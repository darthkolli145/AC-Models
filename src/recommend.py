"""Combine EIA regional demand with FCU fault-risk to recommend units.

Approach
--------
1. Load EIA daily demand per region and compute a "cooling-load index"
   (summer demand relative to annual baseline). Regions with a big
   summer spike are cooling-dominated; regions with a winter spike are
   heating-dominated.
2. Attach a monthly climatology estimate (average OAT / humidity) per
   EIA balancing authority. We ship a coarse lookup; users can replace
   it with NOAA data without touching the pipeline.
3. Run the weather-only risk model over each region-month and produce:
      - expected fault probability
      - most likely fault family
4. For each candidate FCU configuration (cooling-heavy vs heating-heavy
   vs balanced), compute the expected annual failure rate in that
   region, weighted by demand. The lowest-risk configuration is the
   recommendation.

This module is intentionally data-light so it runs without any external
weather feed. The climatology below is hand-seeded for a handful of BA
codes; unknown regions fall back to the US average.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import MODELS_DIR, PROCESSED_DIR, RAW_EIA_DIR, REPORTS_DIR
from .features import add_time_features

# Approximate monthly mean outdoor air temperature (F) per BA.
# Values are smoothed climate normals; replace with NOAA for production.
CLIMATOLOGY: dict[str, list[float]] = {
    # Jan  Feb  Mar  Apr  May  Jun  Jul  Aug  Sep  Oct  Nov  Dec
    "CISO": [49, 52, 55, 58, 63, 68, 73, 73, 71, 65, 56, 49],   # California ISO
    "ERCO": [50, 54, 62, 70, 77, 83, 86, 87, 81, 72, 61, 52],   # ERCOT (TX)
    "PJM":  [32, 34, 43, 54, 64, 73, 78, 76, 69, 57, 46, 35],   # PJM (Mid-Atl)
    "MISO": [22, 26, 38, 51, 62, 72, 76, 74, 66, 54, 40, 27],   # MISO (Midwest)
    "NYIS": [31, 33, 41, 52, 62, 71, 76, 75, 68, 57, 46, 35],   # NY ISO
    "ISNE": [27, 28, 37, 48, 58, 68, 74, 72, 64, 53, 43, 32],   # New England
    "SWPP": [36, 40, 49, 58, 67, 77, 82, 81, 73, 61, 48, 38],   # Southwest Power Pool
    "SOCO": [45, 49, 56, 64, 72, 79, 82, 82, 77, 66, 56, 48],   # Southern Co
    "TVA":  [39, 43, 51, 60, 68, 76, 80, 79, 73, 61, 51, 42],   # Tennessee Valley
    "BPAT": [38, 42, 46, 51, 57, 63, 68, 69, 64, 54, 44, 38],   # Bonneville (PNW)
    "FPL":  [67, 69, 72, 76, 80, 83, 84, 84, 83, 79, 74, 69],   # Florida P&L
    "DUK":  [41, 45, 52, 61, 69, 76, 80, 79, 73, 62, 52, 44],   # Duke Carolinas
    "LDWP": [58, 60, 62, 65, 69, 73, 79, 80, 77, 71, 63, 57],   # LA DWP
    "NEVP": [47, 52, 60, 67, 76, 86, 92, 90, 82, 69, 55, 46],   # Nevada Power
    "AZPS": [54, 58, 64, 72, 81, 90, 93, 91, 86, 75, 62, 54],   # Arizona PS
    "PACW": [40, 43, 47, 52, 58, 64, 69, 70, 65, 55, 45, 40],   # Pacificorp West
    "PACE": [27, 32, 41, 49, 58, 67, 74, 72, 63, 51, 38, 28],   # Pacificorp East
    # --- Desert Southwest ---
    "SRP":  [54, 58, 64, 72, 81, 90, 94, 93, 87, 75, 62, 54],   # Salt River Project (Phoenix AZ)
    "TEPC": [52, 55, 61, 68, 76, 86, 89, 87, 83, 72, 60, 52],   # Tucson Electric
    "EPE":  [46, 52, 59, 67, 76, 84, 84, 83, 77, 67, 55, 46],   # El Paso Electric
    "PNM":  [36, 42, 49, 57, 67, 77, 81, 78, 71, 58, 45, 37],   # Public Service New Mexico (ABQ)
    "WALC": [52, 56, 62, 70, 79, 88, 92, 90, 84, 72, 60, 52],   # WAPA Desert Southwest
    "IID":  [56, 61, 66, 72, 80, 88, 93, 92, 86, 75, 63, 55],   # Imperial Irrigation District
    # --- Mountain West / Northern Plains ---
    "PSCO": [30, 33, 41, 48, 57, 68, 74, 72, 63, 51, 39, 31],   # Xcel Colorado (Denver)
    "WACM": [30, 33, 41, 48, 57, 68, 74, 72, 63, 51, 39, 31],   # WAPA Rocky Mountain
    "IPCO": [31, 37, 45, 51, 59, 68, 77, 76, 65, 53, 40, 31],   # Idaho Power (Boise)
    "NWMT": [22, 27, 36, 45, 54, 62, 69, 68, 57, 46, 33, 23],   # NorthWestern Montana (Helena)
    "WAUW": [25, 30, 39, 47, 57, 66, 74, 73, 61, 49, 36, 26],   # WAPA Upper Great Plains (Billings)
    # --- Pacific Northwest ---
    "AVA":  [29, 34, 42, 49, 57, 65, 72, 72, 62, 49, 37, 29],   # Avista (Spokane)
    "PSEI": [42, 44, 47, 51, 57, 62, 67, 67, 62, 54, 46, 41],   # Puget Sound Energy (Seattle)
    "PGE":  [41, 44, 48, 52, 58, 64, 69, 70, 65, 55, 46, 41],   # Portland General Electric
    # --- Northern California ---
    "BANC": [46, 51, 54, 58, 64, 71, 76, 75, 72, 63, 53, 46],   # Balancing Authority of N. CA (Sacramento)
    # --- Southeast humid subtropical ---
    "LGEE": [36, 40, 48, 58, 67, 75, 79, 78, 71, 59, 49, 39],   # Louisville Gas & Electric (KY)
    "AECI": [32, 37, 46, 56, 65, 74, 78, 77, 69, 58, 45, 34],   # Associated Electric Coop (Springfield MO)
    "SPA":  [42, 46, 54, 63, 71, 79, 83, 83, 76, 64, 53, 44],   # Southwestern Power Admin (Little Rock)
    "CPLE": [40, 43, 50, 59, 67, 75, 79, 78, 72, 60, 51, 42],   # Duke Progress East (Raleigh)
    "SCEG": [45, 49, 56, 64, 72, 80, 83, 82, 76, 65, 56, 47],   # SCE&G / Dominion SC (Columbia)
    # --- Florida ---
    "SEC":  [61, 63, 67, 72, 78, 82, 83, 83, 82, 76, 69, 63],   # Seminole Electric (Orlando)
    "JEA":  [55, 58, 63, 69, 76, 81, 83, 82, 79, 72, 64, 57],   # Jacksonville Electric
    "TEC":  [62, 64, 68, 72, 79, 82, 83, 83, 82, 77, 70, 64],   # Tampa Electric
    "TAL":  [52, 55, 61, 67, 75, 81, 83, 82, 79, 69, 60, 54],   # Tallahassee
}
# Rough humidity (% RH) per BA (annual mean).
HUMIDITY: dict[str, float] = {
    "CISO": 65, "ERCO": 65, "PJM": 67, "MISO": 66, "NYIS": 66, "ISNE": 68,
    "SWPP": 62, "SOCO": 72, "TVA": 71, "BPAT": 75, "FPL": 75, "DUK": 70,
    "LDWP": 60, "NEVP": 30, "AZPS": 35, "PACW": 72, "PACE": 55,
    # Desert Southwest
    "SRP": 35, "TEPC": 40, "EPE": 35, "PNM": 40, "WALC": 35, "IID": 35,
    # Mountain West / Northern Plains
    "PSCO": 50, "WACM": 50, "IPCO": 55, "NWMT": 55, "WAUW": 60,
    # Pacific Northwest
    "AVA": 60, "PSEI": 75, "PGE": 72,
    # Northern California
    "BANC": 65,
    # Southeast humid subtropical
    "LGEE": 70, "AECI": 67, "SPA": 70, "CPLE": 70, "SCEG": 70,
    # Florida
    "SEC": 75, "JEA": 75, "TEC": 75, "TAL": 75,
}
US_AVG_OAT = [34, 36, 44, 53, 62, 71, 75, 74, 67, 56, 45, 36]
US_AVG_HUMD = 65.0


def monthly_climatology(respondent: str) -> pd.DataFrame:
    oat = CLIMATOLOGY.get(respondent, US_AVG_OAT)
    humd = HUMIDITY.get(respondent, US_AVG_HUMD)
    return pd.DataFrame({
        "month": list(range(1, 13)),
        "oat_f": oat,
        "humidity": humd,
    })


def demand_profile(eia_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate EIA daily demand to per-BA monthly profiles."""
    df = eia_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    grp = (
        df.groupby(["respondent", "month"], as_index=False)["demand_mwh"]
        .mean()
        .rename(columns={"demand_mwh": "avg_daily_mwh"})
    )
    annual = (
        df.groupby("respondent", as_index=False)["demand_mwh"].mean()
        .rename(columns={"demand_mwh": "annual_avg_mwh"})
    )
    out = grp.merge(annual, on="respondent")
    out["load_ratio"] = out["avg_daily_mwh"] / out["annual_avg_mwh"]
    return out


def summer_winter_index(profile: pd.DataFrame) -> pd.DataFrame:
    summer = profile[profile["month"].isin([6, 7, 8])].groupby("respondent")["load_ratio"].mean()
    winter = profile[profile["month"].isin([12, 1, 2])].groupby("respondent")["load_ratio"].mean()
    idx = pd.DataFrame({"summer_idx": summer, "winter_idx": winter}).reset_index()
    idx["regime"] = np.where(
        idx["summer_idx"] > idx["winter_idx"] + 0.05, "cooling_dominated",
        np.where(idx["winter_idx"] > idx["summer_idx"] + 0.05, "heating_dominated", "balanced"),
    )
    return idx


def score_region_risk(profile: pd.DataFrame, risk_bundle: dict) -> pd.DataFrame:
    from .features import oat_bin
    from .risk_model import WEATHER_FEATURES, climate_stress_index

    fam_model = risk_bundle["family"]["model"]
    fam_classes = np.array(risk_bundle["family"]["classes"])
    impact_table = risk_bundle["impact_table"]
    impact_lookup = impact_table.set_index(["fault_family", "oat_band"])["excess_dev"]

    rows = []
    for respondent, sub in profile.groupby("respondent"):
        clim = monthly_climatology(respondent).merge(sub, on="month")
        clim["respondent"] = respondent
        clim["FCU_OAT"] = clim["oat_f"]
        clim["FCU_OA_HUMD"] = clim["humidity"]
        clim["hour"] = 14
        clim["is_cooling_season"] = clim["month"].isin([5, 6, 7, 8, 9]).astype(int)
        proba = fam_model.predict_proba(clim[WEATHER_FEATURES])
        clim["top_family"] = fam_classes[proba.argmax(axis=1)]
        clim["top_family_prob"] = proba.max(axis=1)
        clim["oat_band"] = clim["FCU_OAT"].apply(oat_bin)
        clim["climate_stress"] = [
            climate_stress_index(t, h)
            for t, h in zip(clim["FCU_OAT"], clim["FCU_OA_HUMD"])
        ]
        oat_bands = clim["oat_band"].to_numpy()
        impact_matrix = np.zeros_like(proba)
        for j, fam in enumerate(fam_classes):
            impact_matrix[:, j] = [impact_lookup.get((fam, b), 0.0) for b in oat_bands]
        clim["expected_excess_dev"] = (proba * impact_matrix).sum(axis=1)
        clim["risk_score"] = clim["expected_excess_dev"] * (1 + clim["climate_stress"])
        rows.append(clim)
    return pd.concat(rows, ignore_index=True)


def annualize(region_risk: pd.DataFrame) -> pd.DataFrame:
    """Demand-weighted annual risk summary per region."""
    def _agg(g: pd.DataFrame) -> pd.Series:
        w = g["load_ratio"] / g["load_ratio"].sum()
        weighted_risk = float((g["risk_score"] * w).sum())
        weighted_impact = float((g["expected_excess_dev"] * w).sum())
        avg_stress = float((g["climate_stress"] * w).sum())
        dominant = g["top_family"].mode().iat[0]
        peak_month = int(g.loc[g["risk_score"].idxmax(), "month"])
        return pd.Series({
            "weighted_risk_score": weighted_risk,
            "weighted_expected_dev_F": weighted_impact,
            "avg_climate_stress": avg_stress,
            "peak_risk_month": peak_month,
            "dominant_fault_family": dominant,
        })

    return (
        region_risk.groupby("respondent", group_keys=False)
        .apply(_agg, include_groups=False)
        .reset_index()
    )


# Unit catalog: per-family resilience multipliers (<1 = robust, >1 = weak).
# Plus cooling/heating/humidity biases used by the regime-level scoring.
UNIT_CATALOG: dict[str, dict] = {
    "Standard-FCU": {
        "cooling_bias": 1.0, "heating_bias": 1.0, "humid_penalty": 1.0,
        "family_resilience": {"valve": 1.0, "fouling": 1.0, "damper": 1.0,
                               "airflow": 1.0, "sensor": 1.0, "control": 1.0},
        "capex_usd": 4500.0,
        "annual_maintenance_usd": 300.0,
        "fault_intervention_usd": 650.0,
    },
    "CoolingOptimized-FCU": {
        "cooling_bias": 0.80, "heating_bias": 1.15, "humid_penalty": 0.95,
        "family_resilience": {"valve": 0.85, "fouling": 0.9, "damper": 1.0,
                               "airflow": 0.9, "sensor": 1.0, "control": 1.05},
        "capex_usd": 5400.0,
        "annual_maintenance_usd": 320.0,
        "fault_intervention_usd": 600.0,
    },
    "HeatingOptimized-FCU": {
        "cooling_bias": 1.15, "heating_bias": 0.80, "humid_penalty": 1.05,
        "family_resilience": {"valve": 0.9, "fouling": 0.95, "damper": 1.05,
                               "airflow": 1.0, "sensor": 1.0, "control": 0.9},
        "capex_usd": 5200.0,
        "annual_maintenance_usd": 320.0,
        "fault_intervention_usd": 620.0,
    },
    "HighHumidity-FCU": {
        "cooling_bias": 0.9, "heating_bias": 1.0, "humid_penalty": 0.75,
        "family_resilience": {"valve": 0.95, "fouling": 0.75, "damper": 0.9,
                               "airflow": 0.95, "sensor": 1.05, "control": 1.0},
        "capex_usd": 5800.0,
        "annual_maintenance_usd": 360.0,
        "fault_intervention_usd": 580.0,
    },
    "AridClimate-FCU": {
        "cooling_bias": 0.9, "heating_bias": 0.95, "humid_penalty": 1.3,
        "family_resilience": {"valve": 1.0, "fouling": 1.05, "damper": 1.1,
                               "airflow": 0.85, "sensor": 0.9, "control": 0.95},
        "capex_usd": 5600.0,
        "annual_maintenance_usd": 310.0,
        "fault_intervention_usd": 610.0,
    },
}


def expected_5yr_cost(
    row: pd.Series, unit_cfg: dict, fault_rate_proxy: float
) -> float:
    """Return a simple 5-year total-cost-of-ownership estimate (USD).

    Formula (no discounting, kept intentionally simple):
        capex + 5 * annual_maintenance + 5 * fault_rate_proxy * fault_intervention

    `fault_rate_proxy` is a per-year expected number of unplanned fault
    interventions. In this module we feed it the bias-scaled
    `weighted_risk_score` computed in `recommend_unit` so the economics
    reflect how well-matched the unit is to the regional climate/regime.
    The `row` argument is accepted for future extensions (e.g. demand
    scaling) but is not strictly required today.
    """
    _ = row  # currently unused; retained for signature stability
    capex = float(unit_cfg["capex_usd"])
    maint = float(unit_cfg["annual_maintenance_usd"])
    fault = float(unit_cfg["fault_intervention_usd"])
    return capex + 5.0 * maint + 5.0 * float(fault_rate_proxy) * fault


def recommend_unit(
    row: pd.Series, humidity: float, regime: str
) -> tuple[str, float, float]:
    """Pick the lowest-risk unit for this region and cost it out.

    Returns
    -------
    (best_unit, best_score, five_yr_cost_for_best)
        `best_score` is the bias-weighted risk score (same math as before).
        `five_yr_cost_for_best` is `expected_5yr_cost` evaluated on the
        winning unit using `best_score` as the fault-rate proxy.
    """
    best, best_score, best_cfg = None, np.inf, None
    dominant = row["dominant_fault_family"]
    for name, cfg in UNIT_CATALOG.items():
        if regime == "cooling_dominated":
            bias = cfg["cooling_bias"]
        elif regime == "heating_dominated":
            bias = cfg["heating_bias"]
        else:
            bias = 0.5 * (cfg["cooling_bias"] + cfg["heating_bias"])
        humidity_factor = cfg["humid_penalty"] if humidity >= 65 else (2 - cfg["humid_penalty"])
        fam_mult = cfg["family_resilience"].get(dominant, 1.0)
        score = row["weighted_risk_score"] * bias * humidity_factor * fam_mult
        if score < best_score:
            best, best_score, best_cfg = name, score, cfg
    five_yr = (
        float(expected_5yr_cost(row, best_cfg, float(best_score)))
        if best_cfg is not None
        else float("nan")
    )
    return best, float(best_score), five_yr


def build_recommendations(eia_df: pd.DataFrame, risk_bundle: dict) -> pd.DataFrame:
    profile = demand_profile(eia_df)
    regimes = summer_winter_index(profile)
    region_risk = score_region_risk(profile, risk_bundle)
    annual = annualize(region_risk).merge(regimes, on="respondent")
    annual["humidity"] = annual["respondent"].map(HUMIDITY).fillna(US_AVG_HUMD)
    recos = annual.apply(
        lambda r: recommend_unit(r, r["humidity"], r["regime"]), axis=1
    )
    annual["recommended_unit"] = [r[0] for r in recos]
    annual["expected_annual_risk"] = [r[1] for r in recos]
    annual["expected_5yr_cost_usd"] = [r[2] for r in recos]
    return annual.sort_values("expected_annual_risk").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eia", default=str(RAW_EIA_DIR / "eia930_daily_demand.parquet")
    )
    parser.add_argument(
        "--risk", default=str(MODELS_DIR / "risk_weather.joblib")
    )
    parser.add_argument(
        "--out", default=str(REPORTS_DIR / "regional_recommendations.csv")
    )
    args = parser.parse_args()

    eia = pd.read_parquet(args.eia) if args.eia.endswith(".parquet") else pd.read_csv(args.eia)
    risk_bundle = joblib.load(args.risk)
    rec = build_recommendations(eia, risk_bundle)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rec.to_csv(out, index=False)
    print(f"wrote {len(rec)} regions -> {out}")
    print(rec.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
