"""Weather-informed fault-risk modeling.

Two complementary pieces:

1. `family_classifier` - given weather (OAT, humidity, month, hour), predict
   which *fault family* would most likely manifest in an AC unit operating
   under those conditions. This is trained only on *faulty* rows and is
   the "given a fault occurs, what is it" conditional. Accuracy well above
   chance (>2x baseline) confirms different fault families surface under
   different climate regimes.

2. `impact_table` - a lookup of how much each fault family degrades
   operation, measured as the mean absolute deviation of zone temperature
   from setpoint relative to the FaultFree baseline, binned by outdoor
   air temperature. This gives us a "how bad is it" score per (family,
   OAT bin).

The older "P(faulty|weather)" binary model was removed because the LBNL
dataset contains 48 faulty and 1 fault-free CSVs by design, so weather is
uncorrelated with label prevalence (AUC ~= 0.5). Climate stress is
captured instead by the deterministic `climate_stress_index`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

from .config import MODELS_DIR, PROCESSED_DIR
from .features import add_time_features, oat_bin

WEATHER_FEATURES = ["FCU_OAT", "FCU_OA_HUMD", "month", "hour", "is_cooling_season"]


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    out = add_time_features(df)
    out[WEATHER_FEATURES] = out[WEATHER_FEATURES].apply(pd.to_numeric, errors="coerce")
    return out.dropna(subset=WEATHER_FEATURES)


def train_family_classifier(parquet_path: Path) -> dict:
    """P(fault_family | weather) trained only on faulty rows."""
    df = _prep(pd.read_parquet(parquet_path))
    df = df[df["fault_family"] != "none"]
    X = df[WEATHER_FEATURES]
    y = df["fault_family"].astype(str)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    clf = HistGradientBoostingClassifier(
        max_depth=6, max_iter=300, learning_rate=0.08, random_state=42
    )
    clf.fit(X_tr, y_tr)
    acc = float((clf.predict(X_te) == y_te).mean())
    baseline = float(y.value_counts(normalize=True).iloc[0])
    print(f"family | weather accuracy = {acc:.3f} (baseline {baseline:.3f})")
    return {
        "model": clf,
        "feature_names": WEATHER_FEATURES,
        "classes": list(clf.classes_),
        "accuracy": acc,
        "baseline_accuracy": baseline,
    }


def build_impact_table(parquet_path: Path) -> pd.DataFrame:
    """Per (fault_family, OAT bin) operational-impact score.

    We use |RM_TEMP - setpoint| as the headline impact signal because it
    translates directly to occupant comfort, then normalize by the
    fault-free baseline so the score represents *additional* impact
    attributable to the fault family.
    """
    df = pd.read_parquet(parquet_path)
    if "RM_TEMP" not in df.columns:
        raise ValueError("dataset missing RM_TEMP column")

    setpoint = df[["RMCLGSPT", "RMHTGSPT"]].mean(axis=1)
    df = df.assign(
        comfort_abs_dev=(df["RM_TEMP"] - setpoint).abs(),
        oat_band=df["FCU_OAT"].apply(oat_bin),
    )

    baseline = (
        df[df["fault_family"] == "none"]
        .groupby("oat_band", as_index=False)["comfort_abs_dev"].mean()
        .rename(columns={"comfort_abs_dev": "baseline_dev"})
    )

    fam = (
        df[df["fault_family"] != "none"]
        .groupby(["fault_family", "oat_band"], as_index=False)["comfort_abs_dev"].mean()
        .rename(columns={"comfort_abs_dev": "family_dev"})
    )

    impact = fam.merge(baseline, on="oat_band", how="left")
    impact["excess_dev"] = (impact["family_dev"] - impact["baseline_dev"]).clip(lower=0)
    return impact.sort_values(["fault_family", "oat_band"]).reset_index(drop=True)


def climate_stress_index(oat_f: float, humidity: float) -> float:
    """Scalar climate-stress score in [0, 1.5ish].

    Grows with distance from (72F, 50%RH) and is extra punishing for
    hot+humid and cold combinations that load the coils hardest.
    """
    temp_stress = abs(oat_f - 72) / 30.0
    humid_stress = max(0.0, (humidity - 50) / 50.0) + max(0.0, (20 - humidity) / 50.0)
    return float(temp_stress + 0.5 * humid_stress)


def score_region_month(
    oat_f: float,
    humidity: float,
    month: int,
    hour: int,
    bundle: dict,
    impact_table: pd.DataFrame,
) -> dict:
    """Compute risk summary for a single (climate, time) cell."""
    feats = pd.DataFrame([{
        "FCU_OAT": oat_f,
        "FCU_OA_HUMD": humidity,
        "month": month,
        "hour": hour,
        "is_cooling_season": int(month in {5, 6, 7, 8, 9}),
    }])
    probs = bundle["family"]["model"].predict_proba(feats[WEATHER_FEATURES])[0]
    classes = np.array(bundle["family"]["classes"])
    fam_probs = dict(zip(classes, probs))
    band = oat_bin(oat_f)
    impact_by_family = impact_table[impact_table["oat_band"] == band].set_index("fault_family")["excess_dev"]
    expected_impact = float(sum(fam_probs.get(f, 0.0) * impact_by_family.get(f, 0.0) for f in fam_probs))
    stress = climate_stress_index(oat_f, humidity)
    return {
        "top_family": classes[probs.argmax()],
        "top_family_prob": float(probs.max()),
        "family_probs": fam_probs,
        "expected_excess_dev": expected_impact,
        "climate_stress": stress,
        "risk_score": expected_impact * (1 + stress),
        "oat_band": band,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet", default=str(PROCESSED_DIR / "fdd_hourly.parquet")
    )
    args = parser.parse_args()

    family = train_family_classifier(Path(args.parquet))
    impact = build_impact_table(Path(args.parquet))
    print("\nImpact table (excess comfort deviation, F):")
    pivot = impact.pivot(index="fault_family", columns="oat_band", values="excess_dev")
    print(pivot.round(2).to_string())

    out = MODELS_DIR / "risk_weather.joblib"
    joblib.dump({"family": family, "impact_table": impact}, out)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
