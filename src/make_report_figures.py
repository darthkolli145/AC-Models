"""Render headline figures + ``reports/summary.md`` for AC-Models."""
from __future__ import annotations

import argparse, datetime as _dt, json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src import config, recommend

EIA_PATH = config.RAW_EIA_DIR / "eia930_daily_demand.parquet"
REC_PATH = config.REPORTS_DIR / "regional_recommendations.csv"
FDD_PATH = config.PROCESSED_DIR / "fdd_hourly.parquet"
FF_SUMMARY = config.REPORTS_DIR / "fault_family_summary.json"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def fig_monthly_demand(eia: pd.DataFrame, out: Path) -> None:
    shape = recommend.demand_profile(eia).pivot(
        index="month", columns="respondent", values="load_ratio").sort_index()
    top = shape.std().sort_values(ascending=False).head(8).index.tolist()
    fig, ax = plt.subplots(figsize=(9, 5))
    for ba in top: ax.plot(shape.index, shape[ba], marker="o", label=ba)
    ax.set_xticks(range(1, 13)); ax.set_xticklabels(MONTHS)
    ax.set_ylabel("demand / annual mean")
    ax.set_title("Most seasonal balancing authorities (EIA-930)")
    ax.grid(alpha=0.3); ax.legend(ncol=4, fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def fig_expected_risk(rec: pd.DataFrame, out: Path) -> None:
    df = rec[rec["respondent"].isin(recommend.CLIMATOLOGY)].copy()
    df = df.sort_values("expected_annual_risk", ascending=True)
    units = sorted(df["recommended_unit"].unique())
    cmap = plt.get_cmap("tab10")
    colors = {u: cmap(i % 10) for i, u in enumerate(units)}
    fig, ax = plt.subplots(figsize=(9, max(6, 0.28 * len(df))))
    ax.barh(df["respondent"], df["expected_annual_risk"],
            color=[colors[u] for u in df["recommended_unit"]])
    ax.set_xlabel("expected annual risk (bias-weighted)")
    ax.set_title(f"Expected annual risk by BA ({len(df)} regions with climatology)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[u]) for u in units]
    ax.legend(handles, units, fontsize=8, loc="lower right"); ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def fig_cost_vs_risk(rec: pd.DataFrame, out: Path) -> None:
    cmap = plt.get_cmap("Set1")
    colors = {r: cmap(i) for i, r in enumerate(sorted(rec["regime"].unique()))}
    fig, ax = plt.subplots(figsize=(9, 6))
    for regime, g in rec.groupby("regime"):
        ax.scatter(g["expected_annual_risk"], g["expected_5yr_cost_usd"],
                   c=[colors[regime]], label=regime, s=42, alpha=0.85,
                   edgecolor="white", linewidth=0.5)
    for _, r in rec.nlargest(10, "expected_annual_risk").iterrows():
        ax.annotate(r["respondent"],
                    (r["expected_annual_risk"], r["expected_5yr_cost_usd"]),
                    fontsize=8, xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("expected annual risk"); ax.set_ylabel("expected 5-year cost (USD)")
    ax.set_title("Cost vs. risk per balancing authority")
    ax.grid(alpha=0.3); ax.legend(title="regime", fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def _md_table(df: pd.DataFrame) -> str:
    fmt = {"expected_annual_risk": "{:.4f}".format,
           "expected_5yr_cost_usd": "{:,.2f}".format}
    out = ["| " + " | ".join(df.columns) + " |",
           "| " + " | ".join(["---"] * len(df.columns)) + " |"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt.get(c, str)(r[c]) for c in df.columns) + " |")
    return "\n".join(out)


def write_summary(rec: pd.DataFrame, eia: pd.DataFrame, out_dir: Path) -> None:
    fdd = pd.read_parquet(FDD_PATH)
    f1 = json.loads(FF_SUMMARY.read_text()).get("macro_f1") if FF_SUMMARY.exists() else None
    cols = ["respondent", "regime", "recommended_unit",
            "expected_annual_risk", "expected_5yr_cost_usd"]
    lo = rec.nsmallest(5, "expected_annual_risk")[cols]
    hi = rec.nlargest(5, "expected_annual_risk")[cols]
    d = pd.to_datetime(eia["date"])
    f1_line = f"- macro_f1 = **{f1:.4f}**" if f1 is not None else "- macro_f1 unavailable"
    md = "\n".join([
        "# AC-Models \u2014 run summary",
        f"_Generated {_dt.date.today().isoformat()}_", "",
        "## Data",
        f"- EIA-930 daily demand: **{len(eia):,}** rows, **{eia['respondent'].nunique()}** BAs, {d.min().date()} \u2192 {d.max().date()}.",
        f"- Processed FDD hourly parquet: **{fdd.shape[0]:,}** rows \u00d7 {fdd.shape[1]} cols, **{fdd['fault_label'].nunique()}** unique fault labels.",
        "", "## Fault-family classifier", f1_line,
        "- split strategy: per-label temporal hold-out.",
        "", "## Top-5 lowest-risk BAs", _md_table(lo),
        "", "## Top-5 highest-risk BAs", _md_table(hi),
        "", "## Artefacts",
        "- reports/figures/monthly_demand_shape.png",
        "- reports/figures/expected_risk_by_ba.png",
        "- reports/figures/cost_vs_risk.png",
        "- reports/regional_recommendations.csv",
        "- models/risk_weather.joblib",
        "- models/fault_family_clf.joblib", "",
    ])
    (out_dir.parent / "summary.md").write_text(md)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(config.FIGURES_DIR))
    out_dir = Path(ap.parse_args().out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    eia = pd.read_parquet(EIA_PATH); rec = pd.read_csv(REC_PATH)
    fig_monthly_demand(eia, out_dir / "monthly_demand_shape.png")
    fig_expected_risk(rec, out_dir / "expected_risk_by_ba.png")
    fig_cost_vs_risk(rec, out_dir / "cost_vs_risk.png")
    write_summary(rec, eia, out_dir)
    print(f"wrote figures + summary to {out_dir}")


if __name__ == "__main__":
    main()
