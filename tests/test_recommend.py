"""Tests for src.recommend (data-only functions; no model bundle required)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import recommend


def _synthetic_eia_daily(
    respondents=("A", "B"),
    start: str = "2023-01-01",
    periods: int = 730,
    demand_mwh: float = 1000.0,
) -> pd.DataFrame:
    dates = pd.date_range(start=start, periods=periods, freq="D")
    rows = []
    for r in respondents:
        for d in dates:
            rows.append({"respondent": r, "date": d, "demand_mwh": demand_mwh})
    return pd.DataFrame(rows)


def test_demand_profile_shapes():
    eia = _synthetic_eia_daily()
    prof = recommend.demand_profile(eia)

    expected_cols = {
        "respondent", "month", "avg_daily_mwh", "annual_avg_mwh", "load_ratio",
    }
    assert expected_cols.issubset(set(prof.columns))

    assert len(prof) == 2 * 12
    for respondent, sub in prof.groupby("respondent"):
        assert abs(sub["load_ratio"].mean() - 1.0) < 1e-6


def test_summer_winter_index_regime():
    rows = []
    for m in range(1, 13):
        if m in (6, 7, 8):
            ratio_hot, ratio_cold = 1.5, 0.8
        elif m in (12, 1, 2):
            ratio_hot, ratio_cold = 0.8, 1.5
        else:
            ratio_hot = ratio_cold = 1.0
        rows.append({"respondent": "HOT", "month": m, "load_ratio": ratio_hot})
        rows.append({"respondent": "COLD", "month": m, "load_ratio": ratio_cold})
    profile = pd.DataFrame(rows)

    idx = recommend.summer_winter_index(profile).set_index("respondent")

    assert idx.loc["HOT", "regime"] == "cooling_dominated"
    assert idx.loc["COLD", "regime"] == "heating_dominated"


def test_monthly_climatology_fallback():
    clim = recommend.monthly_climatology("XYZ_UNKNOWN")

    assert len(clim) == 12
    assert list(clim["month"]) == list(range(1, 13))
    assert list(clim["oat_f"]) == list(recommend.US_AVG_OAT)
    assert np.all(clim["humidity"].to_numpy() == recommend.US_AVG_HUMD)
