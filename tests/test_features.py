"""Tests for src.features."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import features


def test_oat_bin_boundaries():
    assert features.oat_bin(31) == "freeze"
    assert features.oat_bin(32) == "cold"
    assert features.oat_bin(50) == "mild"
    assert features.oat_bin(70) == "warm"
    assert features.oat_bin(85) == "hot"
    assert features.oat_bin(95) == "extreme_hot"
    assert features.oat_bin(float("nan")) == "unknown"


def test_add_time_features_minimal():
    df = pd.DataFrame({
        "ts": pd.to_datetime([
            "2024-01-15 03:00:00",
            "2024-07-15 14:00:00",
        ])
    })
    out = features.add_time_features(df)

    assert list(out["month"]) == [1, 7]
    assert list(out["hour"]) == [3, 14]
    assert list(out["is_cooling_season"]) == [0, 1]


def test_add_derived_supply_delta():
    df = pd.DataFrame({
        "FCU_RAT": [72.0, 70.0, 68.5],
        "FCU_DAT": [55.0, 60.0, 50.0],
    })
    out = features.add_derived(df)

    assert "dT_supply" in out.columns
    np.testing.assert_allclose(
        out["dT_supply"].to_numpy(),
        np.array([17.0, 10.0, 18.5]),
    )
