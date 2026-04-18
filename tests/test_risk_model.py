"""Tests for src.risk_model (pure-function pieces)."""
from __future__ import annotations

from src import risk_model


def test_climate_stress_index_monotonic():
    baseline = risk_model.climate_stress_index(72, 50)
    assert abs(baseline) < 1e-9

    hot_humid = risk_model.climate_stress_index(95, 80)
    assert hot_humid > baseline

    cold_dry = risk_model.climate_stress_index(20, 20)
    mild_comfy = risk_model.climate_stress_index(40, 50)
    assert cold_dry > mild_comfy
