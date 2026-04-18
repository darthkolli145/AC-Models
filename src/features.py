"""Feature engineering for the FCU fault model and EIA joins."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLS = [
    # Weather / environment (the features we can also get for EIA regions)
    "FCU_OAT", "FCU_OA_HUMD",
    # Zone / room signals
    "RM_TEMP", "RMCLGSPT", "RMHTGSPT",
    # Coil / airflow
    "FCU_MAT", "FCU_DAT", "FCU_RAT",
    "FCU_CVLV", "FCU_HVLV",
    "FCU_CLG_GPM", "FCU_HTG_GPM",
    "FCU_DA_CFM", "FCU_OA_CFM",
    "FCU_DMPR", "FCU_SPD",
    # Humidity
    "FCU_MA_HUMD", "FCU_DA_HUMD", "FCU_RA_HUMD",
]

# Subset used for "weather-only" risk scoring that can be applied to the
# EIA regional data (since we can derive OAT proxies from season/latitude).
WEATHER_COLS = ["FCU_OAT", "FCU_OA_HUMD", "month", "hour", "is_cooling_season"]


def add_time_features(df: pd.DataFrame, ts_col: str = "ts") -> pd.DataFrame:
    out = df.copy()
    ts = pd.to_datetime(out[ts_col])
    out["month"] = ts.dt.month
    out["hour"] = ts.dt.hour
    out["dayofweek"] = ts.dt.dayofweek
    out["is_cooling_season"] = ts.dt.month.isin([5, 6, 7, 8, 9]).astype(int)
    return out


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Cheap physics-motivated deltas useful for fault discrimination."""
    out = df.copy()
    if {"FCU_RAT", "FCU_DAT"}.issubset(out.columns):
        out["dT_supply"] = out["FCU_RAT"] - out["FCU_DAT"]
    if {"FCU_CLG_EWT", "FCU_CLG_RWT"}.issubset(out.columns):
        out["dT_cool_water"] = out["FCU_CLG_RWT"] - out["FCU_CLG_EWT"]
    if {"FCU_HTG_EWT", "FCU_HTG_RWT"}.issubset(out.columns):
        out["dT_heat_water"] = out["FCU_HTG_EWT"] - out["FCU_HTG_RWT"]
    if {"FCU_OAT", "RM_TEMP"}.issubset(out.columns):
        out["oat_minus_rm"] = out["FCU_OAT"] - out["RM_TEMP"]
    if {"FCU_OA_CFM", "FCU_DA_CFM"}.issubset(out.columns):
        denom = out["FCU_DA_CFM"].replace(0, np.nan)
        out["oa_fraction"] = (out["FCU_OA_CFM"] / denom).clip(lower=0, upper=1.5)
    return out


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = add_time_features(df)
    out = add_derived(out)
    feats = [c for c in FEATURE_COLS if c in out.columns]
    extra = [
        "dT_supply", "dT_cool_water", "dT_heat_water",
        "oat_minus_rm", "oa_fraction",
        "month", "hour", "dayofweek", "is_cooling_season",
    ]
    feats = feats + [c for c in extra if c in out.columns]
    keep = ["ts", "fault_label", "fault_family", "is_faulty"] + feats
    return out[[c for c in keep if c in out.columns]]


def oat_bin(x: float) -> str:
    if pd.isna(x):
        return "unknown"
    if x < 32:
        return "freeze"
    if x < 50:
        return "cold"
    if x < 70:
        return "mild"
    if x < 85:
        return "warm"
    if x < 95:
        return "hot"
    return "extreme_hot"
