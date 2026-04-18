"""Project paths and shared constants."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
FDD_DIR = ROOT / "LBNL_FDD_Dataset_FCU"
DATA_DIR = ROOT / "data"
RAW_EIA_DIR = DATA_DIR / "raw" / "eia"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

for p in (RAW_EIA_DIR, PROCESSED_DIR, MODELS_DIR, FIGURES_DIR):
    p.mkdir(parents=True, exist_ok=True)

EIA_API_KEY = os.getenv("EIA_API_KEY", "")
EIA_BASE_URL = "https://api.eia.gov/v2/electricity/rto/daily-region-data/data/"

# Fault classes present in the LBNL FCU dataset. Filenames minus the
# "FCU_" prefix and ".csv" suffix are treated as the fault label.
FAULT_FREE_LABEL = "FaultFree"

# Columns common across all FCU csvs.
FDD_NUMERIC_COLS = [
    "FCU_CTRL", "FAN_CTRL", "RM_TEMP", "RMCLGSPT", "RMHTGSPT",
    "FCU_MAT", "FCU_DAT", "FCU_RAT",
    "FCU_CVLV", "FCU_CVLV_DM", "FCU_CLG_GPM", "FCU_CLG_EWT", "FCU_CLG_RWT",
    "FCU_HVLV", "FCU_HVLV_DM", "FCU_HTG_GPM", "FCU_HTG_EWT", "FCU_HTG_RWT",
    "FCU_DA_CFM", "FCU_OA_CFM", "FCU_DMPR", "FCU_DMPR_DM", "FCU_SPD",
    "FCU_OAT", "FCU_WAT",
    "FCU_MA_HUMD", "FCU_OA_HUMD", "FCU_DA_HUMD", "FCU_RA_HUMD",
]

# Simple taxonomy grouping fault csvs into severity / family buckets.
FAULT_FAMILIES: dict[str, str] = {
    "FaultFree": "none",
    "Control_CoolingReverse": "control",
    "Control_HeatingReverse": "control",
    "Control_Unstable": "control",
    "FanOutletBlockage": "airflow",
    "FilterRestriction_10%": "airflow",
    "FilterRestriction_20%": "airflow",
    "FilterRestriction_50%": "airflow",
    "Fouling_Cooling_Airside_Minor": "fouling",
    "Fouling_Cooling_Airside_Moderate": "fouling",
    "Fouling_Cooling_Airside_Severe": "fouling",
    "Fouling_Cooling_Waterside_Minor": "fouling",
    "Fouling_Cooling_Waterside_Moderate": "fouling",
    "Fouling_Cooling_Waterside_Severe": "fouling",
    "Fouling_Heating_Airside_Minor": "fouling",
    "Fouling_Heating_Airside_Moderate": "fouling",
    "Fouling_Heating_Airside_Severe": "fouling",
    "Fouling_Heating_Waterside_Minor": "fouling",
    "Fouling_Heating_Waterside_Moderate": "fouling",
    "Fouling_Heating_Waterside_Severe": "fouling",
    "OABlockage": "airflow",
    "OADMPRLeak_20": "damper",
    "OADMPRLeak_50": "damper",
    "OADMPRLeak_80": "damper",
    "OADMPRStuck_0": "damper",
    "OADMPRStuck_30": "damper",
    "OADMPRStuck_50": "damper",
    "OADMPRStuck_80": "damper",
    "OADMPRStuck_100": "damper",
    "SensorBias_RMTemp_+2C": "sensor",
    "SensorBias_RMTemp_+4C": "sensor",
    "SensorBias_RMTemp_-2C": "sensor",
    "SensorBias_RMTemp_-4C": "sensor",
    "VLVLeak_Cooling_20": "valve",
    "VLVLeak_Cooling_50": "valve",
    "VLVLeak_Cooling_80": "valve",
    "VLVLeak_Heating_20": "valve",
    "VLVLeak_Heating_50": "valve",
    "VLVLeak_Heating_80": "valve",
    "VLVStuck_Cooling_0": "valve",
    "VLVStuck_Cooling_20": "valve",
    "VLVStuck_Cooling_50": "valve",
    "VLVStuck_Cooling_80": "valve",
    "VLVStuck_Cooling_100": "valve",
    "VLVStuck_Heating_0": "valve",
    "VLVStuck_Heating_20": "valve",
    "VLVStuck_Heating_50": "valve",
    "VLVStuck_Heating_80": "valve",
    "VLVStuck_Heating_100": "valve",
}


def fault_family(label: str) -> str:
    return FAULT_FAMILIES.get(label, "other")
