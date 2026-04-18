"""Tests for src.config."""
from __future__ import annotations

from src import config


def test_fault_family_lookup():
    assert config.fault_family("FaultFree") == "none"
    assert config.fault_family("FilterRestriction_50%") == "airflow"
    assert config.fault_family("OADMPRStuck_100") == "damper"
    assert config.fault_family("NonExistent") == "other"


def test_project_paths_exist():
    assert config.ROOT.is_dir()
    assert config.DATA_DIR.is_dir()
    assert config.PROCESSED_DIR.is_dir()
    assert config.ROOT in config.DATA_DIR.parents or config.DATA_DIR.parent == config.ROOT
    assert config.DATA_DIR in config.PROCESSED_DIR.parents
