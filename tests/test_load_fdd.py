"""Tests for src.load_fdd (no actual CSV I/O)."""
from __future__ import annotations

from pathlib import Path

from src import load_fdd


def test_label_from_filename():
    assert load_fdd.label_from_filename(Path("FCU_FaultFree.csv")) == "FaultFree"
    assert (
        load_fdd.label_from_filename(Path("FCU_OADMPRStuck_100.csv"))
        == "OADMPRStuck_100"
    )
