"""Load and downsample the LBNL FCU FDD dataset.

The raw dataset has 48 csv files, each with 1-minute resolution data for
the year 2018 (~525k rows, ~84 MB per file). We aggregate to hourly means
per file and tag each row with the fault label derived from the filename.

Usage:
    python -m src.load_fdd                     # hourly resample, full dataset
    python -m src.load_fdd --resample 15T      # 15-minute resample
    python -m src.load_fdd --sample-frac 0.1   # 10%% rows per file (fast dev)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .config import FAULT_FAMILIES, FDD_DIR, FDD_NUMERIC_COLS, PROCESSED_DIR, fault_family


def label_from_filename(path: Path) -> str:
    name = path.stem
    if name.startswith("FCU_"):
        name = name[len("FCU_"):]
    return name


def _read_one(path: Path, resample: str | None, sample_frac: float | None) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Datetime"])
    df = df.rename(columns={"Datetime": "ts"}).set_index("ts")

    keep = [c for c in FDD_NUMERIC_COLS if c in df.columns]
    df = df[keep].apply(pd.to_numeric, errors="coerce")

    if sample_frac is not None and 0 < sample_frac < 1:
        df = df.sample(frac=sample_frac, random_state=0).sort_index()

    if resample:
        df = df.resample(resample).mean()

    df = df.dropna(how="all").reset_index()
    label = label_from_filename(path)
    df["fault_label"] = label
    df["fault_family"] = fault_family(label)
    df["is_faulty"] = int(label != "FaultFree")
    return df


def load_all(
    fdd_dir: Path = FDD_DIR,
    resample: str | None = "1h",
    sample_frac: float | None = None,
    files: list[str] | None = None,
) -> pd.DataFrame:
    csvs = sorted(fdd_dir.glob("FCU_*.csv"))
    if files:
        wanted = set(files)
        csvs = [p for p in csvs if p.name in wanted or p.stem in wanted]
    if not csvs:
        raise FileNotFoundError(f"No FCU_*.csv under {fdd_dir}")

    frames: list[pd.DataFrame] = []
    for p in tqdm(csvs, desc="FCU csvs"):
        frames.append(_read_one(p, resample, sample_frac))
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resample",
        default="1h",
        help="Pandas offset alias for downsampling (e.g. 1h, 15T). Use 'none' to skip.",
    )
    parser.add_argument("--sample-frac", type=float, default=None)
    parser.add_argument(
        "--out",
        default=str(PROCESSED_DIR / "fdd_hourly.parquet"),
        help="Output parquet path.",
    )
    args = parser.parse_args()

    resample = None if args.resample.lower() == "none" else args.resample
    df = load_all(resample=resample, sample_frac=args.sample_frac)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    fam_counts = df["fault_family"].value_counts().to_dict()
    print(
        f"Wrote {len(df):,} rows across {df['fault_label'].nunique()} labels "
        f"to {out}\nfamilies: {fam_counts}"
    )


if __name__ == "__main__":
    main()
