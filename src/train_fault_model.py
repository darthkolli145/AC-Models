"""Train a multi-class fault-family classifier for the LBNL FCU dataset.

Input : data/processed/fdd_hourly.parquet (from src.load_fdd)
Output: models/fault_family_clf.joblib
        reports/figures/confusion_matrix.png
        reports/fault_classification_report.txt

Usage:
    python -m src.train_fault_model
    python -m src.train_fault_model --target fault_label  # full 48-class version
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import FIGURES_DIR, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR
from .features import build_feature_frame


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return build_feature_frame(df)


def train(
    parquet_path: Path = PROCESSED_DIR / "fdd_hourly.parquet",
    target: str = "fault_family",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    df = load_dataset(parquet_path)
    df = df.dropna(subset=["ts"]).copy()
    df["ts"] = pd.to_datetime(df["ts"])
    y = df[target].astype(str)
    X = df.drop(columns=["ts", "fault_label", "fault_family", "is_faulty"])
    X = X.apply(pd.to_numeric, errors="coerce").fillna(X.median(numeric_only=True))

    # Per-fault_label temporal split: within each fault_label, sort rows by
    # timestamp and put the first (1 - test_size) fraction into train and the
    # last test_size fraction into test. This prevents temporal leakage
    # between adjacent minutes of the same CSV while still ensuring every
    # fault_label is represented in both splits.
    train_idx: list = []
    test_idx: list = []
    for _, sub in df.groupby(df["fault_label"].astype(str), sort=True):
        ordered = sub["ts"].sort_values().index
        n_train = int(np.floor(len(ordered) * (1 - test_size)))
        train_idx.extend(ordered[:n_train].tolist())
        test_idx.extend(ordered[n_train:].tolist())

    X_tr = X.loc[train_idx]
    X_te = X.loc[test_idx]
    y_tr = y.loc[train_idx]
    y_te = y.loc[test_idx]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", HistGradientBoostingClassifier(
            max_depth=8, max_iter=300, learning_rate=0.08,
            l2_regularization=1.0, random_state=random_state,
        )),
    ])
    model.fit(X_tr, y_tr)

    preds = model.predict(X_te)
    report_txt = classification_report(y_te, preds, digits=3)
    macro_f1 = f1_score(y_te, preds, average="macro")
    print(report_txt)
    print(f"macro F1 = {macro_f1:.3f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODELS_DIR / f"{target}_clf.joblib"
    joblib.dump({"model": model, "feature_names": list(X.columns),
                 "classes": list(model.classes_), "target": target}, model_path)

    (REPORTS_DIR / f"{target}_classification_report.txt").write_text(report_txt)

    labels = sorted(y.unique())
    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay.from_predictions(
        y_te, preds, labels=labels, xticks_rotation=45, normalize="true",
        ax=ax, colorbar=False,
    )
    ax.set_title(f"Normalized confusion matrix - {target}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"confusion_matrix_{target}.png", dpi=150)
    plt.close(fig)

    summary = {
        "target": target,
        "macro_f1": macro_f1,
        "n_train": len(X_tr),
        "n_test": len(X_te),
        "classes": labels,
        "model_path": str(model_path),
        "split_strategy": "per-label-temporal",
    }
    (REPORTS_DIR / f"{target}_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet", default=str(PROCESSED_DIR / "fdd_hourly.parquet")
    )
    parser.add_argument(
        "--target",
        default="fault_family",
        choices=["fault_family", "fault_label", "is_faulty"],
    )
    args = parser.parse_args()
    train(parquet_path=Path(args.parquet), target=args.target)


if __name__ == "__main__":
    main()
