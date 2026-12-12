"""Loading, checking and splitting the ULB Credit Card Fraud data.

Data: Credit Card Fraud Detection, Machine Learning Group - ULB and Worldline
(Kaggle: mlg-ulb/creditcardfraud). 284,807 card transactions from two days in
September 2013, 492 frauds. V1-V28 are PCA components of confidential features,
so the data are already anonymised.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import DATA_RAW

RAW_SHA256 = "d9ade8e5a6c7b39cf3afef2de0fc10ecf9337c2cebdc6cc59a54b1d9dce007cc"  # creditcard.csv.zip
V_COLS = [f"V{i}" for i in range(1, 29)]
FEATURES = V_COLS + ["log_amount", "hour"]  # model inputs
AMOUNT_BANDS = ["< EUR 10", "EUR 10-100", "> EUR 100"]


def raw_path() -> Path:
    for name in ("creditcard.csv.zip", "creditcard.csv"):
        p = DATA_RAW / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Put creditcard.csv.zip (or creditcard.csv) into {DATA_RAW}. "
        "Download: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
    )


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derived columns used by every stage. Works on raw rows (Time, Amount) and is reused by the API."""
    out = df.copy()
    if "hour" not in out.columns:
        out["hour"] = (out["Time"] // 3600) % 24
    out["log_amount"] = np.log1p(out["Amount"].clip(lower=0))
    out["amount_band"] = pd.cut(out["Amount"], [-np.inf, 10, 100, np.inf], right=False,
                                labels=AMOUNT_BANDS)
    out["night"] = out["hour"].between(0, 5)  # 00:00-05:59
    return out


def load(verify: bool = True) -> pd.DataFrame:
    """Raw file -> checked, de-duplicated, time-sorted frame with derived features."""
    p = raw_path()
    if verify and p.suffix == ".zip" and sha256(p) != RAW_SHA256:
        raise ValueError("creditcard.csv.zip differs from the expected public file (SHA-256 mismatch)")
    df = pd.read_csv(p)
    df = df.drop_duplicates().sort_values("Time", kind="stable").reset_index(drop=True)
    return add_features(df)


def time_split(df: pd.DataFrame, frac: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """First `frac` of transactions in time = development, the rest = test (scored once)."""
    cut = int(len(df) * frac)
    dev, test = df.iloc[:cut].copy(), df.iloc[cut:].copy()
    assert dev["Time"].max() <= test["Time"].min()
    return dev, test
