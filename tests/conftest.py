import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def samples() -> pd.DataFrame:
    """Six real test-period transactions: 3 frauds the model blocks, 3 legitimate ones it approves."""
    return pd.read_csv(ROOT / "tests" / "fixtures" / "sample_transactions.csv")


def to_payload(row: pd.Series) -> dict:
    return {k: float(v) for k, v in row.items() if k != "Class"}
