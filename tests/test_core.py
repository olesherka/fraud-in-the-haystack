"""Tests of the model, feature engineering and drift statistics (no web framework needed)."""
import numpy as np
import pandas as pd
from conftest import to_payload

from fraud.data import FEATURES, add_features
from fraud.metrics import expected_cost, psi
from fraud.model import FraudScorer


def test_hour_is_derived_from_time():
    df = add_features(pd.DataFrame({"Time": [0, 3599, 3600, 90000], "Amount": [1, 2, 3, 4]}))
    assert df["hour"].tolist() == [0, 0, 1, 1]          # 90,000 s = 25 h -> hour 1 of the next day
    assert df["night"].tolist() == [True, True, True, True]


def test_amount_bands_and_log():
    df = add_features(pd.DataFrame({"hour": [12, 12, 12], "Amount": [5.0, 50.0, 500.0]}))
    assert df["amount_band"].astype(str).tolist() == ["< EUR 10", "EUR 10-100", "> EUR 100"]
    assert np.allclose(df["log_amount"], np.log1p([5, 50, 500]))


def test_scorer_separates_fixture_cases(samples):
    s = FraudScorer()
    p = s.score([to_payload(r) for _, r in samples.iterrows()])
    assert s.meta["features"] == FEATURES
    assert (p[samples.Class == 1] > s.threshold).all()
    assert (p[samples.Class == 0] < s.threshold).all()


def test_psi_is_zero_for_identical_and_large_for_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 20000)
    assert psi(ref, ref) < 1e-6
    assert psi(ref, rng.normal(0, 1, 20000)) < 0.01           # same distribution, new sample
    assert psi(ref, rng.normal(1.0, 1, 20000)) > 0.25         # one-SD mean shift = significant drift


def test_expected_cost_counts_errors():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.1, 0.8, 0.2])
    assert expected_cost(y, p, 0.5, ratio=50) == 50 * 1 + 1 * 1
