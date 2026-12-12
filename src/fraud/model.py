"""The production fraud scorer: training, saving, loading and scoring.

Model: HistGradientBoostingClassifier on 30 features (V1-V28, log_amount, hour),
with the decision threshold chosen to minimise expected cost (a missed fraud costs
50 false alarms) on out-of-fold predictions of the development period.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import __version__
from .data import FEATURES, add_features
from .metrics import best_threshold, expected_cost
from .paths import MODELS, SEED

COST_RATIO = 50.0
MODEL_FILE = MODELS / "model.joblib"
META_FILE = MODELS / "model_meta.json"


def make_model(seed: int = SEED) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=31,
                                          l2_regularization=1.0, early_stopping=False, random_state=seed)


def oof_scores(X, y, seed: int = SEED) -> np.ndarray:
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return cross_val_predict(make_model(seed), X, y, cv=cv, method="predict_proba")[:, 1]


def train(dev: pd.DataFrame, test: pd.DataFrame | None = None, seed: int = SEED, log_mlflow: bool = True,
          out_dir: Path = MODELS, data_sha: str = "") -> dict:
    X, y = dev[FEATURES].to_numpy(), dev["Class"].to_numpy()
    t0 = time.time()
    oof = oof_scores(X, y, seed)
    thr = best_threshold(y, oof, COST_RATIO)
    model = make_model(seed).fit(X, y)
    metrics = {"dev_oof_pr_auc": float(average_precision_score(y, oof)),
               "dev_oof_roc_auc": float(roc_auc_score(y, oof)),
               "dev_oof_cost_50x": expected_cost(y, oof, thr, COST_RATIO)}
    if test is not None:
        pt = model.predict_proba(test[FEATURES].to_numpy())[:, 1]
        yt = test["Class"].to_numpy()
        metrics.update({"test_pr_auc": float(average_precision_score(yt, pt)),
                        "test_cost_50x": expected_cost(yt, pt, thr, COST_RATIO),
                        "test_frauds_caught": int(((pt >= thr) & (yt == 1)).sum()),
                        "test_frauds": int(yt.sum()),
                        "test_false_alarms": int(((pt >= thr) & (yt == 0)).sum())})
    meta = {"model_version": __version__, "features": FEATURES, "threshold": thr, "cost_ratio": COST_RATIO,
            "seed": seed, "trained_rows": int(len(dev)), "trained_frauds": int(y.sum()),
            "data_sha256": data_sha, "train_seconds": round(time.time() - t0, 1), "metrics": metrics,
            "reference_stats": {c: {"mean": float(dev[c].mean()), "std": float(dev[c].std())} for c in FEATURES}}
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / MODEL_FILE.name)
    (out_dir / META_FILE.name).write_text(json.dumps(meta, indent=2))
    if log_mlflow:
        _log_mlflow(model, meta, out_dir)
    return meta


def _log_mlflow(model, meta: dict, out_dir: Path) -> None:
    """Log parameters, metrics and the model files to MLflow (local ./mlruns by default)."""
    try:
        import mlflow
    except ImportError:
        print("mlflow is not installed: skipping experiment tracking (pip install mlflow-skinny)")
        return
    mlflow.set_experiment("fraud-in-the-haystack")
    with mlflow.start_run(run_name=f"hgb-v{meta['model_version']}"):
        mlflow.log_params({**model.get_params(), "threshold": meta["threshold"],
                           "cost_ratio": meta["cost_ratio"], "data_sha256": meta["data_sha256"][:12]})
        mlflow.log_metrics(meta["metrics"])
        mlflow.log_artifact(str(out_dir / MODEL_FILE.name))
        mlflow.log_artifact(str(out_dir / META_FILE.name))


class FraudScorer:
    """Loads the saved model once and scores raw transactions (Time or hour, Amount, V1-V28)."""

    def __init__(self, model_dir: Path = MODELS):
        self.model = joblib.load(model_dir / MODEL_FILE.name)
        self.meta = json.loads((model_dir / META_FILE.name).read_text())
        self.threshold = float(self.meta["threshold"])
        self.version = self.meta["model_version"]

    def score(self, records: list[dict]) -> np.ndarray:
        df = add_features(pd.DataFrame(records))
        return self.model.predict_proba(df[self.meta["features"]].to_numpy())[:, 1]

    def decide(self, records: list[dict]) -> list[dict]:
        p = self.score(records)
        return [{"fraud_probability": float(pi), "decision": "block" if pi >= self.threshold else "approve",
                 "threshold": self.threshold, "model_version": self.version} for pi in p]


if __name__ == "__main__":  # python -m fraud.model  -> retrain and save the production model
    from .data import load, raw_path, sha256, time_split

    df = load()
    dev, test = time_split(df)
    m = train(dev, test, data_sha=sha256(raw_path()))
    print(json.dumps(m["metrics"], indent=2), "\nthreshold", m["threshold"])
