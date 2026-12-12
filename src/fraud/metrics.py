"""Evaluation helpers: generative quality, privacy, fairness, drift and cost."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors


# ----------------------------------------------------------------------------- generative quality
def prdc(real: np.ndarray, fake: np.ndarray, k: int = 5) -> dict:
    """Precision, recall, density, coverage (Naeem et al., 2020) with k-NN balls.

    precision: share of fake points inside some real point's k-NN ball (realism).
    recall:    share of real points inside some fake point's k-NN ball (diversity).
    coverage:  share of real points whose own k-NN ball contains at least one fake point.
               Low coverage = parts of the real distribution are never generated (mode collapse).
    """
    r_rad = NearestNeighbors(n_neighbors=k + 1).fit(real).kneighbors(real)[0][:, -1]
    f_rad = NearestNeighbors(n_neighbors=k + 1).fit(fake).kneighbors(fake)[0][:, -1]
    d_fr = np.linalg.norm(fake[:, None, :] - real[None, :, :], axis=2)  # (n_fake, n_real)
    precision = float((d_fr <= r_rad[None, :]).any(1).mean())
    recall = float((d_fr.T <= f_rad[None, :]).any(1).mean())
    density = float((d_fr <= r_rad[None, :]).sum(1).mean() / k)
    coverage = float((d_fr.min(0) <= r_rad).mean())
    return {"precision": precision, "recall": recall, "density": density, "coverage": coverage}


def c2st_auc(real: np.ndarray, fake: np.ndarray, seed: int = 0) -> float:
    """Classifier two-sample test: cross-validated ROC-AUC of a gradient-boosting classifier telling real
    from fake (equal numbers of each). 0.5 = indistinguishable, 1.0 = trivially separable."""
    rng = np.random.default_rng(seed)
    fake = fake[rng.choice(len(fake), min(len(fake), len(real)), replace=False)]
    X = np.vstack([real, fake])
    y = np.r_[np.ones(len(real)), np.zeros(len(fake))]
    clf = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, random_state=seed)
    p = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                          method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def mode_occupancy(real: np.ndarray, fake: np.ndarray, centers: np.ndarray) -> dict:
    """Assign real and fake points to the same k-means modes of the REAL data.
    A collapsed generator puts most of its samples into one or two modes."""
    def occ(X):
        lab = np.argmin(((X[:, None, :] - centers[None]) ** 2).sum(2), 1)
        return np.bincount(lab, minlength=len(centers)) / len(X)
    pr, pf = occ(real), occ(fake)
    m = 0.5 * (pr + pf)
    js = 0.5 * (stats.entropy(pr, m, base=2) + stats.entropy(pf + 1e-12, m, base=2))
    return {"real": pr, "fake": pf, "js_divergence": float(js), "modes_used": int((pf > 0.02).sum())}


def dcr(train: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Distance to closest record: for each query point, Euclidean distance to the nearest training point."""
    return NearestNeighbors(n_neighbors=1).fit(train).kneighbors(query)[0][:, 0]


# ----------------------------------------------------------------------------- cost and thresholds
def expected_cost(y, p, thr, ratio: float = 50.0) -> float:
    pred = p >= thr
    return float(ratio * np.sum((y == 1) & ~pred) + np.sum((y == 0) & pred))


THR_GRID = np.unique(np.concatenate([np.geomspace(1e-5, 0.02, 80), np.linspace(0.02, 0.99, 98)]))


def best_threshold(y, p, ratio: float = 50.0) -> float:
    costs = [expected_cost(y, p, t, ratio) for t in THR_GRID]
    return float(THR_GRID[int(np.argmin(costs))])


# ----------------------------------------------------------------------------- fairness
def group_rates(y, pred, groups) -> pd.DataFrame:
    """Per-group false-positive rate (honest customers blocked) and true-positive rate (fraud caught)."""
    df = pd.DataFrame({"y": y, "pred": pred, "g": groups})
    out = df.groupby("g", observed=True).apply(
        lambda d: pd.Series({
            "n": len(d), "frauds": int(d.y.sum()),
            "FPR": d.loc[d.y == 0, "pred"].mean(),
            "TPR": d.loc[d.y == 1, "pred"].mean() if d.y.sum() else np.nan,
        }), include_groups=False)
    return out


def bootstrap_group_ci(y, pred, groups, n_boot: int = 1000, seed: int = 0, stratify_y: bool = True) -> pd.DataFrame:
    """95% percentile bootstrap intervals for per-group FPR and TPR and for the max-min gaps.
    Resampling is stratified by label so that every replicate keeps the rare frauds."""
    rng = np.random.default_rng(seed)
    y, pred, groups = np.asarray(y), np.asarray(pred), np.asarray(groups)
    levels = pd.unique(groups)
    idx_pos, idx_neg = np.where(y == 1)[0], np.where(y == 0)[0]
    rows = []
    for _ in range(n_boot):
        if stratify_y:
            ii = np.r_[rng.choice(idx_pos, len(idx_pos)), rng.choice(idx_neg, len(idx_neg))]
        else:
            ii = rng.integers(0, len(y), len(y))
        yb, pb, gb = y[ii], pred[ii], groups[ii]
        r = {}
        for g in levels:
            m = gb == g
            neg, pos = m & (yb == 0), m & (yb == 1)
            r[f"FPR|{g}"] = pb[neg].mean() if neg.any() else np.nan
            r[f"TPR|{g}"] = pb[pos].mean() if pos.any() else np.nan
        f = [r[f"FPR|{g}"] for g in levels]
        t = [r[f"TPR|{g}"] for g in levels]
        r["FPR gap"] = np.nanmax(f) - np.nanmin(f)
        r["TPR gap"] = np.nanmax(t) - np.nanmin(t)
        rows.append(r)
    B = pd.DataFrame(rows)
    return B.quantile([0.025, 0.5, 0.975]).T.rename(columns={0.025: "low", 0.5: "median", 0.975: "high"})


# ----------------------------------------------------------------------------- drift
def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index with quantile bins of the reference ('expected') sample.
    Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant shift."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_table(ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        ks = stats.ks_2samp(ref[c], cur[c])
        rows.append({"feature": c, "PSI": psi(ref[c], cur[c]), "KS": ks.statistic, "KS p-value": ks.pvalue})
    return pd.DataFrame(rows).set_index("feature").sort_values("PSI", ascending=False)
