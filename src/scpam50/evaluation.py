"""Splitting schemes, patient-level aggregation, metrics and uncertainty."""
from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from . import config as C

Split = tuple[np.ndarray, np.ndarray]


def patient_ids(donors) -> np.ndarray:
    """Map sample-level donor IDs to patients (two samples can come from one patient)."""
    return pd.Series(np.asarray(donors, dtype=object)).replace(C.SAME_PATIENT).to_numpy()


# ------------------------------------------------------------------ splits
def cell_split(obs: pd.DataFrame, n_folds: int = C.N_FOLDS, seed: int = C.SEED) -> Iterator[Split]:
    """The common (leaky) design: cells are shuffled regardless of the tumour they came from."""
    yield from StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(obs, obs["label"])


def donor_split(obs: pd.DataFrame, n_folds: int = C.N_FOLDS, seed: int = C.SEED) -> Iterator[Split]:
    """Every patient is entirely in train or entirely in test; folds stratified by subtype."""
    sgk = StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed)
    yield from sgk.split(obs, obs["label"], groups=patient_ids(obs["donor_id"]))


def cohort_split(obs: pd.DataFrame) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Leave-one-cohort-out: train on 7 studies, test on the unseen 8th."""
    for c in sorted(obs["cohort"].unique()):
        te = np.flatnonzero(obs["cohort"].to_numpy() == c)
        tr = np.flatnonzero(obs["cohort"].to_numpy() != c)
        yield c, tr, te


def assert_disjoint(obs: pd.DataFrame, tr: np.ndarray, te: np.ndarray, key: str = "donor_id") -> None:
    units = patient_ids(obs[key]) if key == "donor_id" else obs[key].to_numpy()
    shared = set(units[tr]) & set(units[te])
    if shared:
        raise AssertionError(f"{len(shared)} {key}(s) in both train and test")


# ------------------------------------------------------------------ cross-validated prediction
def oof_proba(model, X, obs: pd.DataFrame, splits, classes=C.SUBTYPES, check_key: str | None = "donor_id"):
    """Out-of-fold class probabilities for every cell; columns follow ``classes``."""
    y = obs["label"].astype(str).to_numpy()
    P = np.full((X.shape[0], len(classes)), np.nan, dtype=np.float32)
    fold = np.full(X.shape[0], -1)
    for k, (tr, te) in enumerate(splits):
        if check_key:
            assert_disjoint(obs, tr, te, check_key)
        m = clone(model).fit(X[tr], y[tr])
        p = m.predict_proba(X[te])
        cols = [list(m.classes_).index(c) if c in m.classes_ else None for c in classes]
        P[te] = np.column_stack([p[:, j] if j is not None else np.zeros(len(te)) for j in cols])
        fold[te] = k
    return P, fold


# ------------------------------------------------------------------ aggregation & metrics
def aggregate_patients(P: np.ndarray, obs: pd.DataFrame, classes=C.SUBTYPES) -> pd.DataFrame:
    """Tumour-level call = mean of cell log-probabilities (product-of-experts), argmax."""
    logp = pd.DataFrame(np.log(np.clip(P, 1e-6, 1)), columns=classes, index=obs.index)
    logp["donor_id"] = obs["donor_id"].to_numpy()
    agg = logp.groupby("donor_id").mean()
    out = pd.DataFrame(index=agg.index)
    out["label"] = obs.groupby("donor_id")["label"].first().astype(str)
    out["cohort"] = obs.groupby("donor_id")["cohort"].first()
    out["pred"] = np.asarray(classes)[agg[classes].to_numpy().argmax(1)]
    frac = pd.DataFrame(P.argmax(1), index=obs.index, columns=["k"]).assign(donor_id=obs["donor_id"].to_numpy())
    for i, c in enumerate(classes):
        out[f"frac_{c}"] = (frac["k"] == i).groupby(frac["donor_id"]).mean()
    return out


def scores(y_true, y_pred) -> dict:
    return {
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
    }


def cell_and_patient_scores(P: np.ndarray, obs: pd.DataFrame, classes=C.SUBTYPES) -> dict:
    y = obs["label"].astype(str).to_numpy()
    yhat = np.asarray(classes)[P.argmax(1)]
    pt = aggregate_patients(P, obs, classes)
    cell = {f"cell_{k}": v for k, v in scores(y, yhat).items()}
    pat = {f"patient_{k}": v for k, v in scores(pt["label"], pt["pred"]).items()}
    return {**cell, **pat}


def bootstrap_ci(y_true, y_pred, metric=balanced_accuracy_score, n: int = 2000, seed: int = C.SEED,
                 groups=None) -> tuple[float, float, float]:
    """Percentile CI; resamples patients (rows), or clusters if ``groups`` is given."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    if groups is None:
        units = [np.array([i]) for i in range(len(y_true))]
    else:
        groups = np.asarray(groups)
        units = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    stats = []
    for _ in range(n):
        idx = np.concatenate([units[i] for i in rng.integers(0, len(units), len(units))])
        if len(np.unique(y_true[idx])) < 2:
            continue
        stats.append(metric(y_true[idx], y_pred[idx]))
    return float(metric(y_true, y_pred)), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def expected_calibration_error(P: np.ndarray, y_idx: np.ndarray, n_bins: int = 15) -> float:
    conf = P.max(1)
    correct = P.argmax(1) == y_idx
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)
