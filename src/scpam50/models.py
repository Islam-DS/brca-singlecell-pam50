"""Model zoo. Each factory returns an unfitted scikit-learn estimator."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .features import ColumnSubset, HVGSelector, WithinCellRank


class SpearmanCentroid(BaseEstimator, ClassifierMixin):
    """Nearest-centroid classifier with Spearman correlation, as in the PAM50 assay.

    Centroids are the per-class median of (gene-centred) training profiles. Meant
    for bulk or pseudobulk input: across single cells every PAM50 gene has a median
    of zero, so cell-level centroids would be empty.
    A softmax over the correlations gives probabilities that can be aggregated per
    tumour like the other models.
    """

    def __init__(self, temperature: float = 0.05):
        self.temperature = temperature

    def fit(self, X, y):
        from scipy.stats import rankdata

        X = np.asarray(X, dtype=np.float64)
        self.center_ = np.median(X, axis=0)
        Xc = X - self.center_
        self.classes_ = np.unique(y)
        cent = np.stack([np.median(Xc[y == c], axis=0) for c in self.classes_])
        self.centroids_ = rankdata(cent, axis=1)
        return self

    def _corr(self, X):
        from scipy.stats import rankdata

        R = rankdata(np.asarray(X, dtype=np.float64) - self.center_, axis=1)
        R = (R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + 1e-9)
        K = self.centroids_
        K = (K - K.mean(1, keepdims=True)) / (K.std(1, keepdims=True) + 1e-9)
        return R @ K.T / R.shape[1]

    def predict_proba(self, X):
        s = self._corr(X) / self.temperature
        s -= s.max(1, keepdims=True)
        p = np.exp(s)
        return p / p.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[self._corr(X).argmax(1)]


def _logreg(alpha=10.0, balanced=True, max_iter=2000):
    # alpha is the inverse of the classic C (alpha=10 <=> C=0.1): strong L2 for p >> n_tumours
    return LogisticRegression(alpha=alpha, class_weight="balanced" if balanced else None,
                              max_iter=max_iter, tol=1e-4)


def make_model(features: str, learner: str, var, n_hvg: int = C.N_HVG):
    """Build a pipeline from a feature set and a learner.

    features: 'hvg'      - top-N highly variable genes, chosen within the training fold
              'hvg_nopam'- as 'hvg', but PAM50 genes are never eligible
              'pam50'    - the 50 PAM50 genes (fixed panel)
              'pam50rank'- PAM50 genes, within-cell ranks (platform-invariant)
              'scores'   - precomputed programme scores (pass score matrix as X)
    learner:  'logreg' | 'hgb' | 'centroid' (pseudobulk only)
    """
    sym = var["symbol"].to_numpy()
    pam_idx = np.flatnonzero(np.isin(sym, C.PAM50_GENES))

    if features == "hvg":
        steps = [HVGSelector(n_top=n_hvg)]
    elif features == "hvg_nopam":
        steps = [HVGSelector(n_top=n_hvg, exclude=pam_idx)]
    elif features == "pam50":
        steps = [ColumnSubset(pam_idx)]
    elif features == "pam50rank":
        steps = [ColumnSubset(pam_idx), WithinCellRank()]
    elif features == "scores":
        steps = []
    else:
        raise ValueError(features)

    if learner == "logreg":
        steps += [StandardScaler(), _logreg()]
    elif learner == "hgb":
        # no early stopping: its internal validation set would be a random cell split
        steps += [HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
                                                 class_weight="balanced", early_stopping=False,
                                                 random_state=C.SEED)]
    elif learner == "centroid":
        steps += [SpearmanCentroid()]
    else:
        raise ValueError(learner)
    return make_pipeline(*steps)
