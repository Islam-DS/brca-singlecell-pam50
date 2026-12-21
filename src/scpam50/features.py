"""Feature transformers. Everything data-dependent is fitted inside a training fold."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin


def _mean_var(X):
    if sp.issparse(X):
        mean = np.asarray(X.mean(axis=0)).ravel()
        sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
        return mean, sq - mean**2
    return X.mean(axis=0), X.var(axis=0)


class HVGSelector(BaseEstimator, TransformerMixin):
    """Highly variable genes on log-normalised data (Seurat-style binned dispersion).

    Fitted on training cells only, so test tumours never influence the gene set.
    ``force`` genes (column indices) are always kept; ``exclude`` genes never are.
    """

    def __init__(self, n_top: int = 2000, n_bins: int = 20, force=None, exclude=None):
        self.n_top = n_top
        self.n_bins = n_bins
        self.force = force
        self.exclude = exclude

    def fit(self, X, y=None):
        mean, var = _mean_var(X)
        mean = np.maximum(mean, 1e-12)
        disp = np.log(np.maximum(var, 1e-12) / mean)
        bins = np.digitize(mean, np.quantile(mean, np.linspace(0, 1, self.n_bins + 1)[1:-1]))
        z = np.zeros_like(disp)
        for b in np.unique(bins):
            m = bins == b
            sd = disp[m].std()
            z[m] = (disp[m] - disp[m].mean()) / (sd if sd > 0 else 1.0)
        z[mean <= 1e-3] = -np.inf
        if self.exclude is not None:
            z[np.asarray(self.exclude)] = -np.inf
        order = np.argsort(-z)[: self.n_top]
        if self.force is not None:
            order = np.union1d(order, np.asarray(self.force))
        self.support_ = np.sort(order)
        return self

    def transform(self, X):
        Xs = X[:, self.support_]
        return Xs.toarray() if sp.issparse(Xs) else Xs


class ColumnSubset(BaseEstimator, TransformerMixin):
    """Fixed, label-free gene panel (e.g. the 50 PAM50 genes)."""

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        self.support_ = np.asarray(self.columns)
        return self

    def transform(self, X):
        Xs = X[:, self.support_]
        return Xs.toarray() if sp.issparse(Xs) else Xs


class WithinCellRank(BaseEstimator, TransformerMixin):
    """Replace each cell's values by their within-cell ranks (scaled to [0, 1]).

    Ranks are invariant to any monotone per-cell distortion (library size,
    capture efficiency, platform), the single-cell analogue of the Spearman
    centroid used by the clinical PAM50 assay. Needs no fitting, so it cannot
    leak information across tumours or cohorts.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        from scipy.stats import rankdata

        X = np.asarray(X)
        r = rankdata(X, axis=1, method="average").astype(np.float32)  # ties (zeros) share a rank
        return (r - 1) / max(X.shape[1] - 1, 1)
