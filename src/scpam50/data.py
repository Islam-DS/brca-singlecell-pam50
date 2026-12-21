"""Build and load the donor-balanced analysis cohort.

The atlas has 242,613 malignant epithelial cells from 136 tumours in 8 cohorts.
Reading all of it (~6 GB of sparse matrix) is unnecessary: we stream the CSR
matrix from disk once and keep at most ``MAX_CELLS_PER_DONOR`` cells per tumour.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config as C

OBS_COLUMNS = ["donor_id", "Pam50", "batch", "disease", "grade", "assay", "Malignancy_Score", "Cytotrace_Score"]


# ------------------------------------------------------------------ h5ad helpers
def _decode(a):
    return np.array([x.decode() if isinstance(x, bytes) else x for x in a], dtype=object)


def _read_obs_column(obs: h5py.Group, name: str) -> pd.Series:
    node = obs[name]
    if isinstance(node, h5py.Group):  # categorical
        cats = _decode(node["categories"][:])
        codes = node["codes"][:]
        values = np.where(codes >= 0, cats[np.clip(codes, 0, None)], None)
        return pd.Series(values, name=name)
    values = node[:]
    if values.dtype.kind in "SO":
        values = _decode(values)
    return pd.Series(values, name=name)


def read_obs(h5: h5py.File, columns: list[str]) -> pd.DataFrame:
    obs = h5["obs"]
    index = _decode(obs[obs.attrs["_index"]][:])
    df = pd.DataFrame({c: _read_obs_column(obs, c).to_numpy() for c in columns}, index=index)
    return df


def _read_rows(X: h5py.Group, rows: np.ndarray, block: int = 8000) -> sp.csr_matrix:
    """Read selected rows of an on-disk CSR matrix by streaming contiguous blocks."""
    indptr = X["indptr"][:]
    n_cols = int(X.attrs["shape"][1])
    rows = np.sort(rows)
    data_parts, index_parts, lengths = [], [], []
    for start in range(0, len(indptr) - 1, block):
        stop = min(start + block, len(indptr) - 1)
        sel = rows[(rows >= start) & (rows < stop)]
        if sel.size == 0:
            continue
        lo, hi = indptr[start], indptr[stop]
        d = X["data"][lo:hi]
        ix = X["indices"][lo:hi]
        for r in sel:
            a, b = indptr[r] - lo, indptr[r + 1] - lo
            data_parts.append(d[a:b])
            index_parts.append(ix[a:b].astype(np.int32))
            lengths.append(b - a)
    new_indptr = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    return sp.csr_matrix(
        (np.concatenate(data_parts), np.concatenate(index_parts), new_indptr),
        shape=(len(rows), n_cols),
    ), rows


# ------------------------------------------------------------------ cohort
@dataclass
class Cohort:
    X: sp.csr_matrix            # log1p(CP10k) expression, cells x genes
    obs: pd.DataFrame           # per-cell metadata (donor, label, cohort, ...)
    var: pd.DataFrame           # gene_id index, 'symbol' column
    scores: pd.DataFrame        # precomputed programme scores (Hallmark / HBCA / EMP)

    @property
    def donors(self) -> pd.DataFrame:
        g = self.obs.groupby("donor_id", observed=True)
        return pd.DataFrame({
            "label": g["label"].first(),
            "cohort": g["cohort"].first(),
            "grade": g["grade"].first(),
            "n_cells": g.size(),
        })


def select_cells(obs: pd.DataFrame, seed: int = C.SEED) -> pd.DataFrame:
    """Donor-level inclusion, then a per-donor cap. Returns the kept rows of ``obs``."""
    lab = obs[obs["Pam50"].isin(C.SUBTYPES)]
    per_donor = lab.groupby("donor_id").size()
    keep_donors = per_donor[per_donor >= C.MIN_CELLS_PER_DONOR].index
    lab = lab[lab["donor_id"].isin(keep_donors)]
    rng = np.random.default_rng(seed)
    parts = []
    for _, g in lab.groupby("donor_id", sort=True):
        n = min(len(g), C.MAX_CELLS_PER_DONOR)
        parts.append(g.iloc[np.sort(rng.choice(len(g), n, replace=False))])
    return pd.concat(parts)


def build(h5ad: Path = C.H5AD_PATH, out_dir: Path = C.PROCESSED_DIR, seed: int = C.SEED) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5ad, "r") as h5:
        obs_keys = list(h5["obs"].keys())
        score_cols = [k for k in obs_keys if k.endswith(C.SCORE_SUFFIXES)]
        obs = read_obs(h5, OBS_COLUMNS + score_cols)
        obs["row"] = np.arange(len(obs))

        kept = select_cells(obs, seed)
        X, rows = _read_rows(h5["X"], kept["row"].to_numpy())
        kept = kept.set_index("row", drop=False).loc[rows]

        var = pd.DataFrame({
            "gene_id": _decode(h5["var"][h5["var"].attrs["_index"]][:]),
            "symbol": _read_obs_column(h5["var"], "feature_name").to_numpy(),
            "biotype": _read_obs_column(h5["var"], "feature_type").to_numpy(),
        })

    detected = np.asarray((X > 0).mean(axis=0)).ravel()
    gene_mask = detected >= C.MIN_GENE_DETECTION
    X = X[:, gene_mask].tocsr()
    var = var.loc[gene_mask].reset_index(drop=True)

    meta = kept[OBS_COLUMNS].copy()
    meta.index = obs.index[kept["row"].to_numpy()]
    meta = meta.rename(columns={"Pam50": "label", "batch": "cohort"})
    meta.to_csv(out_dir / "obs.csv.gz")
    kept[score_cols].set_index(meta.index).astype("float32").to_csv(out_dir / "scores.csv.gz")
    var.to_csv(out_dir / "var.csv.gz", index=False)
    sp.save_npz(out_dir / "X.npz", X.astype(np.float32))

    summary = {
        "source_cells": int(len(obs)),
        "source_donors": int(obs["donor_id"].nunique()),
        "kept_cells": int(X.shape[0]),
        "kept_donors": int(meta["donor_id"].nunique()),
        "kept_genes": int(X.shape[1]),
        "donors_per_subtype": meta.groupby("label")["donor_id"].nunique().to_dict(),
        "donors_per_cohort": meta.groupby("cohort")["donor_id"].nunique().to_dict(),
        "labels_constant_within_donor": bool(
            (obs.dropna(subset=["Pam50"]).groupby("donor_id")["Pam50"].nunique() == 1).all()
        ),
        "seed": seed,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def load(out_dir: Path = C.PROCESSED_DIR) -> Cohort:
    if not (out_dir / "X.npz").exists():
        raise FileNotFoundError(f"No processed cohort in {out_dir}. Run `python -m scpam50 prepare` first.")
    X = sp.load_npz(out_dir / "X.npz").tocsr()
    obs = pd.read_csv(out_dir / "obs.csv.gz", index_col=0)
    var = pd.read_csv(out_dir / "var.csv.gz").set_index("gene_id")
    scores = pd.read_csv(out_dir / "scores.csv.gz", index_col=0)
    obs["label"] = pd.Categorical(obs["label"], categories=C.SUBTYPES)
    return Cohort(X=X, obs=obs, var=var, scores=scores)
