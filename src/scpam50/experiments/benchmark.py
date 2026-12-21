"""Experiment 2: honest benchmark under donor-level cross-validation.

Questions:
* Which representation carries transferable subtype signal: genome-wide HVGs,
  the 50-gene PAM50 panel, or curated programme scores?
* Does a non-linear learner help once patient memorisation is impossible?
* PAM50 labels were assigned from tumour pseudobulk expression, so PAM50-gene models
  partly re-derive the label. Is there signal once those 50 genes are removed?
* Does single-cell resolution beat simply averaging each tumour (pseudobulk)?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.base import clone

from .. import config as C
from .. import plotting as pl
from ..data import load
from ..evaluation import (aggregate_patients, bootstrap_ci, donor_split, expected_calibration_error,
                          oof_proba, patient_ids, scores)
from ..models import make_model

CONFIGS = [
    # (name, features, learner, matrix)
    ("HVG-2000 + logistic", "hvg", "logreg", "expr"),
    ("HVG-2000 + gradient boosting", "hvg", "hgb", "expr"),
    ("HVG-2000 without PAM50 genes + logistic", "hvg_nopam", "logreg", "expr"),
    ("PAM50 genes + logistic", "pam50", "logreg", "expr"),
    ("PAM50 ranks + logistic", "pam50rank", "logreg", "expr"),
    ("Programme scores + logistic", "scores", "logreg", "scores"),
    ("Programme scores + gradient boosting", "scores", "hgb", "scores"),
]
PSEUDOBULK = [
    ("Pseudobulk HVG + logistic", "hvg", "logreg"),
    ("Pseudobulk PAM50 + logistic", "pam50", "logreg"),
    ("Pseudobulk PAM50 + Spearman centroid", "pam50", "centroid"),
]
OOF_DIR = C.PROCESSED_DIR / "oof"


def cached_oof(co, feats: str, learner: str, matrix: str, splits, resume: bool = False) -> np.ndarray:
    """Out-of-fold probabilities; ``resume`` reuses a stored run of the same configuration."""
    path = OOF_DIR / f"{feats}_{learner}.npy"
    if resume and path.exists():
        return np.load(path)
    X = co.X if matrix == "expr" else co.scores.loc[co.obs.index].to_numpy(np.float32)
    P, _ = oof_proba(make_model(feats, learner, co.var), X, co.obs, splits)
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    np.save(path, P)
    return P


def pseudobulk(co, folds: pd.Series, feats: str, learner: str) -> pd.DataFrame:
    """Average each tumour's cells, then classify tumours (same donor folds)."""
    donors = co.obs["donor_id"].to_numpy()
    uniq, inv = np.unique(donors, return_inverse=True)
    M = sp.csr_matrix((np.ones(len(donors)), (inv, np.arange(len(donors)))), shape=(len(uniq), len(donors)))
    M = sp.diags(1.0 / np.asarray(M.sum(1)).ravel()) @ M
    Xb = (M @ co.X).tocsr()
    y = co.obs.groupby("donor_id")["label"].first().loc[uniq].astype(str).to_numpy()
    f = folds.loc[uniq].to_numpy()
    model = make_model(feats, learner, co.var)
    pred = np.empty(len(uniq), dtype=object)
    for k in np.unique(f):
        tr, te = f != k, f == k
        pred[te] = clone(model).fit(Xb[tr], y[tr]).predict(Xb[te])
    return pd.DataFrame({"label": y, "pred": pred}, index=uniq)


def run(quick: bool = False, resume: bool = False) -> None:
    co = load()
    obs = co.obs
    splits = list(donor_split(obs))
    fold_of_cell = np.empty(len(obs), dtype=int)
    for k, (_, te) in enumerate(splits):
        fold_of_cell[te] = k
    donor_fold = pd.Series(fold_of_cell, index=obs["donor_id"].to_numpy()).groupby(level=0).first()

    y = obs["label"].astype(str).to_numpy()
    y_idx = np.array([C.SUBTYPES.index(v) for v in y])
    nboot = 300 if quick else 2000
    configs = CONFIGS[:3] if quick else CONFIGS
    rows, patient_tables = [], {}

    for name, feats, learner, matrix in configs:
        P = cached_oof(co, feats, learner, matrix, splits, resume)
        yhat = np.asarray(C.SUBTYPES)[P.argmax(1)]
        pt = aggregate_patients(P, obs)
        patient_tables[name] = pt
        b = bootstrap_ci(pt["label"], pt["pred"], n=nboot, groups=patient_ids(pt.index))
        row = {"model": name, "features": feats, "learner": learner,
               **{f"cell_{k}": v for k, v in scores(y, yhat).items()},
               **{f"patient_{k}": v for k, v in scores(pt["label"], pt["pred"]).items()},
               "patient_bacc_ci_low": b[1], "patient_bacc_ci_high": b[2],
               "cell_ece": expected_calibration_error(P, y_idx)}
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    for name, feats, learner in PSEUDOBULK:
        pb = pseudobulk(co, donor_fold, feats, learner)
        b = bootstrap_ci(pb["label"], pb["pred"], n=nboot, groups=patient_ids(pb.index))
        rows.append({"model": name, "features": f"pseudobulk_{feats}", "learner": learner,
                     **{f"patient_{k}": v for k, v in scores(pb["label"], pb["pred"]).items()},
                     "patient_bacc_ci_low": b[1], "patient_bacc_ci_high": b[2]})
        patient_tables[name] = pb
        print(rows[-1], flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(C.RESULTS_DIR / "benchmark_donor_cv.csv", index=False)

    # paired comparison against the reference model: per-tumour correctness, exact McNemar
    from statsmodels.stats.contingency_tables import mcnemar
    ref = patient_tables[configs[0][0]]
    ref_ok = (ref["label"] == ref["pred"])
    tests = []
    for name, pt in patient_tables.items():
        if name == configs[0][0]:
            continue
        ok = (pt["label"] == pt["pred"]).loc[ref_ok.index]
        table = [[int((ref_ok & ok).sum()), int((ref_ok & ~ok).sum())],
                 [int((~ref_ok & ok).sum()), int((~ref_ok & ~ok).sum())]]
        tests.append({"model": name, "vs": configs[0][0], "ref_only_correct": table[0][1],
                      "model_only_correct": table[1][0], "mcnemar_p": mcnemar(table, exact=True).pvalue})
    pd.DataFrame(tests).to_csv(C.RESULTS_DIR / "benchmark_paired_tests.csv", index=False)

    for name, pt in patient_tables.items():
        pt.assign(model=name).to_csv(C.RESULTS_DIR / "benchmark_patient_predictions.csv",
                                     mode="a" if name != configs[0][0] else "w",
                                     header=name == configs[0][0])
    figure(res)


def figure(res: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    pl.setup()
    res = res.sort_values("patient_balanced_accuracy")
    fig, ax = plt.subplots(figsize=(8.2, 0.42 * len(res) + 1.3))
    yy = np.arange(len(res))
    ax.hlines(yy, res.patient_bacc_ci_low, res.patient_bacc_ci_high, color=pl.SCHEME_COLORS["donor"], lw=2)
    ax.scatter(res.patient_balanced_accuracy, yy, s=55, color=pl.SCHEME_COLORS["donor"], zorder=3,
               edgecolor="white", linewidth=1, label="per tumour (95% CI)")
    has_cell = res.cell_balanced_accuracy.notna()
    ax.scatter(res.cell_balanced_accuracy[has_cell], yy[has_cell.to_numpy()], s=40, facecolor="white",
               edgecolor=pl.TEXT_2, linewidth=1.3, zorder=3, label="per cell")
    for yi, v in zip(yy, res.patient_balanced_accuracy):
        ax.text(1.01, yi, f"{v:.2f}", va="center", fontsize=8.5, transform=ax.get_yaxis_transform())
    ax.axvline(0.25, color=pl.NEUTRAL, ls="--", lw=1)
    ax.set_yticks(yy, res.model)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Balanced accuracy on unseen tumours (5-fold donor-level CV)")
    ax.set_title("What generalises to new patients?")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.3, 0), fontsize=8)
    fig.tight_layout()
    pl.save(fig, "fig2_benchmark")
