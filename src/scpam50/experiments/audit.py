"""Experiment 1: is a cell-level PAM50 classifier learning subtypes or patients?

Three complementary tests on the same model (2,000 HVGs + logistic regression):

1. Split design: identical model evaluated with a cell-level split (the common
   design) and a donor-level split (every tumour is unseen at test time).
2. Patient fingerprint probe: can the same features identify *which patient* a
   cell came from? If yes, a cell-level split lets the model look patients up.
3. Donor-level label permutation: PAM50 labels are shuffled *between tumours*
   (all cells of a tumour keep one shared, now meaningless, label). Any
   performance above chance under a split design is then pure patient memorisation.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import config as C
from .. import plotting as pl
from ..data import load
from ..evaluation import (aggregate_patients, bootstrap_ci, cell_split, donor_split, oof_proba,
                          patient_ids)
from ..features import HVGSelector
from ..models import make_model


def _bal_acc(P, obs):
    from sklearn.metrics import balanced_accuracy_score
    y = obs["label"].astype(str).to_numpy()
    return balanced_accuracy_score(y, np.asarray(C.SUBTYPES)[P.argmax(1)])


def _permuted(obs: pd.DataFrame, rng) -> pd.DataFrame:
    donors = obs.groupby("donor_id")["label"].first()
    shuffled = pd.Series(rng.permutation(donors.to_numpy()), index=donors.index)
    out = obs.copy()
    out["label"] = pd.Categorical(out["donor_id"].map(shuffled), categories=C.SUBTYPES)
    return out


def fingerprint_probe(co) -> dict:
    """Predict the donor of held-out cells from expression alone."""
    y = co.obs["donor_id"].to_numpy()
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=C.SEED)
    m = make_pipeline(HVGSelector(C.N_HVG), StandardScaler(),
                      LogisticRegression(alpha=10.0, max_iter=1000))
    m.fit(co.X[tr], y[tr])
    acc = float((m.predict(co.X[te]) == y[te]).mean())
    n = co.obs["donor_id"].nunique()
    return {"donor_id_accuracy": acc, "n_donors": n, "chance": 1.0 / n,
            "majority": float(pd.Series(y[te]).value_counts(normalize=True).iloc[0])}


def run(quick: bool = False) -> None:
    co = load()
    obs, X = co.obs, co.X
    model = make_model("hvg", "logreg", co.var)
    n_perm = 3 if quick else 20
    out = {}

    # 1) split design --------------------------------------------------------------
    rows, preds = [], {}
    for scheme, splits, key in [("cell", cell_split(obs), None), ("donor", donor_split(obs), "donor_id")]:
        P, fold = oof_proba(model, X, obs, splits, check_key=key)
        preds[scheme] = P
        y = obs["label"].astype(str).to_numpy()
        yhat = np.asarray(C.SUBTYPES)[P.argmax(1)]
        cell = bootstrap_ci(y, yhat, groups=patient_ids(obs["donor_id"]), n=300 if quick else 1000)
        pt = aggregate_patients(P, obs)
        pat = bootstrap_ci(pt["label"], pt["pred"], n=300 if quick else 2000, groups=patient_ids(pt.index))
        rows.append({"scheme": scheme, "level": "cell", "balanced_accuracy": cell[0], "ci_low": cell[1], "ci_high": cell[2]})
        rows.append({"scheme": scheme, "level": "patient", "balanced_accuracy": pat[0], "ci_low": pat[1], "ci_high": pat[2]})
        pt.to_csv(C.RESULTS_DIR / f"audit_patient_predictions_{scheme}_split.csv")
        print(scheme, rows[-2:], flush=True)
    split_df = pd.DataFrame(rows)
    split_df.to_csv(C.RESULTS_DIR / "audit_split_design.csv", index=False)
    np.save(C.PROCESSED_DIR / "oof_hvg_logreg_cellsplit.npy", preds["cell"])

    # 2) fingerprint probe -----------------------------------------------------------
    out["fingerprint"] = fingerprint_probe(co)
    print("fingerprint", out["fingerprint"], flush=True)

    # 3) donor-level permutation null --------------------------------------------------
    rng = np.random.default_rng(C.SEED)
    perm_rows = []
    for i in range(n_perm):
        pobs = _permuted(obs, rng)
        for scheme, splits, key in [("cell", cell_split(pobs, seed=C.SEED + i), None),
                                    ("donor", donor_split(pobs, seed=C.SEED + i), "donor_id")]:
            # one fold is enough to estimate the null; keeps 2 x n_perm fits
            tr, te = next(iter(splits))
            Pf, _ = oof_proba(model, X, pobs, [(tr, te)], check_key=key)
            perm_rows.append({"perm": i, "scheme": scheme, "balanced_accuracy": _bal_acc(Pf[te], pobs.iloc[te])})
        print("perm", i, perm_rows[-2:], flush=True)
    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(C.RESULTS_DIR / "audit_permutation_null.csv", index=False)

    # summary ---------------------------------------------------------------------
    out["split_design"] = split_df.to_dict(orient="records")
    out["permutation"] = perm_df.groupby("scheme")["balanced_accuracy"].agg(["mean", "std", "min", "max"]).to_dict(orient="index")
    (C.RESULTS_DIR / "audit_summary.json").write_text(json.dumps(out, indent=2))
    figure(split_df, perm_df, out["fingerprint"])


def figure(split_df: pd.DataFrame, perm_df: pd.DataFrame, fp: dict) -> None:
    import matplotlib.pyplot as plt

    pl.setup()
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), gridspec_kw={"width_ratios": [1.25, 1, 0.8]})

    # a: same model, two split designs
    ax = axes[0]
    levels = ["cell", "patient"]
    x = np.arange(len(levels))
    w = 0.36
    for j, scheme in enumerate(["cell", "donor"]):
        d = split_df[split_df.scheme == scheme].set_index("level").loc[levels]
        xs = x + (j - 0.5) * w
        ax.bar(xs, d.balanced_accuracy, w * 0.92, color=pl.SCHEME_COLORS[scheme],
               label={"cell": "Cell-level split (leaky)", "donor": "Donor-level split"}[scheme])
        ax.errorbar(xs, d.balanced_accuracy, yerr=[d.balanced_accuracy - d.ci_low, d.ci_high - d.balanced_accuracy],
                    fmt="none", ecolor=pl.TEXT, elinewidth=1, capsize=3)
        for xi, v in zip(xs, d.balanced_accuracy):
            ax.text(xi, 0.04, f"{v:.2f}", ha="center", fontsize=9, fontweight="bold", color="white")
    ax.axhline(0.25, color=pl.NEUTRAL, ls="--", lw=1)
    ax.text(1.55, 0.265, "chance", color=pl.TEXT_2, fontsize=8, ha="right")
    ax.set_xticks(x, ["per cell", "per tumour"])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Balanced accuracy (95% CI)")
    ax.set_title("Same model, two evaluation designs")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, fontsize=8)
    pl.panel_label(ax, "a")

    # b: permutation null
    ax = axes[1]
    rng = np.random.default_rng(0)
    for k, scheme in enumerate(["cell", "donor"]):
        v = perm_df[perm_df.scheme == scheme].balanced_accuracy.to_numpy()
        ax.scatter(k + rng.uniform(-0.12, 0.12, len(v)), v, s=22, color=pl.SCHEME_COLORS[scheme],
                   edgecolor="white", linewidth=0.6, zorder=3)
        ax.text(k, v.max() + 0.05, f"mean {v.mean():.2f}", ha="center", fontsize=8.5)
    ax.axhline(0.25, color=pl.NEUTRAL, ls="--", lw=1)
    ax.set_xticks([0, 1], ["cell-level\nsplit", "donor-level\nsplit"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Balanced accuracy, shuffled labels")
    ax.set_title("Labels shuffled between tumours")
    pl.panel_label(ax, "b")

    # c: fingerprint probe
    ax = axes[2]
    vals = [fp["donor_id_accuracy"], fp["majority"], fp["chance"]]
    names = ["model", "majority\ntumour", "uniform\nchance"]
    ax.bar(range(3), vals, 0.6, color=[pl.SCHEME_COLORS["cell"], pl.NEUTRAL, pl.NEUTRAL])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.03, f"{v:.1%}" if v < 0.1 else f"{v:.0%}", ha="center", fontsize=8.5)
    ax.set_xticks(range(3), names)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel(f"Accuracy (1 of {fp['n_donors']} tumours)")
    ax.set_title("Which tumour is this cell from?")
    pl.panel_label(ax, "c")

    fig.tight_layout(w_pad=2.5)
    pl.save(fig, "fig1_shortcut_audit")
