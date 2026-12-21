"""Experiment 5: are the model's explanations biologically credible and stable?

* Coefficients of the standardised HVG logistic model are refitted in each of
  the five donor-level training folds; a gene counts as a stable marker for a
  subtype if it is in that subtype's top-50 positive coefficients in >= 4/5 folds.
* Credibility checks against prior knowledge (written after the gene lists of the
  first version were known, so they are checks, not blinded hypotheses):
  - PAM50 genes should be over-represented among stable markers (hypergeometric test);
  - the HER2-enriched markers should include the 17q12 ERBB2 amplicon;
  - technical gene families (mitochondrial, ribosomal, immunoglobulin, stress)
    should be rare. The same audit is applied to the first version of this
    project (unscaled genes, weak regularisation, cell-level split) for contrast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.base import clone

from .. import config as C
from .. import plotting as pl
from ..data import load
from ..evaluation import donor_split
from ..models import make_model

TOP = 50
MIN_FOLDS = 4
V1_FILES = {  # top-20 gene tables produced by the first version of the project
    "Basal": "v1_top_basal_genes.csv", "Her2": "v1_top_Her2_genes.csv",
    "LumA": "v1_LumA_genes.csv", "LumB": "v1_LumB_genes.csv",
}


def fold_coefficients(co) -> tuple[np.ndarray, list[np.ndarray]]:
    y = co.obs["label"].astype(str).to_numpy()
    coefs, supports = [], []
    for tr, _ in donor_split(co.obs):
        m = clone(make_model("hvg", "logreg", co.var)).fit(co.X[tr], y[tr])
        hvg, lr = m.steps[0][1], m.steps[-1][1]
        full = np.zeros((len(C.SUBTYPES), co.X.shape[1]))
        order = [list(lr.classes_).index(c) for c in C.SUBTYPES]
        full[:, hvg.support_] = lr.coef_[order]
        coefs.append(full)
        supports.append(hvg.support_)
    return np.stack(coefs), supports


def run(quick: bool = False) -> None:
    co = load()
    sym = co.var["symbol"].to_numpy()
    coefs, supports = fold_coefficients(co)          # folds x classes x genes
    universe = np.unique(np.concatenate(supports))   # genes that entered at least one model

    rows, enrich = [], []
    pam = np.isin(sym, C.PAM50_GENES)
    amp = np.isin(sym, C.ERBB2_AMPLICON)
    for k, c in enumerate(C.SUBTYPES):
        top_sets = [set(np.argsort(-coefs[f, k])[:TOP]) for f in range(coefs.shape[0])]
        counts = pd.Series(np.concatenate([list(s) for s in top_sets])).value_counts()
        stable = counts[counts >= MIN_FOLDS].index.to_numpy()
        mean_coef = coefs[:, k, :].mean(0)
        for g in stable:
            rows.append({"subtype": c, "gene_id": co.var.index[g], "symbol": sym[g],
                         "folds_in_top50": int(counts[g]), "mean_coef": mean_coef[g],
                         "min_coef": coefs[:, k, g].min(), "max_coef": coefs[:, k, g].max(),
                         "pam50": bool(pam[g]), "erbb2_amplicon": bool(amp[g]),
                         "technical_class": C.technical_gene_class(sym[g])})
        M, n, N = len(universe), int(pam[universe].sum()), len(stable)
        x = int(pam[stable].sum())
        enrich.append({"subtype": c, "stable_markers": N, "pam50_in_markers": x,
                       "pam50_in_universe": n, "universe": M, "expected": N * n / M,
                       "hypergeom_p": float(hypergeom.sf(x - 1, M, n, N)),
                       "erbb2_amplicon_in_markers": int(amp[stable].sum())})
    markers = pd.DataFrame(rows).sort_values(["subtype", "mean_coef"], ascending=[True, False])
    markers.to_csv(C.RESULTS_DIR / "interpret_stable_markers.csv", index=False)
    enrich = pd.DataFrame(enrich)
    enrich.to_csv(C.RESULTS_DIR / "interpret_pam50_enrichment.csv", index=False)
    print(enrich.to_string(), flush=True)

    tech = technical_audit(co, markers)
    tech.to_csv(C.RESULTS_DIR / "interpret_technical_gene_audit.csv", index=False)
    print(tech.to_string(), flush=True)
    figure(markers, enrich, tech)


def technical_audit(co, markers: pd.DataFrame) -> pd.DataFrame:
    """Share of technical gene families among the top-20 genes per subtype, v1 vs v2."""
    id2sym = co.var["symbol"].to_dict()
    rows = []
    v1_dir = C.RESULTS_DIR / "v1"
    for c in C.SUBTYPES:
        v2 = markers[markers.subtype == c].head(20)["symbol"].tolist()
        rows.append({"version": "v2 (this pipeline)", "subtype": c, "n": len(v2),
                     "technical": sum(C.technical_gene_class(s) is not None for s in v2),
                     "pam50": sum(s in C.PAM50_GENES for s in v2)})
        f = v1_dir / V1_FILES[c]
        if f.exists():
            v1 = [id2sym.get(g, g) for g in pd.read_csv(f)["gene"].head(20)]
            rows.append({"version": "v1 (initial notebook)", "subtype": c, "n": len(v1),
                         "technical": sum(C.technical_gene_class(s) is not None for s in v1),
                         "pam50": sum(s in C.PAM50_GENES for s in v1),
                         "technical_genes": ", ".join(s for s in v1 if C.technical_gene_class(s))})
    return pd.DataFrame(rows)


def figure(markers: pd.DataFrame, enrich: pd.DataFrame, tech: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    pl.setup()
    fig, axes = plt.subplots(1, 5, figsize=(16, 5.0), gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.95]})
    n_show = 12
    for ax, c in zip(axes[:4], C.SUBTYPES):
        d = markers[markers.subtype == c].head(n_show).iloc[::-1]
        yy = np.arange(len(d))
        ax.barh(yy, d.mean_coef, 0.62, color=pl.SUBTYPE_COLORS[c])
        ax.hlines(yy, d.min_coef, d.max_coef, color=pl.TEXT, lw=0.9)
        labels = [s + (" *" if p else "") + (" \u2020" if a else "") for s, p, a in zip(d.symbol, d.pam50, d.erbb2_amplicon)]
        ax.set_yticks(yy, labels, fontsize=8.5)
        for t, p in zip(ax.get_yticklabels(), d.pam50):
            if p:
                t.set_fontweight("bold")
        e = enrich.set_index("subtype").loc[c]
        ax.set_title(f"{c}\nPAM50 genes: {int(e.pam50_in_markers)} of {int(e.stable_markers)}\n"
                     f"(expected {e.expected:.1f}, p={e.hypergeom_p:.1g})", fontsize=9)
        ax.set_xlabel("Coefficient (range over 5 folds)", fontsize=8.5)
        ax.grid(axis="y", visible=False)
    pl.panel_label(axes[0], "a")

    ax = axes[4]
    t = tech.groupby("version")[["technical", "n"]].sum()
    vals = (t.technical / t.n).reindex(["v1 (initial notebook)", "v2 (this pipeline)"]).dropna()
    colors = [pl.SCHEME_COLORS["cell"] if "v1" in v else pl.SCHEME_COLORS["donor"] for v in vals.index]
    ax.bar(range(len(vals)), vals.to_numpy(), 0.55, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.0%}", ha="center", fontsize=9)
    ax.set_xticks(range(len(vals)), [v.replace(" (", "\n(") for v in vals.index], fontsize=8.5)
    ax.set_ylabel("Share of top-20 markers")
    ax.set_ylim(0, max(0.3, vals.max() * 1.3))
    ax.set_title("Technical gene\nfamilies", fontsize=9)
    pl.panel_label(ax, "b")

    fig.text(0.01, -0.02, "* PAM50 gene   \u2020 17q12 ERBB2 amplicon gene   "
             "bars: mean coefficient, whiskers: min-max across donor-level folds",
             fontsize=8, color=pl.TEXT_2)
    fig.tight_layout(w_pad=1.8)
    pl.save(fig, "fig5_interpretation")
