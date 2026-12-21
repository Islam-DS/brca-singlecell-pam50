# Methods

## Data

**Source.** Epithelial compartment of a pan-study breast cancer single-cell atlas distributed by CZ CELLxGENE
([dataset](https://datasets.cellxgene.cziscience.com/08d70005-2171-4c07-b1d0-2c3c17d86187.h5ad);
Chen et al., [preprint](https://doi.org/10.1101/2025.03.13.643025), [journal version](https://doi.org/10.1093/nargab/lqaf217)). 242,613 malignant epithelial
cells, 136 tumours, 8 source studies (`batch`), 5 library chemistries. `X` holds log1p-normalised expression
(10k counts per cell); raw counts are in `raw.X`.

**Label structure.** The `Pam50` column is constant within every tumour (verified for all 136 donors at build time,
`summary.json → labels_constant_within_donor`). It is therefore a tumour-level label broadcast to cells, not a per-cell
call. This single fact determines the correct unit of evaluation: the tumour.

**Label origin and circularity.** The atlas authors summed each tumour's cells into a pseudobulk profile and applied
`molecular.subtyping` from the R package genefu (preprint, *Inference of PAM50 Subtype*). The labels are therefore a
function of the expression of the PAM50 genes in the same data, not an independent clinical assay. A model that sees
those 50 genes partly re-derives the rule that produced the label. Two consequences: scores measure agreement with a
transcriptomic call, not clinical accuracy; and the benchmark includes a control in which the 50 genes can never be
selected.

**Patients with two samples.** `pal_Patient 0029-7C` and `pal_Patient 0029-9C` carry the same patient number and are
treated as one patient: they always share a fold and are resampled together. No other pair of IDs in the cohort shares
a patient number within its study. The cohort is 111 tumours from 110 patients.

**Inclusion.** Tumours labelled Basal, Her2, LumA or LumB with at least 50 labelled cells (Normal-like and unlabelled
tumours excluded). At most 400 cells are drawn at random per tumour (seed fixed), so large tumours cannot dominate
the loss or the metrics. Genes detected in fewer than 0.5% of the sampled cells are dropped; this filter does not use
labels. Result: 39,070 cells, 111 tumours, 16,963 genes.

## Representations

| Name | Definition | Fitted on |
|---|---|---|
| HVG-2000 | Top 2,000 genes by mean-binned dispersion z-score (Seurat v1-style) on log expression | training fold only |
| HVG-2000 without PAM50 | As HVG-2000, with the 50 PAM50 genes excluded | training fold only |
| PAM50 genes | The 50 PAM50 genes (Parker et al., 2009) | fixed panel |
| PAM50 ranks | PAM50 genes replaced by within-cell average ranks, scaled to [0, 1] | no fitting |
| Programme scores | 64 per-cell scores shipped with the atlas: 50 MSigDB Hallmarks, 11 HBCA epithelial states, 3 EMP states | precomputed, label-free |
| Pseudobulk | Mean log expression per tumour, then HVG-2000 or PAM50 genes | training fold only |

All continuous features are standardised inside the training fold before linear models.

## Learners

* **Logistic regression**, multinomial, L2 (`alpha = 10`, i.e. `C = 0.1`), class-balanced weights, L-BFGS.
* **Histogram gradient boosting**, 100 iterations, learning rate 0.1, class-balanced weights, not tuned.
  Early stopping is off because its internal validation set would be a random cell split, with the same patient leak.
* **Spearman nearest centroid**, the decision rule of the clinical PAM50 assay: gene-median-centred training data,
  per-class median centroids, Spearman correlation to each centroid. Applied to pseudobulk only: across single cells
  the median of every one of the 50 genes is zero, so cell-level median centroids are empty.

## Evaluation designs

| Design | Unit held out | Question answered |
|---|---|---|
| Cell-level 5-fold (stratified) | random cells | the common design; included to measure its bias |
| Donor-level 5-fold (`StratifiedGroupKFold`) | whole patients | generalisation to a new patient |
| Leave-one-cohort-out | whole studies | generalisation to a new lab / chemistry / population |

Every donor-level and cohort-level fold is checked at run time for train/test overlap (`assert_disjoint`).

**Tumour-level call.** Mean of cell log-probabilities per tumour (a product-of-experts rule), then argmax.

**Metrics.** Balanced accuracy (primary; robust to the 35/16/26/34 class imbalance), macro-F1, accuracy.
Confidence intervals are percentile bootstraps that resample patients: 1,000 resamples for cell-level metrics,
2,000 for tumour-level metrics. They do not include the variability from refitting the model or redrawing the folds. Paired model comparisons on the
same tumours use an exact McNemar test on per-tumour correctness. Calibration: expected calibration error, 15 bins.

**Partition sensitivity (Experiment 2b).** One 5-fold partition of 110 patients is a noisy yardstick, so the fast
models are re-evaluated on ten patient-level partitions. All models see the same ten partitions; differences are taken
within a partition. The partitions reuse the same patients, so their spread describes sensitivity to the split. It is
not a confidence interval for new patients, and no p-value is computed from it.

## Shortcut audit (Experiment 1)

1. *Split design.* The same HVG + logistic pipeline evaluated with cell-level and donor-level splits.
2. *Tumour fingerprint probe.* Logistic regression predicting the tumour (111 classes) of held-out cells
   (80/20 stratified cell split).
3. *Donor-level permutation null.* Labels are permuted between tumours (every tumour keeps one label, the label
   distribution is unchanged, but the label carries no biology). 20 permutations, one fold each, for both split
   designs. Under the cell-level split the null accuracy measures pure memorisation.

## Intra-tumour heterogeneity (Experiment 4)

Out-of-fold cell predictions from the donor-level CV. Per tumour: fraction of cells called each subtype, normalised
Shannon entropy of that composition, concordant fraction. For every (tumour subtype, called subtype) pair with at least
five tumours that each contain at least 15 concordant and 15 discordant cells, the per-tumour median difference of
nine programme scores is tested with a Wilcoxon signed-rank test across tumours, Benjamini-Hochberg corrected.
Entropy vs histological grade: Kruskal-Wallis.

## Interpretation (Experiment 5)

The HVG + logistic model is refitted in each donor-level training fold. A gene is a *stable marker* of a subtype if it
is among that subtype's 50 largest positive coefficients in at least 4 of 5 folds. Checks: hypergeometric
enrichment of PAM50 genes among stable markers (universe: genes selected as HVG in any fold); presence of 17q12 ERBB2
amplicon genes among Her2 markers; share of technical gene families (mitochondrial, ribosomal, immunoglobulin,
stress/dissociation) among the top-20 markers, compared with the gene lists of the first version of this project.
These checks were written after the first version's gene lists were known. Because the labels derive from the PAM50
genes, their enrichment shows that the model recovers the labelling rule; it is not independent biological validation.

## Reproducibility

Single seed (`config.SEED`) for subsampling and splits; exact package versions in `requirements-lock.txt`;
`python -m scpam50 all` regenerates every table in `results/` and figure in `figures/`; `pytest` checks the
split, aggregation and feature properties the conclusions rely on.
