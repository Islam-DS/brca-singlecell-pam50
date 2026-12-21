# Subtype or patient? Auditing PAM50 prediction from single breast cancer cells

A classifier reads the gene expression of one tumour cell and names the breast cancer subtype with 92% balanced
accuracy. This repository asks whether that number can be trusted, shows that patient recognition can produce most of
it, and measures what is left when the evaluation is done by patient.

**Data:** 39,070 malignant epithelial cells, 111 tumours, 110 patients, 8 published studies.
**Code:** Python and scikit-learn, with tests and one command per experiment.

PAM50 subtypes (Basal, Her2-enriched, Luminal A, Luminal B) group breast tumours by the expression of 50 genes. They
differ in prognosis and treatment, and they are defined on whole tumours, not on single cells.

![Study design](figures/fig0_study_design.png)

## Main findings

| Question | Answer |
|---|---|
| Does a random split of cells give a valid score? | **No.** With subtype labels shuffled between tumours, so that they carry no biology, the model still reaches 0.82. Splitting by patient brings the shuffled score to chance (0.25). |
| Why does it fail? | The same features identify which of 111 tumours a cell came from with 95% accuracy, so the model can recognise the tumour instead of the subtype. |
| What works on new patients? | 0.77 per tumour with 2,000 variable genes, 0.86 with PAM50 genes averaged per tumour (means over ten patient partitions). |
| What works on a new study? | 0.73 to 0.82, close to the new-patient scores, but individual studies can fail badly. |
| Is the signal only in the 50 PAM50 genes? | **No.** Removing them leaves the mean score of the 2,000-gene model unchanged (0.77). |
| Does single-cell resolution improve the tumour call? | **Not here.** Averaging each tumour first is as good or better. |

Scores are balanced accuracies (chance is 0.25) unless stated otherwise.

## Where the question came from

The [first version](notebooks/00_initial_exploration.ipynb) of this project trained logistic regression on a random 80/20
split of cells and reported 0.96 accuracy. Two observations made that number suspicious:

1. The PAM50 label is **constant within every tumour** (136 of 136 in the source atlas). It is a tumour-level label copied
   to each cell, so the effective sample size is the number of tumours, not the number of cells.
2. A random split puts cells of the same tumour in both training and test data.

The model could therefore score well by recognising tumours. The experiments below test that explanation.

## Experiment 1: subtype or patient?

![Shortcut audit](figures/fig1_shortcut_audit.png)

The same model (2,000 variable genes, logistic regression) is scored under two designs.

| | Random cell split | Patient split |
|---|---|---|
| Per cell | 0.92 (0.91–0.93) | 0.65 (0.59–0.70) |
| Per tumour | 1.00 | 0.74 (0.65–0.83) |
| Per cell, labels shuffled between tumours (mean of 20) | **0.82** | **0.25** |

Brackets are 95% bootstrap intervals over patients. The shuffled-label row is the decisive one: any score above chance
there comes from recognising tumours.

## Experiment 2: what transfers to new patients?

![Partition sensitivity](figures/fig2b_split_stability.png)

A single 5-fold partition proved unreliable with 110 patients: the same model scored between 0.73 and 0.81 depending only
on how patients were assigned to folds. The fast models were therefore compared on ten partitions.

| Model | Mean | Range |
|---|---|---|
| Pseudobulk PAM50 + logistic | 0.86 | 0.84–0.88 |
| PAM50 within-cell ranks + logistic | 0.85 | 0.80–0.88 |
| PAM50 genes + logistic | 0.83 | 0.80–0.85 |
| Pseudobulk 2,000 genes + logistic | 0.80 | 0.78–0.82 |
| Pseudobulk PAM50 + Spearman centroid | 0.80 | 0.78–0.82 |
| 64 programme scores + logistic | 0.78 | 0.72–0.84 |
| 2,000 genes + logistic | 0.77 | 0.73–0.81 |
| 2,000 genes without PAM50 + logistic | 0.77 | 0.71–0.81 |

*Pseudobulk* means that a tumour's cells are averaged into one profile before classification.

**The PAM50 rows need care.** The atlas authors assigned the labels by applying a PAM50 classifier to the pseudobulk
expression of these same tumours. Models given the PAM50 genes partly re-derive the rule that made the label, so their lead
is expected. The last row is the control: with those genes excluded, subtype is still predictable from the rest of the
transcriptome.

Untuned gradient boosting did not help (0.69, against 0.74 for logistic regression on the same single partition).
Single-partition results with confidence intervals are in [Figure 2](figures/fig2_benchmark.png) and
[`results/benchmark_donor_cv.csv`](results/benchmark_donor_cv.csv).

## Experiment 3: does it survive a new study?

![Cross-cohort](figures/fig3_cross_cohort.png)

Each study is held out in turn. Pooled scores are up to 0.05 lower than for new patients from known studies. The average
hides uneven behaviour: on Wang 2024 the 2,000-gene model is right for 3 of 10 tumours and the PAM50 model for 7 of 10.
Within-cell ranks were expected to transfer better because they ignore scale differences between platforms. They did not
(0.81, against 0.82 for plain PAM50 expression).

## Experiment 4: are "discordant" cells real?

![Heterogeneity](figures/fig4_intratumour_heterogeneity.png)

In the median tumour, 70% of cells are called with the tumour's own subtype. The rest could be genuine mixing or
classifier error, and the evidence is split:

* **For biology:** in LumB tumours, cells called LumA have lower proliferation scores than cells called LumB (29 tumours,
  q = 3 × 10⁻⁶), as the subtype definitions predict.
* **Against:** in LumA tumours, cells called LumB are not more proliferative (24 tumours, q = 0.9).
* **Against:** the cell-level probabilities are strongly overconfident (calibration error 0.26).

Mixing showed no association with histological grade (p = 0.76). Cell-level calls from this model should not be read as a
map of subclones.

## Experiment 5: are the explanations credible?

![Interpretation](figures/fig5_interpretation.png)

Only genes ranked in a subtype's top 50 in at least four of five patient folds are kept.

* **Her2** recovers the expected biology: *ERBB2* and its 17q12 neighbours *MIEN1*, *ORMDL3* and *PPP1R1B*.
* **PAM50 genes are not enriched** among the stable markers of any subtype. They were expected to be. The result agrees
  with the control in Experiment 2: this model relies mostly on other genes.
* **The top Basal gene is *IGKC***, an immunoglobulin gene that tumour cells are not expected to express. Ambient RNA from
  plasma cells is a plausible source, not tested here. Technical gene families make up 7 of 74 top markers, against 15 of
  80 in the first version.

## Limitations

* The labels are transcriptomic calls from the same data, not clinical assays. The scores measure agreement with those calls
  and say nothing about diagnostic use.
* The cohort has 110 patients, only 16 Her2 tumours, and studies as small as two tumours. Per-study numbers are descriptive.
* The confidence intervals resample patients but do not include refitting. The ten partitions reuse the same patients, so
  their range is not a confidence interval.
* The programme scores in Experiment 4 come from the same expression data as the calls, so they are not independent
  validation.
* No external bulk or protein-level cohort has been tested. That is the natural next step.

## Reproduce

Python 3.11 or newer. The exact package versions used are in `requirements-lock.txt`.

```bash
pip install -e ".[dev]"
pytest

# atlas file (about 2.3 GB)
curl -L -o atlas.h5ad https://datasets.cellxgene.cziscience.com/08d70005-2171-4c07-b1d0-2c3c17d86187.h5ad
python -m scpam50 prepare --h5ad atlas.h5ad

python -m scpam50 design         # study design figure
python -m scpam50 audit          # Experiment 1
python -m scpam50 benchmark      # Experiment 2, single partition
python -m scpam50 stability      # Experiment 2, ten partitions
python -m scpam50 cohort         # Experiment 3
python -m scpam50 heterogeneity  # Experiment 4
python -m scpam50 interpret      # Experiment 5
```

If other jobs share the machine, set `OMP_NUM_THREADS` to the number of free cores. Oversubscribed threads slow the fits
considerably.

```
src/scpam50/     package: data, features, models, evaluation, one module per experiment
tests/           checks on splits, aggregation, features and statistics
docs/METHODS.md  definitions, designs, statistics
results/         tables behind the figures (v1/ holds the first version's gene lists)
figures/         all figures (v1/ holds the first version's plots)
notebooks/       the initial exploration
```

## Data and references

* Atlas: Chen et al., *A highly resolved integrated transcriptomic atlas of human breast cancers*,
  [preprint](https://doi.org/10.1101/2025.03.13.643025) and
  [journal version](https://doi.org/10.1093/nargab/lqaf217). Distributed by CZ CELLxGENE.
* PAM50: Parker et al., *Supervised risk predictor of breast cancer based on intrinsic subtypes*, Journal of Clinical
  Oncology, 2009.

Released under the terms in [LICENSE](LICENSE).
