# Single‑Cell Breast Cancer Atlas – PAM50 Subtype Classifier
Predicting clinically important breast cancer subtypes from single‑cell gene expression using a public epithelial atlas and interpretable machine learning.
## 1. Project in simple words

Breast cancer is not just “one disease”.  
Doctors know that breast tumors behave very differently depending on which **molecular subtype** they belong to, such as:

- **Luminal A** – hormone‑driven, usually less aggressive  
- **Luminal B** – hormone‑driven but more aggressive  
- **HER2‑enriched** – driven by the HER2 receptor  
- **Basal‑like / Triple‑Negative** – lacks ER, PR and HER2, often most aggressive.

These subtypes are usually determined from **bulk** tumor samples using a 50‑gene panel called **PAM50**. 
In this project, the goal is:
To show that these same subtypes can be recognized at the **single‑cell** level using a large breast cancer epithelial cell atlas, and to build a simple, interpretable model that predicts the PAM50 subtype of each tumor cell from its gene expression.
This combines:
- real **cancer biology** (breast cancer subtypes, ER/PR/HER2 biology)  
- modern **single‑cell data** (hundreds of thousands of cells)  
- and **machine learning** (multiclass Logistic Regression with feature interpretation).
## 2. Biological background 
### 2.1 Epithelial cells and breast cancer

- Many organs, including the breast, are lined by **epithelial cells**.  
- The milk ducts and glands in the breast are made of these cells; **over 90% of breast cancers start from breast epithelial cells**.
- When the DNA of these cells is damaged and growth becomes uncontrolled, tumors form.
### 2.2 What is a “cell atlas”?
- A **cell atlas** is like a Google Map for cells: a large digital database where each dot is a single cell, and we know:
  - which genes are active,
  - which proteins are present,
  - and whether the cell is healthy or malignant.
- A **breast cancer epithelial cell atlas** collects tens or hundreds of thousands of breast tumor epithelial cells from many patients, and stores their gene expression profiles and annotations (e.g. subtype labels).
### 2.3 Why PAM50 subtypes matter
Clinically, breast cancers are grouped using markers:

- **ER (Estrogen Receptor)**
- **PR (Progesterone Receptor)**
- **HER2** (a growth factor receptor)
- **Ki‑67** (a marker of how fast cells are dividing)

From these, and from gene expression patterns, molecular subtypes are defined:
- **Luminal A** – ER/PR positive, low Ki‑67, generally best prognosis  
- **Luminal B** – ER/PR positive but higher Ki‑67 and/or HER2 positive, more aggressive  
- **HER2‑enriched** – HER2 high, ER/PR negative  
- **Basal‑like / Triple‑Negative** – ER‑, PR‑, HER2‑; often requires chemotherapy and has limited targeted options
Treatment choices and prognosis strongly depend on these subtypes.  
PAM50 is a 50‑gene signature used to classify tumors into these groups in the clinic.
## 3. What this project does (step‑by‑step)
### 3.1 Load and explore the atlas

- Load a published **breast tumor epithelial single‑cell atlas** (`.h5ad`) with ~242,000 malignant cells and ~37,000 genes.
- Inspect cell‑level metadata:
  - `cell_type` (here: all are malignant epithelial cells)
  - `disease` (e.g. ER‑positive, triple‑negative, HER2‑positive, etc.)
  - `donor_id` (many different patients)
  - `Pam50` (intrinsic subtype label per cell)
  - `Malignancy_Score` and various pathway/EMT scores 
- Visualize precomputed **UMAP** embeddings:
  - Confirm that all cells are malignant epithelial cells.
  - See that PAM50 subtypes (Basal, Luminal A/B, Her2) occupy distinct regions in the 2D map.
### 3.2 Basic QC and downsampling

- Compute simple QC metrics per cell:
  - `n_genes_by_counts` – how many genes are expressed  
  - `total_expression` – total expression per cell
- Plot histograms to confirm that distributions look reasonable; no extreme artifacts.
- Randomly **downsample** to a smaller “mini‑atlas”:
  - From ~242k cells to 5,000 malignant cells
  - Preserve the overall UMAP structure while making the dataset lighter for experiments.

### 3.3 Clean PAM50 labels

- Inspect all values in the `Pam50` column: LumB, LumA, Basal, Her2, Normal, NaN.
- Keep only **four tumor subtypes**:
  - Basal, LumA, LumB, Her2  
  - Drop `Normal` and missing (NaN) labels.
- Result: 4,156 cells with clean labels for a **4‑class classification problem**.

### 3.4 Build the ML dataset

- **Features (X):** gene expression matrix `subset_pam.X` (4,156 cells × 37,389 genes).  
- **Labels (y):** `Pam50` subtype (Basal, Her2, LumA, LumB).  
- Split into train/test sets:
  - 80% training (3,324 cells)
  - 20% testing (832 cells)
  - Stratified by subtype to keep class balance.

### 3.5 Train a baseline PAM50 classifier

- Model: **multinomial Logistic Regression** (scikit‑learn) with `saga` solver, suitable for:
  - multi‑class problems
  - large, sparse gene expression matrices
- Train on `(X_train, y_train)` and evaluate on `(X_test, y_test)`.

**Performance on the held‑out test set (832 cells):**

- Overall accuracy ≈ **0.96**
- F1‑score per class:
  - Basal: 0.96  
  - Her2:  0.95  
  - LumA:  0.94  
  - LumB:  0.97  

A confusion matrix shows that:
- Most Basal, Her2 and LumB cells are predicted correctly.
- Some LumA cells are misclassified as LumB (and vice versa), which is biologically reasonable because Luminal A and Luminal B are closely related intrinsic subtypes.
### 3.6 Interpret the model: subtype‑specific genes

Rather than stopping at accuracy, the project opens the model and asks:  
**“Which genes make a cell look Basal, Her2, LumA, or LumB to the classifier?”**

- Use `clf.coef_` (one coefficient vector per subtype) to find genes with the largest positive weights for each class.
- Map Ensembl IDs to **gene symbols** (e.g. `ENSG00000197956` → `S100A6`).
- For each subtype, save a table of the top 20 genes with:
  - Ensembl ID
  - Gene symbol
  - Model coefficient

Example (Basal subtype, top genes include):
**S100A6, S100A1, MT‑ND4L, LDHB, H3‑3B**, etc.
These genes can be cross‑checked against the literature to see how they relate to known basal‑like, luminal, or HER2‑driven programs.
## Data availability
This project uses a publicly available single-cell dataset.

The data were obtained from:
(https://datasets.cellxgene.cziscience.com/08d70005-2171-4c07-b1d0-2c3c17d86187.h5ad)

Due to size constraints, the `.h5ad` file (≈2.33 GB) is not stored in this GitHub repository.  
To run the analysis, download the dataset from the link above and place it at:

`data/raw/data_singlecell/brca_epithelial_atlas.h5ad`.

