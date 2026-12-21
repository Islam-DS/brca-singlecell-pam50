"""Project-wide constants and paths.

Every path can be overridden with an environment variable so the pipeline runs
unchanged on another machine:

    SCPAM50_H5AD      path to the CELLxGENE epithelial atlas (.h5ad)
    SCPAM50_WORKDIR   where the processed subsample is cached (default: data/processed)
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

H5AD_PATH = Path(os.environ.get("SCPAM50_H5AD", ROOT / "data" / "raw" / "brca_epithelial_atlas.h5ad"))
PROCESSED_DIR = Path(os.environ.get("SCPAM50_WORKDIR", ROOT / "data" / "processed"))
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

ATLAS_URL = "https://datasets.cellxgene.cziscience.com/08d70005-2171-4c07-b1d0-2c3c17d86187.h5ad"

SEED = 20240613

# ---------------------------------------------------------------- cohort design
SUBTYPES = ["Basal", "Her2", "LumA", "LumB"]   # PAM50 'Normal-like' and missing are excluded
MIN_CELLS_PER_DONOR = 50                        # tumours with fewer cells give unstable patient calls
MAX_CELLS_PER_DONOR = 400                       # cap so large tumours cannot dominate training
MIN_GENE_DETECTION = 0.005                      # keep genes detected in >= 0.5% of sampled cells (label-free)
N_HVG = 2000
N_FOLDS = 5

# Precomputed per-cell programme scores shipped with the atlas (label-free).
SCORE_SUFFIXES = ("(Hall.)", "(HBCA)", "(EMP)")

# Samples whose IDs carry the same patient number are one patient and must share a fold.
SAME_PATIENT = {"pal_Patient 0029-7C": "pal_Patient 0029", "pal_Patient 0029-9C": "pal_Patient 0029"}

# ---------------------------------------------------------------- gene sets
# PAM50 intrinsic genes (Parker et al., J Clin Oncol 2009). ORC6L is ORC6 in current HGNC.
PAM50_GENES = [
    "ACTR3B", "ANLN", "BAG1", "BCL2", "BIRC5", "BLVRA", "CCNB1", "CCNE1", "CDC20", "CDC6",
    "CDH3", "CENPF", "CEP55", "CXXC5", "EGFR", "ERBB2", "ESR1", "EXO1", "FGFR4", "FOXA1",
    "FOXC1", "GPR160", "GRB7", "KIF2C", "KRT14", "KRT17", "KRT5", "MAPT", "MDM2", "MELK",
    "MIA", "MKI67", "MLPH", "MMP11", "MYBL2", "MYC", "NAT1", "NDC80", "NUF2", "ORC6",
    "PGR", "PHGDH", "PTTG1", "RRM2", "SFRP1", "SLC39A6", "TMEM45B", "TYMS", "UBE2C", "UBE2T",
]

# Genes of the 17q12 ERBB2 amplicon core (co-amplified with ERBB2 in HER2+ disease).
ERBB2_AMPLICON = [
    "ERBB2", "GRB7", "MIEN1", "PGAP3", "STARD3", "TCAP", "PNMT", "PSMD3", "MED1",
    "CDK12", "ORMDL3", "GSDMB", "PPP1R1B", "NEUROD2", "IKZF3",
]


def technical_gene_class(symbol: str) -> str | None:
    """Flag gene families that usually carry technical or contamination signal."""
    s = symbol.upper()
    if s.startswith("MT-"):
        return "mitochondrial"
    if s == "RPL19":  # lies beside ERBB2 on 17q12, so it can be genuine amplicon signal
        return None
    if s.startswith(("RPL", "RPS")) and not s.startswith(("RPS6K", "RPL3L")):
        return "ribosomal"
    if s.startswith(("IGK", "IGL", "IGH", "JCHAIN")):
        return "immunoglobulin"
    if s in {"HBB", "HBA1", "HBA2"}:
        return "haemoglobin"
    if s.startswith(("MALAT1", "NEAT1")) or s.startswith(("HSPA1", "FOS", "JUN", "DUSP1", "EGR1")):
        return "stress/dissociation"
    return None
