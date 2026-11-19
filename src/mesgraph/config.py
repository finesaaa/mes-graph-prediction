"""konfigurasi global yang dipakai semua notebook."""

import os
from pathlib import Path

# path utama project
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# quick mode: set environment variable MESGRAPH_QUICK=1 untuk smoke test yang cepat
QUICK = os.environ.get("MESGRAPH_QUICK", "0") == "1"
if QUICK:
    # hasil quick mode dipisah agar tidak menimpa hasil experiment penuh
    RESULTS_DIR = RESULTS_DIR / "quick"

# set True untuk memaksa experiment dijalankan ulang walaupun file hasil sudah ada
RERUN = os.environ.get("MESGRAPH_RERUN", "0") == "1"

# protokol evaluasi: stratified k-fold per patient id, diulang untuk beberapa random seed
SEEDS = [0] if QUICK else [0, 1, 2]
N_FOLDS = 3 if QUICK else 5
VAL_SIZE = 0.2  # porsi validation set yang diambil dari training fold

# dimensi embedding per modality setelah pca (hanya untuk modality berdimensi tinggi)
EMB_DIM = 64

# graph construction
KNN_K = 10            # jumlah neighbor top-k per patient
HYBRID_LAMBDA = 0.5   # lambda pada hybrid edge weighting

# training neural model (full-batch: satu epoch = satu gradient step).
# cohort kecil (±350 fit patient) membuat model cepat overfit, sehingga regularisasi dibuat cukup kuat.
HIDDEN_DIM = 32
DROPOUT = 0.5
LR = 1e-3
WEIGHT_DECAY = 1e-3
EPOCHS = 150 if QUICK else 500
PATIENCE = 25 if QUICK else 50

# odir-5k: diagnostic keywords dipakai sebagai text modality sesuai design.
# perhatian: keyword adalah sumber penurunan label (lihat notebook 01), jadi flag ini
# dibuat eksplisit agar mudah dimatikan.
USE_ODIR_KEYWORDS = True

# daftar task yang dievaluasi; odir-5k punya dua task (binary dan multilabel)
TASKS = ["mmist-ccrcc", "upenn-gbm", "odir-5k-binary", "odir-5k-multilabel"]
