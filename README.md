# MES-Graph

Kode dan hasil eksperimen untuk MES-Graph (Multimodal Embedding Similarity Graph), sebuah metode prediksi klinis untuk data multimodal yang tidak lengkap dan kelasnya tidak seimbang. Intinya adalah availability-aware expert base: satu expert XGBoost per modality, lalu sebuah stacker yang menerima availability mask. Di atasnya ada koreksi opsional berupa inductive patient graph, yaitu top-k graph yang similarity-nya hanya dihitung dari modality yang dimiliki kedua pasien, dengan GCN yang di-gate.

Tiga dataset dipakai: MMIST-ccRCC, UPenn-GBM, dan ODIR-5K. Evaluasi memakai patient-level cross-validation.

## Struktur folder

```
data/        dataset mentah dan feature, satu folder per dataset (lihat README di dalamnya)
src/mesgraph/  komponen bersama: data loader, graph, model, training, metrics
notebooks/   satu notebook per stage eksperimen, ditambah notebook figure
scripts/     skrip eksperimen yang lebih panjang dan analisis hasil
results/     output CSV semua eksperimen
figures/     figure paper (PDF dan sumber draw.io)
logs/        log dari run skrip
external/    kode resmi M3Care dan MUSE, tidak ikut repo
```

Isi `results/`: CSV tahap 01 sampai 05 berada langsung di `results/`. Subfolder menyimpan run lain, misalnya `nokw` (ODIR tanpa keyword diagnosis), `thr` (baseline XGBoost dengan threshold yang di-tune), `sweep` (missingness yang disuntikkan), `official` (M3Care dan MUSE resmi), `v3_dev` dan `v3c` (varian MES-Graph dengan expert base), `nomask`, `negtransfer`, `error_v3`, `confirm`, dan `summary`.

Isi `src/mesgraph/` dijelaskan di [notebooks/README.md](notebooks/README.md).

## Setup

Python 3.12 dipakai selama pengembangan.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# macOS: xgboost butuh OpenMP
brew install libomp
```

Di macOS, torch dan xgboost bisa crash karena libomp ganda. Set dua variable ini sebelum menjalankan skrip:

```bash
export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
```

## Data

Setiap folder di `data/` punya `README.md` yang berisi sumber, link unduh, dan syarat penggunaan. Foto fundus mentah ODIR-5K (1,3 GB) tidak ikut repo dan harus diunduh sendiri. Embedding ResNet-50 yang sudah jadi ada di `data/odir-5k/emb_resnet50.npz`, sehingga foto mentah tidak dibutuhkan untuk menjalankan eksperimen.

## Menjalankan eksperimen

Jalankan semua perintah dari root repo.

Notebook di `notebooks/` dijalankan berurutan dari 01 sampai 06. Jika CSV hasil sudah ada di `results/`, notebook memuat hasil itu tanpa training ulang. Dua environment variable mengatur protokol:

| variable | efek |
|---|---|
| `MESGRAPH_QUICK=1` | smoke test dengan 1 seed dan 3 fold, hasil ke `results/quick/` |
| `MESGRAPH_RERUN=1` | jalankan ulang walaupun CSV hasil sudah ada |

Tanpa variable itu, protokol penuh dipakai: 3 seed dan 5 fold.

Pipeline lengkap dari skrip:

```bash
.venv/bin/python scripts/run_pipeline.py                  # semua stage
.venv/bin/python scripts/run_pipeline.py --only report    # hanya agregasi, tanpa training
MESGRAPH_QUICK=1 .venv/bin/python scripts/run_pipeline.py # smoke test
```

Run MES-Graph dengan expert base dan analisis lanjutan memakai seed dan folder output yang bisa dipilih:

```bash
MESGRAPH_SEEDS="0,1,2,3,4,5,6,7,8" MESGRAPH_OUT=results/v3c .venv/bin/python scripts/run_mes_v3c.py
MESGRAPH_SEEDS="0,1,2,3,4,5,6,7,8" MESGRAPH_OUT=results/nomask .venv/bin/python scripts/run_nomask.py
.venv/bin/python scripts/run_official_baselines.py        # butuh external/M3Care dan external/MUSE
```

Skrip `run_official_baselines.py` membutuhkan kode resmi M3Care dan MUSE di `external/M3Care` dan `external/MUSE`. Kode itu tidak ikut repo karena tidak berlisensi.

Tabel ringkasan dihitung ulang dari CSV hasil dengan `scripts/analyze_tables.py` dan `scripts/analyze_confirm.py`. Yang kedua menulis ke `results/confirm/`.

## Reproduksi hasil paper

Setiap tabel dan figure di paper bisa dihitung ulang dari CSV di `results/` tanpa training ulang. Training ulang dilakukan dengan skrip di kolom "run", dan hasilnya ditulis ke folder `results/` yang sama.

| item di paper | run | hitung ulang |
|---|---|---|
| Table cohorts, statistik EDA | `notebooks/01_exploratory_data_analysis.ipynb` | CSV `results/01_*.csv` |
| Table fusion, weighting, modality ablation | notebook 02 dan 03, `scripts/run_odir_nokeywords.py` untuk ODIR | `scripts/analyze_tables.py` |
| Table ablations, AUROC by seed group, learners | `scripts/run_mes_v2.py`, `run_mes_v3.py`, `run_mes_v3c.py` | `scripts/analyze_tables.py`, `scripts/analyze_confirm.py` |
| Table significance tests | `scripts/run_official_baselines.py` dan skrip di atas | `scripts/analyze_confirm.py` |
| Table paired differences | `scripts/run_mes_v3.py` dan baseline stage 02 sampai 04 | `scripts/analyze_paired.py` |
| Table missing-modality methods, injected missingness | `scripts/run_sweep.py`, `scripts/run_sweep_v3.py` | `scripts/analyze_tables.py`, `scripts/summarize_sweep.py` |
| Table per-class metrics, errors by availability | `scripts/run_error_v3.py` | `scripts/analyze_tables.py` |
| Imbalance remedies | `scripts/run_imbalance_v2.py` | `results/v2/imbalance_v2_results.csv` |
| Availability mask removed | `scripts/run_nomask.py` | `scripts/analyze_confirm.py` |
| Neighbor analysis on MMIST-ccRCC | `scripts/run_negative_transfer.py` | `results/negtransfer/` |
| Parameter count dan waktu training | `scripts/run_efficiency_bench.py` | `results/v2/efficiency_bench.csv` |
| Figure | `notebooks/07_paper_figures.ipynb`, `figures/framework.drawio` | `figures/` |

Dua batasan. Pertama, baris studi lain di Table comparison with published results (Mota, BIONIC, MeD-3D, CaPTion, Li) disalin dari paper masing-masing dan tidak dihitung oleh kode ini. Hanya baris MES-Graph di tabel itu yang berasal dari `results/`. Kedua, angka hasil training bergantung pada versi library dan perangkat, sehingga training ulang bisa memberi selisih kecil terhadap CSV yang tersimpan.

## Figure

`notebooks/07_paper_figures.ipynb` membuat `fig_graph_viz.pdf` dan `fig_ct_mnar_diag.pdf` di `figures/`. `framework.pdf` diekspor dari `figures/framework.drawio`, dan `experiments.drawio` serta `med3d_plan.drawio` adalah diagram sumber lain.
