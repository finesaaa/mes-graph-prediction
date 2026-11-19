# notebooks

Satu notebook per stage di `design-18112026.md`. Jalankan berurutan:

| notebook | stage | output di `results/` |
|---|---|---|
| `01_exploratory_data_analysis.ipynb` | exploratory data analysis | – |
| `02_multimodal_fusion_experiments.ipynb` | f0–f8 + modality ablation | `02_fusion_results.csv`, `02_modality_ablation.csv` |
| `03_graph_utilization_experiments.ipynb` | graph construction, graph quality, w0–w3, g0–g9 | `03_*.csv` |
| `04_missing_modality_experiments.ipynb` | m0–m7 + imputation fidelity | `04_*.csv` |
| `05_class_imbalance_experiments.ipynb` | i0–i6 + combined c0–c8 + error analysis | `05_*.csv` |

Komponen bersama ada di `src/mesgraph/`:

| file | isi |
|---|---|
| `config.py` | seed, jumlah fold, k, lambda, hyperparameter, flag keyword odir |
| `data.py` | loader per dataset → `PatientData` (satu baris = satu patient) |
| `splits.py` | stratified k-fold per patient id + fit/validation split |
| `preprocess.py` | embedding per modality (imputer, scaler, pca di-fit pada fit set) |
| `graph.py` | availability-aware / correlation-aware / hybrid edge, knn graph, graph imputation, homophily |
| `models.py` | mlp, cross-attention, multimodal transformer, gnn, proposed graph model |
| `training.py` | loss (weighted bce, focal), full-batch trainer, wrapper lr/xgboost |
| `pipelines.py` | method yang dipakai ulang lintas stage (early fusion, attention fusion, proposed graph) |
| `experiment.py` | unified protocol: loop seed × fold, evaluasi, simpan/load hasil |
| `metrics.py` | f1 macro, recall, precision, accuracy, balanced accuracy, c-index, hamming loss |

## setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# macos: xgboost butuh openmp
brew install libomp
```

## environment variable

- `MESGRAPH_QUICK=1` — smoke test (1 seed, 3 fold, epoch lebih sedikit), hasil ke `results/quick/`.
- `MESGRAPH_RERUN=1` — jalankan ulang experiment walaupun csv hasil sudah ada.

Tanpa variable tersebut, notebook memakai protokol penuh (3 seed × 5 fold). Jika csv hasil sudah ada, notebook langsung me-load hasil sehingga bagian analisis bisa dijalankan ulang tanpa training ulang.
