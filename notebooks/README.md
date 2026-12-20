# notebooks

Satu notebook per stage, jalankan berurutan:

| notebook | isi | output di `results/` |
|---|---|---|
| `01_exploratory_data_analysis.ipynb` | karakteristik dataset, preview modality, extraction, missingness, imbalance, korelasi | tabel EDA |
| `02_multimodal_fusion_experiments.ipynb` | f0 sampai f8, modality ablation | `02_fusion_*.csv`, `02_modality_ablation_*.csv` |
| `03_graph_utilization_experiments.ipynb` | graph construction, graph quality, w0 sampai w3, g0 sampai g9 | `03_*.csv` |
| `04_missing_modality_experiments.ipynb` | m0 sampai m7, imputation fidelity | `04_*.csv` |
| `05_class_imbalance_experiments.ipynb` | i0 sampai i6, combined c0 sampai c8 | `05_*.csv` |
| `06_error_analysis.ipynb` | error graph vs XGBoost, dibaca dari prediksi stage 03 | `06_*.csv` |
| `07_paper_figures.ipynb` | figure diagnostik paper: subgraph tiga konstruksi, sinyal modality dan missingness | `figures/*.pdf` |

Komponen bersama ada di `src/mesgraph/`:

| file | isi |
|---|---|
| `config.py` | seed, jumlah fold, k, lambda, hyperparameter, flag keyword odir |
| `data.py` | loader per dataset jadi `PatientData` (satu baris = satu patient) |
| `splits.py` | stratified k-fold per patient id dan fit/validation split |
| `preprocess.py` | embedding per modality (imputer, scaler, pca di-fit di fit set) |
| `graph.py` | edge availability-aware, correlation-aware, hybrid, knn graph, graph imputation, homophily |
| `models.py` | mlp, cross-attention, multimodal transformer, gnn, proposed graph model |
| `mes.py` | MES-Graph: expert base, supervised graph, gated residual gnn, eval_metrics |
| `training.py` | loss (weighted bce, focal), full-batch trainer, wrapper lr dan xgboost |
| `pipelines.py` | method yang dipakai ulang lintas stage |
| `experiment.py` | protokol seed × fold, evaluasi, simpan dan load hasil |
| `metrics.py` | f1 macro, recall, precision, accuracy, balanced accuracy, c-index, hamming loss |

Script di `scripts/`: `run_pipeline.py` (semua stage), `run_odir_nokeywords.py` (odir tanpa keyword), `run_threshold_matched.py` (baseline XGBoost dengan threshold di-tune), `run_extra.py` (baseline ulang dan odir multilabel), `paired_tests.py` (uji berpasangan).

## setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# macos: xgboost butuh openmp
brew install libomp
```

## environment variable

- `MESGRAPH_QUICK=1`: smoke test (1 seed, 3 fold, epoch lebih sedikit), hasil ke `results/quick/`
- `MESGRAPH_RERUN=1`: jalankan ulang experiment walaupun csv hasil sudah ada

Tanpa variable tersebut, notebook memakai protokol penuh (3 seed × 5 fold). Kalau csv hasil sudah ada, notebook langsung me-load hasil, jadi bagian analisis bisa dijalankan ulang tanpa training ulang.
