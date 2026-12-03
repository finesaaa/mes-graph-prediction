# outline

## tujuan

Memprediksi label di 3 dataset multimodal (mmist, upenn, odir) memakai graph + multimodal learning.
Di odir mulai dari binary dulu, multilabel menyusul.

Status: `ada` = sudah ada hasilnya di repo, `todo` = belum, `sebagian` = ada tapi belum lengkap.

## 1. EDA (nb 01)

| item | status |
|---|---|
| proses extraction tiap fitur, per dataset | ada, lihat `feature-extraction.md` |
| korelasi fitur dengan label, per dataset | ada |
| cek duplicate, imbalance, missingness | ada |
| keyword leakage odir, pakai versi tanpa keyword | ada |

## 2. skenario preprocessing

Dicoba dulu, lalu setting terbaik dipakai di ablation.

| item | status |
|---|---|
| missing modality (nb 04): tanpa imputasi, imputasi biasa, graph imputation | ada |
| imbalance (nb 05): tanpa handling, oversampling, undersampling | ada |

## 3. ablation

| item | status |
|---|---|
| per modality, buang satu modality (nb 02) | ada |
| fusion: early, late, joint (nb 02) | ada |
| bangun graph: node = pasien, edge = kemiripan embedding antar modality (nb 03) | ada |
| bobot edge: equal weight vs bobot dari korelasi tiap modality (nb 03) | ada |
| prediksi: graph saja | ada |
| prediksi: fitur asli + fitur dari graph | ada |
| prediksi: model dasar + residual dari graph untuk memperbaiki prediksi | ada, `g7_residual_gcn` dan `g8_residual_gat` (logit XGBoost + residual dari GNN) |

## 4. metrik

f1 macro, recall, accuracy, precision, ditambah AUROC.
Untuk odir multilabel: macro f1, macro recall, macro precision, subset accuracy, hamming loss.

## 5. analisis hasil

| item | status |
|---|---|
| modality mana yang paling membantu | ada |
| dataset seperti apa yang cocok untuk graph (edge homophily) | ada |
| apakah imputasi membantu graph | ada |
| apakah strategi imbalance membantu graph | ada |
| error analysis | ada, `notebooks/06_error_analysis.ipynb` (3 dataset, XGBoost vs graph) |

## 6. perbandingan dengan baseline paper

Ada di `comparison.md`. Baseline clinical+genomic mmist sudah dijalankan ulang di split kita. Baseline CNN odir dan NGBoost upenn belum (lihat bagian sisa).

---

## catatan koreksi

- `g7_residual_gcn` dan `g8_residual_gat` sudah berupa "logit XGBoost + residual dari graph" (`ResidualGNN` di `src/mesgraph/models.py`), bukan residual connection di dalam GNN. Label "residual connection" di `ringkasan-hasil.md` (kontribusi 4) perlu diperbaiki, termasuk dugaan over-smoothing. Selisih `g7` vs `g1` di odir (0.704 vs 0.565) sebenarnya selisih "dengan base XGBoost" vs "tanpa base XGBoost".
- Di odir binary kelas positif (`y=1`) adalah **normal**, bukan abnormal. Jadi recall, precision, dan `tp` odir di semua tabel adalah untuk pasien normal, dan prioritas "recall dulu" di `ringkasan-hasil.md` untuk odir sebenarnya memprioritaskan menemukan normal, bukan abnormal. Perlu diputuskan apakah label dibalik (abnormal = positif) atau dilaporkan kedua kelas.
- Error analysis sebelumnya hanya ada untuk c8 di notebook 05. Sekarang ada notebook 06 untuk graph vs XGBoost di tiga dataset.

## yang dikerjakan di sesi ini

| item | file |
|---|---|
| error analysis | `notebooks/06_error_analysis.ipynb`, `results/06_*.csv` |
| tabel extraction fitur | `feature-extraction.md` |
| baseline clinical+genomic mmist di split kita | `scripts/run_extra.py`, `results_extra/07_baseline_rerun_*` |
| odir multilabel tanpa keyword (selesai) | `scripts/run_extra.py`, `scripts/summarize_extra.py`, `results_extra/07_odir_multilabel_*`, tabel di `comparison.md` |

## sisa

- baseline CNN odir: selesai untuk binary (1 seed), lihat `comparison.md`. Multilabel belum.
- baseline NGBoost survival upenn (Karabacak): belum dijalankan ulang. Paper melatih di UPenn dan mengetes di UCSF-PDGM, kita tidak punya data UCSF.
- early fusion paper mmist: dijalankan ulang ala paper (`scripts/run_paper_baselines.py`), BAcc terbaik 0.659, belum mencapai 0.82 sampai 0.85.
