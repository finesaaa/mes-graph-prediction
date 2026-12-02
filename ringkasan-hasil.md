# ringkasan hasil notebook 01–05

Bahan presentasi 30 menit. Angka = rata-rata 3 seed × 5 fold. Semua metrik positif class kecuali disebut lain.
AUROC tidak ada di output notebook, dihitung ulang dari `prob` (`scripts/run_pipeline.py`).
Uji berpasangan (Wilcoxon, n = 15) ada di `scripts/paired_tests.py`.

## alur singkat (30 menit)

| menit | bagian | pesan utama |
|---|---|---|
| 0–3 | masalah dan data | 3 dataset, missing modality + class imbalance |
| 3–6 | nb 01 EDA | label odir bocor lewat keyword, mmist positifnya cuma 9.5% |
| 6–11 | nb 02 fusion | modality mana yang penting, fusion belum tentu menang |
| 11–16 | nb 03 graph | graph menaikkan recall, residual connection wajib |
| 16–20 | nb 04 missing modality | `m7_proposed` naik AUROC di ketiga dataset |
| 20–26 | nb 05 imbalance | class weight: perubahan kecil, recall naik drastis |
| 26–30 | kesimpulan | 4 kontribusi signifikan + batasan |

Prioritas metrik: mmist dan odir → **recall / `tp`** dulu lalu **AUROC**; upenn (44% positif) → **AUROC** dan **F1 macro**.
Accuracy dibaca paling akhir karena menipu saat imbalance.

---

## 4 kontribusi yang dampaknya signifikan

Selisih dihitung A − B per fold, `wins` = berapa dari 15 fold A lebih baik.

### 1. class weight pada graph: recall naik besar, perubahannya kecil

Yang diganti hanya pembobotan loss (`graph_i4_class_weight` vs `graph_i0_none`).

| dataset | recall 0 → i4 | selisih | wins | p |
|---|---|---|---|---|
| mmist-ccrcc | 0.000 → 0.667 | **+0.667** | 15/15 | 0.0006 |
| odir-5k | 0.330 → 0.699 | **+0.369** | 15/15 | 0.0007 |
| upenn-gbm | 0.512 → 0.600 | +0.088 | 13/15 | 0.0014 |

- Tanpa penanganan imbalance, graph di mmist menebak semua negatif: accuracy 0.905 tapi `tp` = 0.
- Dengan class weight, `tp` naik dari 0 ke 7.3 per fold.
- AUROC hampir tidak berubah (mmist +0.021, p = 0.19), jadi yang membaik adalah keputusan di decision boundary, bukan ranking.
- Ini perubahan satu baris di loss dengan dampak paling besar di seluruh eksperimen.

### 2. `m7_proposed` untuk missing modality: AUROC naik di ketiga dataset

`m7_proposed` vs `m1_masking`:

| dataset | AUROC | selisih | wins | p |
|---|---|---|---|---|
| mmist-ccrcc | 0.603 → 0.757 | **+0.154** | 14/15 | 0.0004 |
| upenn-gbm | 0.652 → 0.709 | +0.057 | 13/15 | 0.0015 |
| odir-5k | 0.689 → 0.712 | +0.023 | 13/15 | 0.0009 |

- Konsisten di tiga dataset yang kondisinya beda: mmist missing berat (CT cuma 38%), odir hampir lengkap.
- Recall tidak berbeda signifikan (p > 0.1), jadi klaimnya soal ranking, bukan recall.
- Di mmist, `m7` juga lebih baik dari imputasi graph biasa `m6` (AUROC +0.125, p = 0.0002).
- Perlu dicek sebelum presentasi: apakah `m7` hanya mengganti cara handle missing, atau ikut membawa komponen lain.

### 3. graph vs baseline non-graph pada threshold 0.5: recall naik, AUROC sama

`g7_residual_gcn` vs `g0_xgb` (XGBoost tanpa balancing):

| dataset | recall | AUROC | wins recall |
|---|---|---|---|
| mmist-ccrcc | **+0.479** (p = 0.0006) | +0.015 (p = 0.02) | 15/15 |
| odir-5k | **+0.115** (p = 0.0007) | 0.000 (ns) | 15/15 |
| upenn-gbm | +0.065 (p = 0.0009) | −0.001 (ns) | 14/15 |

Batasan penting: ini perbandingan di threshold 0.5. Setelah XGBoost diberi threshold tuning (nb 06 / `results_thr`), selisihnya menyempit:

| `graph_bacc_thr` vs `xgb_bacc_thr` | recall | AUROC |
|---|---|---|
| mmist-ccrcc | +0.127 (p = 0.03) | −0.031 (ns) |
| odir-5k | −0.027 (ns) | **+0.014** (p = 0.0003) |
| upenn-gbm | ns | ns |

Jadi klaim yang jujur: graph unggul jelas di recall saat default threshold. Dengan threshold yang adil, keunggulan tersisa di recall mmist dan AUROC odir.

### 4. residual connection: GNN biasa gagal di odir, residual memperbaikinya

`g7_residual_gcn` vs `g1_gcn` di odir-5k: AUROC 0.565 → 0.704 (**+0.138**, 15/15, p = 0.0001), recall +0.086.
GCN dan GAT biasa hampir acak di odir (AUROC 0.565 dan 0.537). Di mmist dan upenn efeknya tidak signifikan.
Dugaan: over-smoothing, karena kedua fundus sudah informatif sendiri dan graph biasa mengaburkannya. Ini hipotesis, belum diuji.

### tambahan: correlation weighting di mmist

`w2_correlation` vs `w1_equal` di mmist: AUROC +0.036 (13/15, p = 0.0125). Di upenn dan odir tidak ada beda.
Edge homophily mmist juga naik: random 0.826, naive 0.831, equal 0.845, correlation 0.850 (`03_graph_quality_summary.csv`).
Efeknya kecil dan hanya di satu dataset, jadi sebut sebagai temuan pendukung.

---

## notebook 01: EDA

- Ukuran cohort: mmist 580 patient (55 positif, 9.5%, rasio 9.6:1), upenn 606 (43.7% positif), odir 3500 (32.6% positif).
- Missingness mmist: clinical dan WSI 100%, genomic 73%, CT 38%. Hanya 164 dari 580 patient yang lengkap semua modality (pola `1111`).
- **Leakage odir**: aturan sederhana dari keyword saja sudah menebak label 96–100% (`01_odir_keyword_leakage.csv`).
  Karena itu odir diulang tanpa keyword (`results_nokw/`), dan semua angka odir di sini memakai itu.
- Konsekuensi: AUROC odir turun ke sekitar 0.71 (tanpa keyword), ini angka yang valid.

## notebook 02: multimodal fusion dan ablation

Pertanyaan: apakah fusion mengalahkan single modality, dan modality mana yang berguna?

| dataset | terbaik (AUROC) | `f8_proposed_graph` | single terbaik |
|---|---|---|---|
| mmist | `f0_clinical` 0.810 | 0.755 | clinical |
| upenn | `f5_late_stacking` 0.723 | 0.700 | clinical 0.697 |
| odir | `f8_proposed_graph` 0.714 | 0.714 | right fundus 0.693 |

- mmist: clinical sendirian mengalahkan semua fusion (+0.056 AUROC dibanding graph, p = 0.007). Modality lain justru noise.
- `f8` vs `f2_early_xgb`: AUROC sama di mmist dan upenn, tapi recall mmist +0.448 dan odir +0.130 (15/15 fold).
- Ablation: tanpa clinical di mmist, AUROC jatuh 0.767 → 0.538 (−0.229, p = 0.0001). Tanpa right fundus di odir turun 0.031 (15/15).
  Tanpa WSI di mmist malah naik ke 0.796. Demographics di odir tidak berguna.
- Pesan: tambah modality tidak otomatis lebih baik. Satu modality dominan menentukan hasil.

## notebook 03: graph utilization

Pertanyaan: apakah graph dan weighting menambah performa?

- Graph vs MLP: `g3_gat` vs `g0_mlp` mmist AUROC +0.137 dan recall +0.230 (p = 0.003 dan 0.006); upenn AUROC +0.047, recall +0.097.
- Graph vs XGBoost: lihat kontribusi 3. Di upenn AUROC graph = XGBoost (0.709 vs 0.710).
- Model hybrid `xgb+gnn` punya precision lebih tinggi di mmist (0.34–0.39) tapi recall hanya sekitar 0.27.
- Weighting: `w1_equal` lebih baik dari `w0_naive` di ketiga dataset (AUROC +0.069 mmist, +0.030 upenn, +0.008 odir), tapi odir hanya selisih kecil.
- Residual connection: lihat kontribusi 4.

## notebook 04: missing modality

Pertanyaan: mana cara handle missing modality yang terbaik?

| method | mmist AUROC | upenn AUROC | odir AUROC |
|---|---|---|---|
| complete case | 0.499 | 0.623 | – |
| masking | 0.603 | 0.652 | 0.689 |
| mean / kNN | 0.58 | 0.64–0.65 | 0.689–0.691 |
| graph imputation (`m6`) | 0.632 | 0.655 | 0.689 |
| **`m7_proposed`** | **0.757** | **0.709** | **0.712** |

- Complete case paling buruk di mmist karena hanya 164 patient yang dipakai (`tp` 0.6 per fold).
- Imputasi graph lebih akurat merekonstruksi fitur mmist (fidelity clinical 0.197 vs mean −0.024), tapi `m6` tidak otomatis memperbaiki prediksi. Gain besar baru muncul di `m7`.
- F1 per jumlah modality tersedia (`04_f1_by_n_available.csv`): di mmist, `m7` unggul di semua level (n = 2: 0.674 vs masking 0.478).

## notebook 05: class imbalance dan combined

Pertanyaan: teknik imbalance mana yang menaikkan recall minoritas?

| mmist | recall | precision | AUROC | `tp` |
|---|---|---|---|---|
| `graph_i0_none` | 0.000 | 0.000 | 0.736 | 0 |
| `graph_i4_class_weight` | 0.667 | 0.265 | 0.757 | 7.3 |
| `graph_i3_undersampling` | 0.612 | 0.180 | 0.704 | 6.7 |
| `xgb_i2_smote` | 0.291 | 0.476 | 0.798 | 3.2 |

- Class weight terbaik untuk menangkap positif. SMOTE pada XGBoost terbaik untuk precision dan AUROC tapi `tp` kecil.
- Undersampling menaikkan recall tapi menurunkan AUROC di semua dataset. Focal loss gagal di mmist (recall 0).
- Graph class weight vs XGBoost class weight: recall mmist +0.497, odir +0.120 (15/15 fold); AUROC mmist sama (+0.001).
- Combined: `c4_mask+weight` dan `c8_impute+weight` paling stabil (recall 0.58–0.73). `c2_mask+over` punya F1 macro tertinggi di mmist (0.661).
- Upenn hampir seimbang, jadi semua teknik beda tipis (AUROC 0.70–0.72).

---

## batasan yang perlu disebut

1. Fold dari seed yang sama tidak independen, p-value dipakai sebagai indikator konsistensi (`wins` 15/15 lebih bermakna dari p).
2. mmist hanya 55 positif. Dengan sekitar 11 positif per fold, selisih recall antar fold bisa ±0.2–0.3 (std selisih berpasangan 0.15–0.28), jadi angka mmist rapuh.
3. Graph tidak menambah apa-apa di upenn, dan XGBoost dengan threshold tuning masih kompetitif.
4. Karena imbalance, accuracy dan F1 macro bisa menutupi `tp` = 0. Selalu laporkan recall dan `tp`.

## cara mengulang angka

```bash
.venv/bin/python scripts/run_pipeline.py --only report   # all_stages.csv, top10, best_per_stage
.venv/bin/python scripts/paired_tests.py                 # paired_tests.csv
```
