# ringkasan hasil notebook 01-05

Bahan presentasi 30 menit. Angka = rata-rata 3 seed × 5 fold. Semua metrik positif class kecuali disebut lain.
AUROC tidak ada di output notebook, dihitung ulang dari `prob` (`scripts/run_pipeline.py`).
Uji berpasangan (Wilcoxon, n = 15) ada di `scripts/paired_tests.py`.

Prioritas metrik: mmist dan odir → **recall / `tp`** dulu lalu **AUROC**; upenn (44% positif) → **AUROC** dan **F1 macro**.
Accuracy dibaca paling akhir karena menipu saat imbalance.

## metode usulan: XGBoost + koreksi graph + class weight (`g7_residual_gcn`)

Metode: logit XGBoost sebagai base, GCN menambahkan koreksi (residual) di atasnya, loss diberi class weight, missing modality ditangani masking. Detail uji di bagian "uji berpasangan untuk satu konfigurasi usulan".
Catatan penamaan: "residual" di sini berarti GNN mempelajari koreksi atas logit XGBoost (`ResidualGNN`, `src/mesgraph/models.py`), **bukan** residual connection antar layer GNN.

Keunggulan yang signifikan (Wilcoxon n = 15, p < 0.05):
- Recall lebih tinggi dari XGBoost + class weight di ketiga dataset: mmist +0.479, odir +0.115, upenn +0.065 (14-15 dari 15 fold, p < 0.001).
- AUROC lebih tinggi dari transformer + masking di ketiga dataset.
- AUROC mmist naik atas XGBoost (+0.015, p = 0.02).
- Di odir mengalahkan GCN tanpa base XGBoost (AUROC +0.138, 15/15). Ini selisih "dengan vs tanpa base XGBoost", bukan bukti efek residual connection.

Keterbatasan (hasil yang tidak mendukung metode usulan):
- AUROC mmist di bawah clinical saja (-0.039, p = 0.035) dan XGBoost + SMOTE (-0.027, p = 0.03).
- Recall odir di bawah XGBoost + threshold tuning (-0.06, p ≤ 0.02).
- Upenn: tidak ada kandidat yang menang signifikan atas XGBoost di AUROC. Jangan dijadikan dasar klaim.

Imputasi graph dilaporkan sebagai komponen yang diuji dan netral. Kandidat pembanding `graph_i4_class_weight` (GCN + imputasi + class weight) menang AUROC atas XGBoost + threshold tuning di odir (+0.016, p = 0.002) dan recall mmist (+0.188, p = 0.0015).
Pasangan lintas stage memakai kunci `seed` dan `fold` yang sama. Split yang identik belum diverifikasi.

---

## 4 kontribusi yang dampaknya signifikan

Selisih dihitung A - B per fold, `wins` = berapa dari 15 fold A lebih baik.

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

`g7_residual_gcn` vs `g0_xgb` (XGBoost dengan class weight, sama persis dengan `xgb_i4_class_weight`):

| dataset | recall | AUROC | wins recall |
|---|---|---|---|
| mmist-ccrcc | **+0.479** (p = 0.0006) | +0.015 (p = 0.02) | 15/15 |
| odir-5k | **+0.115** (p = 0.0007) | 0.000 (ns) | 15/15 |
| upenn-gbm | +0.065 (p = 0.0009) | -0.001 (ns) | 14/15 |

Batasan penting: ini perbandingan di threshold 0.5. Setelah XGBoost diberi threshold tuning (nb 06 / `results_thr`), selisihnya menyempit:

| `graph_bacc_thr` vs `xgb_bacc_thr` | recall | AUROC |
|---|---|---|
| mmist-ccrcc | +0.127 (p = 0.03) | -0.031 (ns) |
| odir-5k | -0.027 (ns) | **+0.014** (p = 0.0003) |
| upenn-gbm | ns | ns |

Jadi klaim yang jujur: graph unggul jelas di recall saat default threshold. Dengan threshold yang adil, keunggulan tersisa di recall mmist dan AUROC odir.

### 4. base XGBoost + koreksi graph: GCN tanpa base gagal di odir

`g7_residual_gcn` vs `g1_gcn` di odir-5k: AUROC 0.565 → 0.704 (**+0.138**, 15/15, p = 0.0001), recall +0.086.
GCN dan GAT biasa hampir acak di odir (AUROC 0.565 dan 0.537). Di mmist dan upenn efeknya tidak signifikan.
Perhatian: `g7` = logit XGBoost + koreksi GNN, sedangkan `g1` tanpa base XGBoost. Selisihnya bisa berasal dari base XGBoost, bukan dari bentuk residual. Dugaan over-smoothing tidak didukung perbandingan ini dan belum diuji.

### tambahan: correlation weighting di mmist

`w2_correlation` vs `w1_equal` di mmist: AUROC +0.036 (13/15, p = 0.0125). Di upenn dan odir tidak ada beda.
Edge homophily mmist juga naik: random 0.826, naive 0.831, equal 0.845, correlation 0.850 (`03_graph_quality_summary.csv`).
Efeknya kecil dan hanya di satu dataset, jadi sebut sebagai temuan pendukung.

---

## notebook 01: EDA

- Ukuran cohort: mmist 580 patient (55 positif, 9.5%, rasio 9.6:1), upenn 606 (43.7% positif), odir 3500 (32.6% positif).
- Missingness mmist: clinical dan WSI 100%, genomic 73%, CT 38%. Hanya 164 dari 580 patient yang lengkap semua modality (pola `1111`).
- **Leakage odir**: aturan sederhana dari keyword saja sudah menebak label 96-100% (`01_odir_keyword_leakage.csv`).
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
- Ablation: tanpa clinical di mmist, AUROC jatuh 0.767 → 0.538 (-0.229, p = 0.0001). Tanpa right fundus di odir turun 0.031 (15/15).
  Tanpa WSI di mmist malah naik ke 0.796. Demographics di odir tidak berguna.
- Pesan: tambah modality tidak otomatis lebih baik. Satu modality dominan menentukan hasil.

## notebook 03: graph utilization

Pertanyaan: apakah graph dan weighting menambah performa?

- Graph vs MLP: `g3_gat` vs `g0_mlp` mmist AUROC +0.137 dan recall +0.230 (p = 0.003 dan 0.006); upenn AUROC +0.047, recall +0.097.
- Graph vs XGBoost: lihat kontribusi 3. Di upenn AUROC graph = XGBoost (0.709 vs 0.710).
- Model hybrid `xgb+gnn` punya precision lebih tinggi di mmist (0.34-0.39) tapi recall hanya sekitar 0.27.
- Weighting: `w1_equal` lebih baik dari `w0_naive` di ketiga dataset (AUROC +0.069 mmist, +0.030 upenn, +0.008 odir), tapi odir hanya selisih kecil.
- Residual connection: lihat kontribusi 4.

## notebook 04: missing modality

Pertanyaan: mana cara handle missing modality yang terbaik?

| method | mmist AUROC | upenn AUROC | odir AUROC |
|---|---|---|---|
| complete case | 0.499 | 0.623 | - |
| masking | 0.603 | 0.652 | 0.689 |
| mean / kNN | 0.58 | 0.64-0.65 | 0.689-0.691 |
| graph imputation (`m6`) | 0.632 | 0.655 | 0.689 |
| **`m7_proposed`** | **0.757** | **0.709** | **0.712** |

- Complete case paling buruk di mmist karena hanya 164 patient yang dipakai (`tp` 0.6 per fold).
- Imputasi graph lebih akurat merekonstruksi fitur mmist (fidelity clinical 0.197 vs mean -0.024), tapi `m6` tidak otomatis memperbaiki prediksi. Gain besar baru muncul di `m7`.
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
- Combined: `c4_mask+weight` dan `c8_impute+weight` paling stabil (recall 0.58-0.73). `c2_mask+over` punya F1 macro tertinggi di mmist (0.661).
- Upenn hampir seimbang, jadi semua teknik beda tipis (AUROC 0.70-0.72).

---

## ringkasan per dataset: recall dan metrik lain per skenario

Angka = rata-rata 3 seed × 5 fold, kelas positif (`results_summary/recall_pipeline_table.csv` berisi semua baris). Odir = tanpa keyword, dan kelas positifnya **normal**. **Tebal** = tiga recall tertinggi.
Default stage 02-04 = masking + class weight, kecuali ditulis lain di kolom `missing` dan `imbalance`. `tp` = true positive rata-rata per fold.

### A. recall tertinggi per dataset (semua pipeline, BAcc ≥ 0.6)

**mmist**

| id | model | missing | imbalance | recall | precision | F1 macro | BAcc | AUROC | tp |
|---|---|---|---|---|---|---|---|---|---|
| f5_late_stacking | late fusion stacking | per modality | class weight | **0.715** | 0.215 | 0.575 | 0.718 | 0.766 | 7.9 |
| g3_gat | GAT saja | mask | class weight | **0.697** | 0.238 | 0.598 | 0.727 | 0.756 | 7.7 |
| xgb_i3_undersampling | XGBoost | mask | undersampling | **0.673** | 0.172 | 0.523 | 0.664 | 0.707 | 7.4 |
| graph_i4_class_weight | graph GCN | graph imputation | class weight | 0.667 | 0.265 | 0.605 | 0.719 | 0.757 | 7.3 |
| g7_residual_gcn | XGBoost + residual GCN | mask | class weight | 0.648 | 0.207 | 0.572 | 0.694 | 0.771 | 7.1 |
| f8_proposed_graph | graph GCN (proposed) | graph imputation | class weight | 0.618 | 0.261 | 0.619 | 0.714 | 0.755 | 6.8 |
| g1_gcn | GCN saja | mask | class weight | 0.618 | 0.214 | 0.577 | 0.690 | 0.729 | 6.8 |
| graph_i3_undersampling | graph GCN | graph imputation | undersampling | 0.612 | 0.180 | 0.546 | 0.667 | 0.704 | 6.7 |
| graph_bacc_thr | graph GCN | graph imputation | class weight + threshold (BAcc) | 0.606 | 0.232 | 0.585 | 0.688 | 0.735 | 6.7 |
| m7_proposed | graph GCN (proposed) | graph imputation | class weight | 0.606 | 0.245 | 0.602 | 0.697 | 0.757 | 6.7 |
| g2_graphsage | GraphSAGE saja | mask | class weight | 0.600 | 0.239 | 0.584 | 0.686 | 0.732 | 6.6 |
| c4_mask+weight | graph GCN | mask | class weight | 0.600 | 0.239 | 0.583 | 0.683 | 0.746 | 6.6 |

**upenn**

| id | model | missing | imbalance | recall | precision | F1 macro | BAcc | AUROC | tp |
|---|---|---|---|---|---|---|---|---|---|
| f0_clinical | single modality (clinical) | - | class weight | **0.662** | 0.581 | 0.642 | 0.646 | 0.697 | 35.1 |
| xgb_i3_undersampling | XGBoost | mask | undersampling | **0.660** | 0.595 | 0.652 | 0.655 | 0.701 | 35.0 |
| m5_learnable_token | transformer | learnable token | class weight | **0.657** | 0.531 | 0.593 | 0.602 | 0.629 | 34.8 |
| f7_mm_transformer | multimodal transformer | mask | class weight | 0.655 | 0.540 | 0.602 | 0.610 | 0.656 | 34.7 |
| m6_graph_imputation | transformer | graph imputation | class weight | 0.653 | 0.541 | 0.604 | 0.610 | 0.655 | 34.6 |
| g3_gat | GAT saja | mask | class weight | 0.645 | 0.585 | 0.638 | 0.642 | 0.696 | 34.2 |
| m1_masking | transformer | mask | class weight | 0.645 | 0.552 | 0.612 | 0.618 | 0.652 | 34.2 |
| g7_residual_gcn | XGBoost + residual GCN | mask | class weight | 0.641 | 0.600 | 0.652 | 0.654 | 0.709 | 34.0 |
| xgb_cw_bacc_thr | XGBoost | mask | class weight + threshold (BAcc) | 0.636 | 0.580 | 0.623 | 0.631 | 0.710 | 33.7 |
| f5_late_stacking | late fusion stacking | per modality | class weight | 0.635 | 0.600 | 0.649 | 0.651 | 0.723 | 33.7 |
| g9_cross_attention+gnn | cross-attention + GNN | mask | class weight | 0.634 | 0.561 | 0.620 | 0.624 | 0.678 | 33.6 |
| g2_graphsage | GraphSAGE saja | mask | class weight | 0.633 | 0.573 | 0.631 | 0.635 | 0.693 | 33.5 |

**odir (tanpa keyword)**

| id | model | missing | imbalance | recall | precision | F1 macro | BAcc | AUROC | tp |
|---|---|---|---|---|---|---|---|---|---|
| xgb_bacc_thr | XGBoost | mask | threshold (BAcc) | **0.756** | 0.437 | 0.594 | 0.641 | 0.702 | 172.3 |
| xgb_cw_bacc_thr | XGBoost | mask | class weight + threshold (BAcc) | **0.751** | 0.440 | 0.595 | 0.641 | 0.704 | 171.1 |
| graph_bacc_thr | graph GCN | graph imputation | class weight + threshold (BAcc) | **0.728** | 0.454 | 0.610 | 0.650 | 0.716 | 166.1 |
| c4_mask+weight | graph GCN | mask | class weight | 0.725 | 0.459 | 0.622 | 0.655 | 0.716 | 165.2 |
| f7_mm_transformer | multimodal transformer | mask | class weight | 0.711 | 0.439 | 0.600 | 0.636 | 0.689 | 162.1 |
| m3_mean | transformer | mean | class weight | 0.710 | 0.443 | 0.605 | 0.639 | 0.691 | 161.9 |
| f8_proposed_graph | graph GCN (proposed) | graph imputation | class weight | 0.710 | 0.458 | 0.621 | 0.652 | 0.714 | 161.8 |
| c3_mask+under | graph GCN | mask | undersampling | 0.705 | 0.458 | 0.620 | 0.651 | 0.708 | 160.7 |
| c8_impute+weight | graph GCN | graph imputation | class weight | 0.704 | 0.459 | 0.622 | 0.651 | 0.715 | 160.6 |
| m7_proposed | graph GCN (proposed) | graph imputation | class weight | 0.702 | 0.457 | 0.619 | 0.649 | 0.712 | 159.9 |
| m1_masking | transformer | mask | class weight | 0.701 | 0.439 | 0.601 | 0.634 | 0.689 | 159.8 |
| m4_knn | transformer | kNN | class weight | 0.700 | 0.444 | 0.605 | 0.637 | 0.689 | 159.7 |

### B. imputasi missing × penanganan imbalance (graph GCN, stage 05)

| dataset | model | missing | imbalance | recall | precision | F1 macro | BAcc | AUROC | tp |
|---|---|---|---|---|---|---|---|---|---|
| mmist | graph GCN | buang pasien tidak lengkap | tanpa | 0.000 | 0.000 | 0.517 | 0.533 | 0.454 | 0.0 |
| mmist | graph GCN | mask | tanpa | 0.000 | 0.000 | 0.475 | 0.500 | 0.714 | 0.0 |
| mmist | graph GCN | mask | random oversampling | 0.467 | 0.357 | 0.661 | 0.687 | 0.761 | 5.1 |
| mmist | graph GCN | mask | undersampling | 0.503 | 0.149 | 0.533 | 0.634 | 0.679 | 5.5 |
| mmist | graph GCN | mask | class weight | 0.600 | 0.239 | 0.583 | 0.683 | 0.746 | 6.6 |
| mmist | graph GCN | graph imputation | tanpa | 0.000 | 0.000 | 0.475 | 0.500 | 0.740 | 0.0 |
| mmist | graph GCN | graph imputation | random oversampling | 0.412 | 0.331 | 0.637 | 0.661 | 0.757 | 4.5 |
| mmist | graph GCN | graph imputation | undersampling | 0.582 | 0.186 | 0.540 | 0.659 | 0.682 | 6.4 |
| mmist | graph GCN | graph imputation | class weight | 0.582 | 0.240 | 0.602 | 0.694 | 0.746 | 6.4 |
| upenn | graph GCN | buang pasien tidak lengkap | tanpa | 0.345 | 0.610 | 0.586 | 0.603 | 0.678 | 10.5 |
| upenn | graph GCN | mask | tanpa | 0.516 | 0.658 | 0.649 | 0.650 | 0.712 | 27.3 |
| upenn | graph GCN | mask | random oversampling | 0.567 | 0.599 | 0.636 | 0.637 | 0.704 | 30.1 |
| upenn | graph GCN | mask | undersampling | 0.585 | 0.603 | 0.636 | 0.639 | 0.705 | 31.0 |
| upenn | graph GCN | mask | class weight | 0.616 | 0.596 | 0.641 | 0.643 | 0.707 | 32.7 |
| upenn | graph GCN | graph imputation | tanpa | 0.493 | 0.637 | 0.632 | 0.633 | 0.707 | 26.1 |
| upenn | graph GCN | graph imputation | random oversampling | 0.581 | 0.607 | 0.643 | 0.645 | 0.710 | 30.8 |
| upenn | graph GCN | graph imputation | undersampling | 0.593 | 0.602 | 0.635 | 0.638 | 0.700 | 31.4 |
| upenn | graph GCN | graph imputation | class weight | 0.575 | 0.594 | 0.628 | 0.633 | 0.703 | 30.5 |
| odir (tanpa keyword) | graph GCN | mask | tanpa | 0.316 | 0.538 | 0.592 | 0.592 | 0.711 | 71.9 |
| odir (tanpa keyword) | graph GCN | mask | random oversampling | 0.677 | 0.467 | 0.628 | 0.652 | 0.714 | 154.5 |
| odir (tanpa keyword) | graph GCN | mask | undersampling | 0.705 | 0.458 | 0.620 | 0.651 | 0.708 | 160.7 |
| odir (tanpa keyword) | graph GCN | mask | class weight | 0.725 | 0.459 | 0.622 | 0.655 | 0.716 | 165.2 |
| odir (tanpa keyword) | graph GCN | graph imputation | tanpa | 0.340 | 0.544 | 0.603 | 0.601 | 0.715 | 77.6 |
| odir (tanpa keyword) | graph GCN | graph imputation | random oversampling | 0.669 | 0.466 | 0.626 | 0.649 | 0.713 | 152.5 |
| odir (tanpa keyword) | graph GCN | graph imputation | undersampling | 0.688 | 0.458 | 0.620 | 0.647 | 0.707 | 156.8 |
| odir (tanpa keyword) | graph GCN | graph imputation | class weight | 0.704 | 0.459 | 0.622 | 0.651 | 0.715 | 160.6 |

### C. cara handle missing modality (stage 04)

| dataset | model | missing | imbalance | recall | precision | F1 macro | BAcc | AUROC | tp |
|---|---|---|---|---|---|---|---|---|---|
| mmist | complete case | buang pasien tidak lengkap | class weight | 0.269 | 0.103 | 0.433 | 0.487 | 0.499 | 0.6 |
| mmist | transformer | mask | class weight | 0.521 | 0.134 | 0.474 | 0.573 | 0.604 | 5.7 |
| mmist | transformer | zero fill | class weight | 0.442 | 0.118 | 0.467 | 0.541 | 0.580 | 4.9 |
| mmist | transformer | mean | class weight | 0.461 | 0.113 | 0.444 | 0.524 | 0.582 | 5.1 |
| mmist | transformer | kNN | class weight | 0.509 | 0.123 | 0.452 | 0.547 | 0.587 | 5.6 |
| mmist | transformer | learnable token | class weight | 0.533 | 0.130 | 0.466 | 0.568 | 0.600 | 5.9 |
| mmist | transformer | graph imputation | class weight | 0.558 | 0.148 | 0.494 | 0.600 | 0.632 | 6.1 |
| mmist | graph GCN (proposed) | graph imputation | class weight | 0.606 | 0.245 | 0.602 | 0.697 | 0.757 | 6.7 |
| upenn | complete case | buang pasien tidak lengkap | class weight | 0.608 | 0.466 | 0.564 | 0.579 | 0.623 | 18.3 |
| upenn | transformer | mask | class weight | 0.645 | 0.552 | 0.612 | 0.618 | 0.652 | 34.2 |
| upenn | transformer | zero fill | class weight | 0.628 | 0.525 | 0.586 | 0.592 | 0.641 | 33.3 |
| upenn | transformer | mean | class weight | 0.628 | 0.536 | 0.594 | 0.601 | 0.644 | 33.3 |
| upenn | transformer | kNN | class weight | 0.621 | 0.532 | 0.590 | 0.596 | 0.650 | 32.9 |
| upenn | transformer | learnable token | class weight | 0.657 | 0.531 | 0.593 | 0.602 | 0.629 | 34.8 |
| upenn | transformer | graph imputation | class weight | 0.653 | 0.541 | 0.604 | 0.610 | 0.655 | 34.6 |
| upenn | graph GCN (proposed) | graph imputation | class weight | 0.605 | 0.591 | 0.638 | 0.640 | 0.709 | 32.1 |
| odir (tanpa keyword) | transformer | mask | class weight | 0.701 | 0.439 | 0.601 | 0.634 | 0.689 | 159.8 |
| odir (tanpa keyword) | transformer | zero fill | class weight | 0.692 | 0.437 | 0.598 | 0.630 | 0.684 | 157.7 |
| odir (tanpa keyword) | transformer | mean | class weight | 0.710 | 0.443 | 0.605 | 0.639 | 0.691 | 161.9 |
| odir (tanpa keyword) | transformer | kNN | class weight | 0.700 | 0.444 | 0.605 | 0.637 | 0.689 | 159.7 |
| odir (tanpa keyword) | transformer | learnable token | class weight | 0.691 | 0.440 | 0.602 | 0.633 | 0.689 | 157.6 |
| odir (tanpa keyword) | transformer | graph imputation | class weight | 0.685 | 0.442 | 0.604 | 0.633 | 0.689 | 156.2 |
| odir (tanpa keyword) | graph GCN (proposed) | graph imputation | class weight | 0.702 | 0.457 | 0.619 | 0.649 | 0.712 | 159.9 |

### D. penanganan imbalance (stage 05 dan 06)

| dataset | model | missing | imbalance | recall | precision | F1 macro | BAcc | AUROC | tp |
|---|---|---|---|---|---|---|---|---|---|
| mmist | XGBoost | mask | tanpa | 0.067 | 0.307 | 0.527 | 0.530 | 0.766 | 0.7 |
| mmist | XGBoost | mask | random oversampling | 0.133 | 0.338 | 0.565 | 0.554 | 0.748 | 1.5 |
| mmist | XGBoost | mask | SMOTE | 0.291 | 0.476 | 0.646 | 0.627 | 0.798 | 3.2 |
| mmist | XGBoost | mask | undersampling | 0.673 | 0.172 | 0.523 | 0.664 | 0.707 | 7.4 |
| mmist | XGBoost | mask | class weight | 0.170 | 0.426 | 0.591 | 0.573 | 0.756 | 1.9 |
| mmist | XGBoost | mask | threshold tuning | 0.333 | 0.370 | 0.633 | 0.636 | 0.766 | 3.7 |
| mmist | graph GCN | graph imputation | tanpa | 0.000 | 0.000 | 0.475 | 0.500 | 0.736 | 0.0 |
| mmist | graph GCN | graph imputation | random oversampling | 0.400 | 0.310 | 0.633 | 0.655 | 0.763 | 4.4 |
| mmist | graph GCN | graph imputation | SMOTE | 0.394 | 0.304 | 0.623 | 0.645 | 0.758 | 4.3 |
| mmist | graph GCN | graph imputation | undersampling | 0.612 | 0.180 | 0.546 | 0.667 | 0.704 | 6.7 |
| mmist | graph GCN | graph imputation | class weight | 0.667 | 0.265 | 0.605 | 0.719 | 0.757 | 7.3 |
| mmist | graph GCN | graph imputation | focal loss | 0.000 | 0.000 | 0.475 | 0.500 | 0.685 | 0.0 |
| mmist | graph GCN | graph imputation | threshold tuning | 0.327 | 0.372 | 0.623 | 0.629 | 0.727 | 3.6 |
| upenn | XGBoost | mask | tanpa | 0.541 | 0.630 | 0.648 | 0.647 | 0.706 | 28.7 |
| upenn | XGBoost | mask | random oversampling | 0.552 | 0.607 | 0.638 | 0.638 | 0.702 | 29.3 |
| upenn | XGBoost | mask | SMOTE | 0.584 | 0.612 | 0.647 | 0.648 | 0.716 | 30.9 |
| upenn | XGBoost | mask | undersampling | 0.660 | 0.595 | 0.652 | 0.655 | 0.701 | 35.0 |
| upenn | XGBoost | mask | class weight | 0.576 | 0.617 | 0.649 | 0.649 | 0.710 | 30.5 |
| upenn | XGBoost | mask | threshold tuning | 0.575 | 0.616 | 0.640 | 0.644 | 0.706 | 30.5 |
| upenn | graph GCN | graph imputation | tanpa | 0.512 | 0.624 | 0.633 | 0.634 | 0.708 | 27.1 |
| upenn | graph GCN | graph imputation | random oversampling | 0.585 | 0.606 | 0.642 | 0.644 | 0.711 | 31.0 |
| upenn | graph GCN | graph imputation | SMOTE | 0.522 | 0.615 | 0.621 | 0.629 | 0.713 | 27.7 |
| upenn | graph GCN | graph imputation | undersampling | 0.577 | 0.575 | 0.619 | 0.621 | 0.684 | 30.6 |
| upenn | graph GCN | graph imputation | class weight | 0.600 | 0.602 | 0.642 | 0.644 | 0.708 | 31.8 |
| upenn | graph GCN | graph imputation | focal loss | 0.478 | 0.642 | 0.628 | 0.632 | 0.704 | 25.3 |
| upenn | graph GCN | graph imputation | threshold tuning | 0.540 | 0.615 | 0.625 | 0.634 | 0.707 | 28.6 |
| odir (tanpa keyword) | XGBoost | mask | tanpa | 0.225 | 0.571 | 0.562 | 0.572 | 0.702 | 51.3 |
| odir (tanpa keyword) | XGBoost | mask | random oversampling | 0.540 | 0.479 | 0.623 | 0.628 | 0.695 | 123.1 |
| odir (tanpa keyword) | XGBoost | mask | undersampling | 0.650 | 0.457 | 0.618 | 0.639 | 0.701 | 148.3 |
| odir (tanpa keyword) | XGBoost | mask | class weight | 0.579 | 0.479 | 0.629 | 0.638 | 0.704 | 132.1 |
| odir (tanpa keyword) | XGBoost | mask | threshold tuning | 0.551 | 0.482 | 0.625 | 0.632 | 0.702 | 125.6 |
| odir (tanpa keyword) | graph GCN | graph imputation | tanpa | 0.330 | 0.543 | 0.598 | 0.597 | 0.714 | 75.2 |
| odir (tanpa keyword) | graph GCN | graph imputation | random oversampling | 0.671 | 0.465 | 0.625 | 0.649 | 0.713 | 152.9 |
| odir (tanpa keyword) | graph GCN | graph imputation | undersampling | 0.640 | 0.425 | 0.603 | 0.635 | 0.691 | 145.9 |
| odir (tanpa keyword) | graph GCN | graph imputation | class weight | 0.699 | 0.462 | 0.624 | 0.653 | 0.718 | 159.3 |
| odir (tanpa keyword) | graph GCN | graph imputation | threshold tuning | 0.576 | 0.484 | 0.629 | 0.638 | 0.713 | 131.3 |

Threshold tuning (stage 06):

| dataset | model | missing | imbalance | recall | precision | F1 macro | BAcc | AUROC | tp |
|---|---|---|---|---|---|---|---|---|---|
| mmist | graph GCN | graph imputation | class weight + threshold (BAcc) | 0.606 | 0.232 | 0.585 | 0.688 | 0.735 | 6.7 |
| mmist | XGBoost | mask | threshold (BAcc) | 0.479 | 0.368 | 0.644 | 0.682 | 0.766 | 5.3 |
| mmist | XGBoost | mask | class weight + threshold (BAcc) | 0.491 | 0.219 | 0.583 | 0.654 | 0.756 | 5.4 |
| mmist | XGBoost | mask | threshold (F1) | 0.333 | 0.370 | 0.633 | 0.636 | 0.766 | 3.7 |
| upenn | graph GCN | graph imputation | class weight + threshold (BAcc) | 0.594 | 0.597 | 0.622 | 0.631 | 0.708 | 31.5 |
| upenn | XGBoost | mask | threshold (BAcc) | 0.579 | 0.601 | 0.628 | 0.634 | 0.706 | 30.7 |
| upenn | XGBoost | mask | class weight + threshold (BAcc) | 0.636 | 0.580 | 0.623 | 0.631 | 0.710 | 33.7 |
| upenn | XGBoost | mask | threshold (F1) | 0.575 | 0.616 | 0.640 | 0.644 | 0.706 | 30.5 |
| odir (tanpa keyword) | graph GCN | graph imputation | class weight + threshold (BAcc) | 0.728 | 0.454 | 0.610 | 0.650 | 0.716 | 166.1 |
| odir (tanpa keyword) | XGBoost | mask | threshold (BAcc) | 0.756 | 0.437 | 0.594 | 0.641 | 0.702 | 172.3 |
| odir (tanpa keyword) | XGBoost | mask | class weight + threshold (BAcc) | 0.751 | 0.440 | 0.595 | 0.641 | 0.704 | 171.1 |
| odir (tanpa keyword) | XGBoost | mask | threshold (F1) | 0.551 | 0.482 | 0.625 | 0.632 | 0.702 | 125.6 |

### E. model graph vs non-graph (threshold 0.5, class weight)

| dataset | model | missing | imbalance | recall | precision | F1 macro | BAcc | AUROC | tp |
|---|---|---|---|---|---|---|---|---|---|
| mmist | XGBoost | mask | class weight | 0.170 | 0.426 | 0.591 | 0.573 | 0.756 | 1.9 |
| mmist | MLP | mask | class weight | 0.467 | 0.167 | 0.496 | 0.580 | 0.620 | 5.1 |
| mmist | GCN saja | mask | class weight | 0.618 | 0.214 | 0.577 | 0.690 | 0.729 | 6.8 |
| mmist | GraphSAGE saja | mask | class weight | 0.600 | 0.239 | 0.584 | 0.686 | 0.732 | 6.6 |
| mmist | GAT saja | mask | class weight | 0.697 | 0.238 | 0.598 | 0.727 | 0.756 | 7.7 |
| mmist | XGBoost + GCN (fitur) | mask | class weight | 0.267 | 0.342 | 0.612 | 0.604 | 0.777 | 2.9 |
| mmist | XGBoost + GAT (fitur) | mask | class weight | 0.267 | 0.386 | 0.622 | 0.611 | 0.750 | 2.9 |
| mmist | XGBoost + residual GCN | mask | class weight | 0.648 | 0.207 | 0.572 | 0.694 | 0.771 | 7.1 |
| mmist | XGBoost + residual GAT | mask | class weight | 0.455 | 0.257 | 0.608 | 0.656 | 0.764 | 5.0 |
| mmist | late fusion stacking | per modality | class weight | 0.715 | 0.215 | 0.575 | 0.718 | 0.766 | 7.9 |
| mmist | graph GCN (proposed) | graph imputation | class weight | 0.618 | 0.261 | 0.619 | 0.714 | 0.755 | 6.8 |
| upenn | XGBoost | mask | class weight | 0.576 | 0.617 | 0.649 | 0.649 | 0.710 | 30.5 |
| upenn | MLP | mask | class weight | 0.548 | 0.554 | 0.600 | 0.601 | 0.648 | 29.1 |
| upenn | GCN saja | mask | class weight | 0.618 | 0.589 | 0.637 | 0.639 | 0.698 | 32.7 |
| upenn | GraphSAGE saja | mask | class weight | 0.633 | 0.573 | 0.631 | 0.635 | 0.693 | 33.5 |
| upenn | GAT saja | mask | class weight | 0.645 | 0.585 | 0.638 | 0.642 | 0.696 | 34.2 |
| upenn | XGBoost + GCN (fitur) | mask | class weight | 0.587 | 0.599 | 0.640 | 0.640 | 0.706 | 31.1 |
| upenn | XGBoost + GAT (fitur) | mask | class weight | 0.587 | 0.598 | 0.639 | 0.639 | 0.701 | 31.1 |
| upenn | XGBoost + residual GCN | mask | class weight | 0.641 | 0.600 | 0.652 | 0.654 | 0.709 | 34.0 |
| upenn | XGBoost + residual GAT | mask | class weight | 0.628 | 0.601 | 0.650 | 0.652 | 0.710 | 33.3 |
| upenn | late fusion stacking | per modality | class weight | 0.635 | 0.600 | 0.649 | 0.651 | 0.723 | 33.7 |
| upenn | graph GCN (proposed) | graph imputation | class weight | 0.595 | 0.596 | 0.639 | 0.643 | 0.700 | 31.5 |
| odir (tanpa keyword) | XGBoost | mask | class weight | 0.579 | 0.479 | 0.629 | 0.638 | 0.704 | 132.1 |
| odir (tanpa keyword) | GCN saja | mask | class weight | 0.609 | 0.366 | 0.519 | 0.549 | 0.565 | 138.7 |
| odir (tanpa keyword) | GAT saja | mask | class weight | 0.548 | 0.348 | 0.491 | 0.526 | 0.537 | 125.0 |
| odir (tanpa keyword) | XGBoost + GCN (fitur) | mask | class weight | 0.569 | 0.476 | 0.625 | 0.633 | 0.700 | 129.7 |
| odir (tanpa keyword) | XGBoost + GAT (fitur) | mask | class weight | 0.556 | 0.475 | 0.623 | 0.630 | 0.701 | 126.9 |
| odir (tanpa keyword) | XGBoost + residual GCN | mask | class weight | 0.694 | 0.454 | 0.617 | 0.646 | 0.704 | 158.3 |
| odir (tanpa keyword) | XGBoost + residual GAT | mask | class weight | 0.664 | 0.463 | 0.623 | 0.646 | 0.703 | 151.4 |
| odir (tanpa keyword) | graph GCN (proposed) | graph imputation | class weight | 0.710 | 0.458 | 0.621 | 0.652 | 0.714 | 161.8 |

### F. availability: metrik per jumlah modality tersedia

Jumlah positif = gabungan 3 seed × 5 fold. Precision dan F1 dihitung dari `fp`/`fn` per grup.

**mmist**

| n modality | method | n positif (15 fold) | recall | precision | F1 macro | BAcc |
|---|---|---|---|---|---|---|
| 2 | XGBoost | 66 | 0.379 | 0.640 | 0.682 | 0.659 |
| 2 | GAT saja | 66 | 0.924 | 0.455 | 0.706 | 0.804 |
| 2 | XGBoost + residual GCN | 66 | 0.864 | 0.385 | 0.635 | 0.735 |
| 2 | transformer + masking | 66 | 0.652 | 0.256 | 0.478 | 0.555 |
| 2 | transformer + graph imputation | 66 | 0.682 | 0.328 | 0.577 | 0.642 |
| 2 | graph GCN + graph imputation (m7) | 66 | 0.773 | 0.429 | 0.674 | 0.739 |
| 3 | XGBoost | 66 | 0.030 | 0.111 | 0.502 | 0.506 |
| 3 | GAT saja | 66 | 0.561 | 0.151 | 0.545 | 0.663 |
| 3 | XGBoost + residual GCN | 66 | 0.500 | 0.129 | 0.522 | 0.625 |
| 3 | transformer + masking | 66 | 0.485 | 0.099 | 0.474 | 0.577 |
| 3 | transformer + graph imputation | 66 | 0.439 | 0.089 | 0.463 | 0.551 |
| 3 | graph GCN + graph imputation (m7) | 66 | 0.545 | 0.152 | 0.547 | 0.659 |
| 4 | XGBoost | 33 | 0.030 | 0.113 | 0.503 | 0.507 |
| 4 | GAT saja | 33 | 0.515 | 0.144 | 0.542 | 0.647 |
| 4 | XGBoost + residual GCN | 33 | 0.515 | 0.150 | 0.550 | 0.653 |
| 4 | transformer + masking | 33 | 0.333 | 0.059 | 0.421 | 0.476 |
| 4 | transformer + graph imputation | 33 | 0.545 | 0.094 | 0.457 | 0.584 |
| 4 | graph GCN + graph imputation (m7) | 33 | 0.394 | 0.169 | 0.570 | 0.627 |

**upenn**

| n modality | method | n positif (15 fold) | recall | precision | F1 macro | BAcc |
|---|---|---|---|---|---|---|
| 2 | XGBoost | 24 | 0.583 | 0.609 | 0.418 | 0.417 |
| 2 | GAT saja | 24 | 0.625 | 0.750 | 0.591 | 0.604 |
| 2 | XGBoost + residual GCN | 24 | 0.667 | 0.640 | 0.457 | 0.458 |
| 2 | transformer + masking | 24 | 0.458 | 0.647 | 0.462 | 0.479 |
| 2 | transformer + graph imputation | 24 | 0.583 | 0.700 | 0.532 | 0.542 |
| 2 | graph GCN + graph imputation (m7) | 24 | 0.375 | 0.600 | 0.413 | 0.438 |
| 3 | XGBoost | 75 | 0.533 | 0.470 | 0.588 | 0.592 |
| 3 | GAT saja | 75 | 0.720 | 0.505 | 0.633 | 0.654 |
| 3 | XGBoost + residual GCN | 75 | 0.573 | 0.453 | 0.576 | 0.585 |
| 3 | transformer + masking | 75 | 0.587 | 0.463 | 0.587 | 0.596 |
| 3 | transformer + graph imputation | 75 | 0.653 | 0.458 | 0.583 | 0.602 |
| 3 | graph GCN + graph imputation (m7) | 75 | 0.507 | 0.447 | 0.568 | 0.571 |
| 4 | XGBoost | 243 | 0.675 | 0.756 | 0.674 | 0.680 |
| 4 | GAT saja | 243 | 0.617 | 0.728 | 0.634 | 0.642 |
| 4 | XGBoost + residual GCN | 243 | 0.733 | 0.733 | 0.673 | 0.673 |
| 4 | transformer + masking | 243 | 0.646 | 0.686 | 0.607 | 0.609 |
| 4 | transformer + graph imputation | 243 | 0.650 | 0.699 | 0.620 | 0.623 |
| 4 | graph GCN + graph imputation (m7) | 243 | 0.626 | 0.745 | 0.649 | 0.658 |
| 5 | XGBoost | 453 | 0.530 | 0.575 | 0.642 | 0.640 |
| 5 | GAT saja | 453 | 0.649 | 0.534 | 0.637 | 0.645 |
| 5 | XGBoost + residual GCN | 453 | 0.603 | 0.560 | 0.649 | 0.651 |
| 5 | transformer + masking | 453 | 0.664 | 0.509 | 0.617 | 0.629 |
| 5 | transformer + graph imputation | 453 | 0.658 | 0.490 | 0.598 | 0.612 |
| 5 | graph GCN + graph imputation (m7) | 453 | 0.623 | 0.554 | 0.648 | 0.652 |

**odir (tanpa keyword)**

| n modality | method | n positif (15 fold) | recall | precision | F1 macro | BAcc |
|---|---|---|---|---|---|---|
| 1 | XGBoost | 180 | 0.861 | 0.431 | 0.419 | 0.514 |
| 1 | GAT saja | 180 | 0.544 | 0.492 | 0.565 | 0.567 |
| 1 | XGBoost + residual GCN | 180 | 0.978 | 0.426 | 0.332 | 0.507 |
| 1 | transformer + masking | 180 | 0.650 | 0.455 | 0.523 | 0.540 |
| 1 | transformer + graph imputation | 180 | 0.661 | 0.472 | 0.545 | 0.560 |
| 1 | graph GCN + graph imputation (m7) | 180 | 0.628 | 0.493 | 0.570 | 0.578 |
| 2 | XGBoost | 177 | 0.356 | 0.271 | 0.562 | 0.571 |
| 2 | GAT saja | 177 | 0.429 | 0.191 | 0.478 | 0.512 |
| 2 | XGBoost + residual GCN | 177 | 0.458 | 0.249 | 0.544 | 0.575 |
| 2 | transformer + masking | 177 | 0.678 | 0.251 | 0.521 | 0.613 |
| 2 | transformer + graph imputation | 177 | 0.588 | 0.236 | 0.514 | 0.582 |
| 2 | graph GCN + graph imputation (m7) | 177 | 0.582 | 0.230 | 0.506 | 0.574 |
| 3 | XGBoost | 3063 | 0.576 | 0.498 | 0.635 | 0.641 |
| 3 | GAT saja | 3063 | 0.555 | 0.355 | 0.502 | 0.522 |
| 3 | XGBoost + residual GCN | 3063 | 0.691 | 0.472 | 0.625 | 0.649 |
| 3 | transformer + masking | 3063 | 0.705 | 0.457 | 0.611 | 0.640 |
| 3 | transformer + graph imputation | 3063 | 0.692 | 0.460 | 0.613 | 0.640 |
| 3 | graph GCN + graph imputation (m7) | 3063 | 0.713 | 0.477 | 0.631 | 0.658 |

### G. konfigurasi sama, hasil beda (ukuran noise)

`f8_proposed_graph`, `m7_proposed`, `c8_impute+weight`, dan `graph_i4_class_weight` adalah konfigurasi yang sama (`proposed_graph()` dengan graph imputation + class weight), dijalankan di notebook berbeda.

| dataset | id | recall | precision | F1 macro | BAcc | AUROC |
|---|---|---|---|---|---|---|
| mmist | `f8_proposed_graph` | 0.618 | 0.261 | 0.619 | 0.714 | 0.755 |
| mmist | `m7_proposed` | 0.606 | 0.245 | 0.602 | 0.697 | 0.757 |
| mmist | `c8_impute+weight` | 0.582 | 0.240 | 0.602 | 0.694 | 0.746 |
| mmist | `graph_i4_class_weight` | 0.667 | 0.265 | 0.605 | 0.719 | 0.757 |
| upenn | `f8_proposed_graph` | 0.595 | 0.596 | 0.639 | 0.643 | 0.700 |
| upenn | `m7_proposed` | 0.605 | 0.591 | 0.638 | 0.640 | 0.709 |
| upenn | `c8_impute+weight` | 0.575 | 0.594 | 0.628 | 0.633 | 0.703 |
| upenn | `graph_i4_class_weight` | 0.600 | 0.602 | 0.642 | 0.644 | 0.708 |
| odir | `f8_proposed_graph` | 0.710 | 0.458 | 0.621 | 0.652 | 0.714 |
| odir | `m7_proposed` | 0.702 | 0.457 | 0.619 | 0.649 | 0.712 |
| odir | `c8_impute+weight` | 0.704 | 0.459 | 0.622 | 0.651 | 0.715 |
| odir | `graph_i4_class_weight` | 0.699 | 0.462 | 0.624 | 0.653 | 0.718 |

Recall mmist untuk konfigurasi yang sama berkisar 0.582-0.667. Selisih recall di bawah sekitar 0.08 di mmist tidak bisa dianggap beda.

### H. rangkuman

| pertanyaan | mmist | upenn | odir |
|---|---|---|---|
| recall tertinggi | `f5_late_stacking` 0.715, `g3_gat` 0.697, graph + class weight 0.667 | `f0_clinical` 0.662 (graph 0.64-0.65) | `xgb_bacc_thr` 0.756 (graph + threshold 0.728) |
| recall terbaik yang precision dan BAcc-nya seimbang | graph + class weight (P 0.265, BAcc 0.719) | `g7_residual_gcn` (P 0.600, BAcc 0.654) | `c4_mask+weight` (P 0.459, BAcc 0.655) |
| imputasi graph vs masking (graph GCN + class weight) | recall 0.582 vs 0.600, F1 0.602 vs 0.583 | recall 0.575 vs 0.616 | recall 0.704 vs 0.725 |
| imputasi graph vs masking (transformer) | recall 0.558 vs 0.521, `m7` 0.606 | 0.653 vs 0.645, `m7` 0.605 | 0.685 vs 0.701, `m7` 0.702 |
| availability berpengaruh | ya (n=2 recall paling tinggi) | tidak jelas | tidak (91% lengkap) |
| oversampling vs class weight (graph) | 0.400 vs 0.667 | 0.585 vs 0.600 | 0.671 vs 0.699 |
| tanpa penanganan imbalance (graph) | 0.000 | 0.512 | 0.330 |

---

## apakah metode usulan lebih baik dari model biasa atau paper?

Jawaban jujur: belum ada metode usulan yang jelas lebih baik di semua metrik dan dataset. Klaim hanya berlaku di kondisi tertentu.

### imputasi graph (`m6`, `m7`) belum terbukti berguna

Di dalam GCN yang sama, graph imputation vs masking hasilnya sama atau lebih rendah (bagian H):

| dataset | recall (imputation vs masking) | AUROC |
|---|---|---|
| mmist | 0.582 vs 0.600 | 0.746 vs 0.746 |
| upenn | 0.575 vs 0.616 | 0.703 vs 0.707 |
| odir | 0.704 vs 0.725 | 0.715 vs 0.716 |

- `m6` (transformer + graph imputation) hampir sama dengan masking di upenn dan odir (AUROC 0.655 vs 0.652, 0.689 vs 0.689). Hanya mmist naik kecil (0.632 vs 0.603).
- Imputasi merekonstruksi fitur lebih akurat (fidelity 0.197 vs -0.024), tetapi itu tidak menaikkan prediksi.
- Kenaikan `m7` atas `m1_masking` (+0.154 AUROC mmist) **tidak bisa dibaca sebagai efek imputasi**: `m7` adalah GCN dan `m1` transformer, jadi arsitektur dan cara handle missing berubah bersamaan. Kontrol yang adil (GCN + masking vs GCN + imputasi) menunjukkan tidak ada beda. Kenaikan berasal dari arsitektur graph dan class weight.

### dibanding model biasa

| lawan | hasil |
|---|---|
| XGBoost, threshold 0.5 | graph unggul di recall (mmist +0.48, odir +0.12), AUROC sama |
| XGBoost + threshold tuning | keunggulan menyempit: tersisa recall mmist (+0.127) dan AUROC odir (+0.014); upenn tidak beda |
| single modality / late stacking | mmist: `f0_clinical` AUROC 0.810 > proposed 0.755. upenn: `f5_late_stacking` 0.723 > 0.700-0.709 |
| recall tertinggi | mmist: `f5_late_stacking` 0.715 dan `g3_gat` 0.697 > proposed 0.606-0.667. odir: `xgb_bacc_thr` 0.756 > graph 0.728 |

Sebagian besar keunggulan recall graph atas XGBoost adalah efek class weight pada loss graph (di XGBoost mmist class weight hanya menghasilkan recall 0.17, di graph 0.667), bukan efek struktur graph.

### ranking recall (dari bagian A, top 12 per dataset dengan BAcc ≥ 0.6)

Model usulan = graph + class weight (`graph_i4_class_weight`, `f8_proposed_graph`, `m7_proposed`).

**mmist**

| rank | id | recall | precision |
|---|---|---|---|
| 1 | `f5_late_stacking` | 0.715 | 0.215 |
| 2 | `g3_gat` | 0.697 | 0.238 |
| 3 | `xgb_i3_undersampling` | 0.673 | 0.172 |
| 4 | **`graph_i4_class_weight`** | 0.667 | 0.265 |
| 5 | `g7_residual_gcn` | 0.648 | 0.207 |
| 6 | **`f8_proposed_graph`**, `g1_gcn` | 0.618 | 0.261 / 0.214 |
| 8 | `graph_i3_undersampling` | 0.612 | 0.180 |
| 9 | `graph_bacc_thr`, **`m7_proposed`** | 0.606 | 0.232 / 0.245 |

Usulan di peringkat 4-9. Selisih ke peringkat 1 sekitar 0.05-0.11, masih dalam noise mmist (konfigurasi yang sama berkisar 0.582-0.667).

**upenn**

| rank | id | recall |
|---|---|---|
| 1 | `f0_clinical` | 0.662 |
| 2 | `xgb_i3_undersampling` | 0.660 |
| 3 | `m5_learnable_token` | 0.657 |
| 4 | `f7_mm_transformer` | 0.655 |
| 5 | `m6_graph_imputation` | 0.653 |
| 6 | `g3_gat`, `m1_masking` | 0.645 |
| 8 | `g7_residual_gcn` | 0.641 |
| - | **`m7_proposed` 0.605, `f8_proposed_graph` 0.595** | di luar top 12 (batas 0.633) |

**odir (tanpa keyword)**

| rank | id | recall | precision |
|---|---|---|---|
| 1 | `xgb_bacc_thr` | 0.756 | 0.437 |
| 2 | `xgb_cw_bacc_thr` | 0.751 | 0.440 |
| 3 | `graph_bacc_thr` | 0.728 | 0.454 |
| 4 | `c4_mask+weight` | 0.725 | 0.459 |
| 5 | `f7_mm_transformer` | 0.711 | 0.439 |
| 6 | `m3_mean`, **`f8_proposed_graph`** | 0.710 | 0.443 / 0.458 |
| 8 | `c3_mask+under` | 0.705 | 0.458 |
| 9 | `c8_impute+weight` | 0.704 | 0.459 |
| 10 | **`m7_proposed`** | 0.702 | 0.457 |

Catatan:
- Peringkat 1-3 bukan model usulan (late stacking, GAT saja, XGBoost dengan threshold atau undersampling). Usulan ada di tengah atas.
- Recall tinggi sering dibayar precision. Di mmist `xgb_i3_undersampling` recall 0.673 tapi precision 0.172, usulan 0.667 dengan precision 0.265. Di odir usulan punya precision tertinggi (0.457-0.459) di antara yang recall-nya ≥ 0.70.
- Graph imputation tidak menaikkan peringkat: di odir `c4_mask+weight` (0.725) di atas `c8_impute+weight` (0.704).

### uji berpasangan untuk satu konfigurasi usulan

Dua kandidat diuji melawan semua baseline utama (`scripts/candidate_tests.py` → `results_summary/candidate_tests.csv`). Selisih = kandidat - baseline, Wilcoxon n = 15. Cetak tebal = signifikan (p < 0.05) dan menguntungkan kandidat.

**Kandidat A: `g7_residual_gcn`** (XGBoost + residual GCN + class weight, masking)

| lawan | mmist recall | mmist AUROC | upenn recall | upenn AUROC | odir recall | odir AUROC |
|---|---|---|---|---|---|---|
| XGBoost + class weight | **+0.479** (15/15) | **+0.015** (p=0.02) | **+0.065** (14/15) | ns | **+0.115** (15/15) | ns |
| XGBoost + threshold (BAcc) | **+0.170** (p=0.003) | ns | ns | ns | **-0.062** (kalah, p=0.008) | ns |
| MLP | **+0.182** | **+0.151** | **+0.093** | **+0.060** | - | - |
| transformer + masking (`m1`) | **+0.127** | **+0.167** | ns | **+0.057** | ns | **+0.015** |
| GCN biasa (`g1`) | ns | ns | ns | ns | **+0.086** | **+0.138** (15/15) |
| clinical saja (`f0`) | ns | **-0.039** (kalah) | ns | ns | - | - |
| XGBoost + SMOTE | **+0.358** | **-0.027** (kalah) | **+0.058** | ns | - | - |

**Kandidat B: `graph_i4_class_weight`** (GCN + graph imputation + class weight)

| lawan | mmist recall | mmist AUROC | upenn recall | upenn AUROC | odir recall | odir AUROC |
|---|---|---|---|---|---|---|
| XGBoost + class weight | **+0.497** (15/15) | ns | ns | ns | **+0.120** (15/15) | **+0.014** (p=0.01) |
| XGBoost + threshold (BAcc) | **+0.188** (p=0.0015) | ns | ns | ns | **-0.057** (kalah, p=0.02) | **+0.016** (p=0.002) |
| transformer + masking (`m1`) | **+0.146** | **+0.154** | ns | **+0.056** | ns | **+0.029** (14/15) |
| tanpa class weight (`i0`) | **+0.667** | ns | **+0.088** | ns | **+0.369** | ns |

Ringkasan:
- Kandidat A paling mudah dipertahankan: menang atas XGBoost class weight di recall pada ketiga dataset dan atas transformer di AUROC pada ketiga dataset. Dua kekalahan nyata: AUROC mmist di bawah clinical saja dan SMOTE, recall odir di bawah XGBoost dengan threshold tuning.
- Kandidat B satu-satunya yang menang AUROC atas XGBoost dengan threshold tuning (odir, p = 0.002), tapi tidak menang di upenn.
- Di upenn tidak ada kandidat yang mengalahkan XGBoost secara signifikan di AUROC. Upenn jangan dijadikan dasar klaim.
- Semua pasangan lintas stage memakai seed dan fold yang sama.

### dibanding paper

Angka paper belum dimasukkan ke ringkasan ini, jadi belum bisa dinilai.

### class weight sebagai metode usulan

Class weight bisa dijadikan inti metode, dengan bingkai yang tepat:

- **Jangan** diklaim sebagai teknik baru. Class weight standar.
- **Klaim yang bisa dipertahankan**: graph multimodal + class weight (+ koreksi graph di atas base XGBoost) menaikkan recall minoritas besar dan konsisten (mmist 0 → 0.667, odir +0.369, 15/15 fold, p < 0.001), sementara imputasi graph tidak menambah apa-apa. Ini temuan empiris tentang komponen mana yang berguna.
- Kontrol yang mendukung: class weight lebih baik dari oversampling, SMOTE, undersampling, dan focal loss untuk graph (mmist recall 0.667 vs 0.400, 0.394, 0.612, 0.000).
- Batasan: dengan threshold tuning yang adil, XGBoost menyusul di odir dan upenn. Keunggulan paling stabil ada di mmist.
- Saran penamaan: sebut metodenya XGBoost + koreksi graph + class weight, dan imputasi graph sebagai komponen yang diuji dan terbukti netral (temuan negatif).

---

## hasil tambahan 4-9 Des: sweep, med3d, imputasi, set fitur

Angka = rata-rata 3 seed × 5 fold, uji Wilcoxon n = 15 tanpa koreksi multiple testing. M3Care dan MUSE adalah versi `_style` buatan sendiri, bukan kode asli.

### sweep missing rate dan baseline literatur (`results_sweep/`, 4 Des)

Cohort apa adanya, AUROC (belum ada uji berpasangan untuk tabel ini):

| model | mmist | upenn | odir |
|---|---|---|---|
| MES-Graph | 0.775 | 0.710 | 0.704 |
| XGBoost | 0.756 | 0.710 | 0.704 |
| M3Care-style | 0.700 | 0.678 | 0.717 |
| MUSE-style | 0.630 | 0.662 | 0.710 |
| ModDrop | 0.636 | 0.655 | 0.693 |
| transformer + masking | 0.631 | 0.629 | 0.690 |

Recall MES-Graph vs XGBoost: pada threshold 0.5, mmist 0.661 vs 0.170, upenn 0.640 vs 0.576, odir 0.693 vs 0.579. Dengan threshold di-tune di validation, mmist 0.346 vs 0.339, upenn 0.624 vs 0.561, odir 0.584 vs 0.554. Keunggulan recall mmist hampir hilang setelah threshold keduanya di-tune.

Missing rate buatan 0 sampai 60% (MCAR, hanya pasien lengkap), AUROC MES-Graph hybrid:

| dataset | 0% | 20% | 40% | 60% |
|---|---|---|---|---|
| upenn | 0.692 | 0.685 | 0.682 | 0.666 |
| odir | 0.710 | 0.682 | 0.662 | 0.612 |

- upenn: lebih tinggi dari XGBoost di 0-40% (+0.005 sampai +0.015, p < 0.05), tidak beda di 60%. Menang signifikan atas transformer dan ModDrop di semua rate.
- odir: MUSE-style dan M3Care-style punya AUROC lebih tinggi di semua rate. Selisih signifikan di 0%, 20%, dan 60%.
- Edge hybrid vs naive: tidak beda di AUROC upenn. Di odir 40% dan 60% hybrid sedikit lebih rendah (-0.004 dan -0.007, p ≤ 0.01). Sweep ini tidak mendukung klaim edge availability-aware lebih baik saat missing bertambah.

### embedding Med3D CT dan MRI (`results_med3d/`, 9 Des)

Base xgb, lgbm, cat, masing-masing tanpa dan dengan koreksi graph, pada mmist.

- Label: `os12` = label dari `survival_os.csv` (censored dibuang). `full618` = `vital_status_12` bawaan, 618 pasien. Dua label ini **tidak sebanding**, jadi kenaikan AUROC di `full618` (graph 0.805-0.807) tidak boleh dibaca sebagai efek Med3D.
- Menambah fitur Med3D tidak menaikkan AUROC (selisih -0.01 sampai +0.01, p > 0.05). Recall naik hanya pada base tanpa graph: `cat` +0.067 (p = 0.005), `xgb` +0.048 (ct+mri, p = 0.04) dan +0.027 (full618, p = 0.02).
- Koreksi graph vs base di semua varian cohort: recall +0.31 sampai +0.54 (15/15, p ≈ 0.0006); AUROC +0.005 sampai +0.041, signifikan di 13 dari 18 kombinasi (tidak signifikan untuk `cat` di ct+mri dan full618, dan `lgbm` di ct saja).
- Contoh mmist tanpa Med3D: xgb recall 0.152 → graph 0.691, BAcc 0.565 → 0.722.

### imputasi fitur Med3D (`results_impute/`, 9 Des)

- Metode `none`, `neighmean`, `onehop`, `diffusion` hampir tidak beda untuk model graph (recall 0.64-0.72, BAcc 0.71-0.73).
- `onehop` menurunkan base tanpa graph (xgb recall 0.200 → 0.091 pada ct+mri). Imputasi neighbor tetap netral, sama dengan temuan sebelumnya.
- AUROC belum dibaca.

### set fitur clinical+genomic (`results_features/`, 9 Des)

- `clingen` = hanya modality clinical dan genomic. `src` = kolom klinis ke-15 (asal cohort TCGA/CPTAC dari prefix `case_id`). Kolom ini **asumsi**, bukan definisi dari data.
- Pada `clingen` base sudah kuat (BAcc xgb 0.737, lgbm 0.749, cat 0.717). Gain graph kecil: BAcc +0.001 sampai +0.014, recall naik sedikit, dan turun untuk lgbm di `clingen-full618`.
- Pada fitur `src` tanpa clingen, gain graph besar (xgb BAcc 0.571 → 0.700, recall 0.164 → 0.661).
- Belum diuji signifikan, dan AUROC belum dibaca. Waspada: asal cohort bisa jadi jalan pintas (shortcut) yang tidak bermakna klinis.

### perbandingan adil: threshold kedua model di-tune (10 Des, `scripts/run_fair_threshold.py` → `results_fair/`)

Graph correction vs XGBoost class weight, hanya xgb (lightgbm dan catboost belum terpasang di `.venv` lokal), Wilcoxon n = 15, belum dikoreksi multiple testing. `recall_tuned` dan `f1_macro_tuned` memakai threshold dari validation.

| cohort | AUROC | AUPRC | recall tuned | F1 macro tuned |
|---|---|---|---|---|
| mmist fitur penuh | +0.023 (13/15, p = 0.003) | +0.034 (p = 0.010) | +0.085 (p = 0.031) | +0.016 (ns) |
| mmist clingen | +0.001 (ns) | +0.001 (ns) | +0.061 (p = 0.17) | +0.008 (ns) |

Dari run `natural` 4 Des (MES-Graph vs XGBoost, uji baru dihitung 10 Des):

| cohort | AUROC | AUPRC | recall tuned |
|---|---|---|---|
| mmist | +0.019 (p = 0.013) | +0.023 (p = 0.018) | +0.006 (ns) |
| upenn | 0.000 (ns) | +0.004 (ns) | +0.063 (p = 0.032) |
| odir | 0.000 (ns) | -0.001 (ns) | +0.030 (p = 0.028) |

- Dengan threshold adil, F1 macro tidak beda di semua cohort. Keunggulan yang bertahan: AUROC dan AUPRC mmist fitur penuh, recall tuned upenn dan odir (p ≈ 0.03, tidak lolos Holm).
- Pada mmist, set `clingen` (clinical + genomic saja) mengalahkan fitur penuh untuk base: BAcc +0.12 sampai +0.17, Holm p < 0.05. Baseline paling kuat adalah xgb pada `clingen`, dan melawan baseline itu graph tidak menambah AUROC.

Kesimpulan: koreksi graph menaikkan recall secara konsisten di semua varian. Fitur Med3D tidak menambah AUROC. Jika base sudah memakai clinical dan genomic saja, keunggulan graph hampir hilang.

---

## batasan yang perlu disebut

1. Fold dari seed yang sama tidak independen, p-value dipakai sebagai indikator konsistensi (`wins` 15/15 lebih bermakna dari p).
2. mmist hanya 55 positif. Dengan sekitar 11 positif per fold, selisih recall antar fold bisa ±0.2-0.3 (std selisih berpasangan 0.15-0.28), jadi angka mmist rapuh.
3. Graph tidak menambah apa-apa di upenn, dan XGBoost dengan threshold tuning masih kompetitif.
4. Karena imbalance, accuracy dan F1 macro bisa menutupi `tp` = 0. Selalu laporkan recall dan `tp`.

## cara mengulang angka

```bash
.venv/bin/python scripts/run_pipeline.py --only report   # all_stages.csv, top10, best_per_stage
.venv/bin/python scripts/paired_tests.py                 # paired_tests.csv
```
