# perbandingan dengan baseline paper

Angka paper diambil dari paper aslinya. `–` = paper tidak melaporkan metrik itu. Angka kita = rata-rata 3 seed × 5 fold, kelas positif.
**Protokol paper berbeda dari kita (split, label, metrik), jadi ini perbandingan indikatif, bukan head-to-head.**

## mmist-ccrcc (12-month survival, positif ≈ 12%)

Paper: [MMIST-ccRCC, Mota et al., CVPRW 2024](https://arxiv.org/html/2405.01658v1). Split acak stratified 80/20 (497 train, 121 test), hanya **BAcc** yang dilaporkan.

| sumber | method | AUROC | precision | accuracy | F1 | recall | BAcc |
|---|---|---|---|---|---|---|---|
| paper | single modality terbaik (ClinGen) | – | – | – | – | – | 0.732 |
| paper | late fusion WS (all patients) | – | – | – | – | – | 0.732 |
| paper | late fusion LW (all patients) | – | – | – | – | – | 0.694 |
| paper | early fusion mean (all patients) | – | – | – | – | – | 0.823 |
| paper | early fusion cat (all patients) | – | – | – | – | – | 0.785 |
| paper | early fusion mean + reconstruction (all patients) | – | – | – | – | – | 0.847 |
| paper | early fusion cat + reconstruction (all patients) | – | – | – | – | – | 0.833 |

| kita | method | AUROC | precision | accuracy | F1 macro | recall | BAcc |
|---|---|---|---|---|---|---|---|
| kita | `f0_clinical` (02) | 0.810 | 0.314 | 0.837 | 0.654 | 0.588 | 0.725 |
| kita | `f2_early_xgb` (02) | 0.756 | 0.426 | 0.899 | 0.591 | 0.170 | 0.573 |
| kita | `f8_proposed_graph` (02) | 0.755 | 0.261 | 0.791 | 0.619 | 0.618 | 0.714 |
| kita | `m7_proposed` (04) | 0.757 | 0.245 | 0.771 | 0.602 | 0.606 | 0.697 |
| kita | `graph_bacc_thr` (06) | 0.735 | 0.232 | 0.754 | 0.585 | 0.606 | 0.688 |
| kita | `xgb_bacc_thr` (06) | 0.766 | 0.368 | 0.847 | 0.644 | 0.479 | 0.682 |

Catatan: BAcc paper dihitung di satu split test 121 pasien (sekitar 15 kematian), sehingga variansnya besar. Angka kita dari 5-fold CV.

Baseline paper dijalankan ulang di split kita (`scripts/run_extra.py`, hasil di `results_extra/`, 3 seed × 5 fold):

| kita | method | AUROC | precision | accuracy | F1 macro | recall | BAcc |
|---|---|---|---|---|---|---|---|
| rerun | clinical+genomic, LR (baseline terbaik paper) | 0.789 | 0.261 | 0.779 | 0.622 | **0.709** | **0.748** |
| rerun | clinical+genomic, XGBoost | **0.805** | 0.363 | 0.863 | **0.681** | 0.582 | 0.737 |
| rerun | semua modality, XGBoost (early fusion) | 0.756 | **0.426** | **0.899** | 0.591 | 0.170 | 0.573 |
| rerun | proposed graph | 0.754 | 0.254 | 0.767 | 0.601 | 0.618 | 0.700 |

Clinical+genomic saja mengalahkan proposed graph di AUROC, F1, dan BAcc. BAcc-nya (0.737 sampai 0.748) hampir sama dengan angka paper untuk baseline yang sama (0.732), jadi protokol kita sebanding di titik ini. Early fusion paper (0.82 sampai 0.85) belum bisa direproduksi. Early fusion XGBoost semua modality hanya 0.573.

Early fusion ala paper (encoder per modality, agregasi mean atau cat, opsional reconstruction) dijalankan ulang di split kita dengan fitur yang sama (`scripts/run_paper_baselines.py`, `results_extra/08_mmist_early_fusion_*`, 3 seed × 5 fold):

| kita | method | AUROC | precision | accuracy | F1 macro | recall | BAcc |
|---|---|---|---|---|---|---|---|
| rerun | early mean | 0.629 | 0.172 | 0.703 | 0.527 | 0.485 | 0.606 |
| rerun | early cat | 0.676 | 0.217 | 0.725 | 0.555 | 0.533 | 0.639 |
| rerun | early mean + reconstruction | 0.671 | 0.193 | 0.733 | 0.550 | 0.503 | 0.630 |
| rerun | early cat + reconstruction | 0.723 | 0.240 | 0.786 | 0.595 | 0.503 | 0.659 |

Urutan mean < cat < + reconstruction sama dengan paper, tetapi BAcc terbaik hanya 0.659, jauh di bawah paper (0.82 sampai 0.85) dan di bawah proposed graph (0.700 sampai 0.714). Dengan arsitektur ala paper pun di split kita angka paper tidak tercapai.

## upenn-gbm (12-month overall survival)

Paper: [Karabacak et al., Cancers 2024](https://mdpi.com/2072-6694/16/21/3614), NGBoost survival, latih di UPenn-GBM (70/30), **test eksternal di UCSF-PDGM**. Kolom internal = 30% UPenn-GBM. AUROC verbatim. Precision, accuracy, F1, recall 12 bulan berasal dari ringkasan Table 1 (belum diverifikasi verbatim ke PDF).

| sumber | method | AUROC | precision | accuracy | F1 | recall | BAcc |
|---|---|---|---|---|---|---|---|
| paper | NGBoost internal 12-mo | 0.780 | 0.795 | 0.738 | 0.753 | 0.716 | – |
| paper | NGBoost external 12-mo (UCSF-PDGM) | 0.702 | 0.766 | 0.672 | 0.723 | 0.684 | – |

C-index paper: 0.801 internal, 0.725 external. Kelas positif paper dan threshold (Youden) tidak sama dengan kita. F1 paper adalah F1 kelas positif, bukan macro.

| kita | method | AUROC | precision | accuracy | F1 macro | recall | BAcc |
|---|---|---|---|---|---|---|---|
| kita | `f0_clinical` (02) | 0.697 | 0.581 | 0.644 | 0.642 | 0.662 | 0.646 |
| kita | `f2_early_xgb` (02) | 0.710 | 0.617 | 0.658 | 0.649 | 0.576 | 0.649 |
| kita | `f8_proposed_graph` (02) | 0.700 | 0.596 | 0.649 | 0.639 | 0.595 | 0.643 |
| kita | `m7_proposed` (04) | 0.709 | 0.591 | 0.645 | 0.638 | 0.605 | 0.640 |
| kita | `graph_bacc_thr` (06) | 0.708 | 0.597 | 0.635 | 0.622 | 0.594 | 0.631 |
| kita | `xgb_bacc_thr` (06) | 0.706 | 0.601 | 0.641 | 0.628 | 0.579 | 0.634 |

## odir-5k

Paper: [OIA-ODIR benchmark, Li et al.](https://ar5iv.labs.arxiv.org/html/2102.07978). Task 8 label (satu classifier dua kelas per label), gambar fundus kiri dan kanan, 9 CNN × 3 fusi. Metrik: kappa, F1, AUC. **Precision, recall, dan accuracy tidak dilaporkan.** Skema averaging F1 dan AUC tidak disebut di paper. Tabel di bawah memakai fusi SUM, test off-site (500 pasien).

| sumber | method | AUROC | precision | accuracy | F1 | recall | kappa |
|---|---|---|---|---|---|---|---|
| paper | Inception-v4 (SUM) | 0.8800 | – | – | 0.8593 | – | 0.4507 |
| paper | SE-ResNeXt-50 (SUM) | 0.8785 | – | – | 0.8660 | – | 0.4270 |
| paper | Vgg-16 (SUM) | 0.8681 | – | – | 0.8730 | – | 0.4494 |
| paper | ResNeXt-50 (SUM) | 0.8390 | – | – | 0.8660 | – | 0.4588 |
| paper | ResNet-50 (SUM) | 0.7988 | – | – | 0.8452 | – | 0.3799 |
| paper | Inception-v4 (PROD, terbaik Final) | 0.8691 | – | – | 0.8793 | – | 0.5063 |

| kita | method | AUROC | precision | accuracy | F1 macro | recall | BAcc |
|---|---|---|---|---|---|---|---|
| kita | `f8_proposed_graph` (02) | 0.714 | 0.458 | 0.632 | 0.621 | 0.710 | 0.652 |
| kita | `g0_xgb` (03) | 0.704 | 0.479 | 0.658 | 0.629 | 0.579 | 0.638 |
| kita | `m7_proposed` (04) | 0.712 | 0.457 | 0.631 | 0.619 | 0.702 | 0.649 |
| kita | `graph_bacc_thr` (06) | 0.716 | 0.454 | 0.622 | 0.610 | 0.728 | 0.650 |
| kita | `xgb_bacc_thr` (06) | 0.702 | 0.437 | 0.601 | 0.594 | 0.756 | 0.641 |

Baseline CNN ala OIA-ODIR dijalankan ulang di split dan label kita (`scripts/run_paper_baselines.py`, `results_extra/08_odir_cnn_*`): ResNet-50 ImageNet di-fine-tune end-to-end, mata kiri dan kanan berbagi backbone, fusi SUM, 224×224, 5 epoch, class weight, epoch terbaik dipilih dari validation loss. **Hanya seed 0 × 5 fold** (bukan 3 seed), tanpa keyword.

| kita | method | AUROC | precision | accuracy | F1 macro | recall | BAcc |
|---|---|---|---|---|---|---|---|
| rerun | ResNet-50 fine-tuned (SUM) | **0.744** | **0.507** | **0.678** | **0.650** | 0.618 | **0.663** |

AUROC per fold: 0.720, 0.770, 0.749, 0.719, 0.763. CNN fine-tuned lebih baik dari proposed graph di AUROC (0.744 vs 0.714), F1 macro (0.650 vs 0.621), dan BAcc (0.663 vs 0.652), tetapi recall lebih rendah (0.618 vs 0.710). Embedding ResNet-50 beku yang dipakai graph kita jadi batas atas yang lebih rendah daripada fine-tuning. Validation loss naik setelah beberapa epoch (overfit), jadi hasil ini masih bisa berubah dengan tuning.

Odir multilabel 8 label tanpa keyword, dijalankan di split kita (`scripts/run_extra.py`, `results_extra/07_odir_multilabel_*`, 3 seed × 5 fold, threshold 0.5). Precision, recall, dan F1 adalah macro lintas 8 label, accuracy adalah subset accuracy, AUC adalah macro AUC per label.

| kita | method | macro AUC | macro precision | subset accuracy | macro F1 | macro recall | hamming loss |
|---|---|---|---|---|---|---|---|
| multilabel | `g0_xgb` | 0.782 | **0.447** | **0.267** | 0.439 | 0.446 | **0.155** |
| multilabel | `f1_early_lr` | 0.764 | 0.373 | 0.165 | **0.446** | 0.607 | 0.208 |
| multilabel | `f8_proposed_graph` | 0.782 | 0.340 | 0.091 | 0.435 | 0.702 | 0.244 |
| multilabel | `g7_residual_gcn` | **0.785** | 0.314 | 0.064 | 0.411 | **0.744** | 0.289 |

Macro AUC kita (0.76 sampai 0.79) sudah dekat dengan AUC paper (0.80 sampai 0.88), padahal kita memakai embedding ResNet50 beku dan paper melatih CNN. Skema averaging paper tidak disebut, jadi selisihnya belum bisa dipastikan nyata. Graph menaikkan recall (0.70 sampai 0.74 vs 0.45) dengan harga precision, subset accuracy, dan hamming loss yang lebih buruk, pola yang sama dengan binary.

Catatan penting: paper multilabel 8 kelas dengan image, kita binary normal vs abnormal tanpa keyword. AUC paper (0.80 sampai 0.88) lebih tinggi dari AUROC kita (0.70 sampai 0.72), tapi task dan fitur tidak sama. Untuk binary, baseline CNN sudah dijalankan ulang di split dan label kita (tabel di atas). Baseline CNN multilabel belum.

## ringkasan perbandingan dengan paper

| dataset | metrik yang bisa dibandingkan | hasil |
|---|---|---|
| mmist | BAcc | clinical+genomic dijalankan ulang: 0.737 sampai 0.748 vs paper 0.732 (setara). Graph kita 0.69 sampai 0.71 vs early fusion paper 0.82 sampai 0.85 (kita lebih rendah, belum tereproduksi). |
| upenn | AUROC | kita sekitar 0.71 vs paper external 0.702 (setara) dan internal 0.780 (kita lebih rendah). |
| odir | AUC | binary kita 0.70 sampai 0.72, CNN fine-tuned dijalankan ulang 0.744 (1 seed), jadi CNN lebih baik dari graph kita. Multilabel kita (macro AUC) 0.76 sampai 0.79 vs paper 0.80 sampai 0.88 (sedikit lebih rendah, averaging paper tidak disebut). |

Alasan angka tidak bisa dibandingkan langsung:

- **mmist:** paper memakai satu split acak 80/20 (121 pasien test, sekitar 15 kematian), kita memakai 5-fold × 3 seed. Variansnya di paper besar.
- **upenn:** paper melatih di UPenn-GBM dan mengetes eksternal di UCSF-PDGM. Kita hanya memakai UPenn-GBM dengan CV. F1 paper adalah F1 kelas positif, kita macro.
- **odir:** paper multilabel 8 kelas dari gambar fundus, kita binary normal vs abnormal tanpa keyword. Skema averaging F1 dan AUC di paper tidak disebut.
- Precision, accuracy, F1, dan recall Karabacak 12 bulan berasal dari ringkasan Table 1 dan belum diverifikasi verbatim ke PDF. Hanya AUROC-nya yang verbatim.

Status baseline yang dijalankan ulang di split dan label kita: clinical+genomic mmist (selesai), early fusion ala paper mmist (selesai, tidak mencapai angka paper), CNN odir binary (selesai, 1 seed). Belum: NGBoost upenn (butuh data UCSF-PDGM untuk test eksternal) dan CNN odir multilabel.

## sumber

- [MMIST-ccRCC, Mota et al., CVPRW 2024 (arXiv 2405.01658)](https://arxiv.org/html/2405.01658v1)
- [Karabacak et al., Cancers 2024, 16(21), 3614](https://mdpi.com/2072-6694/16/21/3614)
- [OIA-ODIR benchmark (arXiv 2102.07978)](https://ar5iv.labs.arxiv.org/html/2102.07978)

---

# graph vs non-graph (model internal)

Sumber: `results_summary/all_stages.csv` (rata-rata 3 seed × 5 fold). Semua metrik kelas positif kecuali F1 (macro) dan accuracy. **Tebal** = terbaik di kolom itu.
Hasil odir dari `results_nokw` (tanpa keyword, karena keyword bocor ke label).

- non-graph: `g0_*` (MLP, XGBoost, cross-attention). graph: GCN, GraphSAGE, GAT, residual. hybrid: XGBoost + GNN.
- Tabel A: threshold default 0.5 (stage 03). Graph unggul di recall. Catatan: `g0_xgb` sudah memakai class weight (identik dengan `xgb_i4_class_weight`), tetapi threshold-nya belum di-tune, jadi Tabel B lebih adil.
- Tabel B: threshold sudah di-tune per model (stage 06, `results_thr`). Ini perbandingan yang lebih adil.
- odir tidak punya `g0_mlp`, `g0_cross_attention`, `g2`, `g5` di stage 03, jadi barisnya lebih sedikit.

## mmist-ccrcc (positif 9.5%)

### A. threshold 0.5

| tipe | method | AUROC | precision | accuracy | F1 macro | recall |
|---|---|---|---|---|---|---|
| non-graph | `g0_cross_attention` | 0.640 | 0.146 | 0.634 | 0.491 | 0.539 |
| non-graph | `g0_mlp` | 0.620 | 0.167 | 0.672 | 0.496 | 0.467 |
| non-graph | `g0_xgb` | 0.756 | **0.426** | **0.899** | 0.591 | 0.170 |
| graph | `g1_gcn` | 0.729 | 0.214 | 0.749 | 0.577 | 0.618 |
| graph | `g2_graphsage` | 0.732 | 0.239 | 0.756 | 0.584 | 0.600 |
| graph | `g3_gat` | 0.756 | 0.238 | 0.752 | 0.598 | **0.697** |
| hybrid xgb+gnn | `g4_xgb+gcn` | **0.777** | 0.342 | 0.878 | 0.612 | 0.267 |
| hybrid xgb+gnn | `g5_xgb+graphsage` | 0.696 | 0.348 | 0.880 | 0.606 | 0.248 |
| hybrid xgb+gnn | `g6_xgb+gat` | 0.750 | 0.386 | 0.890 | **0.622** | 0.267 |
| graph | `g7_residual_gcn` | 0.771 | 0.207 | 0.732 | 0.572 | 0.648 |
| graph | `g8_residual_gat` | 0.764 | 0.257 | 0.820 | 0.608 | 0.455 |
| graph | `g9_cross_attention+gnn` | 0.671 | 0.164 | 0.674 | 0.518 | 0.545 |

### B. threshold di-tune

| tipe | method | AUROC | precision | accuracy | F1 macro | recall |
|---|---|---|---|---|---|---|
| graph | `graph_bacc_thr` | 0.735 | 0.232 | 0.754 | 0.585 | **0.606** |
| non-graph (xgb) | `xgb_bacc_thr` | **0.766** | 0.368 | 0.847 | **0.644** | 0.479 |
| non-graph (xgb) | `xgb_cw_bacc_thr` | 0.756 | 0.219 | 0.787 | 0.583 | 0.491 |
| non-graph (xgb) | `xgb_f1_thr` | **0.766** | **0.370** | **0.880** | 0.633 | 0.333 |

## upenn-gbm (positif 43.7%)

### A. threshold 0.5

| tipe | method | AUROC | precision | accuracy | F1 macro | recall |
|---|---|---|---|---|---|---|
| non-graph | `g0_cross_attention` | 0.658 | 0.543 | 0.605 | 0.602 | 0.626 |
| non-graph | `g0_mlp` | 0.648 | 0.554 | 0.607 | 0.600 | 0.548 |
| non-graph | `g0_xgb` | 0.710 | **0.617** | **0.658** | 0.649 | 0.576 |
| graph | `g1_gcn` | 0.698 | 0.589 | 0.642 | 0.637 | 0.618 |
| graph | `g2_graphsage` | 0.693 | 0.573 | 0.635 | 0.631 | 0.633 |
| graph | `g3_gat` | 0.696 | 0.585 | 0.641 | 0.638 | **0.645** |
| hybrid xgb+gnn | `g4_xgb+gcn` | 0.706 | 0.599 | 0.647 | 0.640 | 0.587 |
| hybrid xgb+gnn | `g5_xgb+graphsage` | 0.689 | 0.589 | 0.641 | 0.635 | 0.599 |
| hybrid xgb+gnn | `g6_xgb+gat` | 0.701 | 0.598 | 0.646 | 0.639 | 0.587 |
| graph | `g7_residual_gcn` | 0.709 | 0.600 | 0.656 | **0.652** | 0.641 |
| graph | `g8_residual_gat` | **0.710** | 0.601 | 0.655 | 0.650 | 0.628 |
| graph | `g9_cross_attention+gnn` | 0.678 | 0.561 | 0.623 | 0.620 | 0.634 |

### B. threshold di-tune

| tipe | method | AUROC | precision | accuracy | F1 macro | recall |
|---|---|---|---|---|---|---|
| graph | `graph_bacc_thr` | 0.708 | 0.597 | 0.635 | 0.622 | 0.594 |
| non-graph (xgb) | `xgb_bacc_thr` | 0.706 | 0.601 | 0.641 | 0.628 | 0.579 |
| non-graph (xgb) | `xgb_cw_bacc_thr` | **0.710** | 0.580 | 0.631 | 0.623 | **0.636** |
| non-graph (xgb) | `xgb_f1_thr` | 0.706 | **0.616** | **0.652** | **0.640** | 0.575 |

## odir-5k tanpa keyword (positif 32.6%)

### A. threshold 0.5

| tipe | method | AUROC | precision | accuracy | F1 macro | recall |
|---|---|---|---|---|---|---|
| non-graph | `g0_xgb` | 0.704 | **0.479** | **0.658** | **0.629** | 0.579 |
| graph | `g1_gcn` | 0.565 | 0.366 | 0.529 | 0.519 | 0.609 |
| graph | `g3_gat` | 0.537 | 0.348 | 0.519 | 0.491 | 0.548 |
| hybrid xgb+gnn | `g4_xgb+gcn` | 0.700 | 0.476 | 0.655 | 0.625 | 0.569 |
| hybrid xgb+gnn | `g6_xgb+gat` | 0.701 | 0.475 | 0.656 | 0.623 | 0.556 |
| graph | `g7_residual_gcn` | **0.704** | 0.454 | 0.629 | 0.617 | **0.694** |
| graph | `g8_residual_gat` | 0.703 | 0.463 | 0.639 | 0.623 | 0.664 |

### B. threshold di-tune

| tipe | method | AUROC | precision | accuracy | F1 macro | recall |
|---|---|---|---|---|---|---|
| graph | `graph_bacc_thr` | **0.716** | 0.454 | 0.622 | 0.610 | 0.728 |
| non-graph (xgb) | `xgb_bacc_thr` | 0.702 | 0.437 | 0.601 | 0.594 | **0.756** |
| non-graph (xgb) | `xgb_cw_bacc_thr` | 0.704 | 0.440 | 0.603 | 0.595 | 0.751 |
| non-graph (xgb) | `xgb_f1_thr` | 0.702 | **0.482** | **0.660** | **0.625** | 0.551 |

