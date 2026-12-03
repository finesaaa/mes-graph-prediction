# extraction fitur per dataset

Sumber: `src/mesgraph/data.py` (raw ke modality) dan `src/mesgraph/preprocess.py` (modality ke embedding).
`n available` dari `results/01_*_modality_overview.csv`. Semua transformer (imputer, scaler, PCA, vectorizer) di-fit hanya pada fit set tiap fold, dan hanya pada pasien yang modality-nya tersedia.

## preprocessing yang sama untuk semua dataset

| langkah | tabular dan embedding | text |
|---|---|---|
| missing feature value | median imputation + missing indicator | – |
| scaling | StandardScaler | – |
| dimensi tinggi (lebih dari 64) | PCA ke 64 dimensi | bag-of-words, lalu SVD ke 64 dimensi |
| missing modality | baris diisi 0, availability mask `A` mencatat modality yang ada | sama |

Dua jenis missing dibedakan. Missing feature value = nan di dalam modality yang ada. Missing modality = seluruh baris modality tidak ada.

## mmist-ccrcc (580 pasien, label os12)

Label: death dalam 12 bulan = 1, hidup lewat 12 bulan = 0, censored sebelum 12 bulan dibuang. Dihitung dari `survival_os.csv`, bukan dari `vital_status_12` bawaan (kode bawaan tidak membedakan censoring).

| modality | raw dim | embedding dim | n available | asal fitur dan cara extraction |
|---|---|---|---|---|
| clinical | 14 | 20 | 580 | gender, age, grade, riwayat kanker, stage AJCC (T, N, M), race one-hot. Kode `-1` dianggap unknown (missing feature value). |
| genomic | 3 | 3 | 424 | mutasi VHL, PBRM1, TTN. Kode `-1` berarti tidak ada sequencing (missing modality). |
| wsi | 1024 | 64 | 580 | embedding 1024 dimensi per pasien dari file features WSI (`chosen_exam`), lalu PCA. |
| ct | 20 | 31 | 221 | fitur hasil segmentasi ginjal dari CT. Tersedia jika segmentasi berhasil dan ginjal tidak kosong. |

## upenn-gbm (606 pasien, label os12)

Hanya scan baseline (timepoint `_11`) yang dipakai. Label os12 dibuat dari status survival dan hari survival. Pasien censored sebelum 12 bulan dibuang.

| modality | raw dim | embedding dim | n available | asal fitur dan cara extraction |
|---|---|---|---|---|
| clinical | 4 | 6 | 606 | jenis kelamin, usia saat scan, KPS, apakah reseksi lebih dari 90 persen. "Not Available" jadi missing feature value. |
| molecular | 2 | 3 | 510 | IDH1 (mutated atau wildtype), MGMT (methylated atau unmethylated). Tersedia jika minimal satu marker diketahui. |
| mri_structural | 1728 | 64 | 606 | radiomics CaPTk dari T1, T1GD, T2, FLAIR di tiga region (edema, enhancing tumor, necrotic core). Di-transform signed log karena nilainya heavy-tailed. |
| mri_dti | 1728 | 64 | 527 | radiomics CaPTk dari DTI (AD, FA, RD, TR), tiga region, transform yang sama. |
| mri_dsc | 1296 | 64 | 472 | radiomics CaPTk dari DSC (PH, PSR, ap-rCBV), tiga region, transform yang sama. |

## odir-5k (3500 pasien)

Label binary: normal = 1, abnormal = 0. Label multilabel: 8 kelas (N, D, G, C, A, H, M, O). Split per patient id, bukan per gambar.

| modality | raw dim | embedding dim | n available | asal fitur dan cara extraction |
|---|---|---|---|---|
| left_fundus | 2048 | 64 | 3198 | embedding ResNet50 dari foto fundus kiri, lalu PCA. Foto tanpa embedding dihitung missing modality. |
| right_fundus | 2048 | 64 | 3194 | sama, untuk mata kanan. |
| demographics | 2 | 2 | 3500 | usia dan jenis kelamin. |
| keywords | – | 64 | 3500 | gabungan diagnostic keyword kiri dan kanan, bag-of-words lalu SVD. **Tidak dipakai di hasil utama**, karena keyword menurunkan label (lihat nb 01, `01_odir_keyword_leakage.csv`). |

Hasil utama odir memakai tiga modality pertama (`USE_ODIR_KEYWORDS = False`, folder `results_nokw/`).
