# mmist-ccrcc

MMIST-ccRCC: 618 pasien clear cell renal cell carcinoma (TCGA-KIRC dan CPTAC-CCRCC).
Halaman dataset: https://multi-modal-ist.github.io/datasets/ccRCC
Paper (wajib disitasi): Mota et al., CVPR 2024 Workshops, https://arxiv.org/abs/2405.01658
Syarat penggunaan dari halamannya: sitasi paper dan tulis "The results shown in this work used datasets collected from MMIST." Lisensi tidak dinyatakan; data citra asli tunduk pada aturan CPTAC dan TCGA/TCIA.

## File di folder ini dan asalnya
| File | Link unduh |
|---|---|
| `clinical+genomic_split.csv` | https://github.com/Multi-Modal-IST/multi-modal-ist.github.io/blob/master/datasets/ccRCC/Code/clinical%2Bgenomic_split.csv |
| `WSI_patientfiles.csv` | https://github.com/Multi-Modal-IST/multi-modal-ist.github.io/blob/master/datasets/ccRCC/Code/WSI_patientfiles.csv |
| `wsi-features/` (618 dari 2.907 file; yang terpilih di `WSI_patientfiles.csv`) | https://github.com/Multi-Modal-IST/multi-modal-ist.github.io/tree/master/datasets/ccRCC/Code/Features/WSI%20Features |
| `survival/survival_os.csv` | **dibuat sendiri**, bukan unduhan (lihat bawah) |
| `ct-seg/ccrcc_ct_seg_features.csv` | **dibuat sendiri** dari segmentasi CT (lihat bawah) |

## Tidak disalin, tersedia di sumbernya
- CT patient files: https://github.com/Multi-Modal-IST/multi-modal-ist.github.io/blob/master/datasets/ccRCC/Code/CT_patientfiles.csv
- MRI patient files: https://github.com/Multi-Modal-IST/multi-modal-ist.github.io/blob/master/datasets/ccRCC/Code/MRI_patientfiles.csv
- Embedding CT: https://github.com/Multi-Modal-IST/multi-modal-ist.github.io/tree/master/datasets/ccRCC/Code/Features/CT%20Features
- Embedding MRI: https://github.com/Multi-Modal-IST/multi-modal-ist.github.io/tree/master/datasets/ccRCC/Code/Features/MRI%20Features
- Manifest GDC untuk slide TCGA: https://github.com/Multi-Modal-IST/multi-modal-ist.github.io/blob/master/datasets/ccRCC/Code/gdc_manifest.2024-05-27.txt (dipakai dengan GDC Data Transfer Tool)
- Citra CT/MRI CPTAC (sekitar 56,6 GB): https://www.cancerimagingarchive.net/collection/cptac-ccrcc/
- Citra CT/MRI TCGA-KIRC (sekitar 91,6 GB): https://www.cancerimagingarchive.net/collection/tcga-kirc/
- Slide patologi CPTAC (sekitar 190 GB): paket Aspera di halaman dataset MMIST di atas.

## File buatan sendiri
- **`survival_os.csv`**: label overall survival untuk 618 pasien. TCGA dari TCGA-CDR (Liu et al., Cell 2018, `TCGA-CDR-SupplementalTableS1.xlsx`, file PanCanAtlas di GDC); CPTAC dari GDC API (`/cases`, project CPTAC-3: vital_status, days_to_death, follow_ups). API: https://api.gdc.cancer.gov. Skripnya `data/survival/download_survival.py` ada di repo lama.
- **`ccrcc_ct_seg_features.csv`**: 20 fitur dari segmentasi CT, hasil pipeline di repo lama (`output/graph_mining/seg_features.csv`). Tidak ada unduhan publiknya; dibuat dari DICOM CT TCIA di atas.
