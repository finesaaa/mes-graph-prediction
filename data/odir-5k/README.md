# odir-5k

ODIR-5K (Ocular Disease Intelligent Recognition): foto fundus kiri dan kanan, umur, jenis kelamin, keyword diagnosis, dan 8 label (N, D, G, C, A, H, M, O).
Halaman resmi: https://odir2019.grand-challenge.org/dataset/
Mirror di Kaggle (butuh login): https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k
Lisensi dan syarat penggunaan: periksa halaman Kaggle dan situs resmi sebelum dipakai; saya tidak memverifikasinya.

## File di folder ini dan asalnya
| File | Asal |
|---|---|
| `data.xlsx` (3.500 pasien berlabel) | folder `ODIR-5K/ODIR-5K/` dari dataset Kaggle di atas |
| `training-images/` (7.000 foto, 3.500 pasien x 2 mata, **di-gitignore**, 1,3 GB) | `ODIR-5K/ODIR-5K/Training Images/` dari dataset Kaggle yang sama |
| `emb_resnet50.npz` (6.392 foto, 2048-d) | **dibuat sendiri** (lihat bawah) |

## Catatan penting
- `data.xlsx` hanya 3.500 pasien. ODIR-5K asli berisi 5.000 pasien; sisanya (set tes) tidak ada di sini dan labelnya tidak ada di `data.xlsx`.
- `emb_resnet50.npz` dihitung dari `preprocessed_images` milik dataset Kaggle (6.392 foto hasil crop 512x512), bukan dari semua 7.000 foto. Karena itu 302 mata kiri dan 306 mata kanan tidak punya embedding padahal foto mentahnya ada.
- Embedding: ResNet-50 ImageNet (`IMAGENET1K_V2`), keluaran avgpool 2048-d, fc diganti Identity. Skripnya `experiments/missing_aware_graph/odir_embeddings.py` ada di repo lama dan belum disalin ke sini.

## Mengunduh ulang foto mentah
Unduh dataset Kaggle di atas (misalnya `kaggle datasets download -d andrewmvd/ocular-disease-recognition-odir5k`), lalu salin `ODIR-5K/ODIR-5K/Training Images/*` ke `training-images/`.
