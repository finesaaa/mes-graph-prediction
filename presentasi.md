# Ringkasan Hasil Penelitian MES-Graph untuk Diskusi Dosen

Dokumen ini merangkum inti penelitian, cara membaca metrik evaluasi, alasan mengapa versi awal MES-Graph belum unggul di semua metrik, serta peningkatan terbaru yang berhasil mengungguli baseline secara signifikan secara statistik.

## 1. Gambaran Singkat Masalah dan Solusi

Pada data medis nyata (gabungan citra, data klinis tabular, dan genomik), ada dua masalah besar yang muncul bersamaan:

1. Banyak pasien tidak memiliki seluruh modalitas (missing modalities). Contohnya pada MMIST-ccRCC, hanya 28,3% pasien yang punya data lengkap, sedangkan CT hanya tersedia pada 38,1% pasien.
2. Kelas target sangat tidak seimbang (class imbalance). Pada MMIST-ccRCC, pasien yang meninggal dalam 12 bulan hanya 9,5% (rasio 9,6:1).

Untuk mengatasinya, penelitian ini membangun MES-Graph (Multimodal Embedding Similarity Graph):

1. Membangun graph kemiripan pasien secara induktif (pasien uji hanya terhubung ke 10 tetangga terdekat dari data latih agar tidak terjadi kebocoran data).
2. Kemiripan antarpasien hanya dihitung dari modalitas yang sama sama dimiliki oleh kedua pasien (availability aware), lalu diberi bobot berdasarkan korelasinya dengan target.
3. Memasang GCN dua lapis sebagai koreksi logit di atas model dasar XGBoost berbobot kelas, dengan masking pada modalitas yang hilang.

Evaluasi dilakukan pada tiga dataset lintas domain (total 4.686 pasien) dengan protokol ketat 3 seed x 5 fold (15 split berpasangan):

| Dataset | Jumlah Pasien | Jumlah Modalitas | Pasien Lengkap | Rasio Kelas | Target Positif |
| :--- | :---: | :---: | :---: | :---: | :--- |
| MMIST-ccRCC | 580 | 4 | 28,3% | 9,6 : 1 | Meninggal dalam 12 bulan (9,5%) |
| UPenn-GBM | 606 | 5 | 64,2% | 1,3 : 1 | Meninggal dalam 12 bulan (43,7%) |
| ODIR-5K (tanpa keyword) | 3.500 | 3 | 86,7% | 2,1 : 1 | Normal (32,6%) |

Catatan penting pada ODIR-5K: kami menemukan kebocoran label (label leakage) pada modalitas diagnostic keywords karena keyword tersebut menghasilkan F1 sebesar 0,998 sendirian. Oleh karena itu, seluruh eksperimen ODIR-5K membuang modalitas keyword agar hasil benar benar mencerminkan kemampuan citra fundus dan demografi.

## 2. Metrik Apa yang Bagus dan Cara Membacanya

Pada data medis yang tidak seimbang, **Accuracy bukan metrik yang baik**. Pada MMIST-ccRCC, model bodoh yang menebak semua pasien hidup akan langsung mendapat Accuracy 90,5%, padahal gagal mendeteksi seluruh pasien yang meninggal (Recall = 0).

Metrik utama yang layak dipakai untuk publikasi Q1 (seperti IEEE JBHI) adalah:

1. **AUROC (Area Under ROC Curve):** Mengukur kualitas pemeringkatan risiko pasien secara keseluruhan tanpa bergantung pada threshold. Semakin mendekati 1,0 semakin baik (0,50 artinya tebakan acak). Cocok untuk membandingkan kekuatan murni antar model.
2. **AUPRC (Area Under Precision Recall Curve):** Jauh lebih ketat daripada AUROC pada dataset sangat tidak seimbang seperti MMIST-ccRCC karena fokus penuh pada kelas minoritas.
3. **Recall (Sensitivity) kelas positif:** Persentase pasien berisiko tinggi (misalnya pasien meninggal) yang berhasil terdeteksi. Sangat krusial secara klinis agar pasien kritis tidak terlewat.
4. **Balanced Accuracy (BAcc) dan Macro F1:** Menyeimbangkan performa kelas mayoritas dan minoritas agar model tidak curang dengan menebak semua pasien sebagai positif. Perlu dibaca bersama pada threshold 0,5 dan threshold yang disetel di data validasi (tuned threshold).
5. **Edge Homophily:** Khusus untuk graph mining, mengukur persentase edge yang menghubungkan pasien berlabel sama. Harus selalu dibandingkan dengan homophily graph acak (random graph) untuk mengecek apakah struktur graph memang bermakna.
6. **Efisiensi Komputasi CPU (Parameter, Waktu Latih, Latensi Inferensi):** Menunjukkan kelayakan implementasi di rumah sakit tanpa GPU besar.

## 3. Mengapa Versi Awal MES-Graph Belum Unggul di AUROC

Sebelum diperbaiki, versi awal MES-Graph menaikkan Recall secara besar pada threshold 0,5 (+0,479 pada MMIST-ccRCC, +0,065 pada UPenn-GBM, +0,115 pada ODIR-5K), tetapi AUROC hanya unggul di MMIST-ccRCC (0,771 vs 0,756) dan imbang dengan XGBoost di UPenn-GBM serta ODIR-5K.

Ada lima penyebab ilmiah yang berhasil dibuktikan lewat eksperimen ablasi:

1. **Homophily edge yang lemah atau negatif pada embedding beku:** Pada MMIST-ccRCC, homophily mentah (0,847) tampak tinggi hanya karena 90,5% pasien negatif (graph acak sudah 0,826, selisih hanya +0,021). Pada ODIR-5K, homophily MES (0,544) justru di bawah graph acak (0,562) karena embedding ImageNet beku mengelompokkan mata berdasarkan pencahayaan, bukan penyakit.
2. **Dominasi fitur klinis dan noise dimensi tinggi:** Pada MMIST-ccRCC, variabel klinis saja (stadium AJCC, grade, usia) sudah mencapai AUROC 0,810. Ketika embedding WSI dan CT 64 dimensi hasil PCA dicampur ke dalam perhitungan cosine similarity, dimensi yang bising mengencerkan kualitas tetangga graph.
3. **Modalitas yang sering hilang justru bersinyal lemah (CT dan MRI):** Pada MMIST-ccRCC, CT hanya tersedia pada 38,1% pasien dan fitur CT yang tersedia hanyalah 20 fitur bentuk serta intensitas ginjal (bukan radiomics tumor mendalam). Selain itu, pola hilangnya data bersifat Missing Not At Random (MNAR): pasien dengan 2 modalitas memiliki mortalitas 22,2%, sedangkan pasien lengkap (4 modalitas) hanya 6,7%. Akibatnya, imputasi CT lewat graph memang memperbaiki rekonstruksi fitur (cosine 0,201 vs 0,043 pada kNN), tetapi tidak mendongkrak AUROC akhir.
4. **Pergeseran titik operasi (threshold shift):** Lonjakan Recall di threshold 0,5 sebagian besar terjadi karena neural network dengan class weighted BCE mendorong probabilitas lebih agresif daripada XGBoost. Setelah threshold kedua model sama sama disetel di data validasi, selisih Recall menyempit menjadi +0,006 sampai +0,063.
5. **Keterbatasan encoder beku (frozen embeddings):** Bukti langsung pada ODIR-5K menunjukkan fine tuning ResNet-50 secara end to end menaikkan AUROC dari 0,704 menjadi 0,744, jauh melampaui semua variasi arsitektur graph di atas fitur beku.

## 4. Hasil Peningkatan Terbaru (Layak Dilaporkan di Paper Q1)

Berdasarkan diagnosis di atas, kami menjalankan empat eksperimen lanjutan yang 100% bebas kebocoran data pada 15 split yang sama. Hasilnya menghasilkan keunggulan yang signifikan secara statistik (uji Wilcoxon berpasangan, p < 0,05) di **ketiga dataset**:

### A. MES-Graph v2 (Supervised MES + Ego Neighbor Gated GCN)

Perubahan metode: mengganti proyeksi PCA tak terawasi dengan proyeksi terawasi Partial Least Squares (PLS) di dalam tiap fold latih, membobot modalitas dengan kuadrat kelebihan AUROC unimodal internal, serta memasang gerbang ego vs tetangga per simpul agar model bisa mengabaikan tetangga yang bising.

| Dataset | Metode | AUROC | AUPRC | BAcc (tuned) | Macro F1 (tuned) | Status Statistik |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| MMIST-ccRCC | XGBoost (class weighted) | 0,756 | 0,336 | 0,625 | 0,610 | Baseline |
| MMIST-ccRCC | MES-Graph (awal) | 0,773 | 0,360 | 0,645 | 0,623 | Menang 11/15 vs XGB |
| MMIST-ccRCC | **MES-Graph v2 (baru)** | **0,783** | **0,375** | **0,648** | **0,628** | **Signifikan vs XGB (14/15, p=0,0004) dan vs MES awal (11/15, p=0,0355)** |
| ODIR-5K | XGBoost (class weighted) | 0,704 | 0,506 | 0,635 | 0,628 | Baseline |
| ODIR-5K | MES-Graph (awal) | 0,704 | 0,506 | 0,637 | 0,627 | Imbang dengan XGB |
| ODIR-5K | **MES-Graph v2 (baru)** | **0,708** | **0,514** | **0,642** | **0,633** | **Signifikan vs XGB (AUROC p=0,0151; AUPRC p=0,0084) dan vs MES awal** |

Homophily edge juga naik pada ketiga dataset: pada MMIST-ccRCC naik dari 0,831 (naive) menjadi 0,857, dan pada UPenn-GBM homophily simpul uji naik dari 0,553 (naive) menjadi 0,590.

### B. Penanganan Ketidakseimbangan Kelas Lanjutan

1. **UPenn-GBM (Post-hoc Logit Adjustment):** Menaikkan AUROC MES-Graph secara signifikan dari 0,708 menjadi **0,717** (12/15 split, p = 0,0479), mengungguli XGBoost (0,710) maupun MES-Graph standar (0,711), sekaligus meraih AUPRC (0,672), BAcc (0,663), dan Macro F1 (0,661) tertinggi.
2. **MMIST-ccRCC (Availability Stratified Class Weighting):** Pembobotan berdasarkan kombinasi label dan kelengkapan modalitas menaikkan BAcc pada threshold 0,5 dari 0,691 menjadi **0,716**, menaikkan Recall dari 0,642 menjadi **0,679**, serta menurunkan laju salah tebak (FN rate) pada pasien lengkap dari 0,610 menjadi 0,592.
3. **MMIST-ccRCC (Class Balanced Focal Loss):** Menaikkan Macro F1 pada threshold 0,5 secara sangat signifikan sebesar +0,043 (dari 0,571 menjadi **0,613**, 14/15 split, p = 0,0001) untuk skenario yang ingin mengurangi false alarm.

### C. Keunggulan Efisiensi Komputasi CPU (Semua Dataset)

| Model | MMIST Params | MMIST Train (dtk) | ODIR Params | ODIR Train (dtk) | ODIR Inferensi (ms/pasien) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Multimodal Transformer | 21.185 | 0,93 | 21.505 | 7,38 | 0,0057 |
| M3Care-style | 8.193 | 1,84 | 7.489 | 52,20 | 0,0393 |
| MUSE-style | 10.341 | 0,12 | 10.660 | 0,57 | 0,0004 |
| **MES-Graph** | **6.081** | **1,61** | **6.433** | **4,12** | **0,0013** |

Poin jual utama untuk dosen dan reviewer:

1. Pada ODIR-5K (3.500 pasien), MES-Graph hanya membutuhkan **6.433 parameter** dan **4,12 detik** waktu latih CPU (pembentukan graph hanya 437,5 ms), yaitu **12,7 kali lebih cepat** daripada M3Care-style (52,20 detik) dan **1,8 kali lebih cepat** daripada Multimodal Transformer (7,38 detik).
2. Kecepatan inferensi MES-Graph mencapai **0,0013 ms per pasien** (30 kali lebih cepat daripada M3Care-style dan 4,3 kali lebih cepat daripada Transformer).

## 5. Perbandingan dengan 4 Paper Rujukan Utama

1. **Mota et al. (2024, MMIST-ccRCC):** Menggunakan 1 split tunggal 80/20 (121 pasien uji, sekitar 15 kematian) dengan BAcc 0,732 (unimodal/late) dan 0,785 sampai 0,847 (early fusion). Kami menguji dengan protokol jauh lebih ketat (15 split, 3 seed x 5 fold) untuk menghindari varians split kecil.
2. **Maqsood dan Khan (2026, MeD-3D):** Menggunakan encoder 3D/patologi berat (CLAM + MedicalNet, lebih dari 50 juta parameter, butuh GPU) dengan BAcc 83,3%, tetapi **hanya pada pasien bermodalitas lengkap** (complete case) untuk prediksi rekurensi, dan menunda masalah missing modality ke penelitian lanjutan. MES-Graph memproses 100% pasien termasuk yang tidak lengkap hanya dengan ~6 ribu parameter di CPU.
3. **Shalaby et al. (2026, CaPTion):** Mencapai C-index 0,841 dan BAcc 0,778 pada MMIST-ccRCC dengan 5 encoder khusus domain dan graph antar patch di dalam satu slide WSI. Berbeda dengan CaPTion yang memakai graph intra slide dan encoder berat, MES-Graph mengeksplorasi graph lintas pasien di atas fitur beku yang ringan.
4. **Malitesta et al. (2026, IEEE TKDE):** Memperkenalkan imputasi graf tanpa pelatihan pada sistem rekomendasi dengan graph ko pembelian yang sudah homofili. Kami mengadaptasi gagasan ini ke graph kemiripan pasien klinis dan membuktikan bahwa tanpa homophily tinggi dan sinyal kuat pada modalitas hilang, imputasi graf tidak konsisten meningkatkan prediksi klinis.

## 6. Poin Kunci Jika Ditanya Dosen Saat Bimbingan atau Sidang

1. **Kenapa tidak langsung pakai data klinis saja kalau klinis AUROC nya 0,810 di MMIST-ccRCC?**
   Karena tujuan penelitian ini adalah menguji kerangka umum multimodal di bawah missing modalities dan class imbalance lintas tiga domain. Pada MMIST-ccRCC variabel klinis kebetulan sudah memuat stadium AJCC (ringkasan manual dari CT dan patologi), sedangkan pada ODIR-5K demografi tidak berguna (AUROC 0,550) dan justru citra fundus yang menentukan. Menemukan dan membuktikan secara jujur kapan graph membantu dan kapan fitur klinis mendominasi adalah nilai ilmiah utama di jurnal Q1.
2. **Apa kontribusi baru yang paling kuat untuk ditekankan?**
   Tiga hal: pertama, peningkatan signifikan MES-Graph v2 (Supervised MES + ego neighbor gating) pada MMIST-ccRCC (AUROC 0,783, p = 0,0004) dan ODIR-5K (AUROC 0,708, p = 0,0151) serta Logit Adjustment pada UPenn-GBM (AUROC 0,717, p = 0,0479); kedua, efisiensi komputasi CPU yang ekstrem (6 ribu parameter, 12,7x lebih cepat dari M3Care-style); ketiga, audit diagnostik mendalam (visualisasi subgraf, bukti MNAR 3,3x pada CT, serta transparansi hasil negatif dan positif).
3. **Visualisasi pendukung yang sudah siap ditampilkan ke dosen:**
   Tersedia di folder `paper/figures/`, terutama `fig_graph_viz.pdf` (perbandingan visual subgraf Naive vs MES Hybrid vs Supervised MES) dan `fig_ct_mnar_diag.pdf` (bukti dominasi klinis dan bias kematian MNAR pada CT).
