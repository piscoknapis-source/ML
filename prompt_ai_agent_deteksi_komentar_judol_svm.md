# Tugas Proyek Machine Learning & NLP
**Judul:** Deteksi Komentar Judi Online pada Video YouTube Menggunakan Algoritma Support Vector Machine (SVM)

---

## 1. Peran & Tujuan
Bertindaklah sebagai **Senior Data Scientist, NLP Engineer, dan Asisten Riset Akademik**.
Tugas kamu adalah merancang, mengimplementasikan, mengeksekusi, mengevaluasi, dan mendokumentasikan proyek lengkap berjudul **"Deteksi Komentar Judi Online pada Video YouTube Menggunakan Algoritma Support Vector Machine"** secara *end-to-end* di direktori kerja saat ini.

Dataset utama sudah tersedia di direktori ini dengan nama file:
`dataset komentar judol di youtube.xlsx`

> **Aturan Penting:**
> - **JANGAN** mengubah, menimpa, atau menghapus file asli `dataset komentar judol di youtube.xlsx`. Perlakukan file tersebut sebagai *read-only*.
> - **JANGAN** mengarang atau memalsukan angka metrik, jumlah data, atau hasil evaluasi. Semua angka di laporan dan dokumentasi **WAJIB** berasal dari hasil eksekusi nyata kode terhadap dataset.
> - Jalankan seluruh skrip secara nyata hingga selesai tanpa error, verifikasi semua output (file model, grafik, tabel, notebook), dan perbaiki sendiri jika terjadi error atau missing dependency.

---

## 2. Tahap 1: Inspeksi Lingkungan & Eksplorasi Data (EDA)
Sebelum menulis kode pemodelan, lakukan langkah berikut terlebih dahulu:

1. Periksa environment Python yang tersedia dan library yang dibutuhkan (`pandas`, `numpy`, `openpyxl`, `scikit-learn`, `matplotlib`, `seaborn`, `wordcloud`, `Sastrawi`, `joblib`, `imbalanced-learn`, `streamlit`, `jupyter`, `nbconvert`). Install paket yang belum tersedia (gunakan virtual environment jika perlu, atau catat di `requirements.txt`).
2. Baca file `dataset komentar judol di youtube.xlsx` dan tampilkan informasi lengkap:
   - Daftar nama sheet yang ada di dalam file Excel.
   - Dimensi data (jumlah baris dan kolom) serta nama-nama kolom.
   - Contoh 10 baris data pertama.
   - Jumlah *missing values* (NaN/kosong) dan data duplikat.
   - Identifikasi kolom teks komentar dan kolom label/target.
   - Distribusi kelas/label (jumlah dan persentase tiap kelas).
3. **Pengecekan Kolom Label:**
   - Jika kolom label sudah ada (misalnya `0/1`, `judol/non-judol`, `spam/ham`, dll.), lakukan standardisasi menjadi label biner: `1` = **Komentar Judi Online** dan `0` = **Komentar Normal**.
   - Jika ternyata dataset **belum memiliki kolom label**, BERHENTI sejenak dan laporkan kepada saya nama kolom yang ditemukan agar saya dapat mengonfirmasi skema pelabelan sebelum melanjutkan.
4. Analisis karakteristik khusus teks komentar judi online YouTube Indonesia yang ada di dataset, seperti:
   - Penggunaan font Unicode aneh / *mathematical alphanumeric symbols* (contoh: `𝐆𝐀𝐂𝐎𝐑`, `𝕾𝕷𝕺𝕿`, `ＰＵＬＡＵ７７`).
   - Kata yang disamarkan dengan spasi/simbol (contoh: `s.l.o.t`, `g a c o r`, `j_u_d_i`).
   - Emoji, URL, mention, angka khas situs judol (misal `77`, `88`, `138`), dan bahasa gaul/singkatan.

---

## 3. Tahap 2: Text Preprocessing (Khusus Komentar Judol YouTube)
Buat modul *text preprocessing* yang bersih, terstruktur, dan disesuaikan dengan karakteristik komentar YouTube Indonesia:

1. **Data Cleaning:** Hapus baris dengan komentar kosong/NaN dan tangani komentar duplikat (catat jumlah data sebelum dan sesudah pembersihan).
2. **Normalisasi Unicode (WAJIB):** Gunakan `unicodedata.normalize('NFKC', text)` untuk mengubah karakter font aneh/stylized Unicode kembali menjadi huruf ASCII standar (misal `𝐆𝐀𝐂𝐎𝐑` -> `GACOR`).
3. **Case Folding:** Ubah seluruh teks menjadi huruf kecil (*lowercase*).
4. **Noise Removal:**
   - Hapus URL/tautan, mention (`@username`), karakter kontrol, newline berlebih, dan emoji.
   - Bersihkan tanda baca dan spasi berlebih.
   - **Perhatian pada Angka:** Pertimbangkan secara cermat apakah angka perlu dipertahankan atau dihapus, karena nama situs judi online sering mengandung pola kombinasi huruf+angka (contoh: `slot88`, `gacor77`). Dokumentasikan keputusan ini (atau bandingkan dampaknya dalam eksperimen).
5. **Normalisasi Teks & Stopword Removal:**
   - Hapus *stopwords* Bahasa Indonesia yang tidak relevan (gunakan daftar stopword Bahasa Indonesia yang tepat, namun pastikan kata kunci penting terkait judol tidak ikut terhapus).
6. **Stemming:**
   - Gunakan `Sastrawi` untuk stemming Bahasa Indonesia (jika dataset sangat besar sehingga Sastrawi terlalu lambat, gunakan caching kata unik dengan dictionary agar eksekusi jauh lebih cepat).
7. Simpan hasil data yang sudah dibersihkan ke `outputs/tables/dataset_cleaned.csv` beserta tabel contoh perbandingan **Before vs After Preprocessing** (minimal 10 contoh representatif dari kedua kelas) untuk dimasukkan ke laporan tugas.

---

## 4. Tahap 3: Ekstraksi Fitur & Pemodelan Support Vector Machine (SVM)
Bangun pipeline Machine Learning yang benar tanpa *data leakage*:

1. **Data Splitting:**
   - Bagi dataset menjadi Data Latih (80%) dan Data Uji (20%) menggunakan `train_test_split` dengan `stratify=y` dan `random_state=42`.
2. **Ekstraksi Fitur (TF-IDF):**
   - Gunakan `TfidfVectorizer` yang di-`fit` **hanya pada data latih** (wajib dibungkus dalam `sklearn.pipeline.Pipeline` agar tidak terjadi *data leakage*).
   - Eksplorasi penggunaan `ngram_range=(1, 1)` vs `(1, 2)` serta pertimbangkan apakah fitur karakter (`char_wb`) membantu menangkap kata yang disamarkan.
3. **Penanganan Imbalanced Data (Jika Distribusi Kelas Tidak Seimbang):**
   - Jika rasio kelas tidak seimbang, bandingkan performa menggunakan `class_weight='balanced'` pada SVM (dan opsional bandingkan dengan oversampling seperti SMOTE pada data latih saja).
4. **Eksperimen Perbandingan Kernel SVM:**
   Lakukan pelatihan dan evaluasi menggunakan **Stratified 5-Fold Cross-Validation** serta evaluasi pada Data Uji untuk membandingkan minimal 3 kernel SVM:
   - **SVM Linear** (`kernel='linear'`)
   - **SVM RBF** (`kernel='rbf'`)
   - **SVM Polynomial** (`kernel='poly'`)
5. **Hyperparameter Tuning:**
   - Gunakan `GridSearchCV` (dengan `StratifiedKFold(n_splits=5)` dan metrik optimasi `f1` atau `f1_macro`) untuk mencari kombinasi parameter terbaik:
     - TF-IDF: `ngram_range`, `max_features`, `min_df`
     - SVM: `kernel`, `C` (misal `[0.1, 1, 10, 100]`), `gamma` (`['scale', 'auto', 0.1, 0.01]`), `class_weight` (`[None, 'balanced']`).
   - Pilih **Model SVM Terbaik** berdasarkan hasil validasi silang dan performa pada data uji.

---

## 5. Tahap 4: Evaluasi Model & Analisis Mendalam
Evaluasi model terbaik dan seluruh skenario eksperimen dengan lengkap:

1. **Metrik Evaluasi:**
   - Accuracy
   - Precision (per kelas, macro, weighted)
   - Recall (per kelas, macro, weighted)
   - F1-Score (per kelas, macro, weighted)
   - ROC-AUC Score
   - Tabel perbandingan metrik seluruh skenario (Linear vs RBF vs Poly vs Tuned Best Model).
2. **Confusion Matrix & Classification Report:**
   - Tampilkan angka TP, TN, FP, FN secara eksplisit dan berikan interpretasi kontekstual (dampak False Positive vs False Negative pada moderasi komentar YouTube).
3. **Analisis Fitur Penting (Feature Importance):**
   - Ekstrak 20 kata/n-gram teratas dengan bobot positif terbesar (indikator kuat **Judi Online**) dan 20 kata dengan bobot negatif terbesar (indikator **Komentar Normal**) dari model SVM Linear.
4. **Error Analysis:**
   - Simpan dan analisis sampel komentar yang salah diprediksi (**False Positive** dan **False Negative**) ke `outputs/tables/error_analysis.csv` agar dapat dijelaskan dalam bab pembahasan laporan.

---

## 6. Tahap 5: Visualisasi (Siap Masuk Laporan Akademik)
Buat visualisasi berkualitas tinggi (resolusi 300 DPI, label jelas berbahasa Indonesia, rapi, tidak tumpang tindih) dan simpan ke folder `outputs/figures/`:

1. `01_distribusi_kelas.png` — Grafik distribusi jumlah & persentase komentar Judi Online vs Normal.
2. `02_panjang_komentar.png` — Distribusi panjang karakter/kata antar kedua kelas.
3. `03_wordcloud_judol_vs_normal.png` — WordCloud perbandingan kata dominan pada komentar Judi Online dan Komentar Normal.
4. `04_perbandingan_kernel_svm.png` — Bar chart perbandingan Accuracy, Precision, Recall, dan F1-Score antar kernel SVM & model hasil tuning.
5. `05_confusion_matrix_best_svm.png` — Heatmap Confusion Matrix dari model SVM terbaik.
6. `06_roc_curve.png` — Kurva ROC-AUC model terbaik (dan perbandingan kernel).
7. `07_top_features_svm.png` — Bar chart horizontal Top 15-20 fitur/kata paling berpengaruh terhadap klasifikasi judi online vs normal.

---

## 7. Tahap 6: Penyimpanan Model, Demo Aplikasi, & Notebook
1. **Simpan Model:** Simpan pipeline terbaik (TF-IDF + SVM) ke `models/svm_judol_best_model.joblib` beserta metadata metriknya ke `models/model_metadata.json`.
2. **Skrip Prediksi CLI (`src/predict.py`):** Skrip sederhana untuk memprediksi 1 komentar atau batch komentar dari file CSV/Excel baru menggunakan model yang tersimpan (menerapkan *preprocessing* yang persis sama).
3. **Aplikasi Demo Interaktif (`app.py`):** Buat aplikasi web ringan menggunakan **Streamlit** di mana pengguna bisa:
   - Mengetik/menempel komentar YouTube lalu melihat hasil deteksi (**Judi Online** atau **Komentar Normal**), teks hasil *preprocessing*, dan skor kepercayaan/*decision score*.
   - Mengunggah file CSV/Excel berisi daftar komentar untuk dideteksi secara massal dan mengunduh hasilnya.
   - Melihat ringkasan metrik dan visualisasi hasil pelatihan model.
4. **Jupyter Notebook (`notebooks/deteksi_judol_svm.ipynb`):** Buat notebook yang terstruktur rapi dengan narasi Markdown Bahasa Indonesia per tahapan, lalu **eksekusi notebook tersebut** (`jupyter nbconvert --to notebook --execute --inplace`) agar seluruh output sel dan grafik tampil langsung saat dibuka.

---

## 8. Tahap 7: Struktur Direktori & Dokumentasi Laporan
Atur seluruh file proyek ke dalam struktur yang rapi sebagai berikut:

```text
.
├── dataset komentar judol di youtube.xlsx   # Dataset asli (read-only)
├── requirements.txt                         # Daftar dependensi Python
├── README.md                                # Panduan instalasi & cara menjalankan proyek
├── LAPORAN_HASIL.md                         # Ringkasan lengkap hasil eksperimen (siap disalin ke makalah/laporan tugas)
├── app.py                                   # Aplikasi demo interaktif (Streamlit)
├── notebooks/
│   └── deteksi_judol_svm.ipynb              # Notebook eksperimen lengkap (sudah dieksekusi)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                     # Modul pembersihan & normalisasi teks
│   ├── train_evaluate.py                    # Skrip utama training, tuning, evaluasi, & visualisasi
│   └── predict.py                           # Skrip inferensi/prediksi komentar baru
├── models/
│   ├── svm_judol_best_model.joblib          # Pipeline model SVM terbaik
│   └── model_metadata.json                  # Parameter terbaik & skor evaluasi
└── outputs/
    ├── figures/                             # Seluruh grafik visualisasi (PNG 300 DPI)
    └── tables/                              # Tabel hasil evaluasi, contoh preprocessing, error analysis (CSV)
```

### Ketentuan Isi `LAPORAN_HASIL.md`
Tulis `LAPORAN_HASIL.md` dengan gaya bahasa **akademik Bahasa Indonesia** yang sistematis sehingga mudah dijadikan bahan makalah/laporan tugas kuliah, mencakup:
1. **Ringkasan Eksekutif & Tujuan Penelitian**
2. **Deskripsi & Statistik Dataset** (jumlah awal, duplikat/missing, jumlah bersih, distribusi kelas)
3. **Tahapan Text Preprocessing** (beserta tabel contoh nyata *before vs after* dari dataset)
4. **Metodologi Pemodelan** (TF-IDF, pembagian data, skenario kernel SVM, dan konfigurasi `GridSearchCV`)
5. **Hasil Eksperimen & Pembahasan** (tabel perbandingan metrik semua model, analisis Confusion Matrix, fitur kata paling berpengaruh, dan penyisipan link gambar dari `outputs/figures/`)
6. **Analisis Kesalahan (Error Analysis)** (contoh kasus False Positive & False Negative beserta penyebabnya)
7. **Kesimpulan & Saran Pengembangan**

---

## 9. Checklist Verifikasi Akhir (Lakukan Sebelum Selesai)
Sebelum melaporkan bahwa tugas telah selesai, pastikan seluruh poin ini sudah terverifikasi:
- [ ] File `dataset komentar judol di youtube.xlsx` tetap utuh dan tidak termodifikasi.
- [ ] `src/train_evaluate.py` berhasil dijalankan dari awal sampai akhir tanpa error.
- [ ] `src/predict.py` telah diuji dengan minimal 5 contoh komentar uji (campuran komentar normal dan komentar judol berfont Unicode/samaran).
- [ ] Seluruh grafik pada `outputs/figures/` berhasil dibuat dan tidak kosong/rusak.
- [ ] Notebook `notebooks/deteksi_judol_svm.ipynb` sudah dieksekusi tanpa error.
- [ ] `app.py` valid secara sintaks dan siap dijalankan dengan `streamlit run app.py`.
- [ ] Seluruh angka pada `LAPORAN_HASIL.md` dan `README.md` konsisten 100% dengan output nyata model.

Mulai sekarang dengan **Tahap 1: Inspeksi Lingkungan & Eksplorasi Data**.