# Deteksi Komentar Judi Online pada Video YouTube Menggunakan Support Vector Machine (SVM)

Proyek *Machine Learning* & *Natural Language Processing (NLP)* *end-to-end* untuk mendeteksi komentar promosi judi online (*judol*) pada video/live chat YouTube Indonesia menggunakan **TF-IDF** dan **Support Vector Machine (SVM)**.

---

## Fitur Utama

- **Preprocessing Khusus Komentar YouTube Indonesia ([`src/preprocessing.py`](src/preprocessing.py)):**
  - Normalisasi Unicode `NFKC` untuk mengubah font matematis/*fullwidth* (contoh: `𝗱𝗽 𝟭𝟬𝟬 𝗷𝗱 𝟮𝗷𝘁 ... 𝗠𝗘𝗧𝗘𝗢𝗥𝗪𝗜𝗡` $\rightarrow$ `depo 100 2jt ... meteorwin`).
  - Penghapusan URL, `@mention`, *emoji shortcode* (`:fire:`, `:star:`), serta emoji Unicode tanpa menggabungkan kata di sekitarnya.
  - *De-obfuscation* kata yang disamarkan dengan pemisah (`s.l.o.t` $\rightarrow$ `slot`) atau spasi (`k u l o n` $\rightarrow$ `kulon`), serta pemendekan huruf berulang ($\ge 3$ karakter).
  - Normalisasi slang, penghapusan *stopword* Sastrawi dengan *domain whitelist*, dan *stemming* Sastrawi dengan *caching*.
  - Deduplikasi pasca-preprocessing untuk mencegah *data leakage* akibat pesan spam yang berulang ratusan kali.
- **Pelatihan, Perbandingan Kernel, & Tuning ([`src/train_evaluate.py`](src/train_evaluate.py)):**
  - Pipeline bebas *data leakage* (`TfidfVectorizer` di-`fit` hanya pada data latih).
  - Eksperimen ablasi TF-IDF `(1,1)` vs `(1,2)` vs `word+char_wb`, dampak angka, `class_weight='balanced'`, serta `SMOTE` (khusus data latih).
  - Perbandingan kernel SVM (**Linear**, **RBF**, **Polynomial**) dan optimasi `GridSearchCV` (Stratified 5-Fold CV).
  - Visualisasi akademik 300 DPI ke `outputs/figures/` dan tabel evaluasi lengkap ke `outputs/tables/`.
- **Inferensi CLI ([`src/predict.py`](src/predict.py)) & Demo Web Interaktif ([`app.py`](app.py)):**
  - Mendukung prediksi 1 komentar langsung maupun prediksi massal dari file `.csv` / `.xlsx`.
- **Notebook Eksperimen ([`notebooks/deteksi_judol_svm.ipynb`](notebooks/deteksi_judol_svm.ipynb)):**
  - Notebook lengkap beserta narasi Bahasa Indonesia dan seluruh output sel yang sudah dieksekusi.

---

## Struktur Direktori

```text
.
├── dataset komentar judol di youtube.xlsx   # Dataset asli (read-only)
├── requirements.txt                         # Daftar dependensi Python
├── README.md                                # Dokumentasi proyek & panduan penggunaan
├── LAPORAN_HASIL.md                         # Laporan hasil eksperimen akademik lengkap
├── app.py                                   # Aplikasi demo interaktif (Streamlit)
├── notebooks/
│   └── deteksi_judol_svm.ipynb              # Notebook eksperimen lengkap (sudah dieksekusi)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                     # Modul pembersihan & normalisasi teks
│   ├── train_evaluate.py                    # Skrip training, tuning, evaluasi, & visualisasi
│   └── predict.py                           # Skrip inferensi CLI komentar baru
├── models/
│   ├── svm_judol_best_model.joblib          # Pipeline model SVM terbaik
│   └── model_metadata.json                  # Parameter terbaik & skor evaluasi
└── outputs/
    ├── figures/                             # Grafik visualisasi (PNG 300 DPI)
    └── tables/                              # Tabel hasil evaluasi, preprocessing, & error analysis (CSV)
```

---

## Instalasi

```powershell
# 1. Buat & aktifkan virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instal seluruh dependensi
pip install -r requirements.txt
```

---

## Cara Menjalankan

### 1. Melatih, Tuning, & Mengevaluasi Model
```powershell
python src/train_evaluate.py
```
Perintah ini menghasilkan model di `models/`, seluruh tabel CSV di `outputs/tables/`, dan 7 grafik resolusi 300 DPI di `outputs/figures/`.

### 2. Prediksi Komentar Baru via CLI
```powershell
# Prediksi komentar langsung
python src/predict.py -t "𝗱𝗽 𝟭𝟬𝟬 𝗷𝗱 𝟮𝗷𝘁 buruan gas di :fire: 𝗠𝗘𝗧𝗘𝗢𝗥𝗪𝗜𝗡 :fire:" "Keren banget acaranya malam ini!"

# Prediksi massal dari file CSV/Excel
python src/predict.py -i data_baru.xlsx -c message -o hasil_prediksi.csv
```

### 3. Menjalankan Aplikasi Demo Streamlit
```powershell
streamlit run app.py
```

---

## Ringkasan Hasil Model Terbaik

| Metrik (Data Uji, `n = 485`) | SVM Tuned Best (`Linear`, `C = 10`, Bigram) |
|---|---:|
| Accuracy | **99,79%** |
| Precision (Macro / Judi Online) | **99,90%** / **100,00%** |
| Recall (Macro / Judi Online) | **91,67%** / **83,33%** |
| F1-Score (Macro / Judi Online) | **95,40%** / **90,91%** |
| ROC-AUC | **0,9374** |
| Confusion Matrix | `TN=479, FP=0, FN=1, TP=5` |

Detail metodologi, tabel ablasi, fitur kata berpengaruh, serta analisis kesalahan tersedia di [`LAPORAN_HASIL.md`](LAPORAN_HASIL.md).
