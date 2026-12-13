# Laporan Hasil Eksperimen: Deteksi Komentar Judi Online pada Video YouTube Menggunakan Support Vector Machine (SVM)

---

## 1. Ringkasan Eksekutif & Tujuan Penelitian

Maraknya penyebaran komentar spam promosi situs judi online (*judol*) pada siaran langsung dan video YouTube Indonesia menuntut sistem moderasi otomatis yang akurat dan tangguh terhadap berbagai teknik penyamaran teks (*obfuscation*). Penelitian ini merancang, mengimplementasikan, dan mengevaluasi sistem klasifikasi teks otomatis untuk mendeteksi komentar judi online pada kolom komentar YouTube menggunakan algoritma **Support Vector Machine (SVM)** dengan pembobotan fitur **TF-IDF**.

Pipeline pemodelan dibangun secara *end-to-end* tanpa kebocoran data (*data leakage*), mencakup normalisasi Unicode (`NFKC`) untuk menangani karakter font matematis (*stylized Unicode*), pembersihan *emoji shortcode* dan *mention*, de-obfuscation huruf berpemisah, normalisasi bahasa gaul, *stopword removal* berbasis daftar putih (*domain whitelist*), serta *stemming* Bahasa Indonesia menggunakan **Sastrawi**.

Pada evaluasi data uji independen (`n = 485` komentar unik bebas duplikasi), model terbaik **SVM Tuned Best (Linear)** (`C = 10`, `ngram_range = (1, 2)`, `max_features = 3000`, `min_df = 1`) berhasil mencapai:
- **Accuracy:** `99,79%` (`0,9979`)
- **Precision (Macro / Judi Online):** `99,90%` (`0,9990`) / `100,00%` (`1,0000`)
- **Recall (Macro / Judi Online):** `91,67%` (`0,9167`) / `83,33%` (`0,8333`)
- **F1-Score (Macro / Judi Online):** `95,40%` (`0,9540`) / `90,91%` (`0,9091`)
- **ROC-AUC:** `0,9374` (serta `0,9635` pada skenario `SVM Linear + SMOTE` dan `0,9711` pada `SVM Polynomial`)
- **Confusion Matrix:** `TN = 479`, `FP = 0`, `FN = 1`, `TP = 5` (hanya 1 kesalahan dari 485 komentar uji, dengan **0 False Positive**).

---

## 2. Deskripsi & Statistik Dataset

Dataset yang digunakan adalah `dataset komentar judol di youtube.xlsx` (sheet `youtube_chat_jogja_clean`; sheet `Sheet1` kosong berukuran `0 x 0`). Dataset terdiri dari 5 kolom: `datetime`, `author_name`, `message`, `cleaned_message`, dan `label` (`0` = Komentar Normal, `1` = Komentar Judi Online). Seluruh pemrosesan dalam proyek ini dilakukan langsung terhadap kolom teks mentah `message` agar pipeline dapat menggeneralisasi komentar baru di dunia nyata.

### 2.1 Temuan Kunci Eksplorasi Data (EDA) & Penanganan Duplikasi

1. **Data Awal:** Sebanyak **6.350** baris komentar tercatat dengan distribusi awal yang tampak seimbang: `3.163` Komentar Normal (`49,81%`) dan `3.187` Komentar Judi Online (`50,19%`).
2. **Missing Values:** Ditemukan `2` baris dengan kolom `message` kosong/NaN (keduanya berlabel `0`), sehingga tersisa `6.348` baris non-null.
3. **Duplikasi Spam Berulang:** Dari `6.348` baris non-null, terdapat `3.620` duplikat persis pada kolom `message` (hanya `2.728` pesan mentah unik: `2.692` Normal dan `36` Judi Online, dengan `0` konflik label). Contohnya, template spam seperti `'KETIK DI GOOGLE:WISDOMTOTO'` muncul `931` kali dan `'100RB GRATIS WISDOMTOTO:fire:'` muncul `554` kali.
4. **Pencegahan Data Leakage:** Apabila pemisahan *train-test* dilakukan sebelum deduplikasi, pesan spam yang identik akan masuk ke data latih sekaligus data uji dan menyebabkan skor evaluasi semu. Oleh karena itu, deduplikasi wajib dilakukan pasca-preprocessing pada pasangan `(cleaned_text, label)`.
5. **Karakteristik Tekstual Khusus:** Pada `6.348` komentar non-null ditemukan `101` komentar menggunakan font Unicode matematis/*fullwidth* (contoh: `𝗱𝗽 𝟭𝟬𝟬 𝗷𝗱 𝟮𝗷𝘁 buruan gas di :fire: 𝗠𝗘𝗧𝗘𝗢𝗥𝗪𝗜𝗡 :fire:`), `2.934` komentar mengandung *emoji shortcode* (`:fire:`, `:star:`, `:smiling_face_with_heart_eyes:`), `26` komentar mengandung `@mention`, dan `1.942` komentar mengandung angka (kombinasi huruf-angka situs judol seperti `PAS4D`, `100RB`, `2JT`, `d3p0`).

### 2.2 Ringkasan Tahapan Pembersihan Data

| Tahapan Pembersihan | Total Baris | Normal (0) | Judi Online (1) | Keterangan |
|---|---:|---:|---:|---|
| Dataset awal (mentah) | 6.350 | 3.163 (49,81%) | 3.187 (50,19%) | Seluruh baris di sheet `youtube_chat_jogja_clean` |
| Penghapusan `message` kosong/NaN | 6.348 | 3.161 (49,80%) | 3.187 (50,20%) | 2 baris kosong berlabel Normal dihapus |
| Penghapusan teks kosong pasca-preprocessing | 6.207 | - | - | 141 komentar hanya berisi emoji/simbol dihapus |
| **Deduplikasi teks bersih (dataset final)** | **2.421** | **2.391 (98,76%)** | **30 (1,24%)** | **Dataset bebas leakage siap pemodelan** |

![Distribusi Kelas Komentar](../outputs/figures/01_distribusi_kelas.png)
![Perbandingan Panjang Komentar](../outputs/figures/02_panjang_komentar.png)

---

## 3. Tahapan Text Preprocessing

Modul `src/preprocessing.py` menerapkan enam tahap pembersihan terstruktur:

1. **Normalisasi Unicode (`NFKC`):** Menggunakan `unicodedata.normalize('NFKC', text)` untuk mengubah font Unicode matematis/fullwidth kembali ke ASCII standar (misal `𝗠𝗘𝗧𝗘𝗢𝗥𝗪𝗜𝗡` $\rightarrow$ `METEORWIN`, `𝗱𝟯𝗣𝟬` $\rightarrow$ `d3P0`, `apa²` $\rightarrow$ `apa2`).
2. **Noise Removal:** Menghapus karakter kontrol, URL (`http/https/www`), `@mention`, *emoji shortcode* berformat `:nama_emoji:`, serta emoji Unicode dengan menggantinya menjadi spasi agar kata yang mengapit emoji tidak menempel (misal `:fire:PAS4D` tidak bergabung dengan kata sebelumnya).
3. **Case Folding & De-obfuscation:** Mengubah seluruh huruf menjadi huruf kecil, menyatukan kata yang disamarkan dengan pemisah titik/strip/underscore (misal `s.l.o.t` $\rightarrow$ `slot`), menyatukan huruf tunggal berjarak spasi (`k u l o n` $\rightarrow$ `kulon`), dan meringkas huruf berulang berlebihan ($\ge 3$ karakter berturut-turut, misal `minnn` $\rightarrow$ `min`).
4. **Keputusan Penanganan Angka:** Karakter angka (`0-9`) **dipertahankan** karena eksperimen ablasi membuktikan bahwa banyak kata kunci & merek judi online berbentuk alfanumerik atau nominal promosi (`pas4d`, `100rb`, `2jt`, `100`, `dapat100rb`). Penghapusan angka justru menurunkan `F1-Macro` dari `0,9156` menjadi `0,8093` dan meningkatkan False Positive dari `1` menjadi `5`.
5. **Normalisasi Slang & Stopword Removal:** Menormalisasi singkatan/bahasa gaul (misal `dp`/`d3p0` $\rightarrow$ `depo`, `jp` $\rightarrow$ `jackpot`, `min` $\rightarrow$ `admin`, `gk`/`ga` $\rightarrow$ `tidak`), lalu menghapus stopword Sastrawi sambil melindungi kata kunci domain judol dan negasi (`gratis`, `bonus`, `daftar`, `menang`, `pasti`, `anti`, `cuan`, `tidak`, `bukan`, `jangan`).
6. **Stemming Sastrawi dengan Cache:** Menggunakan `StemmerFactory().create_stemmer()` dengan kamus cache token unik (`_STEM_CACHE`) sehingga eksekusi berjalan sangat cepat.

### Contoh Nyata *Before vs After Preprocessing*

| Kelas | Komentar Asli (`raw_message`) | Normalisasi NFKC | Hasil Preprocessing (`cleaned_text`) |
|---|---|---|---|
| Judi Online (1) | `𝗱𝗽 𝟭𝟬𝟬 𝗷𝗱 𝟮𝗷𝘁 buruan gas di :fire: 𝗠𝗘𝗧𝗘𝗢𝗥𝗪𝗜𝗡 :fire:` | `dp 100 jd 2jt buruan gas di :fire: METEORWIN :fire:` | `depo 100 2jt buru gas meteorwin` |
| Judi Online (1) | `𝗱𝟯𝗣𝟬 𝟭𝟬𝟬 j𝗱 𝟮𝗷𝘁 buruan gas 𝗚𝗔𝗥𝗔𝗡𝗦𝗜 𝟭𝟬𝟬% di :fire: 𝗠𝗘𝗧𝗘𝗢𝗥𝗪𝗜𝗡 :fire: ` | `d3P0 100 jd 2jt buruan gas GARANSI 100% di :fire: METEORWIN :fire: ` | `depo 100 2jt buru gas garansi 100 meteorwin` |
| Judi Online (1) | `NewMember :star:PAS4D Pasti Jp SUDAH PASTI` | `NewMember :star:PAS4D Pasti Jp SUDAH PASTI` | `newmember pas4d pasti jackpot pasti` |
| Judi Online (1) | `Main PAS4D :star: Gampang Menangnya` | `Main PAS4D :star: Gampang Menangnya` | `main pas4d gampang menang` |
| Judi Online (1) | `cuman di :smiling_face_with_heart_eyes:PAS4D:smiling_face_with_heart_eyes:DAFTAR dapat Freechip` | `cuman di :smiling_face_with_heart_eyes:PAS4D:smiling_face_with_heart_eyes:DAFTAR dapat Freechip` | `cuman pas4d daftar dapat freechip` |
| Judi Online (1) | `info link gacor` | `info link gacor` | `info link gacor` |
| Normal (0) | `@pipiet macet jalan` | `@pipiet macet jalan` | `macet jalan` |
| Normal (0) | `@DARMO SANJAYA. Kamu kelas berapa aku blm ngerti:socialdist:` | `@DARMO SANJAYA. Kamu kelas berapa aku blm ngerti:socialdist:` | `sanjaya kelas belum ngerti` |
| Normal (0) | `ngko aku tak melu ngebakki dalan:beaming_face_with_smiling_eyes:` | `ngko aku tak melu ngebakki dalan:beaming_face_with_smiling_eyes:` | `ngko melu ngebakki dal` |
| Normal (0) | `untung rumah ku deket :loudly_crying_face:` | `untung rumah ku deket :loudly_crying_face:` | `untung rumah ku deket` |
| Normal (0) | `assalamu'alaikum..` | `assalamu'alaikum..` | `assalamu alaikum` |

![WordCloud Judi Online vs Normal](../outputs/figures/03_wordcloud_judol_vs_normal.png)

---

## 4. Metodologi Pemodelan

1. **Pembagian Data (*Data Splitting*):** Dataset bersih (`2.421` komentar) dibagi secara terstratifikasi (`stratify=y`, `random_state=42`) menjadi **Data Latih 80%** (`1.936` baris: `1.912` Normal, `24` Judi Online) dan **Data Uji 20%** (`485` baris: `479` Normal, `6` Judi Online).
2. **Pencegahan Kebocoran Fitur:** `TfidfVectorizer` dibungkus dalam `sklearn.pipeline.Pipeline` (dan `imblearn.pipeline.Pipeline` untuk skenario SMOTE) sehingga proses `fit` kosakata dan IDF hanya terjadi pada data latih di setiap fold CV.
3. **Eksplorasi Representasi TF-IDF & Penanganan *Imbalanced Data*:** Karena proporsi kelas bersih sangat tidak seimbang (`98,76%` vs `1,24%`), dilakukan studi ablasi membandingkan `class_weight=None`, `class_weight='balanced'`, serta `SMOTE` (khusus data latih), sekaligus membandingkan unigram `(1, 1)`, bigram `(1, 2)`, gabungan `word (1,2) + char_wb (3,5)`, dan penghapusan angka.
4. **Perbandingan Kernel & Optimasi Hyperparameter:** Dilakukan evaluasi menggunakan **Stratified 5-Fold Cross-Validation** (`f1_macro`) untuk membandingkan kernel `Linear`, `RBF`, dan `Polynomial`, kemudian dilakukan pencarian hyperparameter menyeluruh menggunakan `GridSearchCV` pada ruang:
   - `tfidf__ngram_range`: `[(1, 1), (1, 2)]`
   - `tfidf__max_features`: `[None, 3000]`
   - `tfidf__min_df`: `[1, 2]`
   - `clf__kernel`: `['linear', 'rbf', 'poly']`
   - `clf__C`: `[0.1, 1, 10, 100]` (`[0.1, 1, 10]` untuk `poly`)
   - `clf__gamma`: `['scale', 'auto', 0.1, 0.01]` (`['scale', 0.1]` untuk `poly`)
   - `clf__class_weight`: `[None, 'balanced']`

---

## 5. Hasil Eksperimen & Pembahasan

### 5.1 Eksperimen Ablasi TF-IDF, Angka, & *Imbalanced Data*

| Skenario Eksperimen | CV F1-Macro | Accuracy | F1-Macro | Precision (Judol) | Recall (Judol) | F1 (Judol) | ROC-AUC | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF Unigram (1,1) + Linear (Unweighted) | 0,8819 | 0,9938 | 0,8318 | 1,0000 | 0,5000 | 0,6667 | 0,9642 | 3 | 479 | 0 | 3 |
| TF-IDF Unigram (1,1) + Linear (Balanced) | 0,8550 | 0,9959 | 0,9156 | 0,8333 | 0,8333 | 0,8333 | 0,9576 | 5 | 478 | 1 | 1 |
| TF-IDF Bigram (1,2) + Linear (Balanced) | 0,8885 | 0,9959 | 0,9156 | 0,8333 | 0,8333 | 0,8333 | 0,9628 | 5 | 478 | 1 | 1 |
| TF-IDF Word (1,2) + Char_wb (3,5) + Linear (Balanced) | 0,8808 | 0,9959 | 0,9156 | 0,8333 | 0,8333 | 0,8333 | 0,9607 | 5 | 478 | 1 | 1 |
| TF-IDF Unigram (1,1) + Linear + SMOTE (Train Only) | 0,8652 | 0,9959 | 0,9156 | 0,8333 | 0,8333 | 0,8333 | 0,9490 | 5 | 478 | 1 | 1 |
| TF-IDF Unigram (1,1) + Linear (Balanced, Tanpa Angka) | 0,8250 | 0,9875 | 0,8093 | 0,5000 | 0,8333 | 0,6250 | 0,9568 | 5 | 469 | 5 | 1 |

Temuan penting dari tabel ablasi:
- **Dampak `class_weight='balanced'`:** Pada nilai default `C=1`, penggunaan `class_weight=None` membuat SVM bias ke kelas mayoritas sehingga hanya mendeteksi `3/6` komentar judol (`Recall Judol = 50,00%`), sedangkan `class_weight='balanced'` meningkatkan `Recall Judol` ke `83,33%` dan `F1-Macro` dari `0,8318` menjadi `0,9156`.
- **Dampak Bigram `(1, 2)`:** Penambahan bigram meningkatkan rata-rata `CV F1-Macro` dari `0,8550` ke `0,8885` karena menangkap frasa khas seperti `info link`, `slot gacor`, dan `gas meteorwin`.
- **Dampak Mempertahankan Angka:** Menghapus angka menurunkan `Precision (Judol)` dari `0,8333` menjadi `0,5000` (FP melonjak dari `1` ke `5`) dan `F1-Macro` dari `0,9156` menjadi `0,8093`.

### 5.2 Perbandingan Kernel SVM & Hasil Hyperparameter Tuning

| Model | CV F1-Macro | Accuracy | Precision Macro | Recall Macro | F1-Macro | Precision Judol | Recall Judol | F1 Judol | ROC-AUC | TP | TN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SVM Linear (Balanced) | 0,8885 | 0,9959 | 0,9156 | 0,9156 | 0,9156 | 0,8333 | 0,8333 | 0,8333 | 0,9628 | 5 | 478 | 1 | 1 |
| SVM RBF (Balanced) | 0,8246 | 0,9938 | 0,9969 | 0,7500 | 0,8318 | 1,0000 | 0,5000 | 0,6667 | 0,9680 | 3 | 479 | 0 | 3 |
| SVM Polynomial (Balanced) | 0,7934 | 0,9938 | 0,9969 | 0,7500 | 0,8318 | 1,0000 | 0,5000 | 0,6667 | 0,9711 | 3 | 479 | 0 | 3 |
| SVM Linear + SMOTE | 0,9130 | 0,9979 | 0,9990 | 0,9167 | 0,9540 | 1,0000 | 0,8333 | 0,9091 | 0,9635 | 5 | 479 | 0 | 1 |
| **SVM Tuned Best (LINEAR)** | **0,9270** | **0,9979** | **0,9990** | **0,9167** | **0,9540** | **1,0000** | **0,8333** | **0,9091** | **0,9374** | **5** | **479** | **0** | **1** |

Hasil `GridSearchCV` (1.840 *fit*) memilih **SVM Linear** dengan `C = 10`, `class_weight = None`, `tfidf__ngram_range = (1, 2)`, `tfidf__max_features = 3000`, dan `tfidf__min_df = 1` sebagai model terbaik dengan skor validasi silang tertinggi (`CV F1-Macro = 0,9270 ± 0,0933`). Penambahan regulasi longgar (`C = 10`) dan pembatasan dimensi kosakata (`max_features = 3000`) membuat *hyperplane* linear mampu memisahkan komentar judi online dengan presisi sempurna (`1,0000`) tanpa memerlukan bobot kelas tambahan.

![Perbandingan Kernel SVM](../outputs/figures/04_perbandingan_kernel_svm.png)

### 5.3 Confusion Matrix, Interpretasi Kontekstual, & Kurva ROC-AUC

Pada data uji (`485` komentar), model terbaik **SVM Tuned Best (LINEAR)** menghasilkan:
- **True Negative (TN) = 479:** Seluruh `479` komentar normal (`100%`) diklasifikasikan dengan benar sebagai komentar normal.
- **False Positive (FP) = 0:** Tidak ada satupun komentar penonton asli yang salah terhapus/diblokir. Dalam sistem moderasi YouTube, menjaga `FP = 0` sangat krusial agar interaksi penonton normal tidak disensor secara keliru.
- **True Positive (TP) = 5:** Sebanyak `5` dari `6` komentar judi online unik terdeteksi dengan tepat.
- **False Negative (FN) = 1:** Hanya `1` komentar judi online yang lolos ke prediksi normal (`Recall Judol = 83,33%`).

![Confusion Matrix Model Terbaik](../outputs/figures/05_confusion_matrix_best_svm.png)
![Kurva ROC-AUC](../outputs/figures/06_roc_curve.png)

### 5.4 Analisis Fitur Penting (Top 20 Fitur SVM Linear)

Ekstraksi koefisien dari model SVM Linear menunjukkan pemisahan fitur yang sangat jelas:
- **Top Indikator Judi Online (Bobot +):** `info link` (`+3,4525`), `wisdomtoto` (`+3,1014`), `slot gacor` (`+2,8368`), `pas4d` (`+2,8142`), `gas meteorwin` (`+1,5110`), `100 2jt` (`+1,5110`), `daftar` (`+1,3988`), `daftar dapat100rb` (`+1,1211`), `dapat100rb` (`+1,1211`), `100` (`+1,0055`), `gacor hari` (`+0,9354`), `ketik` (`+0,9031`), `jangan wisdomtoto` (`+0,8684`), `anti` (`+0,8670`), `smg` (`+0,8102`), `info` (`+0,7874`), `cuan` (`+0,7790`), `google wisdomtoto` (`+0,7156`), `jackpot pasti` (`+0,7075`), dan `jackpot` (`+0,7075`).
- **Top Indikator Komentar Normal (Bobot -):** `google bismillah` (`-0,5056`), `gas gas` (`-0,4927`), `bismillah` (`-0,4795`), `100 rbu` (`-0,4644`), `info lowker` (`-0,4499`), `info solawatan` (`-0,4494`), `jogja anti` (`-0,4274`), `opoto` (`-0,4236`), `woy` (`-0,3677`), `kui` (`-0,3541`), `spam` (`-0,3478`), `ultah` (`-0,3311`), `parkir` (`-0,3227`), `digoogle` (`-0,3189`), `judol` (`-0,3107`), `nang` (`-0,3062`), `info tugu` (`-0,3004`), `ngko` (`-0,2945`), dan `info lokasi` (`-0,2738`).

![Top 20 Fitur SVM Linear](../outputs/figures/07_top_features_svm.png)

---

## 6. Analisis Kesalahan (*Error Analysis*)

Dari `485` komentar uji, terdapat tepat **1 kesalahan prediksi** (`outputs/tables/error_analysis.csv`), yaitu:

| Tipe Error | Komentar Asli (`raw_message`) | Hasil Preprocessing | Aktual | Prediksi | Decision Score | Probabilitas |
|---|---|---|---:|---:|---:|---:|
| False Negative (FN) | `VIP 500 RIBU` | `vip 500 ribu` | 1 | 0 | -1,0960 | 0,2505 |

**Analisis Penyebab:**
Komentar `'VIP 500 RIBU'` merupakan kalimat promosi yang sangat pendek dan **tidak mengandung nama situs judi** (`wisdomtoto`, `pas4d`, `meteorwin`, `bwtogel`) maupun **kata kunci khas perjudian** (`slot`, `gacor`, `maxwin`, `freebet`, `freechip`, `daftar`, `jackpot`, `cuan`). Kata `500` dan `ribu` juga muncul dalam konteks percakapan umum non-judi, sehingga secara leksikal tanpa konteks riwayat pesan atau nama akun pengirim, model menilainya berada di sisi negatif *hyperplane*. Selain itu, ditemukan sedikit *label noise* pada data asli (misalnya komentar protes `'tolong komen acaranya saja dong..jangan wisdomtoto...'` yang ikut berlabel `1` di dataset mentah) yang turut memengaruhi bobot kata seperti `jangan wisdomtoto` dan `smg`.

---

## 7. Kesimpulan & Saran Pengembangan

### Kesimpulan
1. Penanganan duplikasi teks sebelum pemisahan data sangat krusial pada dataset komentar live chat YouTube karena `3.620` dari `6.348` komentar merupakan spam template identik yang dapat menyebabkan *data leakage* jika tidak dibersihkan.
2. Pipeline preprocessing yang mencakup **normalisasi Unicode `NFKC`**, pembersihan *emoji shortcode*, de-obfuscation huruf berpemisah, serta **mempertahankan angka** terbukti efektif menormalkan komentar judol berfont khusus (`𝗱𝗽 𝟭𝟬𝟬 𝗷𝗱 𝟮𝗷𝘁 ... 𝗠𝗘𝗧𝗘𝗢𝗥𝗪𝗜𝗡`) dan menjaga performa klasifikasi.
3. Pada data bersih bebas duplikasi (`2.421` komentar), model terbaik **SVM Tuned Best (LINEAR)** (`C=10`, TF-IDF Bigram `max_features=3000`) mencapai **Accuracy `99,79%`**, **F1-Macro `95,40%`**, **F1-Score Judi Online `90,91%`**, serta **0 False Positive** pada seluruh data uji.

### Saran Pengembangan
1. **Perluasan Data Unik Judi Online:** Menambahkan lebih banyak variasi komentar promosi judi online dari berbagai kanal video YouTube agar jumlah sampel unik kelas minoritas (`30` pada dataset ini) meningkat dan memperkecil varians antar-fold (`std = 0,0933`).
2. **Audit Anotasi Label:** Meninjau ulang komentar yang sekadar mengeluhkan spam atau menyebut kata slot secara sarkastik/protes agar tidak salah diberi label `1`.
3. **Fitur Kontekstual & Model Hibrida:** Menggabungkan fitur metadata (frekuensi pesan berulang dari `author_name` yang sama dalam rentang waktu singkat) atau *contextual embeddings* (IndoBERT) untuk menangkap promosi implisit seperti `'VIP 500 RIBU'`.
