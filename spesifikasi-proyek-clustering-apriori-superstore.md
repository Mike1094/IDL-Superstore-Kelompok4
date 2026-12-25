# Spesifikasi Proyek: Customer Clustering (K-Means, HAC, DBSCAN) & Market Basket Analysis (Apriori)

Dokumen ini berisi spesifikasi teknis untuk pembuatan **Jupyter Notebook (`.ipynb`)** dan **Aplikasi Web Streamlit (`app.py`)** menggunakan **Superstore Dataset**.

---

## 1. Informasi Dataset

* **Nama Dataset:** Superstore Dataset (Kaggle)
* **Sumber:** `https://www.kaggle.com/datasets/vivek468/superstore-dataset-final`
* **File:** `Sample - Superstore.csv` (9.994 baris, 21 kolom, 793 pelanggan unik, periode 2014–2017)
* **Catatan Teknis Pembacaan File:** Wajib menggunakan parameter `encoding='windows-1252'` atau `encoding='latin1'` pada `pd.read_csv()` untuk menghindari `UnicodeDecodeError`.
* **Aturan Ketat (No-ID Rule):** Kolom identitas/unik (`Row ID`, `Order ID`, `Customer ID`, `Product ID`, `Customer Name`, `Postal Code`, `Product Name`) **DILARANG** dimasukkan sebagai fitur input (`.fit()`) ke dalam model machine learning maupun sebagai item di Apriori. Kolom ID hanya boleh digunakan pada tahap *preprocessing* (`groupby` / `pivot`) dan wajib dibuang atau dijadikan *index* sebelum pemodelan.

---

## 2. Bagian A: Clustering (Segmentasi Pelanggan)

### Tujuan

Mengelompokkan **793 pelanggan unik** berdasarkan perilaku transaksi mereka (*Unsupervised Learning / Clustering*) untuk membandingkan karakteristik dan performa 3 algoritma: **K-Means**, **HAC**, dan **DBSCAN** pada tabel fitur yang sama (*apple-to-apple*).

### Preprocessing & Feature Engineering

1. Konversi kolom `Order Date` ke tipe `datetime`.
2. Lakukan agregasi data berdasarkan `Customer ID` untuk membentuk tabel profil pelanggan dengan 5 fitur numerik:
   * `Recency`: Selisih hari dari tanggal transaksi terakhir di dataset (`max_date + 1 day`) dikurangi tanggal transaksi terakhir pelanggan.
   * `Frequency`: Jumlah transaksi unik (`Order ID` *nunique*) per pelanggan.
   * `Monetary` (`Total_Sales`): Total nilai `Sales` per pelanggan.
   * `Total_Profit`: Total nilai `Profit` per pelanggan.
   * `Avg_Discount`: Rata-rata `Discount` per pelanggan.
3. **Buang kolom `Customer ID`** dari matriks fitur `X` (simpan terpisah atau sebagai *index* hanya untuk pelabelan akhir).
4. Lakukan **Feature Scaling** menggunakan `StandardScaler` (wajib karena ketiga algoritma berbasis jarak).
5. Siapkan reduksi dimensi **PCA (2 komponen)** khusus untuk keperluan visualisasi *scatter plot* 2D.

### Model & Parameter

1. **K-Means Clustering**
   * Cari jumlah klaster optimal ($K$) menggunakan **Elbow Method** (Inertia) dan **Silhouette Score** (rentang $K = 2$ hingga $10$).
   * Melakukan pengelompokan tegas terhadap seluruh pelanggan.
2. **HAC (Hierarchical Agglomerative Clustering)**
   * Bangun **Dendrogram** menggunakan `scipy.cluster.hierarchy` (metode `ward`, serta opsi `complete` dan `average` di Streamlit).
   * Terapkan `AgglomerativeClustering` dengan jumlah klaster optimal berdasarkan potongan dendrogram.
3. **DBSCAN**
   * Gunakan **k-Distance Graph** (*NearestNeighbors*) untuk membantu menentukan nilai `eps` optimal, serta uji kombinasi `min_samples`.
   * Pisahkan klaster padat dari titik ekstrem/anomali yang dilabeli sebagai **Noise (`-1`)**.

### Evaluasi & Interpretasi

* Bandingkan ketiga model menggunakan tabel metrik:
  * **Silhouette Score** (semakin mendekati 1 semakin baik)
  * **Davies-Bouldin Index** (semakin mendekati 0 semakin baik)
  * **Jumlah Klaster Terbentuk** dan **Jumlah/Persentase Noise** (khusus DBSCAN; hitung metrik evaluasi DBSCAN pada titik non-noise serta catat rasio noise-nya).
* Buat tabel **Cluster Profiling** (rata-rata `Recency`, `Frequency`, `Total_Sales`, `Total_Profit`, `Avg_Discount` per klaster) untuk menerjemahkan arti bisnis tiap segmen.

---

## 3. Bagian B: Association Rule Mining (Apriori)

### Tujuan

Menemukan **hubungan keterkaitan antar produk yang sering dibeli bersamaan** dalam satu kali transaksi (*Market Basket Analysis*). Fokus murni pada pola hubungan produk dan rekomendasi barang (*cross-selling*).

### Preprocessing

1. Ambil kolom `Order ID` (sebagai keranjang transaksi) dan `Sub-Category` (17 jenis produk sebagai item yang diasosiasikan).
2. Filter hanya `Order ID` yang memiliki **lebih dari 1 item** agar analisis lebih relevan.
3. Lakukan *pivot* (`groupby(['Order ID', 'Sub-Category'])`) dan ubah menjadi matriks biner **One-Hot Encoding** (`True`/`False` atau `1`/`0`), dengan `Order ID` sebagai *index* baris (bukan kolom fitur) dan 17 `Sub-Category` sebagai kolom.

### Model & Metrik Evaluasi

* Gunakan library `mlxtend.frequent_patterns` (`apriori` dan `association_rules`).
* Cari *frequent itemsets* dengan parameter `min_support` yang disesuaikan dengan kerapatan data Superstore (misal default `0.01` atau `0.02`).
* Bangkitkan aturan asosiasi (`Antecedents -> Consequents`) dengan evaluasi:
  * **Support**
  * **Confidence**
  * **Lift** (filter `Lift > 1.0` untuk memastikan hubungan positif yang nyata).

---

## 4. Target Output 1: Jupyter Notebook (`analisis_superstore.ipynb`)

Susun notebook secara runtut dengan penjelasan Markdown di setiap tahap:

1. **Import Library & Load Data** (termasuk penanganan *encoding* CSV).
2. **EDA Singkat** (cek dimensi, tipe data, *missing values*, duplikat, distribusi `Sales`, `Profit`, `Sub-Category`).
3. **Preprocessing Clustering** (agregasi RFM + Profit + Discount, pembuktian tidak ada kolom ID di matriks `X`, *scaling*).
4. **Modeling & Visualisasi Clustering**:
   * K-Means (Elbow Plot, Silhouette Plot, Scatter Plot PCA, Cluster Profiling).
   * HAC (Dendrogram, Scatter Plot PCA, Cluster Profiling).
   * DBSCAN (k-Distance Plot, Scatter Plot PCA dengan penanda *Noise*, Cluster Profiling).
5. **Komparasi 3 Model Clustering** (tabel & bar chart perbandingan Silhouette Score dan Davies-Bouldin Index).
6. **Preprocessing & Modeling Apriori** (filter transaksi >1 item, one-hot encoding `Sub-Category`, tabel top aturan asosiasi berdasarkan *Lift* & *Confidence*, scatter plot Support vs Confidence).
7. **Kesimpulan Akhir** (ringkasan model clustering terbaik dan pasangan produk paling kuat dari Apriori).

---

## 5. Target Output 2: Aplikasi Web Streamlit (`app.py`)

Buat aplikasi web interaktif bertema **Superstore Customer Segmentation & Product Association Dashboard** dengan struktur navigasi (`st.sidebar` atau `st.tabs`) dan `@st.cache_data` untuk performa cepat:

### Halaman / Tab yang Harus Ada:

1. **Overview & EDA**
   * KPI Metrics (`st.metric`): Total Sales, Total Profit, Total Transaksi, Total Pelanggan.
   * Filter interaktif berdasarkan `Region` dan `Segment`.
   * Grafik distribusi penjualan per `Category` & `Sub-Category` (Plotly).
2. **Customer Clustering (K-Means, HAC, DBSCAN)**
   * Pilihan algoritma + kontrol parameter dinamis:
     * K-Means: Slider jumlah klaster ($K$).
     * HAC: Dropdown metode *linkage* (`ward`, `complete`, `average`) & slider $K$ + tampilan **Dendrogram**.
     * DBSCAN: Slider `eps` & `min_samples`.
   * Visualisasi **Scatter Plot 2D (PCA)** interaktif dengan Plotly.
   * Tabel **Cluster Profiling** (rata-rata RFM, Profit, Discount per klaster) + tombol download hasil CSV (`st.download_button`).
3. **Perbandingan Model Clustering**
   * Tabel dan grafik batang perbandingan **Silhouette Score**, **Davies-Bouldin Index**, dan jumlah *noise* antar K-Means, HAC, dan DBSCAN secara bersamaan.
4. **Market Basket Analysis (Apriori)**
   * Slider interaktif: `min_support`, `min_confidence`, dan `min_lift`.
   * Tabel aturan asosiasi (`Antecedents -> Consequents`) lengkap dengan nilai Support, Confidence, dan Lift.
   * Scatter plot interaktif (Plotly) *Support vs Confidence* dengan skala warna berdasarkan *Lift*.
5. **Simulasi Rekomendasi Produk**
   * Input `st.multiselect` bagi pengguna untuk memilih satu atau lebih `Sub-Category` di keranjang.
   * Menampilkan daftar rekomendasi `Sub-Category` yang paling sering dibeli bersamaan berdasarkan aturan Apriori (beserta nilai Confidence dan Lift).

### Library Python yang Digunakan (`requirements.txt`)

```text
streamlit
pandas
numpy
scikit-learn
scipy
mlxtend
plotly
matplotlib
seaborn
```