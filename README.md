# Superstore Customer Segmentation & Market Basket Analysis Dashboard (Kelompok 4)

Dashboard interaktif berbasis **Streamlit** untuk Tugas Besar **Ilmu Data Lanjut (GIK3DAB3)** yang mengintegrasikan **4 model Unsupervised Learning** dalam satu halaman menggunakan **Superstore Dataset (`Sample - Superstore.csv`)**:

1. **K-Means Clustering** — Siap *drop-in* file `.joblib` (`kelompok/KMeans_model.joblib` atau unggah via sidebar) + mode interaktif cadangan (793 pelanggan, 5 fitur RFM).
2. **HAC (Hierarchical Agglomerative Clustering)** — Menggunakan `kelompok/HAC_model.joblib` & `kelompok/HAC_scaler.joblib` (793 pelanggan, 5 fitur RFM, `Ward`, `K = 3`).
3. **DBSCAN** — Menampilkan artefak asli `kelompok/DBSCAN_model.joblib` & `kelompok/DBSCAN_scaler.joblib` (9.994 transaksi, 4 fitur, `Manhattan`) sekaligus mode pembanding *apple-to-apple* pada 793 pelanggan RFM.
4. **Apriori (Market Basket Analysis)** — Menggunakan `hasil/output_apriori_superstore/apriori_superstore_model.joblib` (2.346 transaksi multi-item, 17 `Sub-Category`, 149 frequent itemsets, 29 strong rules `Lift > 1.0`) + simulasi rekomendasi *cross-selling*.

## Struktur Proyek

```text
.
├── app.py                                           # Aplikasi web Streamlit (1 halaman, 5 tab, 4 model)
├── requirements.txt                                 # Daftar dependensi Python
├── .streamlit/config.toml                           # Konfigurasi server & tema Streamlit
├── spesifikasi-proyek-clustering-apriori-superstore.md
├── dataset/
│   └── Sample - Superstore.csv
├── hasil/
│   ├── 0021_Michael_Eluzai_Situmorang_Apriori_Superstore.ipynb
│   └── output_apriori_superstore/
│       ├── apriori_superstore_model.joblib
│       ├── frequent_itemsets.csv
│       ├── association_rules.csv
│       ├── strong_association_rules.csv
│       └── konfigurasi_apriori.json
└── kelompok/
    ├── HAC_model.joblib
    ├── HAC_scaler.joblib
    ├── DBSCAN_model.joblib
    ├── DBSCAN_scaler.joblib
    └── TUBES_ILDAT_DBSCAN_0034_Salsabila_Putri.ipynb
```

## Menjalankan Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Menambahkan Model K-Means (`.joblib`)

Taruh file `KMeans_model.joblib` (dan opsional `KMeans_scaler.joblib`) ke dalam folder `kelompok/` lalu jalankan/refresh aplikasi, **atau** unggah langsung melalui menu **Drop-In Model K-Means (.joblib)** di sidebar dashboard.

## Cara Hosting Gratis dari GitHub (Streamlit Community Cloud)

> **Catatan tentang Vercel:** Aplikasi Python **Streamlit** membutuhkan server **WebSocket** stateful yang berjalan terus-menerus, sehingga **tidak dapat di-host langsung di Vercel** (Vercel khusus situs statis & fungsi serverless stateless). Hosting resmi gratis untuk Streamlit yang terhubung langsung dengan GitHub adalah **Streamlit Community Cloud**.

Langkah deploy ke **Streamlit Community Cloud**:
1. Buka [https://share.streamlit.io](https://share.streamlit.io) dan login dengan akun GitHub.
2. Klik **Create app** → pilih repository `Mike1094/IDL-Superstore-Kelompok4`.
3. Pilih branch **`main`** dan Main file path **`app.py`**, lalu klik **Deploy**.
