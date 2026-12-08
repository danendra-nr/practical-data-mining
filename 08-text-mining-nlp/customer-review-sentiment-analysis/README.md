# Text Mining Case Study: Analisis Ulasan & Keluhan Pembeli Toko Online

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E.svg)](https://scikit-learn.org/)
[![Domain](https://img.shields.io/badge/domain-UMKM%20%26%20E--Commerce-2ecc71.svg)]()

## Ringkasan Eksekutif & Manfaat untuk Penjual

Bagi penjual UMKM dan pemilik toko online, membaca ratusan hingga ribuan ulasan pembeli satu per satu sangat memakan waktu. Padahal, di dalam ulasan tersebut tersimpan masukan berharga tentang **kualitas produk, kecepatan pengiriman, keamanan pengemasan, dan pelayanan admin**.

Studi kasus ini membangun sistem **Text Mining & Sentiment Analysis** berbahasa Indonesia yang secara otomatis:
1. Mengelompokkan ulasan pembeli menjadi **Positif**, **Netral**, atau **Negatif**.
2. Menangani gaya bahasa sehari-hari pembeli di marketplace (singkatan seperti `gk`, `bgt`, `bgus`, `cpt`).
3. Memetakan **topik keluhan terbanyak** dan **kata kunci pemicu ulasan negatif** sehingga penjual langsung tahu prioritas perbaikan toko.

---

## Alur Kerja Pipeline

```
Dataset Ulasan Excel (dataset_ulasan_toko.xlsx — 2.500 ulasan)
               │
               ▼
[Indonesian Text Preprocessing]
 ├── Lowercase & pembersihan tanda baca
 ├── Normalisasi kata gaul/singkatan (gk → tidak, bgt → banget, bgus → bagus)
 └── Stopword removal (mempertahankan kata negasi: tidak, kurang, belum)
               │
               ▼
[Feature Extraction: TF-IDF Vectorizer (Unigram + Bigram)]
               │
               ▼
[Perbandingan Model Klasifikasi] (Stratified Split 80:20)
 ├── Multinomial Naive Bayes
 ├── Linear SVC
 └── Logistic Regression (Balanced Class Weight)
               │
               ▼
[Ekstraksi Kata Kunci & Pemetaan Topik Keluhan untuk Penjual]
```

---

## Hasil Evaluasi Model

Evaluasi dilakukan pada 500 data uji (*stratified split* 80:20) menggunakan metrik **Accuracy** dan **Macro F1-Score** (agar kelas minoritas `Netral` dan `Negatif` tetap terukur adil):

| Model | Accuracy | Macro F1-Score | Catatan |
| :--- | :---: | :---: | :--- |
| **Multinomial Naive Bayes** | **97.00%** | **0.9606** | Performa terbaik & paling seimbang di seluruh kelas sentimen |
| **Linear SVC** | 96.60% | 0.9584 | Sangat baik untuk pemisahan hyperplane teks berdimensi tinggi |
| **Logistic Regression** | 95.80% | 0.9477 | Memberikan bobot koefisien yang mudah diinterpretasikan per kata |

### Visualisasi Dashboard Ulasan & Evaluasi
![Dashboard Analisis Ulasan Pembeli](./review_sentiment_insights.png)

---

## Panduan Aksi Praktis untuk Penjual

Berdasarkan hasil pemetaan topik keluhan dan kata kunci TF-IDF:
1. **Audit Kemasan (*Kemasan Rusak*):** Tambahkan lapisan *bubble wrap* atau kardus pelindung terutama pada kategori *Skincare*, *Makanan & Minuman*, dan *Perlengkapan Rumah* yang rentan penyok/bocor.
2. **Percepat Serah Terima Kurir (*Pengiriman Lambat*):** Tetapkan batas waktu pengemasan (*same-day dispatch*) untuk pesanan sebelum sore agar status tidak tertahan lama di tahap *dikemas*.
3. **Cek Ulang Sebelum Kirim (*Ukuran/Varian Salah*):** Terapkan daftar periksa singkat (*checklist*) varian & jumlah item sebelum paket dilakban untuk menekan komplain salah kirim.
4. **Pantau Kata Pemicu Keluhan:** Ulasan baru yang mengandung kata seperti `kecewa`, `kapok`, atau `rusak` dapat diprioritaskan untuk segera ditindaklanjuti oleh admin toko.

---

## Cara Menjalankan

```bash
# Jalankan script pipeline lengkap dan simpan grafik
python review_sentiment_analysis.py

# Atau buka notebook interaktif
jupyter lab review_sentiment_analysis.ipynb
```
