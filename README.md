# Deteksi Pneumonia pada Citra Rontgen Dada

Skripsi S1 Teknik Informatika, Universitas Pelita Bangsa (2026). Project ini membandingkan tiga model CNN rancangan sendiri dengan transfer learning **EfficientNet-B0** untuk mengklasifikasikan citra rontgen dada menjadi *normal* atau *pneumonia*.

**Hasil terbaik:** EfficientNet-B0 dengan akurasi **96,92%** dan recall **98,13%** pada 878 citra uji.

**Tech stack:** Python · TensorFlow/Keras · Pandas · NumPy · Scikit-learn · Matplotlib · Plotly · Google Colab

## Dataset
[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dari Kaggle, berisi 5.856 citra.

Pembagian bawaan dataset hanya menyediakan 16 citra validasi. Karena itu, seluruh data digabung lalu dibagi ulang dengan *stratified split*:

| Data | Jumlah citra |
|---|---|
| Latih (70%) | 4.099 |
| Validasi (15%) | 879 |
| Uji (15%) | 878 |

Data tidak seimbang: sekitar 73% pneumonia dan 27% normal. Karena itu, evaluasi juga memakai presisi, recall, dan F1-score, bukan hanya akurasi.

## Alur pengerjaan
1. **Eksplorasi data:** distribusi kelas, ukuran file, dan dimensi citra
2. **Preprocessing:** resize ke 224x224 dan konversi label. Piksel dinormalisasi ke [0, 1] untuk CNN, sedangkan EfficientNet-B0 menerima nilai asli [0, 255] karena normalisasinya sudah ada di dalam model
3. **Pelatihan:** optimizer Adam dengan EarlyStopping, ModelCheckpoint, dan ReduceLROnPlateau
4. **Evaluasi:** confusion matrix, presisi, recall, dan F1-score pada data uji

## Hasil
Metrik dihitung pada 878 citra uji, dengan pneumonia sebagai kelas positif.

| Model | Akurasi | Presisi | Recall | F1-score |
|---|---|---|---|---|
| Model 1: CNN + color jitter | 94,99% | 96,42% | 96,72% | 96,57% |
| Model 2: CNN + augmentasi rotasi dan zoom | 95,90% | 96,04% | **98,44%** | 97,22% |
| Model 3: CNN + batch normalization + color jitter | 91,34% | 91,36% | 97,35% | 94,26% |
| **Model 4: EfficientNet-B0** (fine-tuning 20 layer terakhir) | **96,92%** | **97,67%** | 98,13% | **97,90%** |

Confusion matrix Model 4:

| | Prediksi normal | Prediksi pneumonia |
|---|---|---|
| **Sebenarnya normal** | 222 | 15 |
| **Sebenarnya pneumonia** | 12 | 629 |

**Temuan:** EfficientNet-B0 unggul pada akurasi, presisi, dan F1-score. Model 2 memiliki recall sedikit lebih tinggi (10 kasus pneumonia terlewat, dibanding 12 pada Model 4), tetapi lebih sering salah menandai citra normal sebagai pneumonia (26 dibanding 15).

## Cara menjalankan
1. Buka [`Deteksi_Penyakit_Pneumonia.ipynb`](Deteksi_Penyakit_Pneumonia.ipynb), lalu klik **Open in Colab**.
2. Aktifkan GPU lewat **Runtime → Change runtime type**.
3. Buat API key di [kaggle.com/settings](https://www.kaggle.com/settings), lalu unggah `kaggle.json` saat diminta. Jangan menyimpan file ini di repository.
4. Jalankan sel secara berurutan. Hasil bisa sedikit berbeda di setiap pelatihan.

## Batasan
- Model hanya diuji pada satu dataset publik, belum pada data rumah sakit lain.
- Pembagian data dilakukan per citra, bukan per pasien, sehingga citra dari pasien yang sama bisa berada di data latih dan data uji.
- Project ini dibuat untuk penelitian dan **bukan alat diagnosis medis**.
