# Kasus A: Deteksi Penipuan Pembukaan Rekening (BAF Base, Bulan 0–3)

## Metode & Alasan
Digunakan model **LightGBM** (`LGBMClassifier`) dalam `Pipeline` *scikit-learn* dengan `OneHotEncoder` untuk fitur kategorikal, *passthrough* untuk fitur numerik, serta `scale_pos_weight` untuk mengatasi ketidakseimbangan kelas penipuan. LightGBM dipilih karena cepat dan kuat pada data tabular campuran. Skor probabilitas dievaluasi lewat kurva ROC untuk menentukan *threshold* dengan **TPR tertinggi pada batas FPR ≤ 5%**.

## Pembagian Data & Alasan
Data **BAF varian Base** difilter pada kolom `month` `0–3` dan dibagi secara *time-based split*: **bulan 0–2** sebagai data latih dan **bulan 3** sebagai data validasi. Pembagian berdasarkan urutan waktu dipilih agar pengujian mencerminkan kondisi saat model memprediksi pengajuan pada bulan berikutnya.

## Skor Validasi
- **TPR (FPR <= 5%):** `54.5259%`
- **FPR Aktual:** `4.9992%`
- **Threshold:** `0.827171`
- **ROC-AUC:** `0.9059`

## Cara Menjalankan
1. Instal dependensi: `pip install -r requirements.txt`
2. Jalankan notebook `kasus_a_fraud.ipynb` dari atas ke bawah (model disimpan dengan `joblib` dan diuji muat ulangnya).
