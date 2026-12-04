# Kasus A: Deteksi Penipuan Pembukaan Rekening (BAF Base)
link  : https://43-129-53-240.sslip.io/docs

## Metode & Alasan
Model klasifikasi **LightGBM** (`LGBMClassifier`) dengan penyesuaian ketidakseimbangan kelas (`scale_pos_weight`) digunakan karena cepat dan efektif pada data tabular campuran. Nilai negatif pada kolom numerik diubah menjadi `NaN` dengan kolom penanda `*_missing` agar informasi missing tetap menjadi sinyal, lima kolom kategorikal (`payment_type`, `employment_status`, `housing_status`, `source`, `device_os`) bertipe `category`, dan kolom `fraud_bool`, `month`, serta `device_fraud_count` (kolom konstan nol) dibuang. *Threshold* dipilih pada kurva ROC untuk memaksimalkan **TPR** dengan batas **FPR <= 5%**.

## Pembagian Data & Alasan
Dataset menggunakan **BAF varian Base** (`Base.csv`) pada bulan `0-3` (547.975 baris, 37 fitur setelah pra-pemrosesan) dengan pembagian berbasis waktu:
- **Train:** bulan `0` dan `1` (260.060 baris)
- **Validasi:** bulan `2` (136.979 baris)
- **Test:** bulan `3` (150.936 baris)

## Skor Validasi & Uji
- **Validasi — TPR @ FPR <= 5%:** `48.83%` (`0.4883`)
- **Validasi — FPR Aktual:** `5.00%` (`0.05`)
- **Validasi — ROC-AUC / PR-AUC (AP):** `0.8663` / `0.1137`
- **Threshold Validasi (`threshold_valid`):** `0.67428`
- **Uji (Fixed Threshold dari Validasi `0.67428`):** TPR `65.88%` (`0.6588`), FPR `9.01%` (`0.0901`, `meets_FPR_le_5pct: false`)
- **Uji (Eksplorasi Ideal TPR @ FPR <= 5%):** TPR `52.80%` (`0.528`), FPR `5.00%` (`0.05`), ROC-AUC `0.9007`, AP `0.139`

## Struktur & Cara Menjalankan
- `src/app.py` — layanan FastAPI dengan endpoint `POST /predict` dan autentikasi header `x-api-key`
- `src/predict.py` — modul/skrip pendukung inferensi
- `models/fraud_model.joblib` — bundle model LightGBM, threshold, daftar fitur, dan kategori
- `reports/metrics.json` — ringkasan metrik validasi dan pengujian
- `requirements.txt` — dependensi Python

Jalankan dependensi:
`pip install -r requirements.txt`

Jalankan server FastAPI:
`uvicorn src.app:app --host 0.0.0.0 --port 8000`
