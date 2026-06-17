# Riset Optimasi Seleksi Fitur untuk Prediksi Diabetes dini (Random Forest Classifier)

Proyek ini bertujuan untuk menganalisis dan membandingkan performa algoritma **Random Forest Classifier** menggunakan 10-Fold Cross Validation dengan menerapkan 3 metode seleksi fitur (*Feature Selection*):
1. **SFS (Sequential Forward Selection)**
2. **SBS (Sequential Backward Selection)**
3. **PSO (Particle Swarm Optimization)** - Implementasi Kustom Biner

Tujuan riset ini adalah mengidentifikasi kombinasi fitur paling optimal yang dapat mereduksi jumlah fitur input dari dataset `diabetes_data_upload.csv` (16 fitur awal) namun tetap mempertahankan akurasi klasifikasi yang tinggi, mendekati atau menyamai hasil dari jurnal ilmiah referensi.

---

## Perbandingan Hasil Akhir (10-Fold Cross Validation)

Berdasarkan pengujian deterministik menggunakan `random_state=42` pada dataset `diabetes_data_upload.csv`, berikut adalah hasil evaluasi metrik kinerja model:

| Metode | Jumlah Fitur | Akurasi CV | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Tanpa FS)** | 16 | 98.65% | 98.70% | 98.65% | 98.65% |
| **SFS (Forward)** | **11** | **98.65%** | **98.71%** | **98.65%** | **98.65%** |
| **SBS (Backward)** | 11 | 98.08% | 98.16% | 98.08% | 98.07% |
| **PSO (Optimized)** | **8** | 96.54% | 96.62% | 96.54% | 96.54% |

### Kesimpulan Riset
1. **SFS (Sequential Forward Selection)** terpilih sebagai metode **terbaik** karena mampu memotong jumlah fitur dari 16 menjadi **11 fitur** dengan akurasi yang **sama persis** dengan baseline (98.65%).
2. **PSO** memberikan reduksi fitur paling agresif (hanya butuh **8 fitur**) dengan akurasi yang masih sangat baik di angka **96.54%**, menjadikannya alternatif terbaik apabila efisiensi jumlah fitur adalah prioritas utama.

---

## Panduan Instalasi & Penggunaan

### 1. Prasyarat
Pastikan komputer Anda sudah terinstal **Python 3.10** (atau versi terbaru) dan virtual environment siap digunakan.

### 2. Membuat & Mengaktifkan Virtual Environment
* **Windows (PowerShell)**:
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  ```
* **Windows (CMD)**:
  ```cmd
  python -m venv .venv
  .venv\Scripts\activate.bat
  ```

### 3. Instalasi Dependensi
Jalankan perintah berikut untuk menginstal pustaka yang diperlukan:
```bash
pip install -r requirements.txt
```

### 4. Menjalankan Pipeline Machine Learning
Jalankan skrip utama riset menggunakan Python interpreter di virtual environment Anda:
```bash
python diabetes_ml_pipeline.py
```

---

## Daftar Fitur Optimal Terpilih

### SFS (11 Fitur Terpilih)
1. `Age`
2. `Gender`
3. `Polyuria`
4. `Polydipsia`
5. `sudden weight loss`
6. `Genital thrush`
7. `Itching`
8. `Irritability`
9. `muscle stiffness`
10. `Alopecia`
11. `Obesity`

### SBS (11 Fitur Terpilih)
1. `Age`
2. `Gender`
3. `Polyuria`
4. `Polydipsia`
5. `weakness`
6. `Genital thrush`
7. `visual blurring`
8. `Itching`
9. `delayed healing`
10. `partial paresis`
11. `Alopecia`

### PSO (8 Fitur Terpilih)
1. `Age`
2. `Polyuria`
3. `Polydipsia`
4. `sudden weight loss`
5. `visual blurring`
6. `delayed healing`
7. `muscle stiffness`
8. `Alopecia`
