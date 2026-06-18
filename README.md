# Riset Optimasi Seleksi Fitur untuk Prediksi Diabetes dini (Random Forest Classifier)

Proyek ini bertujuan untuk menganalisis dan membandingkan performa algoritma **Random Forest Classifier** menggunakan 10-Fold Cross Validation dengan menerapkan 3 metode seleksi fitur (*Feature Selection*):
1. **SFS (Sequential Forward Selection)**
2. **SBS (Sequential Backward Selection)**
3. **PSO (Particle Swarm Optimization)** - Implementasi Kustom Biner

Tujuan riset ini adalah mengidentifikasi kombinasi fitur paling optimal yang dapat mereduksi jumlah fitur input dari dataset `diabetes_data_upload.csv` (16 fitur awal) namun tetap mempertahankan akurasi klasifikasi yang tinggi, mendekati atau menyamai hasil dari jurnal ilmiah referensi.

---

## Perbandingan Hasil Akhir (10-Fold Cross Validation)

Berdasarkan pengujian penyesuaian (replikasi) jurnal pada dataset `diabetes_data_upload.csv`, berikut adalah hasil evaluasi akurasi model:

| Metode | Jumlah Fitur | Akurasi CV |
| :--- | :---: | :---: |
| **Baseline (Tanpa FS)** | 16 | 97.50% |
| **SFS (Forward)** | **11** | **98.84%** |
| **SBS (Backward)** | **11** | **99.03%** |
| **PSO (Optimized)** | 8 | 96.54% |

### Kesimpulan Riset
1. **SFS (Sequential Forward Selection)** mampu memotong jumlah fitur dari 16 menjadi **11 fitur** dengan akurasi **98.84%**.
2. **SBS (Sequential Backward Selection)** menghasilkan akurasi tertinggi sebesar **99.03%** dengan jumlah fitur yang sama (11 fitur). Hasil ini sama persis dengan jurnal referensi.
3. **PSO** memberikan reduksi fitur paling agresif (hanya butuh **8 fitur**) dengan akurasi di angka **96.54%**.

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
