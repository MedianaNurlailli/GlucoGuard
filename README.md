# GlucoGuard AI — Early Diabetes Risk Prediction

GlucoGuard AI adalah sistem prediksi risiko diabetes dini berbasis Machine Learning yang dikembangkan untuk membantu tenaga medis melakukan skrining awal secara instan dan presisi. 

Aplikasi ini menggunakan algoritme **Random Forest Classifier** yang dioptimalkan dengan **Particle Swarm Optimization (PSO)** untuk mereduksi fitur dari 16 menjadi 13 fitur penting tanpa mengorbankan akurasi.

## Performa Model

Berdasarkan pengujian komparatif, berikut adalah hasil akurasi model yang digunakan:

| Metode Feature Selection | Jumlah Fitur | CV Accuracy | Test Accuracy | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (Tanpa FS)** | 16 | 97.35% | 99.04% | 0.9904 |
| **SFS (Forward)** | 14 | 96.63% | 100.00% | 1.0000 |
| **SBS (Backward)** | 14 | 97.36% | 97.12% | 0.9713 |
| **PSO (Optimized)** | **13** | **97.36%** | **99.04%** | **0.9904** |

*PSO dipilih sebagai metode utama karena menghasilkan model yang lebih efisien (hanya butuh 13 parameter input) dengan akurasi yang tetap tinggi (99.04%).*

---

## Panduan Instalasi & Penggunaan

### 1. Prasyarat
Pastikan komputer Anda sudah terinstal **Python 3.10** atau versi yang lebih baru, serta **Git**.

### 2. Kloning Repositori
```bash
git clone https://github.com/USERNAME/REPOSITORY_NAME.git
cd REPOSITORY_NAME
```

### 3. Buat & Aktifkan Virtual Environment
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
* **macOS / Linux**:
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

### 4. Instal Dependensi
```bash
pip install -r requirements.txt
```

---

## Menjalankan Aplikasi

### Langkah Awal: Latih & Simpan Model ML
Jalankan skrip berikut untuk melatih model Random Forest (Baseline & PSO) menggunakan dataset `diabetes_data_upload.csv`. Skrip ini akan membuat folder `saved_models/` yang berisi file model ter-serialisasi (`.joblib`):
```bash
python train_and_save_model.py
```

### Langkah Kedua: Jalankan Server Web Flask
Nyalakan server lokal untuk membuka web antarmuka GlucoGuard AI:
```bash
python app.py
```
Setelah berjalan, buka browser Anda dan kunjungi: **`http://localhost:5000`**

---

## Detail Akun Demo (Default)
Untuk login pertama kali sebagai dokter pada sistem lokal, gunakan akun default berikut:
* **Nomor ID Dokter**: `DOC001`
* **Password**: `admin123`

*(Anda juga bisa mendaftarkan akun dokter baru melalui tombol **Daftar** di aplikasi).*

---

## Disclaimer Medis
Hasil prediksi GlucoGuard AI ini merupakan hasil komputasi model Machine Learning dan bersifat sebagai alat penapisan (*screening*) awal. Hasil prediksi **bukan merupakan diagnosis klinis resmi**. Dokter disarankan untuk melakukan konfirmasi lebih lanjut melalui tes laboratorium darah (HbA1c, GDP) sebelum menentukan diagnosis akhir pasien.
