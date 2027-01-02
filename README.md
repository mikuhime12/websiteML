# RumahKira (websiteML) — Website Prediksi Harga Rumah + Machine Learning

Website ini sudah terintegrasi dengan machine learning di `backend/ml/`.
Pengguna mengisi 8 fitur rumah, lalu website menampilkan **dua hasil regresi
harga** sekaligus:

- **Harga prediksi Regresi Linear** (`LinearRegression`)
- **Harga prediksi Random Forest Regressor** (`RandomForestRegressor`)

Keduanya adalah metode **regresi** (memprediksi angka harga dalam juta
rupiah), bukan klasifikasi. Di bawahnya website juga menampilkan kategori
`Murah`/`Mahal` dari model klasifikasi terpilih (bawaan: KNN). Admin dapat
mengganti algoritma utama dan mengetes semua model dari halaman `/admin`.

Notebook eksperimen ada di `machineLearning/` (Regresi Linear dan Random
Forest Regressor sudah lengkap dan dijalankan). Rincian algoritma, metrik,
dan statusnya ada di [ALGORITMA.md](ALGORITMA.md).

## Cara menjalankan (Windows)

Syarat: Node.js dan Python 3 sudah terpasang.

```bat
:: 1. Pasang dependensi Python (machine learning)
pip install -r backend\ml\requirements.txt

:: 2. Pasang dependensi Node
cd backend && npm install && cd ..
cd frontend && npm install && cd ..

:: 3. Buat file .env dari contoh, lalu ganti SESSION_SECRET di backend\.env
copy backend\.env.example backend\.env
copy frontend\.env.example frontend\.env

:: 4. Latih model (menghasilkan backend\ml\models\*.joblib + metrik.json)
cd backend
npm run train
npm run migrate:up
npm run admin -- email@kamu.com username passwordkamu
cd ..

:: 5. Jalankan backend + frontend sekaligus
npm run dev
```

Lalu buka <http://localhost:5173>. Backend berjalan di port 3000, frontend
di port 5173 dan meneruskan `/api` ke backend.

Catatan:

- File model terlatih (`backend/ml/models/`) sudah disertakan di paket ini,
  jadi langkah `npm run train` boleh dilewati bila versi scikit-learn sama.
  Bila muncul error saat memuat model, jalankan ulang `npm run train`.
- Bila perintah `python` di Windows mengarah ke Microsoft Store, isi
  `PYTHON_BIN` di `backend/.env` dengan path `python.exe` yang benar.
- Jangan commit file `.env` dan `backend/data/app.db` ke GitHub.

## Struktur singkat

| Bagian | Isi |
| --- | --- |
| `frontend/public/` | Halaman website (form, hasil dua regresi, admin) |
| `backend/server.js` | API, termasuk `POST /api/predict` |
| `backend/ml/train.py` | Pelatihan semua model dari dataset |
| `backend/ml/predict.py` | Prediksi memakai model terlatih |
| `backend/ml/models/` | Model `.joblib` + `metrik.json` hasil pelatihan |
| `machineLearning/` | Notebook eksperimen per algoritma |
