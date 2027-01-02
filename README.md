# RumahKira

Butuh Node.js 20+ dan Python 3. Jalankan di dua terminal.

Terminal 1 (backend):

    cd backend
    npm install
    npm run migrate:up
    npm run admin -- admin@contoh.com admin GANTI_PASSWORD_KUAT
    npm start

Terminal 2 (frontend):

    cd frontend
    npm install
    npm start

Atau, setelah instalasi, jalankan keduanya dari folder utama dengan `npm run dev`.

Buka http://localhost:5173

## Persiapan ML (sebelum `npm run dev`)

    cd backend
    pip install -r ml/requirements.txt
    npm run train

## File .env
Salin `.env.example` menjadi `.env` di **backend/** dan di **frontend/**, lalu isi.

- backend/.env: PORT, SESSION_SECRET (wajib diganti), PYTHON_BIN, BATAS_MAHAL_JUTA
- frontend/.env: PORT, BACKEND_URL

Jika port backend diubah, sesuaikan BACKEND_URL. Notebook eksperimen ada di machineLearning/.

## Algoritma Machine Learning

Penjelasan lengkap, letak kode, dan status tiap algoritma ada di
[ALGORITMA.md](ALGORITMA.md). Ringkasnya:

- **Notebook eksperimen** (`machineLearning/`):
  - Klasifikasi (kelas Murah/Mahal): KNN (`KNeighborsClassifier`),
    Naive Bayes (`GaussianNB`), Random Forest (`RandomForestClassifier`)
  - Regresi (harga): Regresi Linear / Ridge, KNN Regressor
    (`KNeighborsRegressor`), Random Forest Regressor
    (`RandomForestRegressor`)
- **Model website** (`backend/ml/train.py`, dilatih dengan `npm run train`):
  - Regresi (harga): Linear, Ridge, Lasso, Random Forest Regressor
  - Klasifikasi (kelas Murah/Mahal): KNN, Logistic Regression,
    Decision Tree, SVM
  - Pilihan bawaan website: Regresi Linear dan KNN; admin bisa menggantinya
    dari halaman admin.
