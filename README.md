# RumahKira

Butuh Node.js 20+ dan Python 3. Jalankan di dua terminal.

Terminal 1 (backend):

    cd backend
    npm install
    npm run migrate:up
    npm run admin -- admin@contoh.com admin passwordKuat123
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

Jika port backend diubah, sesuaikan BACKEND_URL. Skrip riset asli ada di riset-ml/.

Machine Learning Metode :
 - Metode Klasifikasi :
   - Algoritma yang digunakan :
      - KNN (KNeighborsClassifier)
      - Naive Bayes (GaussianNB)
      - Random Forest (RandomForestClassifier)
  

 - Metode Regresi
    - Algoritma yang digunakan :
        - Linear Regression / Ridge
        - KNN Regressor (KNeighborsRegressor)
        - Random Forest Regressor (RandomForestRegressor)