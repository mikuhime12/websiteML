# Algoritma Machine Learning — RumahKira (websiteML)

Dokumen ini menandai algoritma yang dikerjakan di proyek ini, letak kodenya, dan
statusnya. Ada dua kelompok yang harus dibedakan:

1. **Notebook eksperimen** di `machineLearning/` — algoritma yang direncanakan
   untuk dikerjakan per notebook.
2. **Model website** di `backend/ml/train.py` — algoritma yang benar-benar
   dilatih dan dipakai website saat ini.

Keduanya memakai dataset yang sama, tetapi daftar algoritmanya **tidak sama
persis**. Perbedaannya ditandai apa adanya di bagian
[Perbedaan notebook dan backend](#perbedaan-notebook-dan-backend).

## Dataset dan target

- File dataset: `machineLearning/DataSet/dataset_harga_rumah.csv`
  (salinan untuk backend: `backend/ml/dataset_harga_rumah.csv`)
- Jumlah data: **300 baris**
- Fitur (8): `luas_tanah_m2`, `luas_bangunan_m2`, `jumlah_kamar`,
  `jumlah_kamar_mandi`, `umur_bangunan_tahun`, `jarak_pusat_kota_km`,
  `jumlah_lantai`, `skor_fasilitas`
- Target regresi: `harga_rumah_juta_rupiah` (angka, satuan juta rupiah)
- Target klasifikasi di backend: kelas **`Murah`** / **`Mahal`**, dibuat dari
  harga dengan batas `BATAS_MAHAL_JUTA`; jika variabel itu tidak diisi, batasnya
  median harga dataset, yaitu **874,4 juta** (150 data `Murah`, 150 data
  `Mahal`). Harga di atas batas = `Mahal`, selain itu = `Murah`.

Supaya hasil notebook klasifikasi bisa dibandingkan dengan backend dan antar
notebook, pakai definisi label, fitur, dan urutan fitur yang sama persis.

## Notebook eksperimen (`machineLearning/`)

| Metode | Algoritma | Kelas scikit-learn | File notebook | Target | Status di zip |
| --- | --- | --- | --- | --- | --- |
| Klasifikasi | KNN | `KNeighborsClassifier` | `machineLearning/MetodeKlasifikasi/KNN.ipynb` | Kelas `Murah`/`Mahal` | Baru berisi sel markdown penanda bagian, belum ada sel kode |
| Klasifikasi | Naive Bayes | `GaussianNB` | `machineLearning/MetodeKlasifikasi/NaiveBayes.ipynb` | Kelas `Murah`/`Mahal` | File kosong (0 byte), belum ada kode |
| Klasifikasi | Random Forest | `RandomForestClassifier` | `machineLearning/MetodeKlasifikasi/RandomForest.ipynb` | Kelas `Murah`/`Mahal` | File kosong (0 byte), belum ada kode |
| Regresi | Regresi Linear / Ridge | `LinearRegression` / `Ridge` | `machineLearning/MetodeRegresi/RegresiLinear.ipynb` | Harga (juta rupiah) | Selesai: kode lengkap dan sudah dijalankan (MAE 72,91 juta, R² 0,9307) |
| Regresi | KNN Regressor | `KNeighborsRegressor` | `machineLearning/MetodeRegresi/KnnRegresor.ipynb` | Harga (juta rupiah) | File kosong (0 byte), belum ada kode |
| Regresi | Random Forest Regressor | `RandomForestRegressor` | `machineLearning/MetodeRegresi/RandomForestRegresor.ipynb` | Harga (juta rupiah) | Selesai: kode lengkap dan sudah dijalankan (MAE 84,85 juta, R² 0,9040) |

Setiap notebook ditandai dengan sel markdown per tahap pengerjaan, disesuaikan
dengan algoritmanya:

- **Klasifikasi** (KNN, Naive Bayes, Random Forest): membaca data → membuat
  label kelas → membagi data latih/uji → persiapan fitur sesuai algoritma →
  melatih model → evaluasi (akurasi, *classification report*, *confusion
  matrix*) → visualisasi → pencarian parameter terbaik → prediksi data baru →
  kesimpulan.
- **Regresi** (Linear/Ridge, KNN Regressor, Random Forest Regressor): membaca
  data → menentukan fitur dan target harga → membagi data latih/uji →
  persiapan fitur sesuai algoritma → melatih model → evaluasi (MAE, RMSE,
  R²) → visualisasi harga aktual vs prediksi → pencarian parameter terbaik →
  prediksi harga data baru → kesimpulan.

Catatan persiapan fitur per algoritma:

- **KNN** (klasifikasi dan regresi) dan **Ridge**: perlu *feature scaling*
  (`StandardScaler`), karena jarak dan penalti koefisien peka terhadap skala.
  Scaler harus dipasang hanya pada data latih, idealnya di dalam `Pipeline`.
- **Naive Bayes (`GaussianNB`)** dan **Random Forest** (klasifikasi dan
  regresi): tidak wajib *scaling*.
- **Regresi Linear biasa**: tidak wajib *scaling*; scaling dipakai saat
  membandingkannya dengan Ridge.

## Model website (`backend/ml/train.py`)

Algoritma berikut sudah ada kodenya dan dilatih dengan perintah
`npm run train` dari folder `backend/`. Hasil latih disimpan per algoritma
sebagai `backend/ml/models/<nama>.joblib`, dan metriknya ditulis ke
`backend/ml/models/metrik.json`. File model dan metrik itu **sudah
disertakan** di paket website terintegrasi ini (hasil pelatihan dari dataset
yang sama); jalankan ulang `npm run train` bila versi scikit-learn berbeda.
Metrik data uji hasil pelatihan: Regresi Linear R² 0,931, MAE 72,9 juta,
RMSE 90,1 juta; Random Forest Regressor R² 0,904, MAE 84,9 juta,
RMSE 106,1 juta.

Pembagian data untuk semua model backend: **80% latih / 20% uji**,
`random_state=42`; khusus klasifikasi memakai `stratify` agar proporsi kelas
di data latih dan uji sama.

### Regresi — memprediksi harga (juta rupiah)

| Kunci model | Algoritma | Kode | Scaling | Metrik |
| --- | --- | --- | --- | --- |
| `linear` | Regresi Linear | `LinearRegression()` | Tidak | R², MAE |
| `ridge` | Ridge | `Ridge(alpha=1.0)` | `StandardScaler` | R², MAE |
| `lasso` | Lasso | `Lasso(alpha=0.001, max_iter=10000)` | `StandardScaler` | R², MAE |
| `random_forest` | Random Forest Regressor | `RandomForestRegressor(n_estimators=300, max_features=0.5, random_state=42)` | Tidak | R², MAE |

### Klasifikasi — memprediksi kelas `Murah` / `Mahal`

| Kunci model | Algoritma | Kode | Scaling | Metrik |
| --- | --- | --- | --- | --- |
| `knn` | KNN | `KNeighborsClassifier()` dicari parameternya dengan `GridSearchCV` (`n_neighbors` 1–20, `weights` `uniform`/`distance`, `p` 1/2, CV 5-fold) | `StandardScaler` | Akurasi |
| `logistic` | Logistic Regression | `LogisticRegression(max_iter=1000)` | `StandardScaler` | Akurasi |
| `decision_tree` | Decision Tree | `DecisionTreeClassifier(max_depth=5, random_state=42)` | Tidak | Akurasi |
| `svm` | SVM | `SVC()` | `StandardScaler` | Akurasi |

### Letak kode algoritma di website

| Bagian | File | Penanda di kode |
| --- | --- | --- |
| Definisi dan pelatihan semua model | `backend/ml/train.py` | Kamus `REGRESI` dan `KLASIFIKASI` |
| Prediksi memakai model terlatih | `backend/ml/predict.py` | Memuat `models/<nama>.joblib`, menyusun input mengikuti `model.feature_names_in_` |
| Daftar algoritma yang boleh dipilih admin | `backend/server.js` | Konstanta `ALGO` (`regresi` dan `klasifikasi`) |
| Pilihan bawaan website | `backend/server.js` | `pilihan = { regresi: 'linear', klasifikasi: 'knn' }`, bisa diganti admin dan disimpan di `backend/data/pilihan.json` |
| Pemanggilan ML dari API | `backend/server.js` | Fungsi `panggilML(...)`, dipakai `POST /api/predict` dan `POST /api/admin/ml/test` |
| Tampilan pilihan dan tes semua model | `frontend/public/admin.html` | Bagian “Algoritma untuk pengguna” dan “Tes semua model” |

Alur prediksinya: pengguna mengisi 8 fitur → `POST /api/predict` selalu
menjalankan **Regresi Linear dan Random Forest Regressor** (keduanya metode
regresi harga, bukan klasifikasi) plus satu model klasifikasi terpilih untuk
kategori `Murah`/`Mahal` → kedua harga prediksi regresi ditampilkan berdua
di website beserta metrik evaluasinya, dan bisa diunduh sebagai PDF setelah
login. Pilihan regresi admin menentukan harga utama; halaman admin juga bisa
mengetes semua model.

## Perbedaan notebook dan backend

Supaya tidak salah klaim, statusnya dibedakan seperti ini:

- **Ada di notebook/README, belum ada di backend:** Naive Bayes
  (`GaussianNB`), Random Forest Classifier (`RandomForestClassifier`), dan
  KNN Regressor (`KNeighborsRegressor`).
- **Ada di backend, belum ada notebooknya:** Lasso, Logistic Regression,
  Decision Tree, dan SVM.
- **Ada di keduanya:** KNN klasifikasi, Regresi Linear/Ridge, dan Random
  Forest Regressor. Notebook Regresi Linear/Ridge dan Random Forest
  Regressor sudah selesai dikerjakan dan dijalankan; notebook KNN
  klasifikasi masih berupa kerangka markdown.

Jadi, untuk laporan: algoritma website yang sudah terimplementasi adalah
**Linear, Ridge, Lasso, Random Forest Regressor, KNN, Logistic Regression,
Decision Tree, dan SVM**. Naive Bayes, Random Forest Classifier, dan KNN
Regressor baru sebatas rencana notebook sampai kodenya benar-benar dibuat
dan, bila akan dipakai website, ditambahkan ke `backend/ml/train.py` dan
konstanta `ALGO` di `backend/server.js`.
