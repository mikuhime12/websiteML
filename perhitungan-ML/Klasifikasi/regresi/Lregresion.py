"""
Klasifikasi kelas harga rumah dengan Logistic Regression.
Dataset : dataset_harga_rumah.csv (300 baris, 8 fitur)
Target  : harga_rumah_juta_rupiah (kontinu) -> dibinning jadi 3 kelas:
          Murah  (< Rp700 jt), Sedang (Rp700-1100 jt), Mahal (> Rp1100 jt)
          Definisi kelas, split, dan CV sama persis dengan KNN dan LDA
          supaya ketiga algoritma klasifikasi bisa dibandingkan secara adil.
Metode  : StandardScaler + LogisticRegression.
          GridSearchCV 5-fold (stratified) atas C dan class_weight,
          scoring f1_macro. Split train/test 80/20, stratify, random_state=42.
Data baru untuk prediksi ditulis di kode (variabel data_baru di bawah),
bukan input terminal, supaya eksperimen bisa diulang dengan input yang sama.
Jalankan : python Lregresion.py [path_csv]

Instalasi: pip install pandas matplotlib scikit-learn joblib
"""

import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize

# Cari dataset: argumen CLI dulu, lalu relatif terhadap lokasi script ini.
# Script ada di perhitungan-ML/Klasifikasi/regresi/, dataset ada di DataSet/
# di root repo, jadi dari folder script harus naik 3 tingkat.
SCRIPT_DIR = Path(__file__).resolve().parent
if len(sys.argv) > 1:
    PATH = Path(sys.argv[1])
else:
    KANDIDAT = [
        SCRIPT_DIR.parents[2] / "DataSet" / "dataset_harga_rumah.csv",
        SCRIPT_DIR.parents[1] / "DataSet" / "dataset_harga_rumah.csv",
        SCRIPT_DIR.parent / "DataSet" / "dataset_harga_rumah.csv",
        SCRIPT_DIR / "dataset_harga_rumah.csv",
        Path("DataSet") / "dataset_harga_rumah.csv",
        Path("dataset_harga_rumah.csv"),
    ]
    PATH = next((p for p in KANDIDAT if p.exists()), KANDIDAT[0])
LABELS = ["Murah", "Sedang", "Mahal"]

# 1. Memuat data dan membuat kelas harga (sama seperti KNN)
df = pd.read_csv(PATH)
df["kelas_harga"] = pd.cut(df["harga_rumah_juta_rupiah"],
                           bins=[-1, 700, 1100, float("inf")], labels=LABELS)
X = df.drop(columns=["harga_rumah_juta_rupiah", "kelas_harga"])
y = df["kelas_harga"]

# 2. Eksplorasi singkat
print("Ukuran data    :", X.shape)
print("Nilai kosong   :", X.isnull().sum().sum())
print("Distribusi kelas:", y.value_counts().to_dict())

# 3. Membagi data latih (80%) dan data uji (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Pipeline: standarisasi + model
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=5000)),
])

# 5. Mencari parameter terbaik dengan cross-validation
param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__class_weight": [None, "balanced"],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(pipeline, param_grid, cv=cv, scoring="f1_macro")
grid.fit(X_train, y_train)
model = grid.best_estimator_

print("\nParameter terbaik:", grid.best_params_)
print(f"Skor F1 (CV)     : {grid.best_score_:.4f}")

# Simpan semua hasil eksperimen parameter, seperti hasil_grid_knn.csv
pd.DataFrame(grid.cv_results_)[
    ["param_model__C", "param_model__class_weight",
     "mean_test_score", "std_test_score"]
].sort_values("mean_test_score", ascending=False).to_csv(
    SCRIPT_DIR / "hasil_grid_logistic_regression.csv", index=False)
print("Hasil grid tersimpan: hasil_grid_logistic_regression.csv "
      "(di folder yang sama dengan script)")

# 6. Evaluasi pada data uji
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)
# Urutan kolom predict_proba mengikuti model.classes_, samakan ke LABELS
urutan = [list(model.classes_).index(kelas) for kelas in LABELS]
y_proba = y_proba[:, urutan]
roc_auc = roc_auc_score(label_binarize(y_test, classes=LABELS), y_proba,
                        average="macro", multi_class="ovr")

print(f"\nAkurasi : {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC AUC (macro, one-vs-rest): {roc_auc:.4f}")
print("\nLaporan klasifikasi:")
print(classification_report(y_test, y_pred, labels=LABELS,
                            target_names=LABELS, digits=3, zero_division=0))

# 7. Visualisasi: confusion matrix + pengaruh fitur
# Koefisien berbentuk (3 kelas x 8 fitur); pengaruh fitur dirata-rata
# dari nilai mutlak koefisien ketiga kelas.
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, labels=LABELS, display_labels=LABELS,
    cmap="Blues", ax=axes[0]
)
axes[0].set_title("Confusion Matrix Logistic Regression")

koef = pd.DataFrame(model.named_steps["model"].coef_,
                    index=model.classes_, columns=X.columns)
pengaruh = koef.abs().mean().sort_values()
pengaruh.plot(kind="barh", ax=axes[1])
axes[1].set_title("Pengaruh Fitur (rata-rata |koefisien| 3 kelas)")
axes[1].set_xlabel("|koefisien| rata-rata")

plt.tight_layout()
plt.savefig(SCRIPT_DIR / "hasil_evaluasi_logistic_regression.png", dpi=120)
plt.close()
print("Grafik tersimpan: hasil_evaluasi_logistic_regression.png "
      "(di folder yang sama dengan script)")

# 8. Menyimpan model, lalu memprediksi data baru dari kode
joblib.dump(model, SCRIPT_DIR / "model_logreg.pkl")
model_muat = joblib.load(SCRIPT_DIR / "model_logreg.pkl")

# Ganti nilai di bawah ini untuk mencoba rumah lain.
# Nama dan urutan fitur harus sama persis dengan dataset.
data_baru = pd.DataFrame([{
    "luas_tanah_m2": 120,
    "luas_bangunan_m2": 90,
    "jumlah_kamar": 3,
    "jumlah_kamar_mandi": 2,
    "umur_bangunan_tahun": 5,
    "jarak_pusat_kota_km": 8.5,
    "jumlah_lantai": 2,
    "skor_fasilitas": 7,
}], columns=X.columns)

hasil = model_muat.predict(data_baru)[0]
peluang = model_muat.predict_proba(data_baru)[0]
print("\nPrediksi data baru:", hasil)
for kelas, p in zip(model_muat.classes_, peluang):
    print(f"  Probabilitas {kelas:<6}: {p:.2%}")
