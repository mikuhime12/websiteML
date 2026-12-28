"""
Klasifikasi kelas harga rumah dengan Linear Discriminant Analysis (LDA).
Dataset : dataset_harga_rumah.csv (300 baris, 8 fitur)
Target  : harga_rumah_juta_rupiah (kontinu) -> dibinning jadi 3 kelas:
          Murah  (< Rp700 jt), Sedang (Rp700-1100 jt), Mahal (> Rp1100 jt)
          Definisi kelas, split, dan CV sama persis dengan KNN dan
          Logistic Regression supaya ketiga algoritma klasifikasi
          bisa dibandingkan secara adil.
Metode  : StandardScaler + SelectKBest + LinearDiscriminantAnalysis.
          GridSearchCV 5-fold (stratified) atas k, solver, dan shrinkage,
          scoring f1_macro. Split train/test 80/20, stratify, random_state=42.
Data baru untuk prediksi ditulis di kode (variabel data_baru di bawah),
bukan input terminal, supaya eksperimen bisa diulang dengan input yang sama.
Jalankan : python lda.py [path_csv]

Instalasi: pip install pandas matplotlib scikit-learn
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Cari dataset: argumen CLI dulu, lalu relatif terhadap lokasi script ini.
# Script ada di perhitungan-ML/Klasifikasi/LDA/, dataset ada di DataSet/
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

# 1. Data dan kelas harga (sama seperti KNN)
df = pd.read_csv(PATH)
df["kelas_harga"] = pd.cut(df["harga_rumah_juta_rupiah"],
                           bins=[-1, 700, 1100, float("inf")], labels=LABELS)
X = df.drop(columns=["harga_rumah_juta_rupiah", "kelas_harga"])
y = df["kelas_harga"]
print("Distribusi kelas:", y.value_counts().to_dict())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("seleksi", SelectKBest(f_classif)),
    ("model", LinearDiscriminantAnalysis()),
])

# 3. Eksperimen parameter (k maksimal 8, sejumlah fitur dataset)
k = [3, 5, 8]
param_grid = [
    {"seleksi__k": k, "model__solver": ["svd"]},
    {"seleksi__k": k, "model__solver": ["lsqr", "eigen"],
     "model__shrinkage": [None, "auto", 0.1, 0.5]},
]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(pipeline, param_grid, cv=cv, scoring="f1_macro")
grid.fit(X_train, y_train)
model = grid.best_estimator_

# Simpan semua hasil eksperimen parameter, seperti hasil_grid_knn.csv
hasil = pd.DataFrame(grid.cv_results_)
kolom_param = [c for c in hasil.columns if c.startswith("param_")]
hasil[kolom_param + ["mean_test_score", "std_test_score"]].sort_values(
    "mean_test_score", ascending=False).to_csv(
    SCRIPT_DIR / "hasil_grid_lda.csv", index=False)
print("Hasil grid tersimpan: hasil_grid_lda.csv "
      "(di folder yang sama dengan script)")

# 4. Evaluasi
y_pred = model.predict(X_test)
print("Parameter terbaik:", grid.best_params_)
print(f"F1 cross-validation: {grid.best_score_:.4f}")
print(f"Akurasi uji        : {accuracy_score(y_test, y_pred):.4f}\n")
print(classification_report(y_test, y_pred, labels=LABELS,
                            target_names=LABELS, digits=3, zero_division=0))

fitur_terpilih = X.columns[model.named_steps["seleksi"].get_support()]
print("Fitur terpilih:", list(fitur_terpilih))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, labels=LABELS, display_labels=LABELS, cmap="Blues"
)
plt.title("Confusion Matrix LDA")
plt.tight_layout()
plt.savefig(SCRIPT_DIR / "confusion_matrix_lda.png", dpi=120)
plt.close()
print("Grafik tersimpan: confusion_matrix_lda.png "
      "(di folder yang sama dengan script)")

# 5. Prediksi data baru dari kode (ganti nilainya untuk mencoba rumah lain)
# Nama dan urutan fitur harus sama persis dengan dataset; semua 8 fitur
# tetap diisi walaupun SelectKBest hanya memakai sebagian.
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

kelas = model.predict(data_baru)[0]
peluang = model.predict_proba(data_baru)[0]
print("\nPrediksi data baru:", kelas)
for nama_kelas, p in zip(model.classes_, peluang):
    print(f"  Probabilitas {nama_kelas:<6}: {p:.2%}")
