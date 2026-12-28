"""
Klasifikasi harga rumah dengan KNN (K-Nearest Neighbors).
Dataset : dataset_harga_rumah.csv (300 baris, 8 fitur)
Target  : harga_rumah_juta_rupiah (kontinu) -> dibinning jadi 3 kelas:
          Murah  (< Rp700 jt), Sedang (Rp700-1100 jt), Mahal (> Rp1100 jt)
Metode  : StandardScaler (wajib, KNN berbasis jarak) + KNeighborsClassifier.
          GridSearchCV 5-fold (stratified) atas k=1..20, weights, p (1=Manhattan, 2=Euclid).
          Split train/test 80/20, stratify, random_state=42 (sama dgn eksperimen regresi).
Jalankan : python knn_klasifikasi_harga_rumah.py [path_csv]
"""
import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Cari dataset: argumen CLI dulu, lalu relatif terhadap lokasi script ini.
# Script ada di perhitungan-ML/Klasifikasi/knn/, dataset ada di DataSet/
# di root repo, jadi dari folder script harus naik 3 tingkat.
# Kandidat lain disertakan supaya script tetap jalan kalau foldernya
# dipindah (misalnya di Klasifikasi/ langsung) atau dijalankan dari root repo.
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

df = pd.read_csv(PATH)
df["kelas_harga"] = pd.cut(df["harga_rumah_juta_rupiah"],
                           bins=[-1, 700, 1100, float("inf")], labels=LABELS)
print("Distribusi kelas:", df["kelas_harga"].value_counts().to_dict())

X = df.drop(columns=["harga_rumah_juta_rupiah", "kelas_harga"])
y = df["kelas_harga"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

cv = StratifiedKFold(5, shuffle=True, random_state=42)
grid = GridSearchCV(
    make_pipeline(StandardScaler(), KNeighborsClassifier()),
    {"kneighborsclassifier__n_neighbors": range(1, 21),
     "kneighborsclassifier__weights": ["uniform", "distance"],
     "kneighborsclassifier__p": [1, 2]},
    cv=cv, scoring="accuracy")
grid.fit(X_train, y_train)
print("Parameter terbaik:", grid.best_params_)
print(f"Akurasi CV 5-fold: {grid.best_score_:.4f}")

pred = grid.best_estimator_.predict(X_test)
print(f"Akurasi test (60 data): {accuracy_score(y_test, pred):.4f}")
print(classification_report(y_test, pred, digits=3))
print("Confusion matrix [baris=asli, kolom=prediksi, urutan Murah/Sedang/Mahal]:")
print(confusion_matrix(y_test, pred, labels=LABELS))

pd.DataFrame(grid.cv_results_)[
    ["param_kneighborsclassifier__n_neighbors",
     "param_kneighborsclassifier__weights",
     "param_kneighborsclassifier__p",
     "mean_test_score", "std_test_score"]
].sort_values("mean_test_score", ascending=False).to_csv(
    SCRIPT_DIR / "hasil_grid_knn.csv", index=False)
print("Hasil grid tersimpan: hasil_grid_knn.csv (di folder yang sama dengan script)")
