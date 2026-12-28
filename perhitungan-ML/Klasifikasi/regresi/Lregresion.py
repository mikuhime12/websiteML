"""
Klasifikasi dengan Logistic Regression
Dataset: Breast Cancer Wisconsin (bawaan scikit-learn)
Kelas  : 0 = malignant (ganas), 1 = benign (jinak)

Instalasi: pip install pandas matplotlib scikit-learn joblib
"""

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             accuracy_score, classification_report,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 1. Memuat data
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

# Untuk data sendiri, ganti bagian di atas dengan:
# df = pd.read_csv("data.csv")
# X = df.drop(columns="target")   # fitur harus numerik
# y = df["target"]
# Sesuaikan juga "data.target_names" di bawah dengan nama kelas Anda.

# 2. Eksplorasi singkat
print("Ukuran data    :", X.shape)
print("Nilai kosong   :", X.isnull().sum().sum())
print("Jumlah per kelas:\n", y.value_counts(), sep="")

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

# 6. Evaluasi pada data uji
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print(f"\nAkurasi : {accuracy_score(y_test, y_pred):.4f}")
print(f"ROC AUC : {roc_auc_score(y_test, y_proba):.4f}")
print("\nLaporan klasifikasi:")
print(classification_report(y_test, y_pred, target_names=data.target_names))

# 7. Visualisasi
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=data.target_names, cmap="Blues", ax=axes[0]
)
axes[0].set_title("Confusion Matrix")

RocCurveDisplay.from_predictions(y_test, y_proba, ax=axes[1])
axes[1].plot([0, 1], [0, 1], "k--")
axes[1].set_title("Kurva ROC")

koef = pd.Series(model.named_steps["model"].coef_[0], index=X.columns)
teratas = koef.loc[koef.abs().sort_values().tail(10).index]
teratas.plot(kind="barh", ax=axes[2])
axes[2].set_title("10 Fitur Paling Berpengaruh")

plt.tight_layout()
plt.savefig("hasil_evaluasi.png", dpi=120)
plt.show()

# 8. Menyimpan model, lalu memprediksi data baru
joblib.dump(model, "model_logreg.pkl")
model_muat = joblib.load("model_logreg.pkl")

data_baru = X_test.iloc[[0]]   # contoh: satu baris data
hasil = model_muat.predict(data_baru)[0]
peluang = model_muat.predict_proba(data_baru)[0]

print("Prediksi data baru:", data.target_names[hasil])
print(f"Probabilitas      : {peluang.max():.2%}")