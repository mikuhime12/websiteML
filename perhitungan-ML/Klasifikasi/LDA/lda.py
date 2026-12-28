"""
Klasifikasi dengan Linear Discriminant Analysis (LDA)
pip install pandas matplotlib scikit-learn
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 1. Data
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("seleksi", SelectKBest(f_classif)),
    ("model", LinearDiscriminantAnalysis()),
])

# 3. Eksperimen parameter
k = [5, 8, 10]
param_grid = [
    {"seleksi__k": k, "model__solver": ["svd"]},
    {"seleksi__k": k, "model__solver": ["lsqr", "eigen"],
     "model__shrinkage": [None, "auto", 0.1, 0.5]},
]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(pipeline, param_grid, cv=cv, scoring="f1_macro")
grid.fit(X_train, y_train)
model = grid.best_estimator_

# 4. Evaluasi
y_pred = model.predict(X_test)
print("Parameter terbaik:", grid.best_params_)
print(f"F1 cross-validation: {grid.best_score_:.4f}")
print(f"Akurasi uji        : {accuracy_score(y_test, y_pred):.4f}\n")
print(classification_report(y_test, y_pred, target_names=data.target_names))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=data.target_names, cmap="Blues"
)
plt.title("Confusion Matrix LDA")
plt.savefig("confusion_matrix_lda.png", dpi=120)
plt.show()   # tutup jendela grafik untuk lanjut ke input

# 5. Input data baru lewat terminal
fitur = X.columns[model.named_steps["seleksi"].get_support()]

while True:
    print("\n=== Input data baru ===")
    baris = X_train.median().to_dict()
    for nama in fitur:
        while True:
            teks = input(f"{nama} ({X_train[nama].min():g} - "
                         f"{X_train[nama].max():g}): ")
            try:
                baris[nama] = float(teks.strip().replace(",", "."))
                break
            except ValueError:
                print("  Harus berupa angka.")

    data_baru = pd.DataFrame([baris], columns=X.columns)
    kelas = model.predict(data_baru)[0]
    peluang = model.predict_proba(data_baru)[0][kelas]
    print(f"Prediksi: {data.target_names[kelas]} ({peluang:.2%})")

    if input("Input lagi? (y/n): ").strip().lower() != "y":
        break