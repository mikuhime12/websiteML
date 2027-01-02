"""Latih semua model. Satu file per algoritma, jadi satu yang rusak tidak mengganggu yang lain."""
import json, os
from pathlib import Path
import joblib, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / "dataset_harga_rumah.csv")
X = df.drop(columns="harga_rumah_juta_rupiah")
harga = df["harga_rumah_juta_rupiah"]
batas = float(os.getenv("BATAS_MAHAL_JUTA") or harga.median())
kelas = (harga > batas).map({True: "Mahal", False: "Murah"})
pakai = lambda m: make_pipeline(StandardScaler(), m)

REGRESI = {
    "linear": LinearRegression(),
    "ridge": pakai(Ridge(alpha=1.0)),
    "lasso": pakai(Lasso(alpha=0.001, max_iter=10000)),
    "random_forest": RandomForestRegressor(n_estimators=300, max_features=0.5, random_state=42),
}
KLASIFIKASI = {
    "knn": GridSearchCV(pakai(KNeighborsClassifier()), {
        "kneighborsclassifier__n_neighbors": range(1, 21),
        "kneighborsclassifier__weights": ["uniform", "distance"],
        "kneighborsclassifier__p": [1, 2]}, cv=5),
    "logistic": pakai(LogisticRegression(max_iter=1000)),
    "decision_tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "svm": pakai(SVC()),
}
(HERE / "models").mkdir(exist_ok=True)
metrik = {"batas_mahal_juta": batas}
for daftar, y, regresi in ((REGRESI, harga, True), (KLASIFIKASI, kelas, False)):
    a, b, c, d = train_test_split(X, y, test_size=0.2, random_state=42, stratify=None if regresi else y)
    for nama, model in daftar.items():
        p = model.fit(a, c).predict(b)
        metrik[nama] = (f"R² {r2_score(d, p):.3f}, MAE {mean_absolute_error(d, p):.1f} juta, RMSE {mean_squared_error(d, p) ** 0.5:.1f} juta" if regresi
                        else f"akurasi {accuracy_score(d, p):.1%}")
        joblib.dump(model, HERE / "models" / f"{nama}.joblib")
        print(nama, metrik[nama])
(HERE / "models" / "metrik.json").write_text(json.dumps(metrik), encoding="utf-8")
