# Tugas Regresi Random Forest - Prediksi Harga Rumah
# Library: numpy, pandas, matplotlib, seaborn, scikit-learn
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------
# 1. Baca data CSV
# ---------------------------------------------------------------
# Struktur folder: websiteML/DataSet/dataset_harga_rumah.csv
#                  websiteML/perhitunganML/regresi/regresi_random_forest.py
base = Path(__file__).resolve().parents[2]
df = pd.read_csv(base / "DataSet" / "dataset_harga_rumah.csv")

# ---------------------------------------------------------------
# 2. Tentukan fitur (X) dan target (y)
# ---------------------------------------------------------------
fitur = [
    "luas_tanah_m2",
    "luas_bangunan_m2",
    "jumlah_kamar",
    "jumlah_kamar_mandi",
    "umur_bangunan_tahun",
    "jarak_pusat_kota_km",
    "jumlah_lantai",
    "skor_fasilitas",
]
target = "harga_rumah_juta_rupiah"

X = df[fitur]
y = df[target]

# ---------------------------------------------------------------
# 3. Bagi data latih (80%) dan data uji (20%)
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------------------------------------
# 4. Latih model Random Forest Regressor
#    n_estimators     : jumlah pohon keputusan
#    max_depth        : kedalaman maksimal tiap pohon (None = tanpa batas)
#    min_samples_leaf : jumlah data minimal di tiap daun pohon
#    random_state     : agar hasil selalu sama setiap dijalankan
# ---------------------------------------------------------------
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=None,
    min_samples_leaf=1,
    random_state=42,
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# ---------------------------------------------------------------
# 5. Hitung skor, MAE, dan selisih
# ---------------------------------------------------------------
skor = r2_score(y_test, y_pred) * 100
mae = mean_absolute_error(y_test, y_pred)

selisih = y_test.values - y_pred            # harga asli - harga prediksi
selisih_abs = np.abs(selisih)

# Tingkat kepentingan tiap fitur
pentingnya_fitur = (
    pd.Series(model.feature_importances_, index=fitur)
    .sort_values(ascending=False)
)

# ---------------------------------------------------------------
# 6. Tampilkan hasil
# ---------------------------------------------------------------
print("=" * 60)
print("HASIL MODEL RANDOM FOREST REGRESSION")
print("=" * 60)
print(f"Skor model                    : {skor:.2f}%")
print()
print(f"Mean Absolute Error (MAE)     : {mae:.2f} juta rupiah")
print()
print("Selisih harga asli dan prediksi (data uji):")
print(f"  Rata-rata selisih           : {selisih.mean():.2f} juta rupiah")
print(f"  Selisih terkecil            : {selisih_abs.min():.2f} juta rupiah")
print(f"  Selisih terbesar            : {selisih_abs.max():.2f} juta rupiah")
print()
print("Tingkat kepentingan fitur:")
for nama, nilai in pentingnya_fitur.items():
    print(f"  {nama:<22}: {nilai * 100:>6.2f}%")
print("=" * 60)

# ---------------------------------------------------------------
# 7. Grafik hasil dengan seaborn
# ---------------------------------------------------------------
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))

# Grafik 1: harga asli vs harga prediksi
sns.scatterplot(x=y_test.values, y=y_pred, ax=axes[0], s=60, alpha=0.8)
batas = [y.min(), y.max()]
axes[0].plot(batas, batas, "r--", label="Prediksi sempurna")
axes[0].set_title(f"Harga Asli vs Prediksi (Skor {skor:.2f}%)")
axes[0].set_xlabel("Harga Asli (juta rupiah)")
axes[0].set_ylabel("Harga Prediksi (juta rupiah)")
axes[0].legend()

# Grafik 2: sebaran selisih harga
sns.histplot(selisih, bins=15, kde=True, ax=axes[1])
axes[1].axvline(0, color="r", linestyle="--")
axes[1].set_title(f"Sebaran Selisih Harga (MAE {mae:.2f} juta)")
axes[1].set_xlabel("Selisih = Harga Asli - Harga Prediksi (juta rupiah)")
axes[1].set_ylabel("Jumlah data")

# Grafik 3: tingkat kepentingan fitur
sns.barplot(x=pentingnya_fitur.values * 100, y=pentingnya_fitur.index,
            ax=axes[2], color="steelblue")
axes[2].set_title("Tingkat Kepentingan Fitur")
axes[2].set_xlabel("Kepentingan (%)")
axes[2].set_ylabel("")

plt.tight_layout()
plt.savefig(Path(__file__).with_name("grafik_random_forest.png"), dpi=150)
plt.show()