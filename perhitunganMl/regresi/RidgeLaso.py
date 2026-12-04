# Tugas Regresi Ridge dan Lasso - Prediksi Harga Rumah
# Library: numpy, pandas, matplotlib, seaborn, scikit-learn
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------
# 1. Baca data CSV
# ---------------------------------------------------------------
# Struktur folder: websiteML/DataSet/dataset_harga_rumah.csv
#                  websiteML/perhitunganML/regresi/regresi_ridge_lasso.py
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
# 4. Siapkan model Ridge dan Lasso
#    - StandardScaler: menyamakan skala fitur (wajib untuk Ridge/Lasso)
#    - RidgeCV / LassoCV: mencari nilai alpha terbaik secara otomatis
#      memakai validasi silang 5 lipatan pada data latih
# ---------------------------------------------------------------
daftar_alpha = np.logspace(-2, 2, 50)   # alpha dari 0.01 sampai 100

model_dict = {
    "Ridge": make_pipeline(
        StandardScaler(), RidgeCV(alphas=daftar_alpha, cv=5)
    ),
    "Lasso": make_pipeline(
        StandardScaler(), LassoCV(alphas=daftar_alpha, cv=5, max_iter=10000)
    ),
}

# ---------------------------------------------------------------
# 5. Latih model, prediksi, dan hitung hasilnya
# ---------------------------------------------------------------
hasil = {}
for nama, model in model_dict.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    selisih = y_test.values - y_pred            # harga asli - harga prediksi

    regresor = model[-1]
    hasil[nama] = {
        "y_pred": y_pred,
        "selisih": selisih,
        "skor": r2_score(y_test, y_pred) * 100,
        "mae": mean_absolute_error(y_test, y_pred),
        "alpha": regresor.alpha_,
    }
    if nama == "Lasso":
        hasil[nama]["fitur_dibuang"] = [
            f for f, k in zip(fitur, regresor.coef_) if k == 0
        ]

# ---------------------------------------------------------------
# 6. Tampilkan hasil
# ---------------------------------------------------------------
for nama, h in hasil.items():
    selisih = h["selisih"]
    print("=" * 60)
    print(f"HASIL MODEL REGRESI {nama.upper()}")
    print("=" * 60)
    print(f"Alpha terbaik                 : {h['alpha']:.4f}")
    print(f"Skor model                    : {h['skor']:.2f}%")
    print()
    print(f"Mean Absolute Error (MAE)     : {h['mae']:.2f} juta rupiah")
    print()
    print("Selisih harga asli dan prediksi (data uji):")
    print(f"  Rata-rata selisih           : {selisih.mean():.2f} juta rupiah")
    print(f"  Selisih terkecil            : {np.abs(selisih).min():.2f} juta rupiah")
    print(f"  Selisih terbesar            : {np.abs(selisih).max():.2f} juta rupiah")
    if nama == "Lasso":
        dibuang = h["fitur_dibuang"]
        print()
        print("Fitur yang dibuang Lasso      :",
              ", ".join(dibuang) if dibuang else "tidak ada")
    print()

# Perbandingan singkat kedua model
print("=" * 60)
print("PERBANDINGAN")
print("=" * 60)
perbandingan = pd.DataFrame({
    "Model": list(hasil.keys()),
    "Skor (%)": [round(h["skor"], 2) for h in hasil.values()],
    "MAE (juta)": [round(h["mae"], 2) for h in hasil.values()],
})
print(perbandingan.to_string(index=False))
print("=" * 60)

# ---------------------------------------------------------------
# 7. Grafik hasil dengan seaborn
#    Baris atas : harga asli vs prediksi
#    Baris bawah: sebaran selisih harga
# ---------------------------------------------------------------
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
batas = [y.min(), y.max()]

for kolom, (nama, h) in enumerate(hasil.items()):
    ax = axes[0, kolom]
    sns.scatterplot(x=y_test.values, y=h["y_pred"], ax=ax, s=60, alpha=0.8)
    ax.plot(batas, batas, "r--", label="Prediksi sempurna")
    ax.set_title(f"{nama}: Harga Asli vs Prediksi (Skor {h['skor']:.2f}%)")
    ax.set_xlabel("Harga Asli (juta rupiah)")
    ax.set_ylabel("Harga Prediksi (juta rupiah)")
    ax.legend()

    ax = axes[1, kolom]
    sns.histplot(h["selisih"], bins=15, kde=True, ax=ax)
    ax.axvline(0, color="r", linestyle="--")
    ax.set_title(f"{nama}: Sebaran Selisih (MAE {h['mae']:.2f} juta)")
    ax.set_xlabel("Selisih = Harga Asli - Harga Prediksi (juta rupiah)")
    ax.set_ylabel("Jumlah data")

plt.tight_layout()
plt.savefig(Path(__file__).with_name("grafik_ridge_lasso.png"), dpi=150)
plt.show()