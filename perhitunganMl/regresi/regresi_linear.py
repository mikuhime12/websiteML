from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

base = Path(__file__).resolve().parents[2]
df = pd.read_csv( base /"DataSet"/"dataset_harga_rumah.csv")

atribut =  [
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

x = df[atribut]
y = df[target]

#proses training
x_train, x_test, y_train,y_test = train_test_split(
    x,y, test_size=0.2, random_state=42 
)

#latih model
model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

skor = r2_score(y_test, y_pred) * 100
mae = mean_absolute_error(y_test, y_pred)

selisih = y_test.values - y_pred
selisih_abs = np.abs(selisih)


#menampilkan hasil
print("=" * 60)
print("HASIL MODEL REGRESI LINEAR")
print("=" * 60)
print(f"Skor model                    : {skor:.2f}%")
print()
print(f"Mean Absolute Error (MAE)     : {mae:.2f} juta rupiah")
print()
print("Selisih harga asli dan prediksi (data uji):")
print(f"  Rata-rata selisih           : {selisih.mean():.2f} juta rupiah")
print(f"  Selisih terkecil            : {selisih_abs.min():.2f} juta rupiah")
print(f"  Selisih terbesar            : {selisih_abs.max():.2f} juta rupiah")
print("=" * 60)

#grafik
sns.set_theme(style="darkgrid")
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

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

plt.tight_layout()
plt.savefig(Path(__file__).with_name("grafik_regresi.png"), dpi=150)
plt.show()
