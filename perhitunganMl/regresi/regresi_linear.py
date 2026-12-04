# Tugas Regresi Linear + Klasifikasi Kategori Harga Rumah
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------
# 1. Baca data CSV
# ---------------------------------------------------------------
# Struktur folder: websiteML/DataSet/dataset_harga_rumah.csv
#                  websiteML/perhitunganML/regresi/regresi_linear.py
base = Path(__file__).resolve().parents[2]
df = pd.read_csv(base / "DataSet" / "dataset_harga_rumah.csv")

print("5 data pertama:")
print(df.head(), "\n")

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
# 4. Latih model Regresi Linear
# ---------------------------------------------------------------
lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred = lr.predict(X_test)

print("=== HASIL REGRESI LINEAR ===")
print("Intercept (a) :", round(lr.intercept_, 4))
for nama, koef in zip(fitur, lr.coef_):
    print(f"Koefisien {nama:<22}: {koef:.4f}")
print("MAE            :", round(mean_absolute_error(y_test, y_pred), 2), "juta")
print("R2 Score       :", round(r2_score(y_test, y_pred), 4), "\n")

# ---------------------------------------------------------------
# 5. Ubah hasil regresi menjadi KLASIFIKASI
#    Harga dibagi 3 kategori memakai batas persentil data latih:
#    Murah (<= 33%), Sedang (33% - 67%), Mahal (> 67%)
# ---------------------------------------------------------------
batas_bawah, batas_atas = np.percentile(y_train, [33.3, 66.7])
label = ["Murah", "Sedang", "Mahal"]


def kategori_harga(harga):
    """Ubah nilai harga (juta rupiah) menjadi kategori."""
    return pd.cut(
        harga,
        bins=[-np.inf, batas_bawah, batas_atas, np.inf],
        labels=label,
    )


print(f"Batas kategori: Murah <= {batas_bawah:.1f} juta | "
      f"Sedang <= {batas_atas:.1f} juta | Mahal > {batas_atas:.1f} juta\n")

kelas_asli = kategori_harga(y_test)
kelas_prediksi = kategori_harga(y_pred)

# ---------------------------------------------------------------
# 6. Evaluasi klasifikasi
# ---------------------------------------------------------------
print("=== HASIL KLASIFIKASI ===")
print(f"Akurasi : {accuracy_score(kelas_asli, kelas_prediksi) * 100:.2f}%\n")

print("Confusion Matrix (baris = asli, kolom = prediksi):")
cm = confusion_matrix(kelas_asli, kelas_prediksi, labels=label)
print(pd.DataFrame(cm, index=label, columns=label), "\n")

print("Classification Report:")
print(classification_report(kelas_asli, kelas_prediksi, labels=label, zero_division=0))

# ---------------------------------------------------------------
# 7. Tabel perbandingan hasil
# ---------------------------------------------------------------
df_hasil = pd.DataFrame({
    "Harga Asli (juta)": y_test.values,
    "Harga Prediksi (juta)": y_pred.round(1),
    "Kategori Asli": kelas_asli.astype(str),
    "Kategori Prediksi": kelas_prediksi.astype(str),
})
print("10 hasil pertama data uji:")
print(df_hasil.head(10).to_string(index=False), "\n")

# ---------------------------------------------------------------
# 8. Prediksi rumah baru
# ---------------------------------------------------------------
rumah_baru = pd.DataFrame([{
    "luas_tanah_m2": 200,
    "luas_bangunan_m2": 120,
    "jumlah_kamar": 3,
    "jumlah_kamar_mandi": 2,
    "umur_bangunan_tahun": 10,
    "jarak_pusat_kota_km": 8.0,
    "jumlah_lantai": 2,
    "skor_fasilitas": 7,
}])
harga_baru = lr.predict(rumah_baru)[0]
print("=== PREDIKSI RUMAH BARU ===")
print(f"Prediksi harga   : {harga_baru:.1f} juta rupiah")
print(f"Kategori         : {kategori_harga(pd.Series([harga_baru]))[0]}")