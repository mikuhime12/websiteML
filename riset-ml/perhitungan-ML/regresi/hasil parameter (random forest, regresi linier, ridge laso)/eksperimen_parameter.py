# ================================================================
# EKSPERIMEN PARAMETER — Prediksi Harga Rumah
# Dari 3 file tugas: regresi_linear.py, RidgeLaso.py, RandomForest.py
# ================================================================
# Tujuan eksperimen ini sederhana:
#   Mencoba banyak kombinasi parameter untuk tiap algoritma,
#   lalu memilih kombinasi yang hasilnya paling bagus.
#
# Alur pengerjaan dari nol:
#   1. Baca dataset_harga_rumah.csv (300 rumah, 8 fitur, 1 target harga)
#   2. Bagi data: 240 rumah untuk LATIHAN, 60 rumah untuk UJIAN
#      (80% / 20%, random_state=42 -> pembagiannya selalu sama persis
#       seperti di 3 file aslimu, jadi hasilnya bisa dibandingkan)
#   3. Untuk tiap algoritma, coba semua kombinasi parameter di bawah
#      memakai GridSearchCV 5-fold:
#      data latihan dibagi 5 bagian, bergantian jadi soal ujian kecil.
#      Parameter yang rata-rata skornya paling tinggi = pemenang.
#   4. Pemenang tiap algoritma diuji sekali di 60 data ujian asli.
#   5. Bandingkan: R2 (makin mendekati 100% makin bagus) dan
#      MAE (rata-rata meleset berapa juta rupiah, makin kecil makin bagus).
#
# Cara menjalankan:
#   - Taruh file ini SEFOLDER dengan dataset_harga_rumah.csv
#     (atau di folder perhitunganMl/regresi/ seperti file aslimu)
#   - Install library sekali saja:
#       pip install pandas numpy scikit-learn matplotlib
#   - Jalankan:
#       python eksperimen_parameter.py
#
# Hasil yang dibuat script ini (di folder yang sama):
#   - ringkasan_model_terbaik.csv   -> parameter terbaik tiap model
#   - hasil_parameter.csv     -> semua kombinasi yang dicoba
#   - grafik_perbandingan_model.png -> grafik R2 dan MAE
# ================================================================

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # simpan grafik ke file, tidak perlu membuka jendela
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LassoCV, LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------
# LANGKAH 1 — Cari dan baca dataset
# ----------------------------------------------------------------
DI_SINI = Path(__file__).resolve().parent
# Script ini ada di perhitungan-ML/regresi/hasil parameter (...)/,
# dataset ada di DataSet/ di root repo, jadi dari folder script
# harus naik 3 tingkat. Kandidat lain disertakan supaya script
# tetap jalan kalau foldernya dipindah atau dijalankan dari root repo.
KANDIDAT_DATASET = [
    DI_SINI.parents[2] / "DataSet" / "dataset_harga_rumah.csv",  # root repo
    DI_SINI.parents[1] / "DataSet" / "dataset_harga_rumah.csv",
    DI_SINI.parent / "DataSet" / "dataset_harga_rumah.csv",
    DI_SINI / "dataset_harga_rumah.csv",                      # sefolder script ini
    Path("DataSet") / "dataset_harga_rumah.csv",              # dijalankan dari root repo
    Path("dataset_harga_rumah.csv"),
]
path_dataset = next((p for p in KANDIDAT_DATASET if p.exists()), None)
if path_dataset is None:
    raise FileNotFoundError(
        "dataset_harga_rumah.csv tidak ditemukan. "
        "Taruh file CSV itu sefolder dengan script ini."
    )

df = pd.read_csv(path_dataset)

FITUR = [
    "luas_tanah_m2",
    "luas_bangunan_m2",
    "jumlah_kamar",
    "jumlah_kamar_mandi",
    "umur_bangunan_tahun",
    "jarak_pusat_kota_km",
    "jumlah_lantai",
    "skor_fasilitas",
]
TARGET = "harga_rumah_juta_rupiah"

X = df[FITUR]   # soal: ciri-ciri rumah
y = df[TARGET]  # jawaban: harga rumah (juta rupiah)
print(f"Dataset terbaca: {len(df)} rumah, {len(FITUR)} fitur, target = {TARGET}")

# ----------------------------------------------------------------
# LANGKAH 2 — Bagi data latihan (240) dan data ujian (60)
# Sama persis seperti 3 file aslimu: test_size=0.2, random_state=42
# ----------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Data latihan: {len(X_train)} rumah | Data ujian: {len(X_test)} rumah\n")


def nilai_di_data_ujian(model):
    """Uji model yang sudah dilatih di 60 data ujian. Kembalikan R2, MAE, RMSE."""
    y_pred = model.predict(X_test)
    return {
        "r2_uji": r2_score(y_test, y_pred),
        "mae_juta": mean_absolute_error(y_test, y_pred),
        "rmse_juta": float(np.sqrt(mean_squared_error(y_test, y_pred))),
    }


# ----------------------------------------------------------------
# LANGKAH 3 — Hasil "vanila" (parameter bawaan 3 file aslimu)
# Ini titik awal sebelum eksperimen: seberapa bagus tanpa utak-atik?
# ----------------------------------------------------------------
print("=" * 70)
print("A. HASIL VANILA (parameter persis seperti 3 file aslimu)")
print("=" * 70)

vanila = {
    # regresi_linear.py: LinearRegression() apa adanya
    "Regresi Linear": LinearRegression(),
    # RidgeLaso.py: alpha dicari otomatis oleh RidgeCV/LassoCV (0,01-100)
    "Ridge": make_pipeline(
        StandardScaler(), RidgeCV(alphas=np.logspace(-2, 2, 50), cv=5)
    ),
    "Lasso": make_pipeline(
        StandardScaler(), LassoCV(alphas=np.logspace(-2, 2, 50), cv=5, max_iter=10000)
    ),
    # RandomForest.py: 200 pohon, kedalaman bebas, daun minimal 1 data
    "Random Forest": RandomForestRegressor(
        n_estimators=200, max_depth=None, min_samples_leaf=1, random_state=42
    ),
}

for nama, model in vanila.items():
    model.fit(X_train, y_train)
    skor = nilai_di_data_ujian(model)
    print(
        f"{nama:<16} R2 uji {skor['r2_uji'] * 100:6.2f}%   "
        f"MAE {skor['mae_juta']:6.2f} juta"
    )

# ----------------------------------------------------------------
# LANGKAH 4 — Eksperimen parameter (GridSearchCV)
# Tiap algoritma dicoba dengan semua kombinasi parameter ini:
#
# Regresi Linear : fit_intercept = pakai titik awal (intercept) atau tidak
# Ridge / Lasso  : alpha = seberapa kuat model "dihukum" agar tidak
#                  berlebihan. Alpha kecil ~ hampir seperti Linear biasa,
#                  alpha besar ~ koefisien dipaksa mengecil.
#                  StandardScaler wajib ada (sama seperti RidgeLaso.py)
#                  supaya satuan fitur yang beda-beda jadi setara.
# Random Forest  : n_estimators    = jumlah pohon
#                  max_depth       = kedalaman maksimal tiap pohon
#                  max_features    = berapa % fitur yang dilihat tiap pohon
#                  min_samples_leaf= minimal data di ujung pohon (daun)
# ----------------------------------------------------------------
print()
print("=" * 70)
print("B. EKSPERIMEN PARAMETER (GridSearchCV 5-fold di data latihan)")
print("=" * 70)

DAFTAR_ALPHA = [0.001, 0.01, 0.1, 1.0, 3.1623, 10.0, 31.6228, 100.0, 316.2278, 1000.0]

eksperimen = {
    "Regresi Linear": (
        LinearRegression(),
        {"fit_intercept": [True, False]},
    ),
    "Ridge": (
        make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": DAFTAR_ALPHA, "ridge__fit_intercept": [True, False]},
    ),
    "Lasso": (
        make_pipeline(StandardScaler(), Lasso(max_iter=10000)),
        {"lasso__alpha": DAFTAR_ALPHA, "lasso__fit_intercept": [True, False]},
    ),
    "Random Forest": (
        RandomForestRegressor(random_state=42),
        {
            "n_estimators": [100, 300],
            "max_depth": [None, 10],
            "max_features": [0.5, 1.0],
            "min_samples_leaf": [1, 3, 5],
        },
    ),
}

baris_ringkasan = []
baris_semua = []

for nama, (model, grid) in eksperimen.items():
    # cv=5 -> data latihan dibagi 5, bergantian jadi ujian kecil.
    # scoring="r2" -> pemenang dipilih dari rata-rata R2 tertinggi.
    pencarian = GridSearchCV(model, grid, cv=5, scoring="r2", n_jobs=-1)
    pencarian.fit(X_train, y_train)

    # Simpan SEMUA kombinasi yang dicoba (untuk lampiran laporan)
    for params, rata_r2, std_r2 in zip(
        pencarian.cv_results_["params"],
        pencarian.cv_results_["mean_test_score"],
        pencarian.cv_results_["std_test_score"],
    ):
        baris_semua.append(
            {
                "model": nama,
                "parameter": str(params),
                "cv_r2_rata_rata": round(float(rata_r2), 4),
                "cv_r2_std": round(float(std_r2), 4),
            }
        )

    # Pemenang diuji sekali di data ujian asli
    skor = nilai_di_data_ujian(pencarian.best_estimator_)
    baris_ringkasan.append(
        {
            "model": nama,
            "parameter_terbaik": str(pencarian.best_params_),
            "cv_r2_rata_rata": round(float(pencarian.best_score_), 4),
            "r2_uji": round(skor["r2_uji"], 4),
            "mae_uji_juta": round(skor["mae_juta"], 2),
            "rmse_uji_juta": round(skor["rmse_juta"], 2),
        }
    )
    print(f"\n{nama}")
    print(f"  Parameter terbaik : {pencarian.best_params_}")
    print(f"  R2 validasi (CV)  : {pencarian.best_score_ * 100:.2f}%")
    print(f"  R2 data ujian     : {skor['r2_uji'] * 100:.2f}%")
    print(f"  MAE data ujian    : {skor['mae_juta']:.2f} juta rupiah")

# ----------------------------------------------------------------
# LANGKAH 5 — Peringkat akhir + simpan CSV dan grafik
# ----------------------------------------------------------------
ringkasan = (
    pd.DataFrame(baris_ringkasan)
    .sort_values("r2_uji", ascending=False)
    .reset_index(drop=True)
)
semua = pd.DataFrame(baris_semua).sort_values(
    ["model", "cv_r2_rata_rata"], ascending=[True, False]
)

print()
print("=" * 70)
print("C. PERINGKAT MODEL TERBAIK (dari R2 data ujian)")
print("=" * 70)
print(ringkasan.to_string(index=False))

terbaik = ringkasan.iloc[0]
print(
    f"\nMODEL TERBAIK: {terbaik['model']} — {terbaik['parameter_terbaik']}"
)
print(
    f"R2 ujian {terbaik['r2_uji'] * 100:.2f}%, "
    f"rata-rata meleset {terbaik['mae_uji_juta']} juta rupiah."
)

ringkasan.to_csv(DI_SINI / "ringkasan_model_terbaik.csv", index=False)
semua.to_csv(DI_SINI / "hasil_parameter.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
warna = ["#8C2F4B" if i == 0 else "#B9A7AD" for i in range(len(ringkasan))]
axes[0].bar(ringkasan["model"], ringkasan["r2_uji"] * 100, color=warna)
axes[0].set_title("R2 Data Ujian (%) — makin tinggi makin bagus")
axes[0].set_ylabel("R2 (%)")
axes[0].set_ylim(0, 100)
for i, nilai in enumerate(ringkasan["r2_uji"] * 100):
    axes[0].text(i, nilai + 1, f"{nilai:.2f}%", ha="center", fontsize=10)

axes[1].bar(ringkasan["model"], ringkasan["mae_uji_juta"], color=warna)
axes[1].set_title("MAE Data Ujian (juta rupiah) — makin kecil makin bagus")
axes[1].set_ylabel("MAE (juta rupiah)")
for i, nilai in enumerate(ringkasan["mae_uji_juta"]):
    axes[1].text(i, nilai + 1, f"{nilai:.2f}", ha="center", fontsize=10)

plt.tight_layout()
plt.savefig(DI_SINI / "grafik_perbandingan_model.png", dpi=150)
print(
    "\nFile hasil tersimpan di folder yang sama: "
    "ringkasan_model_terbaik.csv, hasil_parameter.csv, "
    "grafik_perbandingan_model.png"
)
