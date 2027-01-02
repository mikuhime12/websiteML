# Machine Learning — Notebook Eksperimen

Notebook eksperimen algoritma untuk dataset harga rumah
(`DataSet/dataset_harga_rumah.csv`, 300 baris, 8 fitur). Setiap notebook sudah
ditandai sel markdown per tahap pengerjaan sesuai algoritmanya; kode ditulis
di sel kode kosong di bawah setiap penanda.

## Metode Klasifikasi — target kelas `Murah` / `Mahal`

| Algoritma | Kelas scikit-learn | Notebook |
| --- | --- | --- |
| KNN | `KNeighborsClassifier` | [MetodeKlasifikasi/KNN.ipynb](MetodeKlasifikasi/KNN.ipynb) |
| Naive Bayes | `GaussianNB` | [MetodeKlasifikasi/NaiveBayes.ipynb](MetodeKlasifikasi/NaiveBayes.ipynb) |
| Random Forest | `RandomForestClassifier` | [MetodeKlasifikasi/RandomForest.ipynb](MetodeKlasifikasi/RandomForest.ipynb) |

Label kelas disamakan dengan backend: harga di atas batas = `Mahal`, selain
itu = `Murah` (batas bawaan median harga, 874,4 juta).

## Metode Regresi — target harga (juta rupiah)

| Algoritma | Kelas scikit-learn | Notebook |
| --- | --- | --- |
| Regresi Linear / Ridge | `LinearRegression` / `Ridge` | [MetodeRegresi/RegresiLinear.ipynb](MetodeRegresi/RegresiLinear.ipynb) |
| KNN Regressor | `KNeighborsRegressor` | [MetodeRegresi/KnnRegresor.ipynb](MetodeRegresi/KnnRegresor.ipynb) |
| Random Forest Regressor | `RandomForestRegressor` | [MetodeRegresi/RandomForestRegresor.ipynb](MetodeRegresi/RandomForestRegresor.ipynb) |

## Catatan

Daftar di atas adalah algoritma notebook eksperimen. Algoritma yang sudah
terimplementasi dan dipakai website ada di `backend/ml/train.py` (Linear,
Ridge, Lasso, Random Forest Regressor, KNN, Logistic Regression, Decision
Tree, SVM). Perbedaan dan status lengkapnya ada di
[../ALGORITMA.md](../ALGORITMA.md).
