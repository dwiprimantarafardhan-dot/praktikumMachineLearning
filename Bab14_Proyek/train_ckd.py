import joblib
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, f1_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

# 1. IMPORT DATASET & PEMBERSIHAN AWAL (DATA UNDERSTANDING)
df = pd.read_csv("kidney_disease.csv")

# Membersihkan karakter tab (\t) dan spasi berlebih yang sering muncul di dataset CKD
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].astype(str).str.strip().replace({"nan": np.nan, "?": np.nan})

# Memilih 11 fitur klinis utama + target
fitur_numerik = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "hemo"]
fitur_kategorikal = ["htn", "dm"]
target = "classification"

df = df[fitur_numerik + fitur_kategorikal + [target]].copy()

# Konversi kolom numerik secara aman & mapping target (1 = CKD, 0 = Sehat)
for col in fitur_numerik:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df[target] = df[target].map({"ckd": 1, "notckd": 0})
df = df.dropna(subset=[target])

print("Ukuran dataset bersih:", df.shape)
print("Distribusi Target (1 = CKD, 0 = Sehat):\n", df[target].value_counts(normalize=True).round(3))

# 2. FEATURE ENGINEERING & DATA SPLITTING
def tambah_fitur(data):
    data = data.copy()
    # Rasio Blood Urea terhadap Serum Creatinine (indikator klinis ginjal)
    data["BUN_Creatinine_Ratio"] = data["bu"] / (data["sc"] + 0.1)
    return data

X = tambah_fitur(df.drop(columns=[target]))
y = df[target].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 3. PREPROCESSING PIPELINE (Mencegah Data Leakage)
kolom_num = fitur_numerik + ["BUN_Creatinine_Ratio"]
kolom_kat = fitur_kategorikal

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            kolom_num,
        ),
        (
            "kat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]),
            kolom_kat,
        ),
    ]
)

# 4. KOMPARASI 3 ALGORITMA & HYPERPARAMETER TUNING
model_configs = {
    "Random Forest": (
        Pipeline([
            ("prep", preprocessor),
            ("clf", RandomForestClassifier(random_state=42, class_weight="balanced")),
        ]),
        {
            "clf__n_estimators": [100, 200, 300],
            "clf__max_depth": [4, 6, 10, None],
            "clf__min_samples_split": [2, 5],
        },
    ),
    "Gradient Boosting": (
        Pipeline([
            ("prep", preprocessor),
            ("clf", GradientBoostingClassifier(random_state=42)),
        ]),
        {
            "clf__n_estimators": [100, 150, 200],
            "clf__learning_rate": [0.03, 0.05, 0.1],
            "clf__max_depth": [3, 4],
        },
    ),
    "SVM": (
        Pipeline([
            ("prep", preprocessor),
            ("clf", SVC(probability=True, random_state=42, class_weight="balanced")),
        ]),
        {
            "clf__C": [0.5, 1, 5, 10],
            "clf__gamma": ["scale", 0.01, 0.1],
            "clf__kernel": ["rbf", "linear"],
        },
    ),
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
hasil_terbaik = {}
f1_cv = {}  # <-- BARU

print("\n--- Training & Tuning dengan 5-Fold Stratified CV ---")
for nama, (pipeline, params) in model_configs.items():
    search = RandomizedSearchCV(
        pipeline,
        param_distributions=params,
        n_iter=6,
        cv=skf,
        scoring="f1",
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    hasil_terbaik[nama] = search.best_estimator_
    f1_cv[nama] = round(search.best_score_, 3)  # <-- BARU
    print(f"{nama} | F1 CV: {search.best_score_:.3f} | Params: {search.best_params_}")

# 5. EVALUASI & JUSTIFIKASI MODEL TERBAIK (Skema Pembobotan Modul)
interpretability_score = {
    "Random Forest": 3,
    "Gradient Boosting": 2,
    "SVM": 2,
}

print("\n--- Evaluasi Data Test & Skor Gabungan ---")
skor_gabungan = {}
hasil_json = {}  # <-- BARU
for nama, model in hasil_terbaik.items():
    y_pred = model.predict(X_test)
    f1 = f1_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    gabungan = (0.7 * f1) + (0.3 * (interpretability_score[nama] / 5))
    skor_gabungan[nama] = gabungan
    hasil_json[nama] = {  # <-- BARU
        "F1 CV": f1_cv[nama],
        "F1 Test": round(f1, 3),
        "Recall": round(rec, 3),
        "Interpretability": interpretability_score[nama],
        "Skor Gabungan": round(gabungan, 3),
    }
    print(f"{nama} -> F1-Test: {f1:.3f} | Recall: {rec:.3f} | Skor Gabungan: {gabungan:.3f}")

nama_terpilih = max(skor_gabungan, key=skor_gabungan.get)
model_terpilih = hasil_terbaik[nama_terpilih]

print(f"\nModel Terpilih: {nama_terpilih}")
print(classification_report(y_test, model_terpilih.predict(X_test)))

# 6. SERIALISASI MODEL UNTUK DEPLOYMENT
with open("hasil_model.json", "w", encoding="utf-8") as f:  # <-- BARU
    json.dump(hasil_json, f, indent=2)
print("Hasil perbandingan disimpan ke 'hasil_model.json'")