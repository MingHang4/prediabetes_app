import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score
from lightgbm import LGBMClassifier

# PATH FILE
DATA_PATH = "data/diabetes_prediction_dataset.csv"
MODEL_DIR = "model"

os.makedirs(MODEL_DIR, exist_ok=True)

# BACA DATA CSV
df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["diabetes"])
y = df["diabetes"]

# PREPROCESSING
kolom_kategori = [c for c in X.columns if X[c].dtype == "object"]
kolom_numerik = [c for c in X.columns if c not in kolom_kategori]

preprocessor = ColumnTransformer(
    transformers=[
        ("numerik", StandardScaler(), kolom_numerik),
        ("kategori", OneHotEncoder(handle_unknown="ignore"), kolom_kategori),
    ]
)

# MODEL
model = LGBMClassifier(
    n_estimators=400,
    learning_rate=0.05,
    class_weight="balanced",
    random_state=42
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

# TRAIN
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

pipeline.fit(X_train, y_train)

# EVALUASI
prob = pipeline.predict_proba(X_test)[:, 1]
pred = (prob >= 0.5).astype(int)

print("ROC-AUC:", roc_auc_score(y_test, prob))
print(classification_report(y_test, pred))

# SIMPAN MODEL
joblib.dump(pipeline.named_steps["preprocessor"], "model/preprocessor.joblib")
joblib.dump(pipeline.named_steps["model"], "model/model.joblib")

print("Model & preprocessor berhasil disimpan!")
