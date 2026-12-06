"""
train_ann.py
------------
Pelatihan Model Artificial Neural Network (ANN) untuk Klasifikasi & Rekomendasi
Kategori Minuman Berdasarkan Kaggle Dataset: "Coffee Shop Chain Recipes".

Fitur: 21 Takaran Bahan (Susu, Kopi Espresso, Cokelat, Teh, Es Batu, dll.)
Target: 5 Kategori Minuman Utama
1. Kopi Susu & Creamy
2. Kopi Hitam & Strong
3. Cokelat & Mocha
4. Teh & Matcha
5. Minuman Segar & Buah
"""

import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.neural_network import MLPClassifier
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.models import Sequential, load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "recipes.csv")
MODEL_PATH = os.path.join(BASE_DIR, "barista_model.keras")
METADATA_PATH = os.path.join(BASE_DIR, "model_metadata.json")

# ==========================================
# 1. LOAD DATA & PREPROCESSING
# ==========================================
print(f"[1/7] Memuat dataset dari {DATASET_PATH}...")
df = pd.read_csv(DATASET_PATH, sep=";")


def label_kategori(drink_name: str) -> str:
    d = drink_name.lower()
    if any(k in d for k in ["mocha", "chocolate", "viennese"]):
        return "Cokelat & Mocha"
    elif any(k in d for k in ["tea", "matcha", "chai"]):
        return "Teh & Matcha"
    elif any(
        k in d
        for k in [
            "juice",
            "smoothie",
            "milkshake",
            "fruit",
            "citrus",
            "special company drink",
        ]
    ):
        return "Minuman Segar & Buah"
    elif any(
        k in d
        for k in ["espresso", "ristretto", "lungo", "filter coffee", "con panna"]
    ):
        return "Kopi Hitam & Strong"
    else:
        return "Kopi Susu & Creamy"


df["kategori"] = df["drink_type"].apply(label_kategori)
print("\nDistribusi Kategori Minuman:")
print(df["kategori"].value_counts())

# Kolom fitur bahan dari dataset Kaggle
ing_cols = [
    "milk (in cl)",
    "ice cubes",
    "coffee dose (in number of ristrettos)",
    "coffee dose (in number of espressos)",
    "aroma pumps (=10 ml)",
    "natural fruit extract pumps (=10ml)",
    "chocolate pumps (=30 ml)",
    "teaspoon powder (= 5ml)",
    "tablespoon powder (= 15ml)",
    "cold brew (in cl)",
    "coco milk (in cl)",
    "infused black tea (in cl)",
    "apple juice",
    "fruit packets",
    "freshly pressed orange juice",
    "honey (in grams)",
    "whipped cream",
    "speculoos (in ml)",
    "filter coffee (in cl)",
    "coffee (in grams)",
    "tea bags",
]

X_df = df[ing_cols].copy()
X_df["whipped cream"] = (
    X_df["whipped cream"]
    .map({"small dome": 1.0, "large dome": 2.0})
    .fillna(0.0)
)
def parse_numeric_feature(value):
    if pd.isna(value):
        return 0.0
    text = str(value).strip().replace(",", ".")
    if text.count(".") >= 2:
        digits = text.replace(".", "")
        if digits.isdigit():
            normalized = digits[0] + "." + digits[1:]
            return float(normalized)
    return float(text.replace(".", "")) if text.replace(".", "").isdigit() else 0.0


X_df["coffee (in grams)"] = X_df["coffee (in grams)"].map(parse_numeric_feature)
X_df = X_df.fillna(0.0)

X = X_df.values.astype("float32")

le = LabelEncoder()
y = le.fit_transform(df["kategori"])
class_names = list(le.classes_)

# ==========================================
# 2. SPLIT DATA (Train, Validation, Test)
# ==========================================
print("\n[2/7] Membagi data train, validation, dan test secara stratified...")
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype("float32")
X_val = scaler.transform(X_val).astype("float32")
X_test = scaler.transform(X_test).astype("float32")
print(
    f"Jumlah data training: {X_train.shape[0]}, "
    f"validation: {X_val.shape[0]}, testing: {X_test.shape[0]}"
)

# ==========================================
# 3. DEFINE MODEL ARCHITECTURE (ANN)
# ==========================================
print("\n[3/7] Membangun arsitektur Artificial Neural Network (ANN)...")
model = Sequential(
    [
        Input(shape=(X_train.shape[1],), name="input_fitur_bahan"),
        Dense(32, activation="relu", name="hidden_layer_1"),
        Dropout(0.1, name="dropout_1"),
        Dense(16, activation="relu", name="hidden_layer_2"),
        Dense(len(class_names), activation="softmax", name="output_kategori"),
    ]
)

# ==========================================
# 4. COMPILE MODEL
# ==========================================
print("\n[4/7] Melakukan compile model (Optimizer: Adam, Loss: Sparse Categorical Crossentropy)...")
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# ==========================================
# 5. FIT / TRAINING MODEL
# ==========================================
print("\n[5/7] Melatih model ANN selama 60 epochs...")
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=60,
    batch_size=8,
    callbacks=[
        EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True
        )
    ],
    verbose=1,
)

# ==========================================
# 6. EVALUATION
# ==========================================
print("\n[6/7] Evaluasi model pada data testing...")
train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Akurasi Training : {train_acc * 100:.2f}% | Loss: {train_loss:.4f}")
print(f"Akurasi Testing  : {test_acc * 100:.2f}% | Loss: {test_loss:.4f}")
test_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
print("\nConfusion Matrix (Test):")
print(confusion_matrix(y_test, test_pred))
print("\nClassification Report (Test):")
print(classification_report(y_test, test_pred, target_names=class_names, zero_division=0))
test_matrix = confusion_matrix(y_test, test_pred)
test_report = classification_report(
    y_test,
    test_pred,
    target_names=class_names,
    zero_division=0,
    output_dict=True,
)

crossval_model = make_pipeline(
    StandardScaler(),
    MLPClassifier(
        hidden_layer_sizes=(32, 16),
        max_iter=500,
        random_state=42,
    ),
)
crossval_scores = cross_val_score(
    crossval_model,
    X,
    y,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
)
print(
    "\nStratified 5-Fold Cross-Validation Accuracy: "
    f"{crossval_scores.mean() * 100:.2f}% "
    f"(±{crossval_scores.std() * 100:.2f}%)"
)

# ==========================================
# 7. SAVE MODEL & METADATA
# ==========================================
print(f"\n[7/7] Menyimpan model ke {MODEL_PATH} dan metadata ke {METADATA_PATH}...")
model.save(MODEL_PATH)

metadata = {
    "feature_names": ing_cols,
    "classes": class_names,
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "train_accuracy": float(train_acc),
    "test_accuracy": float(test_acc),
    "validation_accuracy": float(history.history["val_accuracy"][-1]),
    "train_samples": int(X_train.shape[0]),
    "validation_samples": int(X_val.shape[0]),
    "test_samples": int(X_test.shape[0]),
    "confusion_matrix": test_matrix.tolist(),
    "classification_report": test_report,
    "cross_validation_mean_accuracy": float(crossval_scores.mean()),
    "cross_validation_std_accuracy": float(crossval_scores.std()),
}

with open(METADATA_PATH, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("\n=== PELATIHAN MODEL ANN LOKAL SELESAI DENGAN SUKSES! ===")
print("Model siap digunakan secara mandiri tanpa API pihak ketiga.")
