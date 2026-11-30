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
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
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
X_df["coffee (in grams)"] = pd.to_numeric(
    X_df["coffee (in grams)"].astype(str).str.replace(".", "", regex=False),
    errors="coerce",
).fillna(0.0)
X_df = X_df.fillna(0.0)

X = X_df.values.astype("float32")

le = LabelEncoder()
y = le.fit_transform(df["kategori"])
class_names = list(le.classes_)

# Standarisasi fitur
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================
# 2. SPLIT DATA (Train & Test)
# ==========================================
print("\n[2/7] Membagi data train & test (80:20 stratified)...")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Jumlah data training: {X_train.shape[0]}, data testing: {X_test.shape[0]}")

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
    validation_data=(X_test, y_test),
    epochs=60,
    batch_size=8,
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
}

with open(METADATA_PATH, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("\n=== PELATIHAN MODEL ANN LOKAL SELESAI DENGAN SUKSES! ===")
print("Model siap digunakan secara mandiri tanpa API pihak ketiga.")
