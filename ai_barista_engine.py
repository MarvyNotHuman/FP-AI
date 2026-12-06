"""
ai_barista_engine.py
--------------------
Mesin AI Barista Cerdas Lokal yang 100% Mengandalkan Dataset Kaggle
("Coffee Shop Chain Recipes") dan Model Artificial Neural Network (ANN) Lokal.

Alur Kerja:
1. Validasi Keamanan Pangan (Pemeriksaan bahan berbahaya / non-konsumsi).
2. Ekstraksi Fitur & Vektorisasi Bahan (Mapping kata kunci anak kos -> 21 dimensi Kaggle).
3. Prediksi Kategori Minuman menggunakan Model ANN Keras ('barista_model.keras').
4. Content-Based RAG / Nearest Neighbor Matching ke 87 resep coffee shop asli di Kaggle.
5. Generator Resep Adaptif: Mengonversi proporsi kafe internasional ke takaran,
   alat, dan bahan hemat ala anak kos.
"""

import csv
import json
import os
import re
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
RECIPES_PATH = os.path.join(DATASET_DIR, "recipes.csv")
PRICES_PATH = os.path.join(DATASET_DIR, "prices.csv")
MODEL_PATH = os.path.join(BASE_DIR, "barista_model.keras")
METADATA_PATH = os.path.join(BASE_DIR, "model_metadata.json")

# ============================================================================
# 1. VALIDASI KEAMANAN BAHAN (FOOD SAFETY FILTER)
# ============================================================================
BAHAN_BERBAHAYA = [
    "sabun", "deterjen", "detergent", "shampoo", "sampo", "pemutih", "baygon",
    "autan", "hit", "minyak tanah", "bensin", "pertalite", "pertamax", "solar",
    "oli", "obat nyamuk", "parasetamol", "bodrex", "racun", "kamper",
    "hand sanitizer", "alkohol 70", "pasta gigi", "odol", "porstex", "sunlight",
    "rinso", "daia", "soklin", "wipol", "mama lemon", "super pell", "vixal",
    "karbol", "thinner", "lem", "parfum", "cuka apel pekat", "deodorant"
]


def validasi_keamanan(bahan_input: str):
    teks = bahan_input.lower()
    for bahaya in BAHAN_BERBAHAYA:
        if re.search(r"\b" + re.escape(bahaya) + r"\b", teks):
            return (
                f"Bahan '{bahaya}' bukan bahan makanan/minuman yang aman dikonsumsi manusia! "
                "AI Barista hanya meracik menu dari bahan pangan yang layak dan aman."
            )
    return None


# ============================================================================
# 2. VEKTORISASI BAHAN (INDONESIA / KOSAN -> 21 FITUR DATASET KAGGLE)
# ============================================================================
FITUR_NAMES = [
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
    "tea bags"
]

SINONIM_BAHAN = {
    "kopi susu": ["kopi", "susu"],
    "kopi bubuk": ["kopi", "bubuk"],
    "kopi hitam": ["kopi", "tanpa susu"],
    "kopi sachet": ["kopi", "sachet"],
    "krimer": ["creamer", "susu"],
    "susu kental": ["susu", "skm", "kental manis"],
    "coklat": ["cokelat", "chocolate"],
    "jeruk nipis": ["jeruk", "lemon", "lime"],
    "buah jeruk": ["jeruk", "orange"],
    "teh celup": ["teh", "teh celup", "tea bag"],
    "biskuit": ["oreo", "biskuit", "regal", "roma"],
}


def normalisasi_bahan(bahan_input: str) -> str:
    teks = re.sub(r"[^a-z0-9\s,+.-]", " ", bahan_input.lower())
    teks = re.sub(r"\s+", " ", teks).strip()
    for istilah, sinonim in SINONIM_BAHAN.items():
        if istilah in teks:
            teks += " " + " ".join(sinonim)
    return teks


def parse_kaggle_number(value):
    if value is None:
        return 0.0
    text = str(value).strip().replace(",", ".")
    if text.count(".") >= 2:
        digits = text.replace(".", "")
        if digits.isdigit():
            return float(digits[0] + "." + digits[1:])
    try:
        return float(text)
    except (TypeError, ValueError):
        return 0.0


def ekstrak_fitur_vektor(bahan_input: str) -> np.ndarray:
    teks = normalisasi_bahan(bahan_input)
    vektor = np.zeros(len(FITUR_NAMES), dtype=np.float32)

    # 0: milk (in cl)
    if any(k in teks for k in ["susu", "milk", "milku", "ultra milk", "dancow", "indomilk", "skm", "kental manis", "creamer"]):
        vektor[0] = 15.0

    # 1: ice cubes
    if any(k in teks for k in ["es", "ice", "dingin", "batu"]):
        vektor[1] = 6.0

    # 2: ristretto
    if any(k in teks for k in ["ristretto", "pekat", "double shot"]):
        vektor[2] = 1.0

    # 3: espresso dose
    if any(k in teks for k in ["kopi", "coffee", "nescafe", "kapal api", "torabika", "luwak", "good day", "espresso", "americano"]):
        vektor[3] = 2.0

    # 4: aroma pumps (syrup)
    if any(k in teks for k in ["sirup", "syrup", "marjan", "vanila", "caramel", "karamel", "hazelnut", "pandan"]):
        vektor[4] = 2.0

    # 5: natural fruit extract pumps
    if any(k in teks for k in ["sari buah", "ekstrak buah", "lemon", "jeruk", "berry", "stroberi"]):
        vektor[5] = 2.0

    # 6: chocolate pumps
    if any(k in teks for k in ["cokelat", "coklat", "chocolate", "milo", "chocolatos", "beng-beng", "ovaltine", "cocoa"]):
        vektor[6] = 2.0

    # 7: teaspoon powder
    if any(k in teks for k in ["matcha", "taro", "kayu manis", "cinnamon", "bubuk jahe"]):
        vektor[7] = 1.0

    # 8: tablespoon powder
    if any(k in teks for k in ["bubuk cokelat", "bubuk dancow", "creamer bubuk", "krimer"]):
        vektor[8] = 2.0

    # 9: cold brew
    if "cold brew" in teks:
        vektor[9] = 15.0

    # 10: coco milk
    if any(k in teks for k in ["santan", "kelapa", "coconut"]):
        vektor[10] = 15.0

    # 11: infused black tea
    if any(k in teks for k in ["teh", "tea", "sosro", "sariwangi", "tong tji", "teh hitam", "teh tubruk"]):
        vektor[11] = 20.0

    # 12: apple juice
    if "apel" in teks or "apple" in teks:
        vektor[12] = 1.0

    # 13: fruit packets
    if any(k in teks for k in ["buah segar", "buah potong", "mangga", "pisang"]):
        vektor[13] = 1.0

    # 14: orange juice
    if any(k in teks for k in ["jeruk", "orange", "nutrisari"]):
        vektor[14] = 1.0

    # 15: honey (in grams)
    if any(k in teks for k in ["madu", "honey", "madurasa"]):
        vektor[15] = 15.0

    # 16: whipped cream
    if any(k in teks for k in ["whipped cream", "krim", "foam", "busa"]):
        vektor[16] = 1.0

    # 17: speculoos
    if any(k in teks for k in ["oreo", "biskuit", "regal", "roma", "lotus"]):
        vektor[17] = 15.0

    # 18: filter coffee
    if any(k in teks for k in ["tubruk", "saring", "v60", "french press"]):
        vektor[18] = 20.0

    # 19: coffee (in grams)
    if any(k in teks for k in ["sachet", "bungkus"]):
        vektor[19] = 10.0

    # 20: tea bags
    if any(k in teks for k in ["teh celup", "kantong teh"]):
        vektor[20] = 1.0

    return vektor


# ============================================================================
# 3. KONEKSI KE MODEL ANN LOKAL (KERAS) & METADATA
# ============================================================================
_ANN_MODEL = None
_METADATA = None


def load_model_and_metadata():
    global _ANN_MODEL, _METADATA
    if _METADATA is None and os.path.exists(METADATA_PATH):
        try:
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                _METADATA = json.load(f)
        except Exception as e:
            print(f"[ERROR] Gagal memuat metadata ANN: {e}")

    if _ANN_MODEL is None and os.path.exists(MODEL_PATH):
        try:
            from tensorflow.keras.models import load_model
            _ANN_MODEL = load_model(MODEL_PATH)
            print("[INFO] Model ANN barista_model.keras berhasil dimuat.")
        except Exception as e:
            print(f"[WARNING] Gagal memuat barista_model.keras via Keras: {e}")
    return _ANN_MODEL, _METADATA


def prediksi_kategori_ann(vektor: np.ndarray) -> str:
    """Prediksi kategori minuman menggunakan model ANN lokal."""
    model, meta = load_model_and_metadata()
    classes = (meta and meta.get("classes")) or [
        "Cokelat & Mocha",
        "Kopi Hitam & Strong",
        "Kopi Susu & Creamy",
        "Minuman Segar & Buah",
        "Teh & Matcha",
    ]

    # Normalisasi fitur menggunakan scaler mean & scale dari metadata training
    if meta and "scaler_mean" in meta and "scaler_scale" in meta:
        mean = np.array(meta["scaler_mean"], dtype=np.float32)
        scale = np.array(meta["scaler_scale"], dtype=np.float32)
        vektor_scaled = (vektor - mean) / (scale + 1e-7)
    else:
        vektor_scaled = vektor

    if model is not None:
        try:
            input_data = vektor_scaled.reshape(1, -1)
            prediksi = model.predict(input_data, verbose=0)
            idx = int(np.argmax(prediksi[0]))
            return classes[idx]
        except Exception as e:
            print(f"[WARNING] Gagal inferensi ANN: {e}")

    # Fallback heuristik berbasis fitur jika model belum dimuat
    if vektor[6] > 0:
        return "Cokelat & Mocha"
    elif vektor[11] > 0 or vektor[7] > 0 or vektor[20] > 0:
        return "Teh & Matcha"
    elif vektor[14] > 0 or vektor[13] > 0 or vektor[5] > 0 or vektor[12] > 0:
        return "Minuman Segar & Buah"
    elif vektor[3] > 0 and vektor[0] == 0:
        return "Kopi Hitam & Strong"
    else:
        return "Kopi Susu & Creamy"


def prediksi_kategori_ann_detail(vektor: np.ndarray):
    model, meta = load_model_and_metadata()
    classes = (meta and meta.get("classes")) or [
        "Cokelat & Mocha",
        "Kopi Hitam & Strong",
        "Kopi Susu & Creamy",
        "Minuman Segar & Buah",
        "Teh & Matcha",
    ]
    if meta and "scaler_mean" in meta and "scaler_scale" in meta:
        mean = np.array(meta["scaler_mean"], dtype=np.float32)
        scale = np.array(meta["scaler_scale"], dtype=np.float32)
        vektor_scaled = (vektor - mean) / (scale + 1e-7)
    else:
        vektor_scaled = vektor
    if model is not None:
        try:
            probabilities = model.predict(vektor_scaled.reshape(1, -1), verbose=0)[0]
            idx = int(np.argmax(probabilities))
            return classes[idx], float(probabilities[idx])
        except Exception as e:
            print(f"[WARNING] Gagal inferensi ANN: {e}")
    return prediksi_kategori_ann(vektor), 0.0


# ============================================================================
# 4. KAGGLE DATASET SIMILARITY MATCHING (RAG / CBR)
# ============================================================================
_KAGGLE_DATASET = None


def load_kaggle_dataset():
    global _KAGGLE_DATASET
    if _KAGGLE_DATASET is not None:
        return _KAGGLE_DATASET

    resep_rows = []
    with open(RECIPES_PATH, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for r in reader:
            resep_rows.append(r)

    prices_dict = {}
    if os.path.exists(PRICES_PATH):
        with open(PRICES_PATH, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=",")
            for r in reader:
                prices_dict[r["drink_type"]] = r

    dataset_compiled = []
    for r in resep_rows:
        nama = r["drink_type"]
        size = r.get("size (mixed drinks)") or r.get("size (coffee)") or "medium"
        
        # Ekstrak takaran fitur asli
        fitur_row = np.zeros(len(FITUR_NAMES), dtype=np.float32)
        for i, col in enumerate(FITUR_NAMES):
            val = r.get(col, "")
            if val and val.strip():
                try:
                    if col == "whipped cream":
                        fitur_row[i] = 2.0 if "large" in val else 1.0
                    else:
                        fitur_row[i] = parse_kaggle_number(val)
                except Exception:
                    fitur_row[i] = 1.0

        p = prices_dict.get(nama, {})
        harga = p.get("price_medium") or p.get("price_small") or p.get("simple") or "5.0"

        dataset_compiled.append({
            "nama": nama,
            "size": size,
            "fitur": fitur_row,
            "harga": harga,
            "raw": r
        })

    _KAGGLE_DATASET = dataset_compiled
    return _KAGGLE_DATASET


def label_kategori(drink_name: str) -> str:
    d = drink_name.lower()
    if any(k in d for k in ["mocha", "chocolate", "viennese"]):
        return "Cokelat & Mocha"
    elif any(k in d for k in ["tea", "matcha", "chai"]):
        return "Teh & Matcha"
    elif any(k in d for k in ["juice", "smoothie", "milkshake", "fruit", "citrus", "special company drink"]):
        return "Minuman Segar & Buah"
    elif any(k in d for k in ["espresso", "ristretto", "lungo", "filter coffee", "con panna"]):
        return "Kopi Hitam & Strong"
    else:
        return "Kopi Susu & Creamy"


def skor_preferensi_resep(raw_resep: dict, preferensi: str) -> float:
    preferensi = preferensi.lower()
    if not preferensi or "bebas" in preferensi:
        return 0.5

    skor = 0.0
    milk = parse_kaggle_number(raw_resep.get("milk (in cl)", "0"))
    chocolate = parse_kaggle_number(raw_resep.get("chocolate pumps (=30 ml)", "0"))
    coffee = parse_kaggle_number(raw_resep.get("coffee dose (in number of espressos)", "0"))
    fruit = parse_kaggle_number(raw_resep.get("natural fruit extract pumps (=10ml)", "0"))
    tea = parse_kaggle_number(raw_resep.get("infused black tea (in cl)", "0"))
    syrup = parse_kaggle_number(raw_resep.get("aroma pumps (=10 ml)", "0"))

    if any(k in preferensi for k in ["manis", "sweet"]):
        skor += min(1.0, (syrup + chocolate) / 5.0)
    if any(k in preferensi for k in ["creamy", "gurih", "smooth"]):
        skor += min(1.0, milk / 20.0)
    if any(k in preferensi for k in ["pahit", "strong", "pekat"]):
        skor += min(1.0, coffee / 3.0)
    if any(k in preferensi for k in ["segar", "buah", "asam"]):
        skor += min(1.0, (fruit + tea) / 5.0)
    return max(0.0, min(1.0, skor))


def cari_referensi_terbaik_kaggle(
    vektor_user: np.ndarray,
    kategori_ann: str = None,
    preferensi: str = "Bebas / Sesuaikan saja",
):
    """Cari resep kafe asli di Kaggle dataset dengan Cosine Similarity tertinggi."""
    dataset = load_kaggle_dataset()
    norm_user = np.linalg.norm(vektor_user)
    if norm_user == 0:
        norm_user = 1.0

    # Prioritaskan resep di dalam kategori yang sama hasil prediksi ANN
    kandidat = dataset
    if kategori_ann:
        dalam_kategori = [item for item in dataset if label_kategori(item["nama"]) == kategori_ann]
        if dalam_kategori:
            kandidat = dalam_kategori

    terbaik = None
    skor_terbaik = -1.0

    for item in kandidat:
        v_item = item["fitur"]
        norm_item = np.linalg.norm(v_item)
        if norm_item == 0:
            continue
        sim = float(np.dot(vektor_user, v_item) / (norm_user * norm_item))
        taste_score = skor_preferensi_resep(item["raw"], preferensi)
        skor_hybrid = (0.75 * sim) + (0.25 * taste_score)
        if skor_hybrid > skor_terbaik:
            skor_terbaik = skor_hybrid
            terbaik = item

    if terbaik is None and len(dataset) > 0:
        terbaik = dataset[0]

    return terbaik, skor_terbaik


# ============================================================================
# 5. GENERATOR RESEP ADAPTIF ALA ANAK KOS
# ============================================================================
def _adaptasi_takaran_dari_referensi(ref_kaggle: dict, porsi: int = 1):
    raw = ref_kaggle.get("raw", {})
    total_volume = (
        parse_kaggle_number(raw.get("milk (in cl)", "0")) * 10
        + parse_kaggle_number(raw.get("filter coffee (in cl)", "0")) * 10
        + parse_kaggle_number(raw.get("cold brew (in cl)", "0")) * 10
    )
    if total_volume <= 0:
        total_volume = 180.0
    scale = max(0.75, min(1.5, porsi))
    target_volume = total_volume * scale

    milk = parse_kaggle_number(raw.get("milk (in cl)", "0")) * 10
    coffee_g = parse_kaggle_number(raw.get("coffee (in grams)", "0"))
    if coffee_g <= 0:
        coffee_g = parse_kaggle_number(raw.get("filter coffee (in cl)", "0")) * 2
    chocolate = parse_kaggle_number(raw.get("chocolate pumps (=30 ml)", "0")) * 30
    tea = parse_kaggle_number(raw.get("infused black tea (in cl)", "0")) * 10

    return {
        "volume": int(round(target_volume)),
        "milk_ml": int(round(milk * scale)) if milk > 0 else 0,
        "coffee_g": round(coffee_g * scale, 1) if coffee_g > 0 else 0.0,
        "chocolate_ml": int(round(chocolate * scale)) if chocolate > 0 else 0,
        "tea_ml": int(round(tea * scale)) if tea > 0 else 0,
    }


def racik_resep_lokal(
    bahan_input: str,
    preferensi: str = "Bebas / Sesuaikan saja",
    porsi: int = 1,
) -> dict:
    """
    Menghasilkan resep lengkap, estetik, dan kreatif berdasarkan input bahan anak kos
    dan referensi proporsi dari dataset Kaggle.
    """
    # 1. Validasi Keamanan Pangan
    pesan_bahaya = validasi_keamanan(bahan_input)
    if pesan_bahaya:
        return {"error": pesan_bahaya}

    teks_lower = normalisasi_bahan(bahan_input)
    pref_lower = preferensi.lower()

    # 2. Vektorisasi & Prediksi ANN
    vektor = ekstrak_fitur_vektor(bahan_input)
    kategori_ann, confidence = prediksi_kategori_ann_detail(vektor)

    # 3. Cari Referensi Resep Kaggle (difilter berdasarkan kategori ANN)
    ref_kaggle, skor_rekomendasi = cari_referensi_terbaik_kaggle(
        vektor,
        kategori_ann,
        preferensi,
    )
    nama_ref = ref_kaggle["nama"]
    size_ref = ref_kaggle["size"]
    harga_ref = ref_kaggle["harga"]
    referensi_str = f"{nama_ref} (ukuran {size_ref}, harga benchmark kafe asli: ${harga_ref})"
    takaran_ref = _adaptasi_takaran_dari_referensi(ref_kaggle, porsi)

    # Deteksi bahan user untuk disesuaikan dalam resep
    is_dingin = any(k in teks_lower for k in ["es", "ice", "dingin", "batu"]) or "dingin" in pref_lower or "segar" in pref_lower
    has_coffee = any(k in teks_lower for k in ["kopi", "coffee", "nescafe", "kapal api", "torabika", "good day", "luwak", "espresso"])
    has_milk = any(k in teks_lower for k in ["susu", "milk", "milku", "ultra", "dancow", "indomilk", "creamer", "skm", "kental manis"])
    has_choco = any(k in teks_lower for k in ["cokelat", "coklat", "milo", "chocolatos", "beng-beng", "chocolate"])
    has_tea = any(k in teks_lower for k in ["teh", "tea", "sariwangi", "sosro", "tong tji", "matcha"])
    has_fruit = any(k in teks_lower for k in ["jeruk", "lemon", "apel", "mangga", "juice", "jus", "nutrisari", "marjan"])
    has_oreo = any(k in teks_lower for k in ["oreo", "biskuit", "regal", "roma", "lotus"])

    # 4. Merancang Nama Menu & Deskripsi Estetik
    if kategori_ann == "Kopi Susu & Creamy":
        nama_menu = "Kos Velvet Latte Macchiato" if is_dingin else "Warm Kosan Flat White"
        if "nescafe" in teks_lower:
            nama_menu = "Nescafe Creamy Foam Velvet"
        elif "good day" in teks_lower:
            nama_menu = "Good Day Dolce Shakerato"
        elif "kapal api" in teks_lower:
            nama_menu = "Kapal Api Spanish Latte Style"

        deskripsi = (
            f"Kombinasi harmonis antara kepekatan kopi dan gurihnya susu yang meniru rasio emas menu {nama_ref} "
            f"dari coffee shop ternama, disesuaikan dengan bahan praktis minimarket untuk kantong anak kos."
        )

    elif kategori_ann == "Cokelat & Mocha":
        nama_menu = "Dorm Dark Choco-Mocha Blast" if has_coffee else "Velvety Iced Chocolate Kosan"
        if "milo" in teks_lower:
            nama_menu = "Milo Dinosaur Coffee-Crema"
        elif "chocolatos" in teks_lower:
            nama_menu = "Chocolatos Royal Choco-Mocha"

        deskripsi = (
            f"Sensasi rasa cokelat pekat nan creamy yang terinspirasi dari resep {nama_ref} standar kafe asli, "
            f"menciptakan minuman mewah dengan budget super ramah mahasiswa."
        )

    elif kategori_ann == "Kopi Hitam & Strong":
        nama_menu = "Iced Americano Shakerato Kosan" if is_dingin else "Classic Bold Long Black Kostan"
        deskripsi = (
            f"Seduhan kopi hitam berkarakter tegas dan wangi, mengadopsi ekstraksi seimbang dari resep {nama_ref} "
            f"di dataset kafe, cocok sebagai 'fuel' begadang nugas malam."
        )

    elif kategori_ann == "Teh & Matcha":
        if "matcha" in teks_lower:
            nama_menu = "Iced Cloud Matcha Latte Kostan"
            deskripsi = f"Minuman teh hijau berlayer cantik terinspirasi resep {nama_ref}, creamy dan menenangkan."
        else:
            nama_menu = "Royal Milk Tea Ala Anak Kos" if has_milk else "Artisan Sweet Herbal Infusion"
            deskripsi = f"Sensasi wangi teh segar berpadu manis seimbang ala resep {nama_ref} kafe modern."

    else:  # Minuman Segar & Buah
        nama_menu = "Tropical Sunrise Mocktail Kosan"
        deskripsi = (
            f"Minuman buah dingin menyegarkan dengan sentuhan asam-manis pas, terinspirasi dari menu "
            f"{nama_ref} kafe, sempurna melepas dahaga di tengah cuaca panas."
        )

    # 5. Susun Bahan & Takaran Realistis
    daftar_bahan = []
    if has_coffee:
        item_kopi = "Kopi instan/sachet pilihan"
        for brand in ["Nescafe Classic", "Good Day", "Kapal Api", "Torabika"]:
            if brand.lower() in teks_lower:
                item_kopi = brand
                break
        takaran_kopi = takaran_ref["coffee_g"] if takaran_ref["coffee_g"] > 0 else 7.0 * porsi
        daftar_bahan.append({"item": item_kopi, "takaran": f"{takaran_kopi:g} g bubuk kopi"})
        daftar_bahan.append({"item": "Air panas mendidih", "takaran": f"{max(40, int(takaran_ref['volume'] * 0.25))} ml"})

    if has_choco:
        item_choco = "Bubuk Cokelat / Milo / Chocolatos"
        for brand in ["Milo", "Chocolatos", "Beng-Beng Drink", "Ovaltine"]:
            if brand.lower() in teks_lower:
                item_choco = brand
                break
        takaran_coklat = takaran_ref["chocolate_ml"] if takaran_ref["chocolate_ml"] > 0 else 30 * porsi
        daftar_bahan.append({"item": item_choco, "takaran": f"{takaran_coklat} ml setara bubuk/sirup cokelat"})

    if has_tea:
        item_teh = "Matcha bubuk" if "matcha" in teks_lower else "Teh celup/bubuk"
        takaran_teh = (
            f"{max(1, porsi)} sdt matcha (larutkan air hangat)"
            if "matcha" in teks_lower
            else f"{max(1, porsi)} kantong teh (seduh air panas {max(60, takaran_ref['tea_ml'])} ml)"
        )
        daftar_bahan.append({"item": item_teh, "takaran": takaran_teh})

    if has_milk:
        item_susu = "Susu UHT Full Cream / Susu Evaporasi"
        for brand in ["Milku", "Ultra Milk", "Indomilk", "Dancow"]:
            if brand.lower() in teks_lower:
                item_susu = f"Susu {brand}"
                break
        takaran_susu = takaran_ref["milk_ml"] if takaran_ref["milk_ml"] > 0 else 120 * porsi
        daftar_bahan.append({"item": item_susu, "takaran": f"{takaran_susu} ml"})

    # Pemanis
    if "skm" in teks_lower or "kental manis" in teks_lower:
        daftar_bahan.append({"item": "Susu Kental Manis (SKM)", "takaran": "1 - 2 sdm (sesuaikan selera)"})
    elif "madu" in teks_lower:
        daftar_bahan.append({"item": "Madu murni", "takaran": "1 sdm"})
    elif "sirup" in teks_lower or "marjan" in teks_lower:
        daftar_bahan.append({"item": "Sirup rasa pilihan", "takaran": "1.5 sdm (15 ml)"})
    elif "manis" in pref_lower or not (has_milk or has_choco):
        daftar_bahan.append({"item": "Gula pasir / gula aren", "takaran": "1 - 1.5 sdm"})

    if has_oreo:
        daftar_bahan.append({"item": "Oreo / Biskuit", "takaran": "2 keping (hancurkan kasar sebagai topping)"})

    if is_dingin:
        daftar_bahan.append({"item": "Es batu", "takaran": "Secukupnya (6-8 balok es)"})

    # Fallback jika input pengguna sangat singkat
    if len(daftar_bahan) == 0:
        daftar_bahan.append({"item": bahan_input, "takaran": "1 porsi secukupnya"})
        daftar_bahan.append({"item": "Air matang / es batu", "takaran": f"{150 * porsi} ml"})

    # 6. Susun Langkah Pembuatan Praktis Ala Anak Kos
    langkah = []
    step_no = 1

    if has_coffee or has_choco or "matcha" in teks_lower:
        langkah.append(
            f"Langkah {step_no}: Masukkan bubuk minuman ke dalam cangkir, lalu tuangkan 40-50 ml air panas. "
            "Aduk cepat menggunakan sendok hingga bubuk larut sempurna dan tidak ada butiran menggumpal."
        )
        step_no += 1

    if has_milk:
        langkah.append(
            f"Langkah {step_no} (Trik Barista Kos): Jika punya tumbler atau botol minum bekas bersih bertutup, "
            "tuangkan susu cair ke dalamnya, lalu kocok kencang selama 20-30 detik untuk menghasilkan busa lembut (foam) ala kafe!"
        )
        step_no += 1

    if is_dingin:
        langkah.append(
            f"Langkah {step_no}: Siapkan gelas saji utama, lalu isi dengan es batu hingga 3/4 tinggi gelas."
        )
        step_no += 1

        if has_milk:
            langkah.append(
                f"Langkah {step_no}: Tuang susu cair secara perlahan di atas es batu."
            )
            step_no += 1

        if has_coffee:
            langkah.append(
                f"Langkah {step_no}: Tuangkan larutan kopi pekat secara perlahan tepat di atas permukaan es batu. "
                "Trik ini akan menciptakan efek dua lapisan warna (layering gradient) estetik yang siap difoto!"
            )
            step_no += 1
        elif has_choco or has_tea:
            langkah.append(
                f"Langkah {step_no}: Tuangkan larutan utama perlahan ke dalam gelas."
            )
            step_no += 1
    else:
        langkah.append(
            f"Langkah {step_no}: Tuangkan susu hangat / air panas ke dalam cangkir dan aduk hingga merata seimbang."
        )
        step_no += 1

    if has_oreo:
        langkah.append(
            f"Langkah {step_no}: Taburkan remahan biskuit di atas foam sebagai garnish sentuhan akhir."
        )
        step_no += 1

    langkah.append(
        f"Langkah {step_no}: Aduk rata sebelum dinikmati untuk perpaduan rasa yang pas dan nikmat!"
    )

    # 7. Tips Barista Khusus
    if "manis" in pref_lower:
        tips = "Larutkan pemanis saat cairan masih panas agar larut sempurna dan tidak menyisakan butiran gula di dasar es."
    elif "creamy" in pref_lower or "gurih" in pref_lower:
        tips = "Kocok susu cair dalam botol tertutup selama 30 detik untuk menciptakan microfoam creamy yang membungkus rasa kopi."
    elif "pahit" in pref_lower or "strong" in pref_lower:
        tips = "Gunakan hanya 30 ml air panas saat melarutkan kopi agar rasa 'bold' tetap dominan saat es batu mulai mencair."
    else:
        tips = f"Rasio takaran ini terinspirasi dari formula {nama_ref} di dataset Kaggle ({ref_kaggle.get('harga', '5.0')}$ di kafe). Kocok susu dingin di botol tertutup untuk sensasi kafe bintang lima."

    return {
        "nama_menu": nama_menu,
        "deskripsi": deskripsi,
        "kategori_ann": kategori_ann,
        "confidence_ann": round(confidence * 100, 1),
        "skor_kemiripan_resep": round(max(0.0, min(1.0, skor_rekomendasi)) * 100, 1),
        "porsi": porsi,
        "estimasi_biaya": round(max(3000, 2500 * porsi + len(daftar_bahan) * 700), -2),
        "estimasi_nutrisi": {
            "kalori_kcal": 80 * porsi + (60 if has_milk else 0) + (90 if has_choco else 0),
            "gula_perkiraan_g": (12 if "manis" in pref_lower or "skm" in teks_lower else 6) * porsi,
        },
        "bahan": daftar_bahan,
        "langkah": langkah,
        "tips": tips,
        "referensi_dataset": referensi_str
    }
