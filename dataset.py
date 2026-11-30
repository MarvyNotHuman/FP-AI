"""
dataset.py
----------
Modul pembantu untuk mengelola dan memuat data dari Kaggle
"Coffee Shop Chain Recipes" (recipes.csv & prices.csv).
"""

import ai_barista_engine

get_dataset = ai_barista_engine.load_kaggle_dataset


def cari_referensi(bahan_input: str, n: int = 2):
    """Mencari referensi resep Kaggle terdekat berdasarkan input bahan."""
    vektor = ai_barista_engine.ekstrak_fitur_vektor(bahan_input)
    kat = ai_barista_engine.prediksi_kategori_ann(vektor)
    ref = ai_barista_engine.cari_referensi_terbaik_kaggle(vektor, kat)
    return [ref] if ref else []


def nama_referensi_saja(daftar_referensi: list) -> str:
    """Ambil nama resep referensi saja."""
    if not daftar_referensi:
        return ""
    return ", ".join(r["nama"] for r in daftar_referensi)
