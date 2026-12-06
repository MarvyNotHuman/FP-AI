"""
app.py
------
Backend Flask untuk "AI Barista Anak Kos".
100% Mandiri Menggunakan Model AI Lokal (ANN) dan Dataset Kaggle
("Coffee Shop Chain Recipes"). Bebas dari API Pihak Ketiga (100% Offline Machine Learning).

Alur:
1. Frontend kirim POST /api/racik dengan { "bahan": "Nescafe sachet + Milku cokelat", "preferensi": "manis" }
2. AI Barista Engine memvalidasi keamanan pangan bahan input.
3. Model ANN ('barista_model.keras') memprediksi kategori minuman dari fitur bahan.
4. Content-Based Matching mencari resep proporsi kafe terdekat dari dataset Kaggle (recipes.csv + prices.csv).
5. Generator lokal menyusun resep estetik, takaran, langkah pembuatan, dan tips barista.
6. Hasilnya disimpan ke SQLite via database.py, lalu dikirim balik ke frontend.
7. Frontend juga bisa GET /api/riwayat untuk menampilkan riwayat eksperimen.
"""

from flask import Flask, request, jsonify, render_template
import database
import ai_barista_engine
import os

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024

# Inisialisasi database SQLite saat aplikasi dimulai
database.init_db()

# Preload model ANN dan dataset Kaggle saat server boot
ai_barista_engine.load_model_and_metadata()
ai_barista_engine.load_kaggle_dataset()


@app.route("/")
def index():
    """Halaman antarmuka utama."""
    return render_template("index.html")


@app.route("/api/racik", methods=["POST"])
def racik():
    """
    Endpoint utama peracik resep AI Barista.
    Menerima bahan & preferensi user, lalu meracik resep secara cerdas
    berdasarkan model ANN lokal dan dataset Kaggle.
    """
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({"error": "Format JSON tidak valid."}), 400

    bahan_input = data.get("bahan")
    preferensi = data.get("preferensi", "Bebas / Sesuaikan saja")
    porsi = data.get("porsi", 1)

    if not isinstance(bahan_input, str):
        return jsonify({"error": "Field bahan harus berupa teks."}), 400
    if not isinstance(preferensi, str):
        return jsonify({"error": "Field preferensi harus berupa teks."}), 400
    bahan_input = bahan_input.strip()
    preferensi = preferensi.strip()

    if len(bahan_input) > 500:
        return jsonify({"error": "Bahan maksimal 500 karakter."}), 400
    if len(preferensi) > 100:
        return jsonify({"error": "Preferensi maksimal 100 karakter."}), 400
    if isinstance(porsi, bool) or not isinstance(porsi, int) or porsi not in (1, 2, 3):
        return jsonify({"error": "Porsi harus bernilai 1, 2, atau 3."}), 400

    if not bahan_input:
        return (
            jsonify({"error": "Bahan tidak boleh kosong. Coba tulis dulu isi kulkas/lacimu!"}),
            400,
        )

    # Racik resep dengan AI Barista Engine lokal (Kaggle Dataset + Model ANN)
    resep = ai_barista_engine.racik_resep_lokal(bahan_input, preferensi, porsi=porsi)

    # Jika terdeteksi bahan tidak aman / non-pangan
    if "error" in resep:
        return jsonify({"error": resep["error"]}), 422

    # Simpan hasil racikan ke database SQLite lokal
    new_id = database.simpan_resep(
        bahan_input, resep, resep.get("referensi_dataset", "")
    )
    resep["id"] = new_id

    return jsonify(resep), 200


@app.route("/api/riwayat", methods=["GET"])
def riwayat():
    """Ambil daftar riwayat eksperimen resep."""
    limit = request.args.get("limit", default=50, type=int)
    limit = max(1, min(limit or 50, 100))
    daftar = database.ambil_riwayat(limit=limit)
    return jsonify(daftar), 200


@app.route("/api/riwayat/<int:resep_id>", methods=["DELETE"])
def hapus_riwayat(resep_id):
    if not database.hapus_resep(resep_id):
        return jsonify({"error": "Resep tidak ditemukan"}), 404
    return jsonify({"message": "Resep berhasil dihapus"}), 200


@app.route("/api/riwayat/<int:resep_id>/favorit", methods=["PATCH"])
def ubah_favorit(resep_id):
    data = request.get_json(silent=True) or {}
    favorit = data.get("favorit")
    if not isinstance(favorit, bool):
        return jsonify({"error": "Field favorit harus berupa boolean."}), 400
    if not database.ubah_favorit(resep_id, favorit):
        return jsonify({"error": "Resep tidak ditemukan"}), 404
    return jsonify({"id": resep_id, "favorit": favorit}), 200


@app.route("/api/riwayat/<int:resep_id>", methods=["GET"])
def detail_riwayat(resep_id):
    """Ambil satu resep spesifik berdasarkan ID."""
    resep = database.ambil_resep_by_id(resep_id)
    if not resep:
        return jsonify({"error": "Resep tidak ditemukan"}), 404
    return jsonify(resep), 200


if __name__ == "__main__":
    print("[SERVER] Menjalankan AI Barista Anak Kos di http://127.0.0.1:5000 ...")
    app.run(
        debug=os.getenv("FLASK_DEBUG", "0") == "1",
        host=os.getenv("FLASK_HOST", "127.0.0.1"),
        port=int(os.getenv("FLASK_PORT", "5000")),
    )
