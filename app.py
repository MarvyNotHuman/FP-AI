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

app = Flask(__name__)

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
    bahan_input = (data.get("bahan") or "").strip()
    preferensi = (data.get("preferensi") or "Bebas / Sesuaikan saja").strip()

    if not bahan_input:
        return (
            jsonify({"error": "Bahan tidak boleh kosong. Coba tulis dulu isi kulkas/lacimu!"}),
            400,
        )

    # Racik resep dengan AI Barista Engine lokal (Kaggle Dataset + Model ANN)
    resep = ai_barista_engine.racik_resep_lokal(bahan_input, preferensi)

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
    daftar = database.ambil_riwayat(limit=limit)
    return jsonify(daftar), 200


@app.route("/api/riwayat/<int:resep_id>", methods=["GET"])
def detail_riwayat(resep_id):
    """Ambil satu resep spesifik berdasarkan ID."""
    resep = database.ambil_resep_by_id(resep_id)
    if not resep:
        return jsonify({"error": "Resep tidak ditemukan"}), 404
    return jsonify(resep), 200


if __name__ == "__main__":
    print("[SERVER] Menjalankan AI Barista Anak Kos di http://127.0.0.1:5000 ...")
    app.run(debug=True, port=5000)
