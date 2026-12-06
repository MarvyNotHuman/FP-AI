# ☕ AI Barista Anak Kos

### Local AI-Powered Beverage Recommendation & Recipe Generator

Sistem cerdas peracik minuman berbasis **Artificial Intelligence (AI)** yang mengubah bahan-bahan sederhana dari minimarket atau warung sekitar kos menjadi resep minuman kreatif ala kafe.

AI Barista Anak Kos mengadaptasi proporsi resep dari dataset coffee shop profesional di Kaggle menggunakan **Artificial Neural Network (ANN)** dan **Case-Based Reasoning (CBR)**. Sistem dirancang berjalan secara lokal tanpa API AI eksternal serta dilengkapi penyimpanan riwayat eksperimen menggunakan SQLite.

---

## 📌 Tentang Proyek

AI Barista Anak Kos merupakan aplikasi rekomendasi dan peracik minuman yang membantu mahasiswa menciptakan minuman kreatif berdasarkan bahan yang tersedia, preferensi rasa, dan kondisi anak kos.

Alih-alih menggunakan resep generik, sistem memanfaatkan dataset resep minuman profesional sebagai referensi komposisi. Resep tersebut kemudian diadaptasi ke satuan yang lebih praktis dan terjangkau, seperti sachet, sendok makan, dan gelas.

### 🎯 Tujuan

- Menghasilkan rekomendasi minuman kreatif dari bahan yang tersedia.
- Mengadaptasi resep minuman profesional menjadi versi praktis anak kos.
- Mengimplementasikan Machine Learning menggunakan Artificial Neural Network.
- Menerapkan Case-Based Reasoning untuk mencari resep referensi yang serupa.
- Menyediakan sistem AI lokal yang dapat dijalankan tanpa API eksternal.
- Menyimpan riwayat eksperimen racikan ke database lokal.

---

## ✨ Fitur Utama

| Fitur | Deskripsi |
|---|---|
| 🧠 AI Recipe Generator | Menghasilkan rekomendasi dan formula minuman menggunakan model ANN lokal. |
| 🧪 Ingredient-Based Mixing | Meracik minuman berdasarkan bahan yang tersedia. |
| 🎯 Taste Preference | Menyesuaikan racikan berdasarkan preferensi pengguna. |
| 📊 Kaggle Recipe Matching | Mencari resep profesional yang paling relevan menggunakan Cosine Similarity. |
| 🥤 Anak Kos Adaptation | Mengubah takaran profesional menjadi satuan praktis dan ekonomis. |
| 🛡️ Food Safety Filter | Menolak bahan berbahaya atau bahan non-konsumsi. |
| 📚 Recipe History | Menyimpan dan melihat riwayat racikan sebelumnya. |
| ⭐ Favorit & Hapus Riwayat | Menandai resep favorit dan menghapus riwayat. |
| 🥛 Pilihan Porsi | Menyesuaikan 1, 2, atau 3 gelas. |
| 🖨️ Cetak / PDF | Menyimpan resep menggunakan dialog cetak browser. |
| 💾 Local Database | Menggunakan SQLite untuk penyimpanan data secara lokal. |
| 🌐 Web Interface | Antarmuka web untuk berinteraksi dengan sistem AI Barista. |

---

## 🧠 Artificial Intelligence Architecture

Proyek ini menggabungkan beberapa pendekatan Artificial Intelligence untuk menghasilkan rekomendasi minuman.

### 1. Dataset Reference — Kaggle

Dataset yang digunakan sebagai referensi berasal dari:

**Coffee Shop Chain Recipes**

Dataset terdiri dari:

- 87 resep minuman kafe.
- 21 dimensi fitur bahan numerik.
- Data komposisi bahan minuman profesional.
- Dataset harga minuman melalui `prices.csv`.

Fitur bahan mencakup komposisi seperti:

- Milk quantity
- Ice cubes
- Ristretto / espresso dose
- Syrup pumps
- Natural fruit extract
- Chocolate pumps
- Tea infusion
- Coconut milk
- Speculoos
- Dan berbagai komponen minuman lainnya.

Dataset ini digunakan sebagai basis pembelajaran model dan referensi komposisi resep.

---

### 2. Artificial Neural Network (ANN)

Model klasifikasi minuman dibangun menggunakan **TensorFlow / Keras**.

#### Model Architecture

| Layer | Configuration |
|---|---|
| Input Layer | 21 numerical features |
| Hidden Layer 1 | 32 neurons, ReLU |
| Dropout | Rate 0.1 |
| Hidden Layer 2 | 16 neurons, ReLU |
| Output Layer | 5 neurons, Softmax |

#### Output Classification

Model mengklasifikasikan minuman ke dalam lima kategori:

| No. | Category | Examples |
|---|---|---|
| 1 | Kopi Susu & Creamy | Latte, Cappuccino, Macchiato |
| 2 | Kopi Hitam & Strong | Espresso, Ristretto, Long Black, Filter Coffee |
| 3 | Cokelat & Mocha | Mocha, Iced Chocolate, Viennese Coffee |
| 4 | Teh & Matcha | Matcha Latte, Chai Latte, Fruit Iced Tea |
| 5 | Minuman Segar & Buah | Smoothie, Fresh Fruit Juice, Milkshake |

#### Model Evaluation

| Metric | Result |
|---|---|
| Training Accuracy | **98.04%** |
| Validation Accuracy | Terlapor melalui proses Early Stopping |
| Testing Accuracy | **77.78%** |
| Stratified 5-Fold CV Accuracy | **94.25% ± 5.12%** |
| Training Framework | TensorFlow / Keras |
| Training Epochs | Maksimal 60 dengan Early Stopping |
| Output Activation | Softmax |

> Angka testing dan cross-validation dapat berubah saat training dijalankan ulang karena kondisi data dan inisialisasi acak. Gunakan nilai terbaru pada `model_metadata.json` sebagai catatan hasil evaluasi.

---

### 3. Case-Based Reasoning (CBR)

Sistem menggunakan pendekatan **Case-Based Reasoning** untuk mencari resep minuman profesional yang memiliki komposisi bahan paling mirip dengan input pengguna.

Proses pencarian menggunakan **Cosine Similarity** untuk membandingkan vektor bahan pengguna dengan vektor komposisi resep pada dataset Kaggle. Skor akhir juga memperhitungkan preferensi rasa secara numerik dengan bobot 75% kemiripan bahan dan 25% kecocokan preferensi.

Resep dengan nilai similarity tertinggi digunakan sebagai referensi komposisi dalam proses adaptasi resep.

#### Workflow

1. Pengguna memasukkan bahan yang tersedia.
2. Sistem mengubah input menjadi representasi fitur numerik.
3. Sistem membandingkan vektor input dengan resep pada dataset.
4. Cosine Similarity digunakan untuk menghitung tingkat kemiripan.
5. Resep referensi terdekat dipilih sebagai acuan.
6. Komposisi referensi digunakan untuk menurunkan takaran susu, kopi, cokelat, dan teh.
7. Sistem mengadaptasi komposisi menjadi resep versi anak kos.

---

### 4. Kaggle-to-Anak-Kos Adaptation Engine

Sistem mengadaptasi komposisi resep kafe profesional menjadi takaran yang lebih mudah digunakan mahasiswa.

| Professional Measurement | Anak Kos Measurement |
|---|---|
| Centiliter (cl) | Gelas / takaran sederhana |
| Espresso shot | Kopi instan / kopi sachet |
| Syrup pump | Sendok makan / sendok teh |
| Milk quantity | Takaran gelas |
| Ice cubes | Es batu secukupnya |

Adaptasi dilakukan agar resep lebih realistis, mudah dibuat, dan menggunakan bahan yang lebih mudah ditemukan di sekitar kos.

---

### 5. Food Safety Filter

Sistem dilengkapi filter keamanan bahan berbasis aturan (*rule-based filtering*) untuk mencegah penggunaan bahan berbahaya atau bahan yang tidak diperuntukkan bagi konsumsi.

Contoh bahan yang ditolak:

- Deterjen
- Sabun
- Pemutih
- Bahan kimia non-konsumsi

Filter ini menjadi lapisan keamanan sebelum proses rekomendasi dan pembuatan resep dilakukan.

---

## 🔄 System Workflow

```mermaid
flowchart TD
    A[User Input Ingredients] --> B[Food Safety Filter]
    B --> C[Ingredient Vectorization]
    C --> D[ANN Classification]
    D --> E[Drink Category Prediction]
    E --> F[Kaggle Recipe Matching]
    F --> G[Cosine Similarity]
    G --> H[Recipe Adaptation Engine]
    H --> I[Generated Drink Recipe]
    I --> J[Save to SQLite]
    J --> K[Recipe History]
```

---

## 🗄️ Database Architecture

Aplikasi menggunakan **SQLite** sebagai database lokal yang disimpan dalam file `barista.db` dan dikelola melalui `database.py`.

### Table: `resep`

| Column | Data Type | Description |
|---|---|---|
| `id` | INTEGER (PK) | Primary key dengan auto increment. |
| `bahan_input` | TEXT | Bahan mentah yang dimasukkan pengguna. |
| `nama_menu` | TEXT | Nama menu hasil racikan AI. |
| `deskripsi` | TEXT | Deskripsi profil rasa dan karakter minuman. |
| `bahan_json` | TEXT (JSON) | Array bahan beserta takarannya. |
| `langkah_json` | TEXT (JSON) | Array langkah pembuatan minuman. |
| `tips` | TEXT | Tips penyajian atau racikan. |
| `referensi_dataset` | TEXT | Resep referensi Kaggle dan benchmark harga. |
| `favorit` | INTEGER | Status resep favorit (`0` atau `1`). |
| `created_at` | TIMESTAMP | Waktu pembuatan resep. |

---

## 🔌 Backend API

Backend menggunakan Flask untuk menyediakan endpoint yang menghubungkan frontend dengan sistem AI dan database.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Menampilkan halaman utama aplikasi. |
| `POST` | `/api/racik` | Menghasilkan resep berdasarkan bahan dan preferensi pengguna. |
| `GET` | `/api/riwayat?limit=...` | Mengambil riwayat resep terbaru (dibatasi 1–100). |
| `GET` | `/api/riwayat/<id>` | Mengambil detail resep berdasarkan ID. |
| `DELETE` | `/api/riwayat/<id>` | Menghapus resep dari riwayat. |
| `PATCH` | `/api/riwayat/<id>/favorit` | Mengubah status favorit. |

---

## 🛠️ Tech Stack

| Technology | Usage |
|---|---|
| Python | Backend & AI processing |
| Flask | Web framework & REST API |
| TensorFlow / Keras | Artificial Neural Network |
| NumPy | Numerical computation |
| Pandas | Dataset processing |
| Scikit-learn | Machine Learning utilities |
| SQLite | Local database |
| HTML | Web structure |
| CSS | Interface styling |
| JavaScript | Frontend interaction & AJAX |
| Kaggle Dataset | Professional beverage recipe reference |

---

## 📁 Project Structure

```text
ai-barista-anak-kos/
│
├── dataset/
│   ├── recipes.csv
│   └── prices.csv
│
├── templates/
│   └── index.html
│
├── static/
│   ├── style.css
│   ├── script.js
│   └── logo.png
│
├── tests/
│   └── test_regression.py
│
├── app.py
├── ai_barista_engine.py
├── train_ann.py
├── database.py
│
├── barista_model.keras
├── model_metadata.json
├── requirements.txt
└── README.md
```

### File Description

| File | Description |
|---|---|
| `app.py` | Flask server dan routing API. |
| `ai_barista_engine.py` | Engine AI untuk vectorization, ANN inference, recipe matching, dan recipe generation. |
| `train_ann.py` | Script training model ANN. |
| `database.py` | Pengelolaan koneksi dan query SQLite. |
| `barista_model.keras` | Model ANN yang telah dilatih. |
| `model_metadata.json` | Metadata feature scaling dan label kategori model. |
| `recipes.csv` | Dataset referensi resep minuman. |
| `prices.csv` | Data benchmark harga minuman. |
| `requirements.txt` | Daftar dependensi Python. |

---

## 🚀 Getting Started

### Prerequisites

Pastikan perangkat telah memiliki:

- Python 3.10 atau Python 3.11
- Git (opsional, untuk cloning repository)

### 1. Clone Repository

```bash
git clone https://github.com/USERNAME/ai-barista-anak-kos.git
```

Masuk ke direktori proyek:

```bash
cd ai-barista-anak-kos
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

### 3. Activate Virtual Environment

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
python app.py
```

Buka browser dan akses:

```text
http://127.0.0.1:5000
```

Untuk deployment lokal atau pengujian, pengaturan server dapat diatur melalui environment variable:

```bash
set FLASK_DEBUG=0
set FLASK_HOST=127.0.0.1
set FLASK_PORT=5000
set BARISTA_DB_PATH=C:\data\barista.db
python app.py
```

---

## 🧪 Model Training

Model ANN yang sudah dilatih tersedia dalam file `barista_model.keras` beserta metadata `model_metadata.json`.

Training ulang model dapat dilakukan secara opsional menggunakan dataset yang tersedia.

```bash
python train_ann.py
```

Proses training meliputi:

1. Membaca dataset resep dari `dataset/recipes.csv`.
2. Memperbaiki parsing nilai numerik, termasuk nilai desimal pada `coffee (in grams)`.
3. Mempersiapkan 21 fitur input.
4. Membagi data secara stratified menjadi training, validation, dan testing.
5. Fit `StandardScaler` hanya pada data training.
6. Melatih model Artificial Neural Network dengan Early Stopping.
7. Mengevaluasi performa menggunakan loss, accuracy, confusion matrix, precision, recall, dan F1-score.
8. Menjalankan stratified 5-fold cross-validation.
9. Menyimpan model terbaru dan metadata.

## 🧪 Automated Tests

Regression test dapat dijalankan dengan:

```bash
python -m unittest discover -s tests -v
```

Pengujian saat ini mencakup ekstraksi bahan/sinonim, parser nilai Kaggle, validasi payload API, operasi favorit/hapus riwayat, dan pemeriksaan bahwa riwayat tidak dirender menggunakan `innerHTML`.

---

## 🤖 Local AI — No External AI API

AI Barista Anak Kos dirancang sebagai sistem **Local AI**.

| Component | Implementation |
|---|---|
| AI Inference | Local ANN model |
| Model Training | TensorFlow / Keras |
| Recipe Matching | Cosine Similarity |
| Dataset | Local Kaggle dataset |
| Database | SQLite |
| Backend | Flask |
| External AI API | Not Used |

> Seluruh proses klasifikasi dan inferensi model dilakukan secara lokal. Aplikasi tidak menggunakan API eksternal seperti Gemini API maupun OpenAI API.

---

## 📊 AI Implementation Summary

| AI Concept | Implementation |
|---|---|
| Artificial Neural Network | Klasifikasi kategori minuman |
| Deep Learning | Training dan inference model ANN |
| Feature Vectorization | Mengubah bahan menjadi representasi numerik |
| Cosine Similarity | Mencari resep referensi terdekat |
| Case-Based Reasoning | Mengadaptasi resep berdasarkan kasus serupa |
| Rule-Based System | Filter keamanan bahan |
| Data Adaptation | Mengadaptasi resep kafe menjadi versi anak kos |

---

## 🎓 Academic Project

Proyek ini dikembangkan sebagai implementasi konsep Artificial Intelligence, Machine Learning, dan pengolahan dataset dalam aplikasi berbasis web.

Fokus implementasi meliputi:

- Penerapan Artificial Neural Network.
- Pengolahan dataset dan feature engineering.
- Klasifikasi kategori minuman.
- Similarity-based recipe matching.
- Case-Based Reasoning.
- Rule-based food safety filtering.
- Integrasi AI dengan web application.
- Local database management menggunakan SQLite.

---

## 👨‍💻 Contributors

Developed as an academic Artificial Intelligence project.

---

<p align="center">
  <b>☕ AI Barista Anak Kos</b><br>
  <i>Turning simple ingredients into creative café-style drinks.</i>
</p>
