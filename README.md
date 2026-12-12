# Model Klasifikasi Analisis Sentimen Pelanggan — Disuruhsuruh

Model machine learning dan REST API untuk mengklasifikasikan sentimen ulasan pelanggan website **Disuruhsuruh** menjadi dua kelas (**Positif = `1`**, **Negatif = `0`**) setelah layanan selesai dikerjakan, untuk ditampilkan pada **Dashboard Admin**.

Layanan yang dicakup:
- `antar_barang_motor`
- `antar_barang_mobil`
- `titip_beli`
- `cleaning_ruangan`
- `cleaning_tandon_air`

---

## Ringkasan Arsitektur & Performa

Model dibangun menggunakan pendekatan **Classical ML** yang ringan untuk server CPU dengan batas **512 MB RAM**:
- **Preprocessing (`src/preprocessing.py`):** Normalisasi teks Bahasa Indonesia (`IndonesianTextNormalizer`), pemetaan slang/singkatan kasual, dan *negation joining* (`tidak_X`, `kurang_X`, `belum_X`, `bukan_X`, `jangan_X`, `tanpa_X`) agar frasa seperti *"gak pernah kecewa"* atau *"tanpa mengeluh"* tidak terbaca sebagai sentimen negatif.
- **Ekstraksi Fitur:** `FeatureUnion` dari TF-IDF level kata (`ngram_range=(1, 2)`, `max_features=20000`) dan TF-IDF level subword karakter (`char_wb`, `ngram_range=(3, 5)`, `max_features=25000`).
- **Classifier Terpilih:** `LogisticRegression(C=4.0, max_iter=1000)` (`tfidf-classical-v1.0.0`), ukuran artefak **`0.118 MB`**.
- **Performa Runtime Live (`uvicorn --workers 1`):** Memori RSS **`177.1 MB`** dengan latensi inferensi **`8.63 ms`** per ulasan.

### Hasil Evaluasi

**5-Fold Stratified Cross-Validation (2.157 baris gabungan data latih):**
- Macro F1: **`0.9759`** | Negative Recall: **`0.9805`** | ROC-AUC: **`0.9981`**

**Evaluasi Hold-Out:**

| Dataset Uji | Jumlah | Macro F1 | Accuracy | Recall Negatif (`0`) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `data/sentiment_test_external.csv` | 497 | **0.9859** | 0.9859 | 0.9799 | 0.9993 |
| `data/sentiment_test_disuruhsuruh.csv` | 125 | **0.8408** | 0.8800 | 0.9600 | 0.9776 |
| `data/disuruhsuruh_tandon_test.csv` | 40 | **0.9250** | 0.9250 | 0.9000 | 0.9825 |

---

## Struktur Proyek

```text
├── artifacts/
│   ├── sentiment_pipeline.joblib             # Pipeline model siap deploy (0.118 MB)
│   ├── sentiment_pipeline_base_only.joblib   # Pipeline baseline tanpa data domain ekstra
│   ├── model_metadata.json                   # Versi model & leaderboard CV
│   └── evaluation_report.json                # Laporan evaluasi hold-out & error analysis
├── data/
│   ├── sentiment_train.csv                   # Data latih utama (1.987 baris)
│   ├── disuruhsuruh_domain_extra_train.csv   # Tambahan data latih domain tandon air & titip beli (170 baris)
│   ├── sentiment_test_external.csv           # Data uji eksternal seimbang (497 baris)
│   ├── sentiment_test_disuruhsuruh.csv       # Data uji domain Disuruhsuruh (125 baris)
│   └── disuruhsuruh_tandon_test.csv          # Data uji khusus cleaning_tandon_air & titip_beli (40 baris)
├── notebooks/
│   └── sentiment_modeling_disuruhsuruh.ipynb # Notebook eksplorasi, training, visualisasi, & simulasi
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                      # Normalizer & negation joining
│   ├── train.py                              # Training, 5-fold CV, & export model
│   ├── evaluate.py                           # Evaluasi multi-dataset & error analysis
│   └── api.py                                # FastAPI inference service
├── tests/
│   └── test_api_and_model.py                 # Automated unit & API tests
├── Dockerfile
├── requirements.txt                          # Dependensi runtime produksi
├── requirements-dev.txt                      # Dependensi training, notebook, & testing
└── README_INTEGRATION.md                     # Panduan deploy & kontrak integrasi tim FS
```

---

## Cara Menjalankan Secara Lokal

### 1. Instalasi Dependensi

Untuk pengembangan, training, dan testing:
```bash
pip install -r requirements-dev.txt
```

Untuk runtime API produksi saja:
```bash
pip install -r requirements.txt
```

### 2. Training, Evaluasi & Pengujian

```bash
python src/train.py
python src/evaluate.py
pytest -v
```

### 3. Menjalankan API Server

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --workers 1
```

Dokumentasi interaktif Swagger UI tersedia di `http://localhost:8000/docs`.

---

## Ringkasan API Endpoint

| Method & Path | Deskripsi |
| :--- | :--- |
| `GET /health` | Status service, `model_version`, `selected_model`, dan daftar kelas |
| `POST /predict` | Klasifikasi sentimen 1 ulasan pelanggan |
| `POST /predict/batch` | Klasifikasi massal hingga 100 ulasan per request |

**Contoh Request (`POST /predict`):**
```json
{
  "text": "Kuras tandonnya bersih banget, lumut hilang dan air langsung jernih.",
  "service_category": "cleaning_tandon_air",
  "order_id": "ORD-20261212-001"
}
```

**Contoh Response (`200 OK`):**
```json
{
  "order_id": "ORD-20261212-001",
  "service_category": "cleaning_tandon_air",
  "label": 1,
  "sentiment": "positive",
  "confidence": 0.9109,
  "probabilities": {
    "negative": 0.0891,
    "positive": 0.9109
  },
  "needs_manual_review": false,
  "model_version": "tfidf-classical-v1.0.0",
  "latency_ms": 8.63
}
```

Untuk panduan lengkap deployment (Git, Docker, server 512 MB RAM) serta rekomendasi skema database dan Dashboard Admin tim Full-Stack, lihat [README_INTEGRATION.md](README_INTEGRATION.md).
