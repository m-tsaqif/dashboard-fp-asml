# PsychGraph v2.1 — Dashboard Radar Risiko Blunder Catur Blitz

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://dashboard-fp-asml-ybg5zamoyuwr8yq9zowxge.streamlit.app/)

**Live Demo:** https://dashboard-fp-asml-ybg5zamoyuwr8yq9zowxge.streamlit.app/

Aplikasi web interaktif berbasis **Streamlit** untuk memprediksi probabilitas *blunder* sekuensial secara *realtime* pada catur Blitz daring menggunakan model terlatih **PsychGraph Inverted Transformer dengan Prior Kausal** (`970.767` parameter).

> **Konteks Riset:** *Prediksi Risiko Blunder pada Catur Blitz Menggunakan PsychGraph Inverted Transformer dengan Prior Kausal* — Final Project EAS ASML (Kelompok 2), Departemen Statistika, Fakultas Sains dan Analitika Data, Institut Teknologi Sepuluh Nopember (ITS).

---

## Fitur Utama

### 0. Panduan Fitur Interaktif (*Spotlight Guided Tour*)
- Saat aplikasi pertama kali dibuka, panduan interaktif otomatis menyorot setiap kotak fitur secara berurutan (**Langkah 1–6**) lengkap dengan efek *spotlight highlight*, tombol **Sebelumnya / Lanjut / Lewati**, serta tombol **Ulangi panduan fitur** di sidebar kapan saja dibutuhkan.
- Tema bawaan menggunakan **Light Mode** modern bernuansa biru-navy bersih (tetap dilengkapi *toggle* ke **Dark Mode** di menu *Settings* pojok kanan atas).

### 1. Arena Blitz Live & Radar PsychGraph (`app_pages/live_arena.py`)
- **Papan Catur SVG Interaktif (Streamlit CCv2):** Mendukung *drag-and-drop* dan *click-to-move*, indikator langkah legal, modal promosi pion, *eval bar*, jam Blitz *millisecond* (`180+2` / `180+0`), serta *toggle* **Overlay Fragility** yang menyorot bidak rapuh yang sedang diserang.
- **Lawan AI Bawaan + Dukungan Opsional Stockfish UCI:** Langsung bisa dimainkan tanpa instalasi binary eksternal menggunakan engine *pure-Python* PeSTO Alpha-Beta terkalibrasi Elo (`900–2400`), atau dihubungkan ke binary Stockfish lokal melalui sidebar.
- **Inferensi CPU PsychGraph Realtime:** Sebelum setiap giliran, mengekstrak 14 kanal deret waktu kausal (dinamika evaluasi, jejak *Tilt*, penggunaan jam kedua pemain, serta *Barthélemy Graph Fragility* $F$ tanpa engine), lalu menampilkan:
  - *Gauge* probabilitas *blunder* dan estimasi *Win-Probability Loss* ($\hat{r}$)
  - Monitor 3 pemicu dinamis (*Zeitnot*, *Tilt*, *Piece Tension & Fragility*)
  - Grafik *Risk Timeline*, peta atensi `14×14` langsung, log langkah, dan ekspor *PGN* beranotasi
  - Tombol demo cepat **Muat Sisilia (ply 16)** dan **Uji Zeitnot (<10 dtk)**

### 2. Benchmark Model & Kalibrasi (`app_pages/benchmark.py`)
- Perbandingan setara (*input parity*) melawan **2-Layer LSTM**, **PatchTST**, dan **Vanilla iTransformer** pada `216.857` sampel uji kronologis (`29.747` partai representatif dari `1,99 juta` partai Lichess).
- Visualisasi Apache ECharts interaktif untuk **5 kondisi uji kritis** (*Zeitnot <30 dtk*, *Zeitnot <10 dtk*, *Pasca-Tilt 5–15%*, *Fragility Tinggi Top 20%*, *Unseen Players*), **kurva Precision-Recall**, **kalibrasi 12 kuantil**, **konvergensi per epoch**, dan **3 pemicu empiris**.

### 3. Ablation & XAI Attention Lab (`app_pages/ablation_xai.py`)
- Tangga studi ablasi inkremental **A1 → A7** (*Global PR-AUC*, *Zeitnot <10 dtk PR-AUC*, dan penurunan *ECE*).
- Eksplorasi *heatmap* interaktif **Causal-Prior Attention `14×14`** lintas rating Elo (*Selisih Elo Tinggi − Rendah*, *Elo Rendah 800–1300*, *Elo Menengah 1300–1900*, *Elo Tinggi ≥1900*), matriks prior domain $B_{\text{causal}}$, serta bobot skalar terlatih ($\alpha_h$).

### 4. Simulator What-If (`app_pages/simulator.py`)
- Eksperimen langsung terhadap model terlatih dengan preset skenario (*Posisi tenang*, *Zeitnot ekstrem*, *Tilt berat pasca-blunder*, *Badai taktis Master*).
- *Batch inference* 48 skenario sekaligus untuk menggambar kurva sensitivitas *penurunan sisa waktu (150 dtk → 2 dtk) × rating Elo* beserta peta atensi `14×14` *live*.

---

## Struktur Direktori

```text
dashboard/
├── .streamlit/
│   └── config.toml                 # Tema dual-mode (Light Mode default + Dark Mode toggle)
├── app_pages/
│   ├── live_arena.py               # Halaman 1: Arena Blitz live, spotlight tour & radar blunder
│   ├── benchmark.py                # Halaman 2: Benchmark model, kurva PR/kalibrasi & konvergensi
│   ├── ablation_xai.py             # Halaman 3: Studi ablasi A1–A7 & lab atensi 14x14
│   └── simulator.py                # Halaman 4: Simulator what-if sensitivitas risiko live
├── artifacts/                      # Artefak ringan mandiri (~3,78 MB total, siap GitHub)
│   ├── psychgraph_v2_best.pt       # Bobot terlatih PsychGraph-iTransformer v2.1
│   ├── scaler.json                 # Statistik Z-score partisi train (14 kanal kausal)
│   ├── master_results.csv          # Ringkasan benchmark 4 model × 5 irisan kritis
│   ├── ablation_results.csv        # Hasil studi ablasi A1–A7
│   ├── significance_tests.csv      # Uji signifikansi paired bootstrap (1.000 resamples)
│   ├── training_histories.csv      # Riwayat konvergensi validasi per epoch
│   └── curves_and_xai.json         # Data kurva PR/kalibrasi, pemicu empiris & peta atensi XAI
├── components/
│   ├── chessboard_v2.py            # Papan catur SVG interaktif + jam Blitz via Streamlit CCv2
│   ├── echarts_builders.py         # Builder grafik Apache ECharts 6.1 (Light & Dark friendly)
│   ├── guided_tour.py              # Panduan spotlight interaktif langkah demi langkah (6 tahap)
│   └── styles.py                   # CSS terlingkup (.st-key-*) & header kartu konsisten
├── core/
│   ├── chess_engine.py             # AI catur pure-Python PeSTO Alpha-Beta + jembatan Stockfish UCI
│   ├── constants.py                # Definisi 14 kanal, klasifikasi risiko & konfigurasi model
│   ├── data_loader.py              # Loader ter-cache untuk artefak evaluasi & XAI
│   ├── features.py                 # Ekstraktor 14 kanal kausal & Barthélemy Graph Fragility
│   ├── game_session.py             # Manajemen state partai Blitz, jam, telemetri & ekspor PGN
│   └── model.py                    # Arsitektur PyTorch PsychGraphITransformer & inferensi CPU
├── streamlit_app.py                # Entrypoint multipage st.navigation & pengaturan sidebar
├── requirements.txt                # Dependensi Python (PyTorch CPU)
├── packages.txt                    # Paket sistem Linux opsional (Stockfish untuk Streamlit Cloud)
├── .gitignore
└── README.md
```

---

## Cara Menjalankan di Lokal

### 1. Buat virtual environment dan instal dependensi

```bash
cd dashboard
python -m venv .venv
```

Aktifkan virtual environment:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Instal paket:

```bash
pip install -r requirements.txt
```

### 2. Jalankan aplikasi Streamlit

```bash
streamlit run streamlit_app.py
```

Buka `http://localhost:8501` di browser. Panduan interaktif akan muncul otomatis pada kunjungan pertama (dan bisa diulang melalui tombol **Ulangi panduan fitur** di sidebar).

---

## Deploy ke Streamlit Community Cloud

Dashboard ini sudah aktif dan dapat langsung dicoba melalui tautan berikut:  
**https://dashboard-fp-asml-ybg5zamoyuwr8yq9zowxge.streamlit.app/**

Karena folder `artifacts/` bersifat mandiri (`~3,78 MB`, tanpa Git LFS), `requirements.txt` menggunakan wheel PyTorch CPU, dan `packages.txt` menyertakan Stockfish untuk Linux Cloud:

1. Push folder `dashboard/` ke repositori GitHub Anda.
2. Buka [share.streamlit.io](https://share.streamlit.io) → klik **New app**.
3. Pilih repositori & branch, lalu arahkan **Main file path** ke `streamlit_app.py` (atau `dashboard/streamlit_app.py`).
4. Klik **Deploy**.

---

## Ringkasan Hasil Uji (Partisi Test, N = 216.857)

| Model | Parameter | PR-AUC Global | ROC-AUC | Brier ↓ | ECE ↓ | Zeitnot (<10 dtk) PR-AUC | Unseen Players PR-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2-Layer LSTM | 215.105 | 0,2973 | 0,7842 | 0,0824 | **0,0036** | 0,3760 | 0,3023 |
| PatchTST | 606.145 | 0,2552 | 0,7570 | 0,0851 | 0,0054 | 0,3318 | 0,2591 |
| Vanilla iTransformer | 607.297 | 0,2509 | 0,7526 | 0,0855 | 0,0117 | 0,3207 | 0,2556 |
| **PsychGraph v2.1 (Ours)** | **970.767** | **0,3083** | **0,7897** | **0,0818** | 0,0061 | **0,4035** | **0,3140** |

*Seluruh peningkatan PR-AUC signifikan secara statistik ($p < 0,001$, uji paired bootstrap 1.000 resamples).*

---

## Tim Penyusun

- **Rendi Andria Gita Putra**
- **Muhammad Tsaqif**
- **Nurus Shofy Al Azizi**

Departemen Statistika, Fakultas Sains dan Analitika Data, **Institut Teknologi Sepuluh Nopember (ITS)**.
