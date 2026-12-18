"""PsychGraph v2.1 — Aplikasi dashboard Streamlit multipage prediksi risiko blunder catur Blitz."""

from __future__ import annotations

import streamlit as st

from components.guided_tour import init_tour_state, start_tour
from components.styles import inject_app_chrome_css
from core.chess_engine import detect_stockfish_binary
from core.constants import ARTIFACTS_DIR

st.set_page_config(
    page_icon=":material/psychology:",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_app_chrome_css()
init_tour_state()

if "stockfish_path" not in st.session_state:
    st.session_state.stockfish_path = ""

arena_page = st.Page(
    "app_pages/live_arena.py",
    title="Arena Blitz live",
    url_path="live-arena",
    icon=":material/sports_esports:",
    default=True,
    help=(
        "Bermain catur Blitz interaktif melawan AI atau Pass & Play sambil memantau "
        "prediksi probabilitas blunder, Graph Fragility, dan atensi 14×14 secara realtime."
    ),
)

pages = [
    arena_page,
    st.Page(
        "app_pages/benchmark.py",
        title="Benchmark model",
        url_path="benchmark",
        icon=":material/leaderboard:",
        help=(
            "Perbandingan PsychGraph v2.1 melawan 2-Layer LSTM, PatchTST, dan Vanilla iTransformer "
            "pada metrik global, kurva PR & kalibrasi, konvergensi, dan 5 irisan kondisi kritis."
        ),
    ),
    st.Page(
        "app_pages/ablation_xai.py",
        title="Ablation & XAI lab",
        url_path="ablation-xai",
        icon=":material/hub:",
        help=(
            "Eksplorasi kontribusi studi ablasi A1–A7, bobot prior kausal terlatih, "
            "serta peta atensi 14×14 antara pemain Elo rendah (800–1300) dan Elo tinggi (≥1900)."
        ),
    ),
    st.Page(
        "app_pages/simulator.py",
        title="Simulator what-if",
        url_path="simulator",
        icon=":material/tune:",
        help=(
            "Simulasikan perubahan sisa waktu (Zeitnot), riwayat kesalahan (Tilt), "
            "Graph Fragility, dan rating Elo secara langsung ke model PsychGraph terlatih."
        ),
    ),
]

current_page = st.navigation(pages, position="top")

with st.sidebar:
    st.markdown("### :material/psychology: PsychGraph v2.1")
    st.caption(
        "Inverted Transformer dengan Prior Kausal untuk prediksi risiko blunder catur Blitz "
        "secara realtime — dilatih pada 29.747 partai Lichess (1,46 juta window kausal)."
    )

    ckpt_ok = (ARTIFACTS_DIR / "psychgraph_v2_best.pt").exists()
    if ckpt_ok:
        st.badge("Model aktif · 970,8K parameter", icon=":material/check_circle:", color="green")
    else:
        st.badge("Bobot model tidak ditemukan", icon=":material/error:", color="red")

    if st.button(
        "Ulangi panduan fitur",
        icon=":material/auto_awesome:",
        width="stretch",
        key="sidebar_replay_tour",
        help="Tampilkan kembali tur sorotan fitur langkah demi langkah di halaman Arena Blitz.",
    ):
        start_tour()
        if current_page != arena_page:
            st.switch_page(arena_page)
        else:
            st.rerun()

    with st.expander("Pengaturan engine & tampilan", icon=":material/settings:"):
        sf_path = st.text_input(
            "Path binary Stockfish (opsional)",
            value=st.session_state.stockfish_path,
            key="sidebar_sf_path",
            placeholder=r"Contoh: C:\stockfish\stockfish.exe",
            help=(
                "Kosongkan untuk memakai evaluator taktis & AI bawaan (pure-Python PeSTO Alpha-Beta). "
                "Isi path lokal Stockfish jika ingin memakai engine Stockfish UCI."
            ),
        )
        st.session_state.stockfish_path = sf_path
        detected_sf = detect_stockfish_binary(sf_path)
        if detected_sf:
            st.caption(f"Engine aktif: Stockfish (`{detected_sf}`)")
        else:
            st.caption("Engine aktif: AI bawaan pure-Python (PeSTO Alpha-Beta)")
        st.caption(
            "Tips tampilan: Mode bawaan adalah Light Mode. Anda tetap dapat beralih ke Dark Mode "
            "melalui menu Settings di pojok kanan atas."
        )

    st.caption("Kelompok 2 · Departemen Statistika, FSAD ITS")

current_page.run()
