"""Halaman 3: Studi Ablasi Inkremental (A1–A7) & Lab Interpretabilitas Atensi 14×14 (XAI)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from components.echarts_builders import (
    build_ablation_ece_option,
    build_ablation_prauc_option,
    build_attention_heatmap_option,
)
from components.styles import card_header
from core.constants import CHANNEL_LABELS
from core.data_loader import load_ablation_results, load_curves_and_xai

abl_df = load_ablation_results()
bundle = load_curves_and_xai()
xai = bundle["xai_attention"]

# --- Header ---
with st.container(border=True, key="hero_banner"):
    st.html('<div class="pg-section-kicker">KONTRIBUSI ARSITEKTUR & INTERPRETABILITAS (XAI)</div>')
    st.subheader("Studi ablasi inkremental (A1–A7) & lab atensi 14×14", anchor=False)
    st.caption(
        "Mengisolasi kontribusi tiap komponen dari Vanilla iTransformer (A1) hingga PsychGraph penuh (A7), "
        "serta membandingkan pergeseran peta atensi antarfitur berdasarkan tingkat rating Elo."
    )

# --- Bagian Ablasi ---
c_pr, c_ece = st.columns([1.35, 1.0], gap="medium")
with c_pr:
    with st.container(border=True):
        card_header(
            "Perkembangan PR-AUC studi ablasi (Global vs Zeitnot <10 dtk)",
            "Horizon Context + SoftElo (A2) memberi lonjakan terbesar (+22,70% PR-AUC); Causal Prior (A4) mencapai puncak Zeitnot 0,4048 hanya dengan 765,8K parameter.",
        )
        st.echarts_chart(
            build_ablation_prauc_option(abl_df),
            height=310,
            key="chart_ablation_prauc",
            alt="Grafik garis studi ablasi menunjukkan lonjakan PR-AUC terbesar pada A2 Horizon Context dan puncak Zeitnot pada A4 Causal Prior",
        )

with c_ece:
    with st.container(border=True):
        card_header(
            "Penurunan galat kalibrasi (ECE ↓)",
            "SoftElo-AdaLN (A5) mencatat ECE terendah sepanjang ablasi (0,0048; turun 59,4% dari A1).",
        )
        st.echarts_chart(
            build_ablation_ece_option(abl_df),
            height=310,
            key="chart_ablation_ece",
            alt="Grafik batang ECE studi ablasi menurun dari 0,0117 pada A1 menjadi 0,0048 pada A5 SoftElo-AdaLN",
        )

with st.expander("Lihat tabel metrik lengkap studi ablasi A1–A7", icon=":material/table_chart:"):
    st.dataframe(
        abl_df[
            [
                "Model",
                "Params",
                "Global PR-AUC",
                "Global ROC-AUC",
                "Global Brier",
                "Global ECE",
                "Zeitnot (<30d) PR-AUC",
                "Zeitnot (<10d) PR-AUC",
                "Post-Inacc Tilt (5-15%) PR-AUC",
                "High Fragility (Top 20%) PR-AUC",
                "Unseen Players PR-AUC",
            ]
        ],
        hide_index=True,
        column_config={
            "Params": st.column_config.NumberColumn("Parameter", format="%d"),
            "Global PR-AUC": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
            "Global ROC-AUC": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
            "Global Brier": st.column_config.NumberColumn("Brier ↓", format="%.4f"),
            "Global ECE": st.column_config.NumberColumn("ECE ↓", format="%.4f"),
            "Zeitnot (<30d) PR-AUC": st.column_config.NumberColumn("Zeitnot <30 dtk", format="%.4f"),
            "Zeitnot (<10d) PR-AUC": st.column_config.NumberColumn("Zeitnot <10 dtk", format="%.4f"),
            "Post-Inacc Tilt (5-15%) PR-AUC": st.column_config.NumberColumn("Pasca-Tilt", format="%.4f"),
            "High Fragility (Top 20%) PR-AUC": st.column_config.NumberColumn("Fragility Tinggi", format="%.4f"),
            "Unseen Players PR-AUC": st.column_config.NumberColumn("Unseen Players", format="%.4f"),
        },
        alt="Tabel lengkap hasil studi ablasi A1 hingga A7 pada metrik global dan lima kondisi uji kritis",
    )

# --- Eksplorasi Atensi 14x14 (XAI) ---
with st.container(border=True):
    with st.container(horizontal=True, vertical_alignment="center"):
        card_header(
            "Eksplorasi peta Causal-Prior Attention 14×14",
            "Bandingkan cara PsychGraph membagi fokus atensi antarfitur di berbagai tingkat Elo serta inspeksi matriks prior domain B_causal.",
        )
        map_choice = st.segmented_control(
            "Pilih matriks atensi",
            [
                "Selisih (Elo Tinggi − Rendah)",
                "Elo Rendah (800–1300)",
                "Elo Menengah (1300–1900)",
                "Elo Tinggi (≥1900)",
                "Matriks Prior B_causal",
            ],
            default="Selisih (Elo Tinggi − Rendah)",
            selection_mode="single",
            label_visibility="collapsed",
            key="xai_map_choice",
        )

    col_map, col_info = st.columns([1.45, 1.0], gap="medium")
    with col_map:
        if map_choice == "Selisih (Elo Tinggi − Rendah)":
            mat = np.asarray(xai["map_diff"], dtype=np.float32)
            st.echarts_chart(
                build_attention_heatmap_option(mat, diverging=True, title_unit="Δ Atensi (Tinggi − Rendah)"),
                height=440,
                key="xai_heatmap_main",
                alt="Heatmap selisih atensi 14x14 menunjukkan fokus lebih kuat pada Eval Vol C4 bagi Elo tinggi dan interaksi Jam kali Fragility bagi Elo rendah",
            )
        elif map_choice == "Elo Rendah (800–1300)":
            mat = np.asarray(xai["map_low"], dtype=np.float32)
            st.echarts_chart(
                build_attention_heatmap_option(mat, diverging=False, title_unit="Atensi Elo Rendah"),
                height=440,
                key="xai_heatmap_main",
                alt="Heatmap rata-rata atensi 14x14 untuk kelompok pemain Elo rendah 800 hingga 1300",
            )
        elif map_choice == "Elo Menengah (1300–1900)":
            mat = np.asarray(xai["map_mid"], dtype=np.float32)
            st.echarts_chart(
                build_attention_heatmap_option(mat, diverging=False, title_unit="Atensi Elo Menengah"),
                height=440,
                key="xai_heatmap_main",
                alt="Heatmap rata-rata atensi 14x14 untuk kelompok pemain Elo menengah 1300 hingga 1900",
            )
        elif map_choice == "Elo Tinggi (≥1900)":
            mat = np.asarray(xai["map_high"], dtype=np.float32)
            st.echarts_chart(
                build_attention_heatmap_option(mat, diverging=False, title_unit="Atensi Elo Tinggi"),
                height=440,
                key="xai_heatmap_main",
                alt="Heatmap rata-rata atensi 14x14 untuk kelompok pemain Elo tinggi 1900 ke atas",
            )
        else:
            mat = np.asarray(xai["b_causal"], dtype=np.float32)
            st.echarts_chart(
                build_attention_heatmap_option(mat, diverging=False, title_unit="Prior kausal B"),
                height=440,
                key="xai_heatmap_main",
                alt="Matriks prior domain catur simetris B_causal 14x14 bernilai 1,0 pada diagonal, 0,8 interaksi kuat, dan 0,5 moderat",
            )

    with col_info:
        with st.container(border=True):
            st.markdown("**:material/trending_up: Pola pemain Elo tinggi (≥1900)**")
            st.badge(f"N = {xai['n_high']:,} sampel uji · Δ hingga +0,0289", color="red")
            st.markdown(
                "Atensi terpusat kuat pada **C4: Eval Vol (3)** yang dipicu oleh **C14: Piece Tension**, "
                "**C9: Burn Ratio**, dan **C11: Fragility F** — risiko *blunder* pemain mahir lebih terkait "
                "ketegangan taktis dan fluktuasi evaluasi jangka pendek."
            )

        with st.container(border=True):
            st.markdown("**:material/hourglass_bottom: Pola pemain Elo rendah (800–1300)**")
            st.badge(f"N = {xai['n_low']:,} sampel uji · Δ hingga -0,0150", color="blue")
            st.markdown(
                "Model lebih menekankan interaksi **keterbatasan waktu (C5: Log Clock & C6: Clock Frac)** "
                "dengan **kerapuhan struktur papan (C11: Fragility F & C14: Piece Tension)** — kombinasi jam "
                "menipis dan papan rapuh menjadi pemicu paling dominan."
            )

        with st.container(border=True):
            card_header(
                "Bobot Causal-Prior terlatih (α_h)",
                "Skalar bobot per attention head yang diekstrak langsung dari checkpoint psychgraph_v2_best.pt.",
            )
            alphas_df = pd.DataFrame(xai["learned_alphas"], index=["Head 1", "Head 2", "Head 3", "Head 4"]).T.reset_index()
            alphas_df = alphas_df.rename(columns={"index": "Blok encoder"})
            st.dataframe(
                alphas_df,
                hide_index=True,
                column_config={
                    h: st.column_config.NumberColumn(h, format="%.4f")
                    for h in ["Head 1", "Head 2", "Head 3", "Head 4"]
                },
                alt="Tabel bobot skalar prior kausal alpha_h terlatih pada 3 blok encoder dan 4 attention heads",
            )

        flat_idx = np.argsort(np.abs(mat).ravel())[::-1]
        top_pairs = []
        for idx in flat_idx:
            r_i, c_i = divmod(int(idx), 14)
            if r_i == c_i and map_choice == "Matriks Prior B_causal":
                continue
            top_pairs.append(
                {
                    "Penerima atensi": CHANNEL_LABELS[r_i],
                    "Sumber atensi": CHANNEL_LABELS[c_i],
                    "Bobot": round(float(mat[r_i, c_i]), 4),
                }
            )
            if len(top_pairs) >= 5:
                break
        st.caption(f"5 pasangan interaksi terkuat pada **{map_choice}**:")
        st.dataframe(
            pd.DataFrame(top_pairs),
            hide_index=True,
            alt=f"Lima pasangan interaksi fitur terkuat pada {map_choice}",
        )
