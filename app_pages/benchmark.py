"""Halaman 2: Benchmark Model, Konvergensi Validasi, Kalibrasi & Kondisi Kritis."""

from __future__ import annotations

import streamlit as st

from components.echarts_builders import (
    build_calibration_option,
    build_convergence_option,
    build_critical_slices_option,
    build_empirical_trigger_option,
    build_pr_curve_option,
)
from components.styles import card_header
from core.data_loader import (
    load_curves_and_xai,
    load_master_results,
    load_significance_tests,
    load_training_histories,
)

master_df = load_master_results()
sig_df = load_significance_tests()
hist_df = load_training_histories()
bundle = load_curves_and_xai()
test_summary = bundle["test_summary"]

# --- Header ---
with st.container(border=True, key="hero_banner"):
    st.html('<div class="pg-section-kicker">EVALUASI PARTISI TEST · 216.857 LANGKAH · 29.747 PARTAI</div>')
    st.subheader("Benchmark model, kalibrasi probabilitas & ketahanan kondisi kritis", anchor=False)
    st.caption(
        "Perbandingan setara (input parity) antara PsychGraph v2.1 melawan 2-Layer LSTM, PatchTST, "
        "dan Vanilla iTransformer pada partisi test kronologis Lichess Oktober 2026 (signifikan p < 0,001)."
    )

# --- 4 Kartu KPI Utama ---
with st.grid(4, gap="medium"):
    st.metric(
        "PR-AUC PsychGraph",
        "0,3083",
        delta="+3,69% atas LSTM (p < 0,001)",
        border=True,
        height="stretch",
        help="Metrik utama pada kelas blunder tidak seimbang (10,38%); unggul +22,88% atas Vanilla iTransformer.",
    )
    st.metric(
        "Zeitnot (<10 dtk) PR-AUC",
        "0,4035",
        delta="+7,31% atas LSTM",
        border=True,
        height="stretch",
        help="Margin keunggulan terbesar muncul pada tekanan waktu ekstrem <10 detik (+25,81% atas Vanilla iTransformer).",
    )
    st.metric(
        "ROC-AUC & Brier Score",
        "0,7897",
        delta="Brier 0,0818 (terbaik) · ECE 0,0061",
        delta_color="off",
        border=True,
        height="stretch",
        help="Daya diskriminasi dan Brier Score terbaik; 2-Layer LSTM mempertahankan ECE agregat lebih rendah (0,0036).",
    )
    st.metric(
        "Unseen Players PR-AUC",
        "0,3140",
        delta=f"{test_summary['unseen_player_share'] * 100:.1f}% pemain baru di test",
        delta_color="off",
        border=True,
        height="stretch",
        help="Generalisasi tetap kuat (+3,87% atas LSTM) pada pemain yang tidak pernah dijumpai saat pelatihan.",
    )

# --- Pilihan Tampilan ---
section = st.segmented_control(
    "Pilih bagian evaluasi",
    [
        "Irisan kritis & tabel peringkat",
        "Kurva PR & kalibrasi",
        "Konvergensi pelatihan",
        "Pemicu empiris blunder",
    ],
    default="Irisan kritis & tabel peringkat",
    selection_mode="single",
    key="benchmark_section",
)

if section == "Irisan kritis & tabel peringkat":
    with st.container(border=True):
        card_header(
            "Performa PR-AUC pada lima irisan kondisi uji kritis",
            "PsychGraph mengungguli seluruh model baseline di setiap kondisi kritis, dengan lonjakan tertinggi pada Zeitnot (<10 detik).",
            badge=":green-badge[Margin maks +7,31%]",
        )
        st.echarts_chart(
            build_critical_slices_option(master_df),
            height=340,
            key="chart_critical_slices",
            alt="Grafik batang berkelompok menunjukkan PsychGraph unggul di lima kondisi kritis dengan PR-AUC tertinggi 0,4035 pada Zeitnot di bawah 10 detik",
        )

    c_tbl, c_sig = st.columns([1.65, 1.0], gap="medium")
    with c_tbl:
        with st.container(border=True):
            card_header(
                "Tabel performa global pada partisi test",
                "Seluruh model dilatih dengan kesetaraan masukan (5 tensor identik), AdamW, cosine schedule, dan early stopping.",
            )
            display_df = master_df[
                [
                    "Model",
                    "Params",
                    "Global PR-AUC",
                    "Global ROC-AUC",
                    "Global Brier",
                    "Global ECE",
                    "Zeitnot (<10d) PR-AUC",
                    "Unseen Players PR-AUC",
                ]
            ].copy()
            st.dataframe(
                display_df,
                hide_index=True,
                column_config={
                    "Params": st.column_config.NumberColumn("Parameter", format="%d"),
                    "Global PR-AUC": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
                    "Global ROC-AUC": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
                    "Global Brier": st.column_config.NumberColumn("Brier ↓", format="%.4f"),
                    "Global ECE": st.column_config.NumberColumn("ECE ↓", format="%.4f"),
                    "Zeitnot (<10d) PR-AUC": st.column_config.NumberColumn("Zeitnot <10 dtk", format="%.4f"),
                    "Unseen Players PR-AUC": st.column_config.NumberColumn("Unseen Players", format="%.4f"),
                },
                alt="Tabel perbandingan performa global PsychGraph melawan 2-Layer LSTM, PatchTST, dan Vanilla iTransformer",
            )
    with c_sig:
        with st.container(border=True):
            card_header(
                "Uji signifikansi paired bootstrap",
                "1.000 resamples pada partisi test membuktikan kenaikan PR-AUC signifikan (p < 0,001).",
            )
            sig_view = sig_df.copy()
            sig_view["p-value"] = "< 0,001"
            st.dataframe(
                sig_view,
                hide_index=True,
                column_config={
                    "Comparison": st.column_config.TextColumn("Perbandingan"),
                    "Delta PR-AUC": st.column_config.NumberColumn("Δ PR-AUC", format="+%.5f"),
                    "CI 95% Low": st.column_config.NumberColumn("CI 95% Bawah", format="%.5f"),
                    "CI 95% High": st.column_config.NumberColumn("CI 95% Atas", format="%.5f"),
                },
                alt="Tabel selang kepercayaan paired bootstrap menunjukkan seluruh peningkatan PR-AUC PsychGraph signifikan pada p di bawah 0,001",
            )
            st.caption(
                "Konsisten di kedua format kontrol waktu Blitz: PR-AUC 0,3097 pada 180+0 dan 0,3063 pada 180+2."
            )

elif section == "Kurva PR & kalibrasi":
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            card_header(
                "Kurva Precision-Recall (Partisi Test)",
                "PsychGraph mendominasi di seluruh rentang recall, terutama pada zona presisi tinggi yang penting untuk peringatan dini.",
            )
            st.echarts_chart(
                build_pr_curve_option(bundle["pr_curves"]),
                height=360,
                key="chart_pr_curve",
                alt="Kurva Precision-Recall memperlihatkan PsychGraph berada di atas 2-Layer LSTM, PatchTST, dan Vanilla iTransformer di seluruh rentang recall",
            )
    with c2:
        with st.container(border=True):
            card_header(
                "Kurva kalibrasi probabilitas (12 quantile bins)",
                "PsychGraph rapat mengikuti garis diagonal hingga probabilitas ~0,37; 2-Layer LSTM tetap unggul tipis pada ECE agregat (0,0036 vs 0,0061).",
            )
            st.echarts_chart(
                build_calibration_option(bundle["calibration_curves"]),
                height=360,
                key="chart_calibration",
                alt="Kurva kalibrasi 12 kuantil menunjukkan prediksi PsychGraph menempel rapat pada garis diagonal ideal hingga probabilitas 0,37",
            )

elif section == "Konvergensi pelatihan":
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            card_header(
                "Perkembangan PR-AUC validasi per epoch",
                "PsychGraph terus meningkat hingga epoch ke-25, sedangkan 2-Layer LSTM memuncak di epoch 12 lalu berhenti di epoch 17 (early stopping).",
            )
            st.echarts_chart(
                build_convergence_option(hist_df, "val_prauc", "PR-AUC Validasi"),
                height=350,
                key="chart_conv_prauc",
                alt="Kurva konvergensi PR-AUC validasi menunjukkan PsychGraph naik konsisten hingga epoch 25 sementara baseline stagnan lebih dini",
            )
    with c2:
        with st.container(border=True):
            card_header(
                "Penurunan Brier Score validasi per epoch",
                "Fungsi kerugian gabungan (BCE + Brier + Huber) menurunkan galat probabilitas secara stabil sepanjang pelatihan.",
            )
            st.echarts_chart(
                build_convergence_option(hist_df, "val_brier", "Brier Score Validasi ↓"),
                height=350,
                key="chart_conv_brier",
                alt="Kurva Brier Score validasi menunjukkan PsychGraph mencapai galat probabilitas terendah hingga epoch 25",
            )

else:
    triggers = bundle["empirical_triggers"]
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        with st.container(border=True):
            card_header("(a) Sisa waktu (Zeitnot)", "Laju blunder mencapai 13,3% saat <10 detik dibanding 9,3% pada >120 detik.")
            st.echarts_chart(
                build_empirical_trigger_option(triggers["clock"], accent_color="#DC2626", chart_type="bar"),
                height=290,
                key="chart_emp_clock",
                alt="Tingkat blunder empiris naik menjadi 13,3% saat sisa waktu kurang dari 10 detik",
            )
    with c2:
        with st.container(border=True):
            card_header("(b) Kesalahan langkah lalu (Tilt)", "Lonjakan >3× lipat dari 8,0% (langkah bersih) menjadi 25,7% setelah blunder berat.")
            st.echarts_chart(
                build_empirical_trigger_option(triggers["tilt"], accent_color="#D97706", chart_type="line"),
                height=290,
                key="chart_emp_tilt",
                alt="Tingkat blunder empiris melonjak lebih dari tiga kali lipat dari 8,0% ke 25,7% setelah kesalahan berat sebelumnya",
            )
    with c3:
        with st.container(border=True):
            card_header("(c) Graph Fragility papan (F)", "Kenaikan monoton dari 7,4% (Q1) hingga 12,4% (Q4) tanpa bantuan engine.")
            st.echarts_chart(
                build_empirical_trigger_option(triggers["fragility"], accent_color="#0284C7", chart_type="bar"),
                height=290,
                key="chart_emp_frag",
                alt="Tingkat blunder empiris meningkat monoton dari 7,4% di kuartil Q1 ke 12,4% di kuartil Q4 indeks Graph Fragility",
            )

    rep = bundle["representativeness"]
    with st.container(border=True):
        card_header(
            "Audit representativitas sampling terhadap populasi Lichess",
            "Systematic sampling (29.747 partai, k = 67) diverifikasi terhadap populasi 1.993.014 partai Blitz valid.",
        )
        r_cols = st.columns(4)
        r_cols[0].metric("Uji χ² kontrol waktu", f"p = {rep.get('tc_pval', 0.67):.2f}", delta="Tidak berbeda signifikan", delta_color="off")
        r_cols[1].metric("Selisih rerata Elo", "< 1,0 Elo", delta="1.763,95 vs 1.764,86", delta_color="off")
        r_cols[2].metric("Rerata panjang partai", "68,86 ply", delta="vs 68,80 ply populasi", delta_color="off")
        r_cols[3].metric("Proporsi blunder test", f"{test_summary['blunder_rate'] * 100:.2f}%", delta=f"N = {test_summary['n_test']:,}", delta_color="off")
