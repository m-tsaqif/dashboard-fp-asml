"""Halaman 4: Simulator What-If Risiko Blunder (Inferensi Live PsychGraph v2.1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from components.echarts_builders import (
    build_attention_heatmap_option,
    build_risk_gauge_option,
    build_whatif_sweep_option,
)
from components.styles import card_header
from core.constants import ALLOWED_TC, BASE_BLUNDER_RATE, CHANNEL_LABELS, classify_risk_tier
from core.features import build_channel_vector, build_normalized_inputs, load_scaler
from core.model import load_psychgraph_model, predict_batch, predict_single

model = load_psychgraph_model()
scaler = load_scaler()

PRESETS: dict[str, dict[str, float | int | bool | str]] = {
    "Posisi tenang": {
        "sim_tc": "180+2",
        "sim_elo": 1600,
        "sim_opp_elo": 1600,
        "sim_clock": 125.0,
        "sim_opp_clock": 120.0,
        "sim_think": 3.5,
        "sim_win_prob": 55,
        "sim_prev_err": 1,
        "sim_eval_vol": 0.02,
        "sim_frag": 0.06,
        "sim_tension": 12,
        "sim_legal": 34,
        "sim_check": False,
        "sim_ply": 28,
    },
    "Zeitnot ekstrem (<8 dtk)": {
        "sim_tc": "180+0",
        "sim_elo": 1350,
        "sim_opp_elo": 1400,
        "sim_clock": 6.5,
        "sim_opp_clock": 38.0,
        "sim_think": 4.2,
        "sim_win_prob": 48,
        "sim_prev_err": 6,
        "sim_eval_vol": 0.08,
        "sim_frag": 0.24,
        "sim_tension": 28,
        "sim_legal": 32,
        "sim_check": False,
        "sim_ply": 58,
    },
    "Tilt berat pasca-blunder": {
        "sim_tc": "180+0",
        "sim_elo": 1450,
        "sim_opp_elo": 1500,
        "sim_clock": 42.0,
        "sim_opp_clock": 65.0,
        "sim_think": 1.2,
        "sim_win_prob": 32,
        "sim_prev_err": 28,
        "sim_eval_vol": 0.14,
        "sim_frag": 0.26,
        "sim_tension": 32,
        "sim_legal": 29,
        "sim_check": True,
        "sim_ply": 44,
    },
    "Badai taktis Master": {
        "sim_tc": "180+2",
        "sim_elo": 2150,
        "sim_opp_elo": 2150,
        "sim_clock": 24.0,
        "sim_opp_clock": 26.0,
        "sim_think": 9.5,
        "sim_win_prob": 52,
        "sim_prev_err": 8,
        "sim_eval_vol": 0.13,
        "sim_frag": 0.34,
        "sim_tension": 36,
        "sim_legal": 42,
        "sim_check": False,
        "sim_ply": 50,
    },
}

for k, v in PRESETS["Posisi tenang"].items():
    if k not in st.session_state:
        st.session_state[k] = v


def _apply_preset(preset_name: str) -> None:
    for k, v in PRESETS[preset_name].items():
        st.session_state[k] = v


# --- Header ---
with st.container(border=True, key="sim_hero"):
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            st.html('<div class="pg-section-kicker">SIMULASI SENSITIVITAS KAUSAL · INFERENSI LIVE</div>')
            st.subheader("Simulator what-if risiko blunder", anchor=False)
            st.caption(
                "Ubah tekanan waktu (Zeitnot), riwayat kesalahan (Tilt), Graph Fragility, dan rating Elo "
                "untuk menguji respons langsung dari jaringan PsychGraph v2.1 terlatih."
            )
        with st.container(horizontal=True, horizontal_alignment="right", width="content"):
            for idx_p, pname in enumerate(PRESETS):
                st.button(
                    pname,
                    key=f"sim_preset_{idx_p}",
                    on_click=_apply_preset,
                    args=(pname,),
                )

col_ctrl, col_out = st.columns([0.92, 1.25], gap="medium")

with col_ctrl:
    with st.container(border=True):
        card_header("1 · Keahlian & tekanan waktu (Zeitnot)", "Mengatur SoftElo-AdaLN dan kanal waktu C5–C10")
        sim_tc = st.segmented_control(
            "Kontrol waktu Blitz",
            ["180+2", "180+0"],
            selection_mode="single",
            key="sim_tc",
        )
        c_e1, c_e2 = st.columns(2)
        with c_e1:
            sim_elo = st.slider("Player Elo", 800, 2600, step=50, key="sim_elo")
        with c_e2:
            sim_opp_elo = st.slider("Opponent Elo", 800, 2600, step=50, key="sim_opp_elo")

        c_t1, c_t2 = st.columns(2)
        with c_t1:
            sim_clock = st.slider("Sisa waktu Anda (detik)", 1.0, 180.0, step=0.5, key="sim_clock")
        with c_t2:
            sim_opp_clock = st.slider("Sisa waktu lawan (detik)", 1.0, 180.0, step=1.0, key="sim_opp_clock")

        sim_think = st.slider("Durasi berpikir terakhir (detik)", 0.3, 30.0, step=0.1, key="sim_think")

    with st.container(border=True):
        card_header("2 · Psikologi Tilt & Graph Fragility papan", "Mengatur dinamika evaluasi C1–C4 dan struktur graf C11–C14")
        c_p1, c_p2 = st.columns(2)
        with c_p1:
            sim_win_prob = st.slider("Win Prob sebelum melangkah (%)", 15, 95, step=1, key="sim_win_prob")
        with c_p2:
            sim_prev_err = st.slider("WPLoss kesalahan sebelumnya (%)", 0, 40, step=1, key="sim_prev_err")

        c_f1, c_f2 = st.columns(2)
        with c_f1:
            sim_frag = st.slider("Graph Fragility F", 0.0, 0.55, step=0.01, key="sim_frag")
        with c_f2:
            sim_tension = st.slider("Piece Tension / bidak diserang (%)", 0, 60, step=2, key="sim_tension")

        c_m1, c_m2, c_m3 = st.columns([1.0, 1.0, 0.85], vertical_alignment="bottom")
        with c_m1:
            sim_eval_vol = st.slider("Eval Vol (3)", 0.0, 0.25, step=0.01, key="sim_eval_vol")
        with c_m2:
            sim_legal = st.slider("Jumlah langkah legal", 4, 65, step=1, key="sim_legal")
        with c_m3:
            sim_check = st.toggle("Sedang skak", key="sim_check")

        sim_ply = st.slider("Kedalaman ply permainan", 12, 120, step=2, key="sim_ply")


def _synthesize_window(
    clock_sec: float,
    elo_val: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a realistic causal history leading into the configured simulation state."""
    t_base = 180.0
    n_steps = min(16, max(4, int(sim_ply) // 2))
    rows: list[np.ndarray] = []
    wp = float(sim_win_prob) / 100.0
    prev_err_f = float(sim_prev_err) / 100.0
    tens_f = float(sim_tension) / 100.0

    for step in range(n_steps):
        frac_prog = (step + 1) / n_steps
        step_clk = clock_sec + (1.0 - frac_prog) * min(90.0, max(5.0, (180.0 - clock_sec) * 0.6))
        step_clk = min(180.0, max(0.5, step_clk))
        step_opp_clk = float(sim_opp_clock) + (1.0 - frac_prog) * min(60.0, max(5.0, (180.0 - float(sim_opp_clock)) * 0.5))
        step_err = prev_err_f if step == n_steps - 1 else prev_err_f * 0.25 * frac_prog
        step_frag = float(sim_frag) * (0.45 + 0.55 * frac_prog)
        step_fdelta = float(sim_frag) * 0.15 if step == n_steps - 1 else 0.01
        burn = min(1.0, float(sim_think) / max(step_clk + float(sim_think), 1.0))

        rows.append(
            build_channel_vector(
                win_prob_before=wp,
                own_wploss=step_err,
                opp_wploss=0.02,
                eval_vol_3=float(sim_eval_vol) * (0.4 + 0.6 * frac_prog),
                clock_after=step_clk,
                clock_opp=step_opp_clk,
                t_base=t_base,
                own_think_sec=float(sim_think),
                burn_ratio=burn,
                opp_think_sec=max(0.8, float(sim_think) * 0.85),
                fragility=step_frag,
                fragility_delta=step_fdelta,
                legal_moves_count=int(sim_legal),
                piece_tension=tens_f * (0.5 + 0.5 * frac_prog),
            )
        )

    return build_normalized_inputs(
        rows,
        ply_target=int(sim_ply),
        fragility_curr=float(sim_frag),
        legal_moves_count=int(sim_legal),
        is_in_check=bool(sim_check),
        win_prob_before=wp,
        opp_think_sec=max(0.8, float(sim_think) * 0.85),
        own_elo=float(elo_val),
        opp_elo=float(sim_opp_elo),
        games_seen=20,
        scaler=scaler,
    )


tc_id = ALLOWED_TC.get(sim_tc or "180+2", 1)
x_seq, m_mask, s_skill, s_now = _synthesize_window(float(sim_clock), float(sim_elo))
pred = predict_single(model, x_seq, m_mask, s_skill, tc_id, s_now)
tier_label, tier_color, tier_hex = classify_risk_tier(pred.blunder_prob)

with col_out:
    with st.container(border=True):
        card_header(
            "Hasil prediksi PsychGraph realtime",
            f"Sumber atensi paling dominan: {CHANNEL_LABELS[pred.top_channel_idx]}",
            badge=f":{tier_color}-badge[{tier_label}]",
        )
        g_col, m_col = st.columns([1.05, 1.0], vertical_alignment="center")
        with g_col:
            st.echarts_chart(
                build_risk_gauge_option(pred.blunder_prob, tier_label, tier_hex),
                height=210,
                key="sim_gauge",
                alt=f"Gauge simulasi probabilitas blunder sebesar {pred.blunder_prob * 100:.1f}% ({tier_label})",
            )
        with m_col:
            diff_pp = (pred.blunder_prob - BASE_BLUNDER_RATE) * 100.0
            st.metric(
                "Probabilitas blunder",
                f"{pred.blunder_prob * 100:.1f}%",
                delta=f"{diff_pp:+.1f} pp vs prior 10,4%",
                delta_color="inverse",
                border=True,
            )
            st.metric(
                "Estimasi WPLoss (r̂)",
                f"{pred.expected_wploss * 100:.1f}%",
                delta=f"Rasio risiko: {pred.blunder_prob / BASE_BLUNDER_RATE:.2f}× baseline",
                delta_color="off",
                border=True,
            )

    # Batch inference 48 skenario sekaligus (12 titik jam × 4 tingkat Elo)
    clock_grid = [150, 120, 90, 60, 45, 30, 20, 15, 10, 7, 4, 2]
    elo_curves = [("Elo 1000", 1000.0), ("Elo 1500", 1500.0), ("Elo 2100", 2100.0), ("Selected Elo", float(sim_elo))]
    xs, ms, sks, tcs, sns = [], [], [], [], []
    for _, elo_v in elo_curves:
        for clk_v in clock_grid:
            xi, mi, ski, sni = _synthesize_window(float(clk_v), elo_v)
            xs.append(xi)
            ms.append(mi)
            sks.append(ski)
            tcs.append(tc_id)
            sns.append(sni)

    probs_batch, _ = predict_batch(
        model,
        np.stack(xs),
        np.stack(ms),
        np.stack(sks),
        np.asarray(tcs, dtype=np.int64),
        np.stack(sns),
    )
    sweep_dict: dict[str, list[object]] = {"clock_label": [f"{c} dtk" for c in clock_grid]}
    n_c = len(clock_grid)
    for ci, (cname, _) in enumerate(elo_curves):
        sweep_dict[cname] = [round(float(v) * 100.0, 2) for v in probs_batch[ci * n_c : (ci + 1) * n_c]]
    sweep_df = pd.DataFrame(sweep_dict)

    with st.container(border=True):
        card_header(
            "Kurva sensitivitas penurunan waktu × rating Elo (Batch inference live)",
            "Mempertahankan kondisi Tilt dan Graph Fragility pilihan Anda sambil menyapu sisa waktu dari 150 detik turun ke 2 detik.",
        )
        st.echarts_chart(
            build_whatif_sweep_option(sweep_df),
            height=265,
            key="sim_sweep_chart",
            alt="Kurva sensitivitas live menunjukkan probabilitas blunder meningkat saat sisa waktu menyusut dari 150 detik ke 2 detik di berbagai tingkat Elo",
        )

    with st.expander("Lihat peta atensi 14×14 live untuk skenario ini", icon=":material/hub:"):
        st.echarts_chart(
            build_attention_heatmap_option(
                pred.attention_matrix,
                diverging=False,
                title_unit="Atensi skenario",
                compact=True,
            ),
            height=330,
            key="sim_attn_map",
            alt="Peta atensi 14x14 live yang dihasilkan PsychGraph untuk konfigurasi skenario what-if saat ini",
        )
