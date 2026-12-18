"""Halaman 1: Arena Blitz Live & Radar Risiko Blunder PsychGraph Realtime."""

from __future__ import annotations

import chess
import pandas as pd
import streamlit as st

from components.chessboard_v2 import blitz_chessboard
from components.echarts_builders import (
    build_attention_heatmap_option,
    build_live_risk_timeline_option,
    build_risk_gauge_option,
)
from components.guided_tour import (
    get_active_tour_target,
    inject_tour_spotlight_css,
    render_tour_callout,
)
from components.styles import card_header
from core.chess_engine import choose_ai_move
from core.constants import BASE_BLUNDER_RATE, CHANNEL_LABELS, classify_risk_tier
from core.features import load_scaler
from core.game_session import (
    SAMPLE_TACTICAL_OPENING,
    LiveGameState,
    apply_move,
    build_board_payload,
    create_new_game,
    export_game_pgn,
    process_human_move_and_ai_reply,
    refresh_realtime_prediction,
)
from core.model import load_psychgraph_model

model = load_psychgraph_model()
scaler = load_scaler()

if "live_game" not in st.session_state:
    st.session_state.live_game = create_new_game(
        human_color=chess.WHITE,
        time_control="180+2",
        player_elo=1550,
        opponent_elo=1550,
        play_mode="vs AI",
        stockfish_path=st.session_state.get("stockfish_path", ""),
        model=model,
        scaler=scaler,
    )
if "last_processed_seq_id" not in st.session_state:
    st.session_state.last_processed_seq_id = -1

game: LiveGameState = st.session_state.live_game
game.stockfish_path = st.session_state.get("stockfish_path", "")


def _start_fresh_game() -> None:
    side_str = st.session_state.get("arena_side", "Putih")
    tc = st.session_state.get("arena_tc", "180+2")
    mode = st.session_state.get("arena_mode", "vs AI")
    p_elo = int(st.session_state.get("arena_player_elo", 1550))
    o_elo = int(st.session_state.get("arena_opp_elo", 1550))
    st.session_state.live_game = create_new_game(
        human_color=chess.WHITE if side_str == "Putih" else chess.BLACK,
        time_control=tc,
        player_elo=p_elo,
        opponent_elo=o_elo,
        play_mode=mode,
        stockfish_path=st.session_state.get("stockfish_path", ""),
        model=model,
        scaler=scaler,
    )
    st.session_state.last_processed_seq_id = -1


def _load_tactical_demo() -> None:
    tc = st.session_state.get("arena_tc", "180+2")
    p_elo = int(st.session_state.get("arena_player_elo", 1550))
    o_elo = int(st.session_state.get("arena_opp_elo", 1650))
    fresh = create_new_game(
        human_color=chess.WHITE,
        time_control=tc,
        player_elo=p_elo,
        opponent_elo=o_elo,
        play_mode=st.session_state.get("arena_mode", "vs AI"),
        stockfish_path=st.session_state.get("stockfish_path", ""),
        model=model,
        scaler=scaler,
    )
    for uci_s, think_s in SAMPLE_TACTICAL_OPENING:
        mv = chess.Move.from_uci(uci_s)
        if mv in fresh.board.legal_moves:
            apply_move(fresh, mv, elapsed_sec=think_s, model=model, scaler=scaler)
    fresh.status_message = "Posisi Sisilia Najdorf (ply 16) dimuat — giliran Anda melangkah sebagai Putih!"
    st.session_state.live_game = fresh
    st.session_state.last_processed_seq_id = -1


def _trigger_zeitnot_stress() -> None:
    g: LiveGameState = st.session_state.live_game
    if g.board.is_game_over():
        return
    turn = g.board.turn
    g.clocks[turn] = 8.5
    g.clock_running = True
    refresh_realtime_prediction(g, model, scaler, clock_override_sec=8.5)
    g.last_alert = (
        "warning",
        "Simulasi Zeitnot aktif: sisa waktu diturunkan ke 8,5 detik untuk melihat respons risiko PsychGraph pada fase <10 detik.",
    )


def _auto_play_one_turn() -> None:
    g: LiveGameState = st.session_state.live_game
    if g.board.is_game_over():
        return
    ai_res = choose_ai_move(
        g.board,
        target_elo=g.player_elo if g.board.turn == g.human_color else g.opponent_elo,
        stockfish_path=g.stockfish_path or None,
    )
    if g.play_mode == "vs AI" and g.board.turn == g.human_color:
        process_human_move_and_ai_reply(g, ai_res.move.uci(), ai_res.think_seconds, model, scaler)
    else:
        apply_move(
            g,
            ai_res.move,
            elapsed_sec=ai_res.think_seconds,
            eval_after_white_cp=ai_res.eval_after_white_cp,
            model=model,
            scaler=scaler,
        )


def _handle_board_move() -> None:
    comp_val = st.session_state.get("blitz_board_widget")
    if not comp_val:
        return
    ev = getattr(comp_val, "move_event", None)
    if not isinstance(ev, dict):
        return
    uci = ev.get("uci")
    seq_id = ev.get("seq_id")
    elapsed = float(ev.get("elapsed_sec", 2.0))
    g: LiveGameState = st.session_state.live_game
    if not uci or seq_id != g.move_seq_id or seq_id == st.session_state.last_processed_seq_id:
        return
    st.session_state.last_processed_seq_id = seq_id
    process_human_move_and_ai_reply(g, str(uci), elapsed, model, scaler)


# --- Spotlight CSS untuk Guided Tour (muncul otomatis saat pertama kali dibuka) ---
inject_tour_spotlight_css()
active_tour_key, tour_step_num, tour_total = get_active_tour_target()


def _tour_badge(target_key: str) -> str | None:
    if active_tour_key == target_key:
        return f":blue-badge[:material/auto_awesome: Sorotan {tour_step_num}/{tour_total}]"
    return None


# --- Panel 1 (Tour Step 1): Header & Aksi Cepat ---
render_tour_callout("tour_hero_actions")
with st.container(border=True, key="tour_hero_actions"):
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            st.html('<div class="pg-section-kicker">PREDIKSI RISIKO BLUNDER REALTIME · CATUR BLITZ</div>')
            badge_1 = _tour_badge("tour_hero_actions")
            title_suffix = f" {badge_1}" if badge_1 else ""
            st.subheader(f"Arena Blitz live & radar PsychGraph{title_suffix}", anchor=False)
            st.caption(
                "Mainkan catur Blitz dengan drag-and-drop atau klik petak. Sebelum setiap giliran, "
                "PsychGraph v2.1 membaca 24 riwayat langkah, ritme jam, jejak Tilt, dan Graph Fragility tanpa engine."
            )
        with st.container(horizontal=True, horizontal_alignment="right", width="content"):
            st.button(
                "Main baru",
                icon=":material/refresh:",
                type="primary",
                key="btn_new_game",
                on_click=_start_fresh_game,
            )
            st.button(
                "Muat Sisilia (ply 16)",
                icon=":material/bolt:",
                key="btn_demo_sicilian",
                on_click=_load_tactical_demo,
                help="Langsung masuk ke posisi tengah permainan yang tajam dengan riwayat kausal aktif.",
            )
            st.button(
                "Uji Zeitnot (<10 dtk)",
                icon=":material/timer:",
                key="btn_zeitnot_sim",
                on_click=_trigger_zeitnot_stress,
                help="Turunkan sisa waktu pemain aktif menjadi 8,5 detik untuk menguji respons tekanan waktu ekstrem.",
            )

# --- Panel 2 (Tour Step 2): Pengaturan Pertandingan & SoftElo ---
render_tour_callout("tour_match_setup")
with st.container(border=True, key="tour_match_setup"):
    b2 = _tour_badge("tour_match_setup")
    if b2:
        st.markdown(f"**Pengaturan pertandingan & SoftElo-AdaLN** {b2}")
    c_mode, c_tc, c_side, c_pelo, c_oelo = st.columns([1.05, 0.9, 0.85, 1.35, 1.35], vertical_alignment="bottom")
    with c_mode:
        st.segmented_control(
            "Mode bermain",
            ["vs AI", "Pass & Play"],
            default=game.play_mode,
            selection_mode="single",
            key="arena_mode",
        )
    with c_tc:
        st.segmented_control(
            "Kontrol waktu Blitz",
            ["180+2", "180+0"],
            default=game.time_control,
            selection_mode="single",
            key="arena_tc",
        )
    with c_side:
        st.segmented_control(
            "Bidak Anda",
            ["Putih", "Hitam"],
            default="Putih" if game.human_color == chess.WHITE else "Hitam",
            selection_mode="single",
            key="arena_side",
        )
    with c_pelo:
        new_p_elo = st.slider(
            "Player Elo (SoftElo-AdaLN)",
            min_value=800,
            max_value=2600,
            value=game.player_elo,
            step=50,
            key="arena_player_elo",
        )
    with c_oelo:
        new_o_elo = st.slider(
            "Opponent Elo",
            min_value=900,
            max_value=2400,
            value=game.opponent_elo,
            step=50,
            key="arena_opp_elo",
        )

    if new_p_elo != game.player_elo or new_o_elo != game.opponent_elo:
        game.player_elo = int(new_p_elo)
        game.opponent_elo = int(new_o_elo)
        refresh_realtime_prediction(game, model, scaler)

# Peringatan kondisi permainan (blunder, skakmat, atau Zeitnot)
if game.last_alert:
    sev, msg = game.last_alert
    if sev == "error":
        st.error(msg, icon=":material/timer_off:")
    elif sev == "warning":
        st.warning(msg, icon=":material/warning:")
    elif sev == "success":
        st.success(msg, icon=":material/emoji_events:")
    else:
        st.info(msg, icon=":material/info:")

# --- Area Utama 2 Kolom: Kiri = Papan Interaktif, Kanan = Radar Blunder Realtime ---
col_board, col_radar = st.columns([1.08, 1.0], gap="medium")

with col_board:
    # Panel 3 (Tour Step 3): Papan Catur Interaktif
    render_tour_callout("tour_board_panel")
    with st.container(border=True, key="tour_board_panel"):
        with st.container(horizontal=True, vertical_alignment="center"):
            b3 = _tour_badge("tour_board_panel")
            ply_badge = f":blue-badge[Ply {game.board.ply()}]"
            card_header(
                "Papan catur Blitz interaktif",
                game.status_message,
                badge=f"{ply_badge} {b3}" if b3 else ply_badge,
            )
            with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                show_frag = st.toggle(
                    "Overlay Fragility",
                    value=True,
                    key="toggle_fragility_overlay",
                    help="Sorot bidak yang sedang diserang dan berkontribusi pada skor Graph Fragility F.",
                )
                show_aura = st.toggle(
                    "Bingkai risiko",
                    value=True,
                    key="toggle_risk_aura",
                    help="Warnai bingkai papan sesuai tingkat risiko blunder saat ini.",
                )

        payload = build_board_payload(game)
        blitz_chessboard(
            payload,
            show_fragility=show_frag,
            show_risk_aura=show_aura,
            key="blitz_board_widget",
            on_move_event_change=_handle_board_move,
        )

        # Kontrol notasi langkah (aksesibilitas keyboard) + AI Step + Unduh PGN
        with st.container(horizontal=True, vertical_alignment="bottom"):
            legal_sans = [game.board.san(m) for m in game.board.legal_moves]
            chosen_san = st.selectbox(
                "Jalankan langkah via notasi (opsional)",
                options=legal_sans if legal_sans else ["Permainan selesai"],
                key="arena_move_select",
                disabled=not bool(legal_sans),
            )
            if st.button(
                "Jalankan",
                icon=":material/send:",
                key="btn_play_selected_move",
                disabled=not bool(legal_sans),
            ):
                mv = game.board.parse_san(chosen_san)
                process_human_move_and_ai_reply(game, mv.uci(), 2.5, model, scaler)
                st.rerun()

            st.button(
                "Langkah AI",
                icon=":material/smart_toy:",
                key="btn_ai_step",
                on_click=_auto_play_one_turn,
                disabled=game.board.is_game_over(),
                help="Biarkan AI memainkan satu giliran berikutnya secara otomatis.",
            )

            pgn_text = export_game_pgn(game)
            st.download_button(
                "Unduh PGN",
                data=pgn_text,
                file_name="psychgraph_blitz_game.pgn",
                mime="application/x-chess-pgn",
                icon=":material/download:",
                key="btn_download_pgn",
                disabled=len(game.telemetry_log) == 0,
            )

with col_radar:
    pred = game.current_prediction
    risk_prob = pred.blunder_prob if pred else BASE_BLUNDER_RATE
    exp_wploss = pred.expected_wploss if pred else 0.035
    top_ch_label = CHANNEL_LABELS[pred.top_channel_idx] if pred else CHANNEL_LABELS[0]
    tier_label, tier_badge_color, tier_hex = classify_risk_tier(risk_prob)

    hero_key_map = {
        "green": "risk_hero_low",
        "blue": "risk_hero_moderate",
        "orange": "risk_hero_elevated",
        "red": "risk_hero_critical",
    }

    # Panel 4 (Tour Step 4): Radar Prediksi Risiko Blunder
    render_tour_callout("tour_risk_radar")
    with st.container(key="tour_risk_radar"):
        with st.container(border=True, key=hero_key_map[tier_badge_color]):
            with st.container(horizontal=True, vertical_alignment="center"):
                turn_str = "Putih" if game.board.turn == chess.WHITE else "Hitam"
                b4 = _tour_badge("tour_risk_radar")
                tier_b = f":{tier_badge_color}-badge[{tier_label}]"
                card_header(
                    f"Prediksi risiko blunder langkah berikutnya ({turn_str})",
                    f"Inferensi CPU realtime · Pemicu atensi utama: {top_ch_label}",
                    badge=f"{tier_b} {b4}" if b4 else tier_b,
                )

            g_col, kpi_col = st.columns([1.05, 1.0], vertical_alignment="center")
            with g_col:
                st.echarts_chart(
                    build_risk_gauge_option(risk_prob, tier_label, tier_hex),
                    height=205,
                    key="live_risk_gauge",
                    alt=f"Gauge probabilitas blunder sebesar {risk_prob * 100:.1f}% dengan kategori {tier_label}",
                )
            with kpi_col:
                rel_vs_prior = (risk_prob - BASE_BLUNDER_RATE) * 100.0
                st.metric(
                    "Probabilitas blunder",
                    f"{risk_prob * 100:.1f}%",
                    delta=f"{rel_vs_prior:+.1f} pp vs prior 10,4%",
                    delta_color="inverse",
                    border=True,
                    help="Probabilitas terkalibrasi bahwa langkah berikutnya menurunkan peluang menang minimal 15 poin persentase.",
                )
                st.metric(
                    "Estimasi WPLoss (r̂)",
                    f"{exp_wploss * 100:.1f}%",
                    delta=f"Graph Fragility F = {game.current_fragility:.3f}",
                    delta_color="off",
                    border=True,
                    help="Estimasi kepala regresi tambahan (Huber) atas besaran penurunan peluang menang pada langkah berikutnya.",
                )

    # Panel 5 (Tour Step 5): Monitor 3 Pemicu Dinamis
    active_clk = game.clocks[game.board.turn]
    last_side_rows = game.side_history[game.board.turn]
    last_own_err = float(last_side_rows[-1][1]) if last_side_rows else 0.0

    zeitnot_status = (
        "Kritis (<10 dtk)" if active_clk < 10.0 else ("Zeitnot (<30 dtk)" if active_clk < 30.0 else "Longgar")
    )
    tilt_status = (
        "Tilt berat (>15%)" if last_own_err >= 0.15 else ("Inakurasi (5–15%)" if last_own_err >= 0.05 else "Tenang")
    )
    frag_status = (
        "Top 20% rapuh" if game.current_fragility >= 0.1827 else ("Sedang" if game.current_fragility >= 0.08 else "Stabil")
    )

    render_tour_callout("tour_three_triggers")
    with st.container(key="tour_three_triggers"):
        b5 = _tour_badge("tour_three_triggers")
        if b5:
            st.markdown(f"**Tiga pemicu dinamis blunder** {b5}")
        with st.grid(3, gap="small"):
            st.metric(
                "Tekanan waktu (Zeitnot)",
                f"{active_clk:.1f} dtk",
                delta=zeitnot_status,
                delta_color="off",
                border=True,
                height="stretch",
            )
            st.metric(
                "Jejak Tilt (err lalu)",
                f"{last_own_err * 100:.1f}%",
                delta=tilt_status,
                delta_color="off",
                border=True,
                height="stretch",
            )
            st.metric(
                "Piece Tension",
                f"{game.current_tension * 100:.0f}%",
                delta=frag_status,
                delta_color="off",
                border=True,
                height="stretch",
            )

    # Panel 6 (Tour Step 6): Inspektor Telemetri, Atensi 14x14 & Log Langkah
    render_tour_callout("tour_telemetry_panel")
    with st.container(border=True, key="tour_telemetry_panel"):
        with st.container(horizontal=True, vertical_alignment="center"):
            b6 = _tour_badge("tour_telemetry_panel")
            card_header(
                "Inspektor telemetri live",
                "Pilih grafik Risk Timeline, peta Atensi 14×14, atau Log Langkah",
                badge=b6,
            )
            view_mode = st.segmented_control(
                "Tampilan telemetri",
                ["Risk Timeline", "Atensi 14×14", "Log Langkah"],
                default="Risk Timeline",
                selection_mode="single",
                label_visibility="collapsed",
                key="arena_telemetry_view",
            )

        if view_mode == "Risk Timeline":
            if game.telemetry_log:
                telem_df = pd.DataFrame([t.__dict__ for t in game.telemetry_log])
                st.echarts_chart(
                    build_live_risk_timeline_option(telem_df),
                    height=260,
                    key="live_timeline_chart",
                    alt="Grafik lintasan prediksi probabilitas blunder, WPLoss aktual, dan Graph Fragility di tiap ply",
                )
            else:
                st.caption(
                    "Mainkan langkah pada papan (atau klik **Muat Sisilia (ply 16)** di atas) untuk "
                    "menampilkan grafik lintasan risiko blunder dan Graph Fragility secara realtime."
                )

        elif view_mode == "Atensi 14×14":
            if pred is not None:
                st.echarts_chart(
                    build_attention_heatmap_option(
                        pred.attention_matrix,
                        diverging=False,
                        title_unit="Atensi live",
                        compact=True,
                    ),
                    height=315,
                    key="live_attn_heatmap",
                    alt="Peta bobot atensi 14x14 live dari blok encoder terakhir PsychGraph untuk posisi papan saat ini",
                )
                st.caption(
                    "Rata-rata bobot atensi 4 attention heads dari blok ke-3 Causal-Prior Attention "
                    "untuk posisi papan saat ini."
                )

        else:
            if game.telemetry_log:
                log_df = pd.DataFrame(
                    [
                        {
                            "Ply": t.ply,
                            "Sisi": "Putih" if t.side == "White" else "Hitam",
                            "Langkah": t.san,
                            "Prediksi risiko": t.pred_blunder_prob_before,
                            "WPLoss aktual": t.actual_wploss,
                            "Blunder": "Ya" if t.was_blunder else "Tidak",
                            "Fragility F": t.fragility_f,
                            "Sisa jam (dtk)": t.clock_after_sec,
                            "Berpikir (dtk)": t.think_sec,
                        }
                        for t in reversed(game.telemetry_log)
                    ]
                )
                st.dataframe(
                    log_df,
                    hide_index=True,
                    height=265,
                    column_config={
                        "Prediksi risiko": st.column_config.ProgressColumn(
                            "Prediksi risiko", min_value=0.0, max_value=0.60, format="%.1%"
                        ),
                        "WPLoss aktual": st.column_config.ProgressColumn(
                            "WPLoss aktual", min_value=0.0, max_value=0.50, format="%.1%"
                        ),
                        "Fragility F": st.column_config.NumberColumn(format="%.3f"),
                    },
                    alt="Tabel log langkah demi langkah berisi prediksi risiko blunder, WPLoss aktual, Graph Fragility, dan sisa waktu",
                )
            else:
                st.caption("Belum ada langkah tercatat. Silakan jalankan langkah pembuka pada papan catur.")
