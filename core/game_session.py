"""Live Blitz game session state manager with real-time PsychGraph telemetry."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from typing import Any

import chess
import chess.pgn
import numpy as np

from core.chess_engine import choose_ai_move, evaluate_position_white_cp
from core.constants import ALLOWED_TC, BLUNDER_WPLOSS_THRESH, CHANNEL_LABELS, classify_risk_tier
from core.features import (
    FeatureScaler,
    build_channel_vector,
    build_normalized_inputs,
    compute_barthelemy_fragility_and_tension,
    lichess_win_prob,
)
from core.model import BlunderPrediction, PsychGraphITransformer, predict_single


@dataclass
class MoveTelemetry:
    ply: int
    move_number: int
    side: str  # "White" or "Black"
    san: str
    uci: str
    eval_white_cp: float
    win_prob_player: float
    actual_wploss: float
    was_blunder: bool
    pred_blunder_prob_before: float
    pred_wploss_before: float
    clock_after_sec: float
    think_sec: float
    fragility_f: float
    piece_tension: float
    top_driver: str


@dataclass
class LiveGameState:
    board: chess.Board = field(default_factory=chess.Board)
    human_color: chess.Color = chess.WHITE
    time_control: str = "180+2"
    player_elo: int = 1550
    opponent_elo: int = 1600
    games_seen: int = 25
    play_mode: str = "vs AI"  # "vs AI" or "Pass & play"
    stockfish_path: str = ""

    clocks: dict[bool, float] = field(default_factory=lambda: {chess.WHITE: 180.0, chess.BLACK: 180.0})
    turn_started_ts: float = field(default_factory=time.time)
    clock_running: bool = False
    last_eval_white_cp: float = 20.0
    last_move_uci: str | None = None

    # Per-side causal histories (each entry is raw 14-channel float32 vector)
    side_history: dict[bool, list[np.ndarray]] = field(
        default_factory=lambda: {chess.WHITE: [], chess.BLACK: []}
    )
    side_prev_frag: dict[bool, float] = field(
        default_factory=lambda: {chess.WHITE: 0.0, chess.BLACK: 0.0}
    )
    side_p_hist: dict[bool, list[float]] = field(
        default_factory=lambda: {chess.WHITE: [], chess.BLACK: []}
    )
    last_opp_wploss: float = 0.0
    last_opp_think: float = 0.0

    # Latest real-time prediction for the CURRENT side to move (before they play)
    current_prediction: BlunderPrediction | None = None
    current_fragility: float = 0.0
    current_tension: float = 0.0
    current_attacked_map: dict[int, float] = field(default_factory=dict)

    telemetry_log: list[MoveTelemetry] = field(default_factory=list)
    engine_label: str = "PsychGraph Bot"
    status_message: str = "Siap bermain — jalankan langkah pertama untuk memulai jam Blitz."
    last_alert: tuple[str, str] | None = None  # (severity, message)
    move_seq_id: int = 0

    @property
    def t_base(self) -> float:
        return float(self.time_control.split("+")[0])

    @property
    def t_inc(self) -> float:
        return float(self.time_control.split("+")[1])

    @property
    def tc_id(self) -> int:
        return ALLOWED_TC.get(self.time_control, 1)


def create_new_game(
    *,
    human_color: chess.Color,
    time_control: str,
    player_elo: int,
    opponent_elo: int,
    play_mode: str,
    stockfish_path: str,
    model: PsychGraphITransformer,
    scaler: FeatureScaler,
) -> LiveGameState:
    """Initialize a fresh Blitz game and run the opening real-time PsychGraph prediction."""
    t_base = float(time_control.split("+")[0])
    state = LiveGameState(
        board=chess.Board(),
        human_color=human_color,
        time_control=time_control,
        player_elo=int(player_elo),
        opponent_elo=int(opponent_elo),
        play_mode=play_mode,
        stockfish_path=stockfish_path.strip(),
        clocks={chess.WHITE: t_base, chess.BLACK: t_base},
        turn_started_ts=time.time(),
        clock_running=False,
        last_eval_white_cp=20.0,
    )
    refresh_realtime_prediction(state, model, scaler)

    # If human plays Black in vs AI mode, let AI open immediately
    if play_mode == "vs AI" and human_color == chess.BLACK:
        ai_res = choose_ai_move(
            state.board,
            target_elo=state.opponent_elo,
            stockfish_path=state.stockfish_path or None,
        )
        state.engine_label = ai_res.engine_label
        apply_move(
            state,
            ai_res.move,
            elapsed_sec=ai_res.think_seconds,
            eval_after_white_cp=ai_res.eval_after_white_cp,
            model=model,
            scaler=scaler,
        )
        state.clock_running = True
        state.turn_started_ts = time.time()
    return state


def refresh_realtime_prediction(
    state: LiveGameState,
    model: PsychGraphITransformer,
    scaler: FeatureScaler,
    *,
    clock_override_sec: float | None = None,
) -> BlunderPrediction:
    """Run PsychGraph v2.1 for the player currently on move before they commit a move."""
    board = state.board
    turn = board.turn
    frag_curr, tension_curr, sq_map = compute_barthelemy_fragility_and_tension(board)
    legal_cnt = board.legal_moves.count()

    cp_before = state.last_eval_white_cp if turn == chess.WHITE else -state.last_eval_white_cp
    p_before = lichess_win_prob(cp_before)

    own_elo = state.player_elo if (state.play_mode == "vs AI" and turn == state.human_color) else state.opponent_elo
    opp_elo = state.opponent_elo if (state.play_mode == "vs AI" and turn == state.human_color) else state.player_elo
    if state.play_mode == "Pass & Play":
        own_elo = state.player_elo if turn == chess.WHITE else state.opponent_elo
        opp_elo = state.opponent_elo if turn == chess.WHITE else state.player_elo

    history = list(state.side_history[turn])
    # If the live clock has ticked down significantly since the last recorded move,
    # inject a fresh clock-aware snapshot into the tail copy for accurate Zeitnot sensing.
    if clock_override_sec is not None and history:
        live_last = history[-1].copy()
        opp_color = chess.BLACK if turn == chess.WHITE else chess.WHITE
        clk_rem = max(0.0, float(clock_override_sec))
        live_last[4] = float(np.log1p(clk_rem))
        live_last[5] = min(1.5, clk_rem / max(1.0, state.t_base))
        live_last[6] = max(-1.0, min(1.0, (clk_rem - state.clocks[opp_color]) / max(1.0, state.t_base)))
        history[-1] = live_last

    x_seq, m_mask, s_skill, s_now = build_normalized_inputs(
        history,
        ply_target=board.ply() + 1,
        fragility_curr=frag_curr,
        legal_moves_count=legal_cnt,
        is_in_check=board.is_check(),
        win_prob_before=p_before,
        opp_think_sec=state.last_opp_think,
        own_elo=own_elo,
        opp_elo=opp_elo,
        games_seen=state.games_seen,
        scaler=scaler,
    )
    pred = predict_single(model, x_seq, m_mask, s_skill, state.tc_id, s_now)

    state.current_prediction = pred
    state.current_fragility = frag_curr
    state.current_tension = tension_curr
    state.current_attacked_map = sq_map
    return pred


def apply_move(
    state: LiveGameState,
    move: chess.Move,
    *,
    elapsed_sec: float,
    model: PsychGraphITransformer,
    scaler: FeatureScaler,
    eval_after_white_cp: float | None = None,
) -> MoveTelemetry | None:
    """Validate and apply a move, update clocks & causal channels, and refresh risk forecast."""
    board = state.board
    if move not in board.legal_moves or board.is_game_over():
        return None

    turn = board.turn
    opp_color = chess.BLACK if turn == chess.WHITE else chess.WHITE
    ply_idx = board.ply() + 1
    move_num = board.fullmove_number
    san = board.san(move)

    # Pre-move state and forecast
    pred_before = state.current_prediction or refresh_realtime_prediction(state, model, scaler)
    frag_curr = state.current_fragility
    tension_curr = state.current_tension
    legal_cnt = board.legal_moves.count()

    cp_before = state.last_eval_white_cp if turn == chess.WHITE else -state.last_eval_white_cp
    p_before = lichess_win_prob(cp_before)

    # Clock accounting (Lichess rule: no increment on ply 1 & 2)
    clk_prev_own = state.clocks[turn]
    think_sec = max(0.05, min(clk_prev_own, float(elapsed_sec)))
    inc_applied = 0.0 if ply_idx <= 2 else state.t_inc
    clk_after = max(0.0, clk_prev_own - think_sec + inc_applied)
    burn_ratio = min(1.0, max(0.0, think_sec / max(clk_prev_own, 1.0)))

    # Push move and evaluate resulting board
    board.push(move)
    if eval_after_white_cp is None:
        ev_after_white = evaluate_position_white_cp(
            board, stockfish_path=state.stockfish_path or None, depth=2
        )
    else:
        ev_after_white = float(eval_after_white_cp)

    cp_after = ev_after_white if turn == chess.WHITE else -ev_after_white
    p_after = lichess_win_prob(cp_after)
    own_wploss = max(0.0, p_before - p_after)
    was_blunder = own_wploss >= BLUNDER_WPLOSS_THRESH

    # Evaluation volatility over last 3 moves of this player
    p_hist = state.side_p_hist[turn]
    p_hist.append(p_before)
    vol_3 = float(np.std(p_hist[-3:])) if len(p_hist) >= 2 else 0.0
    frag_delta = frag_curr - state.side_prev_frag[turn]

    ch_vec = build_channel_vector(
        win_prob_before=p_before,
        own_wploss=own_wploss,
        opp_wploss=state.last_opp_wploss,
        eval_vol_3=vol_3,
        clock_after=clk_after,
        clock_opp=state.clocks[opp_color],
        t_base=state.t_base,
        own_think_sec=think_sec,
        burn_ratio=burn_ratio,
        opp_think_sec=state.last_opp_think,
        fragility=frag_curr,
        fragility_delta=frag_delta,
        legal_moves_count=legal_cnt,
        piece_tension=tension_curr,
    )
    state.side_history[turn].append(ch_vec)
    state.side_prev_frag[turn] = frag_curr
    state.clocks[turn] = clk_after
    state.last_eval_white_cp = ev_after_white
    state.last_opp_wploss = own_wploss
    state.last_opp_think = think_sec
    state.last_move_uci = move.uci()
    state.clock_running = not board.is_game_over() and clk_after > 0.0
    state.turn_started_ts = time.time()
    state.move_seq_id += 1

    telem = MoveTelemetry(
        ply=ply_idx,
        move_number=move_num,
        side="White" if turn == chess.WHITE else "Black",
        san=san,
        uci=move.uci(),
        eval_white_cp=round(ev_after_white, 1),
        win_prob_player=round(p_after, 4),
        actual_wploss=round(own_wploss, 4),
        was_blunder=was_blunder,
        pred_blunder_prob_before=round(pred_before.blunder_prob, 4),
        pred_wploss_before=round(pred_before.expected_wploss, 4),
        clock_after_sec=round(clk_after, 1),
        think_sec=round(think_sec, 2),
        fragility_f=round(frag_curr, 4),
        piece_tension=round(tension_curr, 4),
        top_driver=CHANNEL_LABELS[pred_before.top_channel_idx],
    )
    state.telemetry_log.append(telem)

    # Alert & status summary
    if clk_after <= 0.0:
        winner = "Hitam" if turn == chess.WHITE else "Putih"
        state.status_message = f"Waktu habis (Time forfeit) — {winner} menang."
        state.last_alert = ("error", state.status_message)
    elif board.is_checkmate():
        winner = "Putih" if turn == chess.WHITE else "Hitam"
        state.status_message = f"Skakmat! {winner} menang setelah langkah {san}."
        state.last_alert = ("success", state.status_message)
    elif board.is_game_over():
        state.status_message = f"Permainan remis ({board.outcome().termination.name.replace('_', ' ').lower()})."
        state.last_alert = ("info", state.status_message)
    else:
        if was_blunder:
            state.last_alert = (
                "warning",
                f"Blunder terdeteksi pada langkah {san} (WPLoss {own_wploss * 100:.1f}% ≥ 15%). Waspadai efek Tilt pada langkah berikutnya!",
            )
        elif own_wploss >= 0.05:
            state.last_alert = (
                "info",
                f"Inakurasi pada langkah {san} (WPLoss {own_wploss * 100:.1f}%). Jejak Tilt diperbarui.",
            )
        else:
            state.last_alert = None

        refresh_realtime_prediction(state, model, scaler)
        next_side = "Putih" if board.turn == chess.WHITE else "Hitam"
        next_p = state.current_prediction.blunder_prob if state.current_prediction else 0.0
        tier_lbl, _, _ = classify_risk_tier(next_p)
        state.status_message = f"Giliran {next_side} · {tier_lbl} (risiko blunder {next_p * 100:.1f}%)"

    return telem


def process_human_move_and_ai_reply(
    state: LiveGameState,
    uci_str: str,
    elapsed_sec: float,
    model: PsychGraphITransformer,
    scaler: FeatureScaler,
) -> bool:
    """Apply a human UCI move and trigger AI reply when in vs AI mode."""
    try:
        move = chess.Move.from_uci(uci_str)
    except ValueError:
        return False
    if move not in state.board.legal_moves:
        return False

    telem = apply_move(state, move, elapsed_sec=elapsed_sec, model=model, scaler=scaler)
    if telem is None:
        return False

    if (
        state.play_mode == "vs AI"
        and not state.board.is_game_over()
        and state.clocks[state.human_color] > 0.0
        and state.board.turn != state.human_color
    ):
        ai_res = choose_ai_move(
            state.board,
            target_elo=state.opponent_elo,
            stockfish_path=state.stockfish_path or None,
        )
        state.engine_label = ai_res.engine_label
        apply_move(
            state,
            ai_res.move,
            elapsed_sec=ai_res.think_seconds,
            eval_after_white_cp=ai_res.eval_after_white_cp,
            model=model,
            scaler=scaler,
        )
    return True


def export_game_pgn(state: LiveGameState) -> str:
    """Export the live game with PsychGraph blunder probability annotations as PGN."""
    game = chess.pgn.Game()
    game.headers["Event"] = "PsychGraph Live Blitz Arena"
    game.headers["TimeControl"] = state.time_control
    game.headers["White"] = "You" if state.human_color == chess.WHITE else state.engine_label
    game.headers["Black"] = state.engine_label if state.human_color == chess.WHITE else "You"
    game.headers["WhiteElo"] = str(state.player_elo if state.human_color == chess.WHITE else state.opponent_elo)
    game.headers["BlackElo"] = str(state.opponent_elo if state.human_color == chess.WHITE else state.player_elo)

    node = game
    for row in state.telemetry_log:
        mv = chess.Move.from_uci(row.uci)
        node = node.add_variation(mv)
        node.comment = (
            f"eval={row.eval_white_cp / 100.0:+.2f} "
            f"clk={row.clock_after_sec:.1f}s "
            f"risk={row.pred_blunder_prob_before * 100:.1f}% "
            f"F={row.fragility_f:.3f}"
        )

    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
    return game.accept(exporter)


def build_board_payload(state: LiveGameState) -> dict[str, Any]:
    """Build JSON-serializable state passed down into the CCv2 interactive chessboard."""
    board = state.board
    legal_map: dict[str, list[dict[str, Any]]] = {}
    for mv in board.legal_moves:
        from_sq = chess.square_name(mv.from_square)
        to_sq = chess.square_name(mv.to_square)
        legal_map.setdefault(from_sq, []).append(
            {
                "to": to_sq,
                "uci": mv.uci(),
                "promo": chess.piece_symbol(mv.promotion) if mv.promotion else None,
                "capture": board.is_capture(mv),
            }
        )

    pieces: dict[str, str] = {}
    for sq, piece in board.piece_map().items():
        pieces[chess.square_name(sq)] = piece.symbol()

    attacked_squares = {
        chess.square_name(sq): round(val, 4)
        for sq, val in state.current_attacked_map.items()
        if val > 0.0
    }

    king_in_check = None
    if board.is_check():
        ksq = board.king(board.turn)
        if ksq is not None:
            king_in_check = chess.square_name(ksq)

    pred = state.current_prediction
    risk_prob = pred.blunder_prob if pred else 0.1038
    tier_label, _, tier_hex = classify_risk_tier(risk_prob)

    interactive = (
        not board.is_game_over()
        and state.clocks[chess.WHITE] > 0.0
        and state.clocks[chess.BLACK] > 0.0
        and (state.play_mode == "Pass & Play" or board.turn == state.human_color)
    )

    return {
        "fen": board.fen(),
        "pieces": pieces,
        "legalMoves": legal_map,
        "orientation": "white" if state.human_color == chess.WHITE else "black",
        "turn": "white" if board.turn == chess.WHITE else "black",
        "interactive": interactive,
        "lastMove": state.last_move_uci,
        "kingInCheck": king_in_check,
        "attackedFragility": attacked_squares,
        "whiteClock": round(state.clocks[chess.WHITE], 2),
        "blackClock": round(state.clocks[chess.BLACK], 2),
        "clockRunning": state.clock_running,
        "whiteLabel": f"Putih ({state.player_elo if state.human_color == chess.WHITE else state.opponent_elo} Elo)",
        "blackLabel": f"Hitam ({state.opponent_elo if state.human_color == chess.WHITE else state.player_elo} Elo)",
        "riskProb": round(risk_prob, 4),
        "riskTier": tier_label,
        "riskColor": tier_hex,
        "evalWhiteCp": round(state.last_eval_white_cp, 1),
        "moveSeqId": state.move_seq_id,
    }


SAMPLE_TACTICAL_OPENING: list[tuple[str, float]] = [
    ("e2e4", 1.2), ("c7c5", 1.4),
    ("g1f3", 1.5), ("d7d6", 1.8),
    ("d2d4", 2.1), ("c5d4", 1.3),
    ("f3d4", 1.1), ("g8f6", 1.6),
    ("b1c3", 2.0), ("a7a6", 2.4),
    ("c1g5", 3.5), ("e7e6", 2.8),
    ("f2f4", 4.1), ("f8e7", 3.2),
    ("d1f3", 4.8), ("d8c7", 3.9),
]
