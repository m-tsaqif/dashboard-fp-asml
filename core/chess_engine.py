"""Pure-Python tactical chess evaluator & AI opponent with optional Stockfish UCI support."""

from __future__ import annotations

import os
import random
import shutil
import time
from dataclasses import dataclass

import chess
import chess.engine

# PeSTO-inspired tapered middlegame/endgame piece values (centipawns)
MG_VALUE: dict[int, int] = {
    chess.PAWN: 82,
    chess.KNIGHT: 337,
    chess.BISHOP: 365,
    chess.ROOK: 477,
    chess.QUEEN: 1025,
    chess.KING: 0,
}

EG_VALUE: dict[int, int] = {
    chess.PAWN: 94,
    chess.KNIGHT: 281,
    chess.BISHOP: 297,
    chess.ROOK: 512,
    chess.QUEEN: 936,
    chess.KING: 0,
}

PHASE_WEIGHT: dict[int, int] = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 1,
    chess.ROOK: 2,
    chess.QUEEN: 4,
    chess.KING: 0,
}

# Piece-square tables oriented from White's perspective (index 0 = a1 ... 63 = h8)
# Written rank 8 -> rank 1 then flipped so rank 1 is indices 0..7.
def _flip_table(rows_rank8_to_1: list[int]) -> tuple[int, ...]:
    out: list[int] = []
    for r in range(7, -1, -1):
        out.extend(rows_rank8_to_1[r * 8 : (r + 1) * 8])
    return tuple(out)


PST_MG: dict[int, tuple[int, ...]] = {
    chess.PAWN: _flip_table([
        0,   0,   0,   0,   0,   0,   0,   0,
        98, 134,  61,  95,  68, 126,  34, -11,
        -6,   7,  26,  31,  65,  56,  25, -20,
        -14,  13,   6,  21,  23,  12,  17, -23,
        -27,  -2,  -5,  12,  17,   6,  10, -25,
        -26,  -4,  -4, -10,   3,   3,  33, -12,
        -35,  -1, -20, -23, -15,  24,  38, -22,
        0,   0,   0,   0,   0,   0,   0,   0,
    ]),
    chess.KNIGHT: _flip_table([
        -167, -89, -34, -49,  61, -97, -15, -107,
        -73, -41,  72,  36,  23,  62,   7,  -17,
        -47,  60,  37,  65,  84, 129,  73,   44,
        -9,  17,  19,  53,  37,  69,  18,   22,
        -13,   4,  16,  13,  28,  19,  21,   -8,
        -23,  -9,  12,  10,  19,  17,  25,  -16,
        -29, -53, -12,  -3,  -1,  18, -14,  -19,
        -105, -21, -58, -33, -17, -28, -19,  -23,
    ]),
    chess.BISHOP: _flip_table([
        -29,   4, -82, -37, -25, -42,   7,  -8,
        -26,  16, -18, -13,  30,  59,  18, -47,
        -16,  37,  43,  40,  35,  50,  37,  -2,
        -4,   5,  19,  50,  37,  37,   7,  -2,
        -6,  13,  13,  26,  34,  12,  10,   4,
        0,  15,  15,  15,  14,  27,  18,  10,
        4,  15,  16,   0,   7,  21,  33,   1,
        -33,  -3, -14, -21, -13, -12, -39, -21,
    ]),
    chess.ROOK: _flip_table([
        32,  42,  32,  51,  63,   9,  31,  43,
        27,  32,  58,  62,  80,  67,  26,  44,
        -5,  19,  26,  36,  17,  45,  61,  16,
        -24, -11,   7,  26,  24,  35,  -8, -20,
        -36, -26, -12,  -1,   9,  -7,   6, -23,
        -45, -25, -16, -17,   3,   0,  -5, -33,
        -44, -16, -20,  -9,  -1,  11,  -6, -71,
        -19, -13,   1,  17,  16,   7, -37, -26,
    ]),
    chess.QUEEN: _flip_table([
        -28,   0,  29,  12,  59,  44,  43,  45,
        -24, -39,  -5,   1, -16,  57,  28,  54,
        -13, -17,   7,   8,  29,  56,  47,  57,
        -27, -27, -16, -16,  -1,  17,  -2,   1,
        -9, -26,  -9, -10,  -2,  -4,   3,  -3,
        -14,   2, -11,  -2,  -5,   2,  14,   5,
        -35,  -8,  11,   2,   8,  15,  -3,   1,
        -1, -18,  -9,  10, -15, -25, -31, -50,
    ]),
    chess.KING: _flip_table([
        -65,  23,  16, -15, -56, -34,   2,  13,
        29,  -1, -20,  -7,  -8,  -4, -38, -29,
        -9,  24,   2, -16, -20,   6,  22, -22,
        -17, -20, -12, -27, -30, -25, -14, -36,
        -49,  -1, -27, -39, -46, -44, -33, -51,
        -14, -14, -22, -46, -44, -30, -15, -27,
        1,   7,  -8, -64, -43, -16,   9,   8,
        -15,  36,  12, -54,   8, -28,  24,  14,
    ]),
}

PST_EG: dict[int, tuple[int, ...]] = {
    chess.PAWN: _flip_table([
        0,   0,   0,   0,   0,   0,   0,   0,
        178, 173, 158, 134, 147, 132, 165, 187,
        94, 100,  85,  67,  56,  53,  82,  84,
        32,  24,  13,   5,  -2,   4,  17,  17,
        13,   9,  -3,  -7,  -7,  -8,   3,  -1,
        4,   7,  -6,   1,   0,  -5,  -1,  -8,
        13,   8,   8,  10,  13,   0,   2,  -7,
        0,   0,   0,   0,   0,   0,   0,   0,
    ]),
    chess.KNIGHT: _flip_table([
        -58, -38, -13, -28, -31, -27, -63, -99,
        -25,  -8, -25,  -2,  -9, -25, -24, -52,
        -24, -20,  10,   9,  -1,  -9, -19, -41,
        -17,   3,  22,  22,  22,  11,   8, -18,
        -18,  -6,  16,  25,  16,  17,   4, -18,
        -23,  -3,  -1,  15,  10,  -3, -20, -22,
        -42, -20, -10,  -5,  -2, -20, -23, -44,
        -29, -51, -23, -15, -22, -18, -50, -64,
    ]),
    chess.BISHOP: _flip_table([
        -14, -21, -11,  -8,  -7,  -9, -17, -24,
        -8,  -4,   7, -12,  -3, -13,  -4, -14,
        2,  -8,   0,  -1,  -2,   6,   0,   4,
        -3,   9,  12,   9,  14,  10,   3,   2,
        -6,   3,  13,  19,   7,  10,  -3,  -9,
        -12,  -3,   8,  10,  13,   3,  -7, -15,
        -14, -18,  -7,  -1,   4,  -9, -15, -27,
        -23,  -9, -23,  -5,  -9, -16,  -5, -17,
    ]),
    chess.ROOK: _flip_table([
        13,  10,  18,  15,  12,  12,   8,   5,
        11,  13,  13,  11,  -3,   3,   8,   3,
        7,   7,   7,   5,   4,  -3,  -5,  -3,
        4,   3,  13,   1,   2,   1,  -1,   2,
        3,   5,   8,   4,  -5,  -6,  -8, -11,
        -4,   0,  -5,  -1,  -7, -12,  -8, -16,
        -6,  -6,   0,   2,  -9,  -9, -11,  -3,
        -9,   2,   3,  -1,  -5, -13,   4, -20,
    ]),
    chess.QUEEN: _flip_table([
        -9,  22,  22,  27,  27,  19,  10,  20,
        -17,  20,  32,  41,  58,  25,  30,   0,
        -20,   6,   9,  49,  47,  35,  19,   9,
        3,  22,  24,  45,  57,  40,  57,  36,
        -18,  28,  19,  47,  31,  34,  39,  23,
        -16, -27,  15,   6,   9,  17,  10,   5,
        -22, -23, -30, -16, -16, -23, -36, -32,
        -33, -28, -22, -43,  -5, -32, -20, -41,
    ]),
    chess.KING: _flip_table([
        -74, -35, -18, -18, -11,  15,   4, -17,
        -12,  17,  14,  17,  17,  38,  23,  11,
        10,  17,  23,  15,  20,  45,  44,  13,
        -8,  22,  24,  27,  26,  33,  26,   3,
        -18,  -4,  21,  24,  27,  23,   9, -11,
        -19,  -3,  11,  21,  23,  16,   7,  -9,
        -27, -11,   4,  13,  14,   4,  -5, -17,
        -53, -34, -21, -11, -28, -14, -24, -43,
    ]),
}

_MATE_SCORE = 10000


def detect_stockfish_binary(custom_path: str | None = None) -> str | None:
    """Return usable Stockfish binary path if explicitly provided, on PATH, or in standard Linux paths."""
    if custom_path:
        cleaned = custom_path.strip().strip('"').strip("'")
        if cleaned and os.path.isfile(cleaned):
            return cleaned
    found = shutil.which("stockfish")
    if found:
        return found
    for candidate in ("/usr/games/stockfish", "/usr/bin/stockfish", "/usr/local/bin/stockfish"):
        if os.path.isfile(candidate):
            return candidate
    return None


def static_eval_white_cp(board: chess.Board) -> float:
    """Fast tapered PeSTO static evaluation from White's perspective (centipawns)."""
    if board.is_checkmate():
        return -_MATE_SCORE if board.turn == chess.WHITE else _MATE_SCORE
    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_fifty_moves():
        return 0.0

    mg_score = 0
    eg_score = 0
    phase = 0

    for sq, piece in board.piece_map().items():
        pt = piece.piece_type
        phase += PHASE_WEIGHT[pt]
        if piece.color == chess.WHITE:
            mg_score += MG_VALUE[pt] + PST_MG[pt][sq]
            eg_score += EG_VALUE[pt] + PST_EG[pt][sq]
        else:
            msq = chess.square_mirror(sq)
            mg_score -= MG_VALUE[pt] + PST_MG[pt][msq]
            eg_score -= EG_VALUE[pt] + PST_EG[pt][msq]

    # Small bishop-pair bonus
    if len(board.pieces(chess.BISHOP, chess.WHITE)) >= 2:
        mg_score += 28
        eg_score += 42
    if len(board.pieces(chess.BISHOP, chess.BLACK)) >= 2:
        mg_score -= 28
        eg_score -= 42

    mg_phase = min(24, phase)
    eg_phase = 24 - mg_phase
    score = (mg_score * mg_phase + eg_score * eg_phase) / 24.0
    # Slight tempo bonus for side to move
    score += 12.0 if board.turn == chess.WHITE else -12.0
    return float(score)


def _move_order_key(board: chess.Board, move: chess.Move) -> int:
    score = 0
    if board.is_capture(move):
        victim = board.piece_at(move.to_square)
        attacker = board.piece_at(move.from_square)
        v_val = MG_VALUE.get(victim.piece_type, 100) if victim else 100
        a_val = MG_VALUE.get(attacker.piece_type, 100) if attacker else 100
        score += 10000 + v_val * 10 - a_val
    if move.promotion:
        score += 9000 + MG_VALUE.get(move.promotion, 0)
    if board.gives_check(move):
        score += 450
    return score


def _quiescence(board: chess.Board, alpha: float, beta: float, qdepth: int) -> float:
    stand_pat = static_eval_white_cp(board)
    if board.turn == chess.BLACK:
        stand_pat = -stand_pat
    if qdepth <= 0 or abs(stand_pat) >= _MATE_SCORE - 100:
        return stand_pat
    if stand_pat >= beta:
        return beta
    if stand_pat > alpha:
        alpha = stand_pat

    captures = [m for m in board.legal_moves if board.is_capture(m) or m.promotion]
    captures.sort(key=lambda m: _move_order_key(board, m), reverse=True)
    for move in captures[:12]:
        board.push(move)
        score = -_quiescence(board, -beta, -alpha, qdepth - 1)
        board.pop()
        if score >= beta:
            return beta
        if score > alpha:
            alpha = score
    return alpha


def _negamax(
    board: chess.Board,
    depth: int,
    alpha: float,
    beta: float,
    deadline: float,
) -> float:
    if board.is_checkmate():
        return -(_MATE_SCORE - (10 - depth))
    if board.is_stalemate() or board.is_insufficient_material() or board.is_repetition(2):
        return 0.0
    if depth <= 0 or time.perf_counter() > deadline:
        return _quiescence(board, alpha, beta, 2)

    moves = sorted(
        board.legal_moves,
        key=lambda m: _move_order_key(board, m),
        reverse=True,
    )
    best = -1e9
    for move in moves:
        board.push(move)
        val = -_negamax(board, depth - 1, -beta, -alpha, deadline)
        board.pop()
        if val > best:
            best = val
        if val > alpha:
            alpha = val
        if alpha >= beta:
            break
    return best


def evaluate_position_white_cp(
    board: chess.Board,
    *,
    stockfish_path: str | None = None,
    depth: int = 2,
) -> float:
    """Evaluate board from White's perspective in centipawns clipped to [-1000, 1000]."""
    if board.is_checkmate():
        return -1000.0 if board.turn == chess.WHITE else 1000.0
    if board.is_stalemate() or board.is_insufficient_material():
        return 0.0

    sf_bin = detect_stockfish_binary(stockfish_path)
    if sf_bin:
        try:
            with chess.engine.SimpleEngine.popen_uci(sf_bin) as engine:
                info = engine.analyse(board, chess.engine.Limit(depth=10, time=0.12))
                score = info["score"].white()
                if score.is_mate():
                    mate_val = score.mate()
                    return 1000.0 if (mate_val is not None and mate_val > 0) else -1000.0
                cp = score.score()
                if cp is not None:
                    return float(max(-1000.0, min(1000.0, float(cp))))
        except Exception:
            pass

    deadline = time.perf_counter() + 0.14
    side_score = _negamax(board.copy(), depth=depth, alpha=-1e9, beta=1e9, deadline=deadline)
    white_cp = side_score if board.turn == chess.WHITE else -side_score
    return float(max(-1000.0, min(1000.0, white_cp)))


@dataclass(frozen=True)
class EngineMoveResult:
    move: chess.Move
    eval_after_white_cp: float
    think_seconds: float
    engine_label: str


def choose_ai_move(
    board: chess.Board,
    *,
    target_elo: int = 1600,
    stockfish_path: str | None = None,
) -> EngineMoveResult:
    """Choose a move calibrated to target_elo with realistic Blitz think-time telemetry."""
    legal = list(board.legal_moves)
    if not legal:
        raise ValueError("No legal moves available on board.")

    sf_bin = detect_stockfish_binary(stockfish_path)
    if sf_bin:
        try:
            t0 = time.perf_counter()
            with chess.engine.SimpleEngine.popen_uci(sf_bin) as engine:
                elo_clamped = max(1320, min(2600, int(target_elo)))
                try:
                    engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo_clamped})
                except Exception:
                    pass
                res = engine.play(board, chess.engine.Limit(time=0.15))
                if res.move is not None:
                    b_after = board.copy()
                    b_after.push(res.move)
                    ev_cp = evaluate_position_white_cp(b_after, stockfish_path=sf_bin)
                    elapsed = max(0.4, time.perf_counter() - t0)
                    return EngineMoveResult(
                        move=res.move,
                        eval_after_white_cp=ev_cp,
                        think_seconds=round(elapsed + random.uniform(0.5, 2.2), 2),
                        engine_label=f"Stockfish (~{elo_clamped} Elo)",
                    )
        except Exception:
            pass

    t0 = time.perf_counter()
    # Map target Elo to search depth and stochastic error band
    if target_elo < 1150:
        depth, noise_sigma = 1, 140.0
    elif target_elo < 1500:
        depth, noise_sigma = 2, 65.0
    elif target_elo < 1850:
        depth, noise_sigma = 2, 22.0
    else:
        depth, noise_sigma = 3, 6.0

    deadline = time.perf_counter() + (0.28 if depth >= 3 else 0.16)
    ordered = sorted(legal, key=lambda m: _move_order_key(board, m), reverse=True)

    scored: list[tuple[float, float, chess.Move]] = []
    work_board = board.copy()
    for move in ordered:
        work_board.push(move)
        raw_val = -_negamax(work_board, depth - 1, -1e9, 1e9, deadline)
        work_board.pop()
        noisy_val = raw_val + random.gauss(0.0, noise_sigma)
        scored.append((noisy_val, raw_val, move))

    scored.sort(key=lambda item: item[0], reverse=True)
    _, best_raw, chosen = scored[0]

    # Convert side-to-move score after chosen move to White perspective
    white_cp_after = best_raw if board.turn == chess.WHITE else -best_raw
    white_cp_after = float(max(-1000.0, min(1000.0, white_cp_after)))

    # Realistic simulated Blitz opponent think time (1.0 - 4.5s depending on branching/phase)
    sim_think = round(max(0.6, min(5.5, (time.perf_counter() - t0) * 3.0 + random.uniform(0.8, 3.2))), 2)
    return EngineMoveResult(
        move=chosen,
        eval_after_white_cp=white_cp_after,
        think_seconds=sim_think,
        engine_label=f"PsychGraph Bot (~{target_elo} Elo)",
    )
