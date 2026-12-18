"""Exact 14-channel causal feature extraction and Barthélemy Graph Fragility."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import chess
import networkx as nx
import numpy as np
import streamlit as st

from core.constants import ARTIFACTS_DIR, NUM_CHANNELS, SEQ_LEN


@dataclass(frozen=True)
class FeatureScaler:
    channels: list[str]
    mean: np.ndarray
    std: np.ndarray


@st.cache_data(show_spinner=False)
def load_scaler() -> FeatureScaler:
    """Load the exact Z-score mean/std fitted strictly on train M==1 steps."""
    path = ARTIFACTS_DIR / "scaler.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    return FeatureScaler(
        channels=list(raw["channels"]),
        mean=np.asarray(raw["mean"], dtype=np.float32),
        std=np.asarray(raw["std"], dtype=np.float32),
    )


def lichess_win_prob(cp: float) -> float:
    """Convert Stockfish centipawn evaluation [-1000, 1000] to Lichess win probability."""
    c = max(-1000.0, min(1000.0, float(cp)))
    return 1.0 / (1.0 + math.exp(-0.00368208 * c))


def compute_barthelemy_fragility_and_tension(
    board: chess.Board,
) -> tuple[float, float, dict[int, float]]:
    """Compute engine-free Graph Fragility F and Piece Tension on directed piece graph G(V, E).

    Returns (fragility_F, piece_tension, per_square_fragility_contrib).
    """
    piece_map = board.piece_map()
    n_pieces = len(piece_map)
    if n_pieces < 3:
        return 0.0, 0.0, {}

    graph = nx.DiGraph()
    graph.add_nodes_from(piece_map)
    attacked = {sq: 0 for sq in piece_map}
    for sq, piece in piece_map.items():
        for target_sq in board.attacks(sq):
            if target_sq in piece_map:
                graph.add_edge(sq, target_sq)
                if piece_map[target_sq].color != piece.color:
                    attacked[target_sq] = 1

    bc = nx.betweenness_centrality(graph, normalized=True, endpoints=False)
    sq_contrib = {sq: float(bc[sq] * attacked[sq]) for sq in piece_map if attacked[sq] == 1}
    fragility = float(sum(sq_contrib.values()))
    piece_tension = float(sum(attacked.values())) / float(n_pieces)
    return fragility, piece_tension, sq_contrib


def build_channel_vector(
    *,
    win_prob_before: float,
    own_wploss: float,
    opp_wploss: float,
    eval_vol_3: float,
    clock_after: float,
    clock_opp: float,
    t_base: float,
    own_think_sec: float,
    burn_ratio: float,
    opp_think_sec: float,
    fragility: float,
    fragility_delta: float,
    legal_moves_count: int,
    piece_tension: float,
) -> np.ndarray:
    """Build one unnormalized 14-channel causal step matching notebook 01 exactly."""
    return np.array(
        [
            float(win_prob_before),
            float(max(0.0, own_wploss)),
            float(max(0.0, opp_wploss)),
            float(max(0.0, eval_vol_3)),
            math.log1p(max(0.0, clock_after)),
            min(1.5, max(0.0, clock_after / max(1.0, t_base))),
            max(-1.0, min(1.0, (clock_after - clock_opp) / max(1.0, t_base))),
            math.log1p(max(0.0, own_think_sec)),
            min(1.0, max(0.0, burn_ratio)),
            math.log1p(max(0.0, opp_think_sec)),
            float(max(0.0, fragility)),
            float(fragility_delta),
            min(1.6, legal_moves_count / 45.0),
            float(max(0.0, min(1.0, piece_tension))),
        ],
        dtype=np.float32,
    )


def build_normalized_inputs(
    history_rows: list[np.ndarray],
    *,
    ply_target: int,
    fragility_curr: float,
    legal_moves_count: int,
    is_in_check: bool,
    win_prob_before: float,
    opp_think_sec: float,
    own_elo: float,
    opp_elo: float,
    games_seen: int,
    scaler: FeatureScaler,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble and Z-score (X_seq, M_mask, s_skill, s_now) identically to notebook 02."""
    x_seq = np.zeros((NUM_CHANNELS, SEQ_LEN), dtype=np.float32)
    m_mask = np.zeros((SEQ_LEN,), dtype=np.float32)

    valid_rows = history_rows[-SEQ_LEN:]
    n_valid = len(valid_rows)
    if n_valid > 0:
        pad_left = SEQ_LEN - n_valid
        raw_mat = np.stack(valid_rows, axis=1)  # (14, n_valid)
        x_seq[:, pad_left:] = (raw_mat - scaler.mean[:, None]) / scaler.std[:, None]
        m_mask[pad_left:] = 1.0
    else:
        # Cold start on move 1: seed single synthetic neutral pre-history step so tokenizer sees valid stats
        neutral = scaler.mean.copy()
        neutral[0] = win_prob_before
        neutral[10] = fragility_curr
        neutral[12] = min(1.6, legal_moves_count / 45.0)
        x_seq[:, -1] = (neutral - scaler.mean) / scaler.std
        m_mask[-1] = 1.0

    elo_diff = (float(own_elo) - float(opp_elo)) / 400.0
    rd_est = 1.0 / math.sqrt(max(1, int(games_seen)))
    s_skill = np.array([float(own_elo), float(opp_elo), elo_diff, rd_est], dtype=np.float32)

    legal_norm = min(1.6, legal_moves_count / 45.0)
    opp_think_log = math.log1p(max(0.0, opp_think_sec))

    s_now = np.array(
        [
            min(1.5, float(ply_target) / 80.0),
            (float(fragility_curr) - float(scaler.mean[10])) / float(scaler.std[10]),
            (legal_norm - float(scaler.mean[12])) / float(scaler.std[12]),
            1.0 if is_in_check else 0.0,
            (float(win_prob_before) - float(scaler.mean[0])) / float(scaler.std[0]),
            (opp_think_log - float(scaler.mean[9])) / float(scaler.std[9]),
        ],
        dtype=np.float32,
    )
    return x_seq, m_mask, s_skill, s_now
