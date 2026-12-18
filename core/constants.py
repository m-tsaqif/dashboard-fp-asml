"""Domain constants, channel definitions, and risk thresholds for PsychGraph."""

from __future__ import annotations

from pathlib import Path

DASHBOARD_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = DASHBOARD_ROOT / "artifacts"

SEQ_LEN = 24
NUM_CHANNELS = 14
BLUNDER_WPLOSS_THRESH = 0.15
BASE_BLUNDER_RATE = 0.1038

ALLOWED_TC: dict[str, int] = {"180+0": 0, "180+2": 1}

CHANNEL_NAMES: list[str] = [
    "win_prob_before",
    "own_wploss",
    "opp_wploss",
    "eval_volatility_3",
    "log_clock_rem",
    "clock_frac_rem",
    "clock_advantage",
    "own_think_log",
    "clock_burn_ratio",
    "opp_think_log",
    "graph_fragility",
    "fragility_delta",
    "legal_moves_norm",
    "piece_tension",
]

CHANNEL_LABELS: list[str] = [
    "C1: Win Prob",
    "C2: Own WPLoss",
    "C3: Opp WPLoss",
    "C4: Eval Vol (3)",
    "C5: Log Clock",
    "C6: Clock Frac",
    "C7: Clock Adv",
    "C8: Own Think",
    "C9: Burn Ratio",
    "C10: Opp Think",
    "C11: Fragility F",
    "C12: Fragility Δ",
    "C13: Legal Moves",
    "C14: Piece Tension",
]

CHANNEL_SHORT: list[str] = [
    "C1 WinProb",
    "C2 OwnErr",
    "C3 OppErr",
    "C4 EvalVol",
    "C5 LogClk",
    "C6 ClkFrac",
    "C7 ClkAdv",
    "C8 Think",
    "C9 Burn",
    "C10 OppThk",
    "C11 Frag F",
    "C12 Frag Δ",
    "C13 Legal",
    "C14 Tension",
]

CHANNEL_GROUPS: dict[str, list[int]] = {
    "Evaluation & tilt": [0, 1, 2, 3],
    "Clock & tempo": [4, 5, 6, 7, 8, 9],
    "Board graph fragility": [10, 11, 12, 13],
}

MODEL_CONFIG: dict[str, int | float] = {
    "n_vars": NUM_CHANNELS,
    "seq_len": SEQ_LEN,
    "d_model": 128,
    "n_heads": 4,
    "d_ff": 512,
    "n_blocks": 3,
    "n_tc": 2,
    "dropout": 0.12,
}


def classify_risk_tier(prob: float) -> tuple[str, str, str]:
    """Return (label, streamlit_badge_color, hex_accent) for a blunder probability."""
    if prob >= 0.28:
        return "Risiko kritis", "red", "#DC2626"
    if prob >= 0.18:
        return "Risiko tinggi", "orange", "#D97706"
    if prob >= 0.11:
        return "Waspada", "blue", "#0284C7"
    return "Risiko rendah", "green", "#059669"
