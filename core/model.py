"""Exact PsychGraph-iTransformer v2.1 PyTorch model and cached inference wrapper."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.constants import ARTIFACTS_DIR, MODEL_CONFIG


def build_causal_prior_matrix() -> torch.Tensor:
    """Symmetric chess-domain prior graph B_causal (14x14) registered as buffer."""
    B = np.zeros((14, 14), dtype=np.float32)
    np.fill_diagonal(B, 1.0)
    strong_pairs = [
        (1, 7), (1, 0), (1, 3), (10, 4), (10, 7),
        (10, 13), (10, 11), (4, 7), (4, 8), (9, 7),
    ]
    mod_pairs = [
        (0, 3), (2, 7), (2, 1), (4, 5), (4, 6),
        (9, 6), (10, 12), (10, 3), (12, 7), (13, 4),
    ]
    for i, j in strong_pairs:
        B[i, j] = B[j, i] = 0.8
    for i, j in mod_pairs:
        B[i, j] = B[j, i] = 0.5
    return torch.tensor(B, dtype=torch.float32)


class MultiScaleCausalTokenizer(nn.Module):
    def __init__(self, n_vars: int = 14, seq_len: int = 24, d_model: int = 128):
        super().__init__()
        self.conv3 = nn.Conv1d(2, 32, kernel_size=3)
        self.conv7 = nn.Conv1d(2, 32, kernel_size=7)
        self.raw_lin = nn.Linear(seq_len, 64)
        self.fuse = nn.Linear(192, d_model)
        self.ln = nn.LayerNorm(d_model)
        self.var_id = nn.Parameter(torch.randn(1, n_vars, d_model) * 0.02)

    def _pool_last_and_masked_mean(
        self, feat: torch.Tensor, m_flat: torch.Tensor
    ) -> torch.Tensor:
        last_v = feat[:, :, -1]
        denom = m_flat.sum(dim=-1).clamp(min=1.0)
        mean_v = (feat * m_flat).sum(dim=-1) / denom
        return torch.cat([last_v, mean_v], dim=-1)

    def forward(self, X: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
        bsz, n_vars, seq_len = X.shape
        m_exp = M.unsqueeze(1).expand(-1, n_vars, -1)
        xm = torch.stack([X, m_exp], dim=2).reshape(bsz * n_vars, 2, seq_len)
        m_flat = m_exp.reshape(bsz * n_vars, 1, seq_len)

        a = self._pool_last_and_masked_mean(F.gelu(self.conv3(F.pad(xm, (2, 0)))), m_flat)
        b = self._pool_last_and_masked_mean(F.gelu(self.conv7(F.pad(xm, (6, 0)))), m_flat)
        c = self.raw_lin((X * m_exp).reshape(bsz * n_vars, seq_len))
        h = F.gelu(self.ln(self.fuse(torch.cat([a, b, c], dim=-1))))
        return h.view(bsz, n_vars, -1) + self.var_id


class SoftEloConditioner(nn.Module):
    def __init__(self, n_tc: int = 2, d_skill: int = 128):
        super().__init__()
        self.e_weak = nn.Parameter(torch.randn(1, 64) * 0.02)
        self.e_strong = nn.Parameter(torch.randn(1, 64) * 0.02)
        self.tc_emb = nn.Embedding(n_tc, 16)
        self.proj = nn.Linear(146, d_skill)
        self.ln = nn.LayerNorm(d_skill)

    def _soft_elo(self, elo_val: torch.Tensor) -> torch.Tensor:
        g = ((3000.0 - elo_val) / 2500.0).clamp(0.0, 1.0)
        return g * self.e_weak + (1.0 - g) * self.e_strong

    def forward(self, s_skill: torch.Tensor, tc_id: torch.Tensor) -> torch.Tensor:
        cat = torch.cat(
            [
                self._soft_elo(s_skill[:, 0:1]),
                self._soft_elo(s_skill[:, 1:2]),
                self.tc_emb(tc_id),
                s_skill[:, 2:4],
            ],
            dim=-1,
        )
        return F.gelu(self.ln(self.proj(cat)))


class EloAdaLN(nn.Module):
    def __init__(self, d_model: int = 128, d_skill: int = 128):
        super().__init__()
        self.ln = nn.LayerNorm(d_model, elementwise_affine=False)
        self.mod = nn.Linear(d_skill, 2 * d_model)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)

    def forward(self, h: torch.Tensor, e_skill: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.mod(e_skill).chunk(2, dim=-1)
        return (1.0 + gamma.unsqueeze(1)) * self.ln(h) + beta.unsqueeze(1)


class PsychGraphBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 512,
        d_skill: int = 128,
        dropout: float = 0.12,
        use_causal_prior: bool = True,
        use_elo_adaln: bool = True,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.use_causal_prior = use_causal_prior
        self.use_elo_adaln = use_elo_adaln

        self.adaln1 = EloAdaLN(d_model, d_skill) if use_elo_adaln else nn.LayerNorm(d_model)
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        if use_causal_prior:
            self.alpha = nn.Parameter(torch.full((n_heads,), 0.10))
            self.u_dyn = nn.Linear(d_model, n_heads * 4)
            self.v_dyn = nn.Linear(d_model, n_heads * 4)
            nn.init.zeros_(self.v_dyn.weight)
            nn.init.zeros_(self.v_dyn.bias)

        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
        self.adaln2 = EloAdaLN(d_model, d_skill) if use_elo_adaln else nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self, h: torch.Tensor, e_skill: torch.Tensor, b_causal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_vars, dim = h.shape
        x = self.adaln1(h, e_skill) if self.use_elo_adaln else self.adaln1(h)
        q = self.w_q(x).view(bsz, n_vars, self.n_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(bsz, n_vars, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(bsz, n_vars, self.n_heads, self.d_k).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        if self.use_causal_prior:
            prior = self.alpha.view(1, self.n_heads, 1, 1) * b_causal.view(1, 1, n_vars, n_vars)
            u = self.u_dyn(x).view(bsz, n_vars, self.n_heads, 4).transpose(1, 2)
            v_d = self.v_dyn(x).view(bsz, n_vars, self.n_heads, 4).transpose(1, 2)
            logits = logits + prior + torch.matmul(u, v_d.transpose(-2, -1)) / 2.0

        attn_weights = F.softmax(logits, dim=-1)
        out = (
            torch.matmul(self.attn_drop(attn_weights), v)
            .transpose(1, 2)
            .contiguous()
            .view(bsz, n_vars, dim)
        )
        h = h + self.proj_drop(self.w_o(out))
        x2 = self.adaln2(h, e_skill) if self.use_elo_adaln else self.adaln2(h)
        return h + self.ffn(x2), attn_weights


class PsychGraphITransformer(nn.Module):
    def __init__(
        self,
        n_vars: int = 14,
        seq_len: int = 24,
        d_model: int = 128,
        n_heads: int = 4,
        d_ff: int = 512,
        n_blocks: int = 3,
        n_tc: int = 2,
        dropout: float = 0.12,
        use_multiscale_tok: bool = True,
        use_causal_prior: bool = True,
        use_elo_adaln: bool = True,
        use_gated_pool: bool = True,
    ):
        super().__init__()
        self.use_multiscale_tok = use_multiscale_tok
        self.use_gated_pool = use_gated_pool
        self.register_buffer("b_causal", build_causal_prior_matrix())

        self.tokenizer = (
            MultiScaleCausalTokenizer(n_vars, seq_len, d_model)
            if use_multiscale_tok
            else nn.Linear(seq_len, d_model)
        )
        self.skill_cond = SoftEloConditioner(n_tc, d_model)
        self.horizon_enc = nn.Sequential(
            nn.Linear(6 + 3 * n_vars, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [
                PsychGraphBlock(
                    d_model,
                    n_heads,
                    d_ff,
                    d_model,
                    dropout,
                    use_causal_prior=use_causal_prior,
                    use_elo_adaln=use_elo_adaln,
                )
                for _ in range(n_blocks)
            ]
        )
        self.final_ln = nn.LayerNorm(d_model)
        if use_gated_pool:
            self.gate_mlp = nn.Sequential(nn.Linear(d_model, 64), nn.Tanh(), nn.Linear(64, 1))

        self.head_shared = nn.Sequential(
            nn.Linear(d_model * 3, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(192, 64),
            nn.GELU(),
        )
        self.head_blunder = nn.Linear(64, 1)
        self.head_wploss = nn.Linear(64, 1)

    def forward(
        self,
        X: torch.Tensor,
        M: torch.Tensor,
        s_skill: torch.Tensor,
        tc_id: torch.Tensor,
        s_now: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.tokenizer(X, M) if self.use_multiscale_tok else self.tokenizer(X)
        e_skill = self.skill_cond(s_skill, tc_id)

        x_f32 = X.float()
        m_f = M.float().unsqueeze(1)
        denom = m_f.sum(dim=-1).clamp(min=1.0)
        x_last = x_f32[:, :, -1]
        x_mean = (x_f32 * m_f).sum(dim=-1) / denom
        x_var = (((x_f32 - x_mean.unsqueeze(-1)) ** 2) * m_f).sum(dim=-1) / denom
        x_std = torch.sqrt(x_var.clamp(min=1e-4))
        z_now = self.horizon_enc(torch.cat([s_now.float(), x_last, x_mean, x_std], dim=-1))

        attn_final = None
        for blk in self.blocks:
            h, attn_final = blk(h, e_skill, self.b_causal)

        h = self.final_ln(h)
        h_mean = h.mean(dim=1)
        if self.use_gated_pool:
            w = F.softmax(self.gate_mlp(h), dim=1)
            z_seq = 0.5 * h_mean + 0.5 * (w * h).sum(dim=1)
        else:
            z_seq = h_mean

        fused = self.head_shared(torch.cat([z_seq, z_now, e_skill], dim=-1))
        return self.head_blunder(fused), torch.sigmoid(self.head_wploss(fused)), attn_final


@dataclass(frozen=True)
class BlunderPrediction:
    blunder_prob: float
    expected_wploss: float
    attention_matrix: np.ndarray  # shape (14, 14), head-averaged last encoder block
    top_channel_idx: int


@st.cache_resource(max_entries=2, show_spinner="Loading trained PsychGraph v2.1 model...")
def load_psychgraph_model(weights_path: str | None = None) -> PsychGraphITransformer:
    """Load the trained PsychGraph-iTransformer v2.1 checkpoint onto CPU in eval mode."""
    ckpt = Path(weights_path) if weights_path else ARTIFACTS_DIR / "psychgraph_v2_best.pt"
    if not ckpt.exists():
        raise FileNotFoundError(
            f"PsychGraph weights not found at {ckpt}. "
            "Ensure artifacts/psychgraph_v2_best.pt is present."
        )
    model = PsychGraphITransformer(
        n_vars=int(MODEL_CONFIG["n_vars"]),
        seq_len=int(MODEL_CONFIG["seq_len"]),
        d_model=int(MODEL_CONFIG["d_model"]),
        n_heads=int(MODEL_CONFIG["n_heads"]),
        d_ff=int(MODEL_CONFIG["d_ff"]),
        n_blocks=int(MODEL_CONFIG["n_blocks"]),
        n_tc=int(MODEL_CONFIG["n_tc"]),
        dropout=float(MODEL_CONFIG["dropout"]),
    )
    state_dict = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


@torch.no_grad()
def predict_single(
    model: PsychGraphITransformer,
    x_seq: np.ndarray,
    m_mask: np.ndarray,
    s_skill: np.ndarray,
    tc_id: int,
    s_now: np.ndarray,
) -> BlunderPrediction:
    """Run single-step real-time CPU inference returning probability, WPLoss, and 14x14 attention."""
    x_t = torch.from_numpy(x_seq.astype(np.float32)).unsqueeze(0)
    m_t = torch.from_numpy(m_mask.astype(np.float32)).unsqueeze(0)
    sk_t = torch.from_numpy(s_skill.astype(np.float32)).unsqueeze(0)
    tc_t = torch.tensor([int(tc_id)], dtype=torch.long)
    sn_t = torch.from_numpy(s_now.astype(np.float32)).unsqueeze(0)

    logit_y, pred_dp, attn = model(x_t, m_t, sk_t, tc_t, sn_t)
    prob = float(torch.sigmoid(logit_y).item())
    wploss = float(pred_dp.item())
    attn_mean = attn[0].mean(dim=0).cpu().numpy().astype(np.float32)  # (14, 14)
    col_importance = attn_mean.mean(axis=0)
    top_ch = int(np.argmax(col_importance))
    return BlunderPrediction(
        blunder_prob=prob,
        expected_wploss=wploss,
        attention_matrix=attn_mean,
        top_channel_idx=top_ch,
    )


@torch.no_grad()
def predict_batch(
    model: PsychGraphITransformer,
    x_seq: np.ndarray,
    m_mask: np.ndarray,
    s_skill: np.ndarray,
    tc_ids: np.ndarray,
    s_now: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run vectorized batch CPU inference for fast sensitivity sweeps in the What-If simulator."""
    x_t = torch.from_numpy(x_seq.astype(np.float32))
    m_t = torch.from_numpy(m_mask.astype(np.float32))
    sk_t = torch.from_numpy(s_skill.astype(np.float32))
    tc_t = torch.from_numpy(tc_ids.astype(np.int64))
    sn_t = torch.from_numpy(s_now.astype(np.float32))

    logit_y, pred_dp, _ = model(x_t, m_t, sk_t, tc_t, sn_t)
    probs = torch.sigmoid(logit_y).squeeze(-1).cpu().numpy().astype(np.float32)
    wploss = pred_dp.squeeze(-1).cpu().numpy().astype(np.float32)
    return probs, wploss
