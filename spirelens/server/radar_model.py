#!/usr/bin/env python3
"""Standalone, zero-coupling independent RadarNet architecture for SpireLens.

Reads ONLY raw public game state (run scalars, master deck multiset + static catalog
features, owned relics, owned potions) via a from-scratch Set Transformer encoder +
24 learned Encounter Cross-Attention queries -> 24 x 4 = 96 risk outputs:
  [p_death, surv_mean_hp_loss, surv_p90_hp_loss, mean_pots_used]

Zero dependency on SpireNet weights, hidden states, or tokenizer.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# W2-03: Lock TF32 off globally for exact FP32 split-invariance (D2 <= 5e-5) across CPU and H100/H200 GPU.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from radar_dataset import (
    CARD_STATIC_DIM,
    CARD_STATIC_DIM_V21,
    GLOBAL_DIM,
    POTION_STATIC_DIM_V21,
    RELIC_STATIC_DIM_V21,
)


@dataclass
class RadarNetConfig:
    n_cards: int
    n_relics: int
    n_potions: int
    n_enchants: int
    n_chars: int = 16
    n_acts: int = 4
    n_encounters: int = 24
    n_outputs: int = 4  # 4 for v1.x (death, mean, p90, pots); 6 for v2.0 (death, mean, p10, p50, p90, pots)
    d_model: int = 256
    n_heads: int = 4
    n_enc_layers: int = 3
    n_dec_layers: int = 2
    d_ff: int = 768
    dropout: float = 0.10
    card_static_dim: int = CARD_STATIC_DIM
    global_dim: int = GLOBAL_DIM
    n_potion_policies: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PreLNEncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.ff(self.norm2(x))
        return x


class PreLNCrossAttnBlock(nn.Module):
    """Encounter queries cross-attend over encoded deck/relic/potion/run tokens, then self-attend across encounters."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop_c = nn.Dropout(dropout)

        self.norm_s = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop_s = nn.Dropout(dropout)

        self.norm_f = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        qh = self.norm_q(q)
        kvh = self.norm_kv(kv)
        c_out, _ = self.cross_attn(qh, kvh, kvh, key_padding_mask=kv_padding_mask, need_weights=False)
        q = q + self.drop_c(c_out)

        sh = self.norm_s(q)
        s_out, _ = self.self_attn(sh, sh, sh, need_weights=False)
        q = q + self.drop_s(s_out)

        q = q + self.ff(self.norm_f(q))
        return q


def _run_inputs(batch, char_emb, act_emb, policy_emb):
    parts = [batch["global_f"], char_emb, act_emb]
    if policy_emb is not None:
        has_pots = (~batch["potion_pad"]).any(dim=1).to(dtype=char_emb.dtype).unsqueeze(-1)
        raw = batch.get("potion_policy")
        if raw is None:
            raw = torch.ones_like(batch["char_id"])
        parts.append(policy_emb(raw.clamp(0, policy_emb.num_embeddings - 1)) * has_pots)
    return parts


class RadarNet(nn.Module):
    """Independent Set-Transformer + 24 Encounter Cross-Attention Queries."""

    def __init__(self, cfg: RadarNetConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # Entity type embeddings: 0=RUN, 1=CARD, 2=RELIC, 3=POTION
        self.type_emb = nn.Embedding(4, d)

        # Global / run token projection
        self.char_emb = nn.Embedding(cfg.n_chars + 4, 32)
        self.act_emb = nn.Embedding(cfg.n_acts + 2, 32)
        n_pp = max(0, int(getattr(cfg, "n_potion_policies", 0) or 0))
        if n_pp > 0:
            self.potion_policy_emb: nn.Embedding | None = nn.Embedding(n_pp, 16)
            run_in_dim = cfg.global_dim + 64 + 16
        else:
            self.potion_policy_emb = None
            run_in_dim = cfg.global_dim + 64
        self.run_proj = nn.Sequential(
            nn.Linear(run_in_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        # Card token projection (ID + upgrade + enchant + static catalog + copy count stats)
        self.card_emb = nn.Embedding(cfg.n_cards + 16, 128, padding_idx=0)
        self.upg_emb = nn.Embedding(4, 16)
        self.ench_emb = nn.Embedding(cfg.n_enchants + 8, 24, padding_idx=0)
        self.card_proj = nn.Sequential(
            nn.Linear(128 + 16 + 24 + cfg.card_static_dim + 3, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        # Relic token projection
        self.relic_emb = nn.Embedding(cfg.n_relics + 16, 128, padding_idx=0)
        self.relic_proj = nn.Sequential(
            nn.Linear(128 + 1, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        # Potion token projection
        self.potion_emb = nn.Embedding(cfg.n_potions + 16, 96, padding_idx=0)
        self.potion_proj = nn.Sequential(
            nn.Linear(96, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        # Set encoder over [RUN, CARDS..., RELICS..., POTIONS...]
        self.enc_layers = nn.ModuleList([
            PreLNEncoderBlock(d, cfg.n_heads, cfg.d_ff, cfg.dropout)
            for _ in range(cfg.n_enc_layers)
        ])
        self.enc_norm = nn.LayerNorm(d)

        # 24 learned Encounter queries conditioned on run summary
        self.enc_queries = nn.Parameter(torch.randn(1, cfg.n_encounters, d) * 0.02)
        self.dec_layers = nn.ModuleList([
            PreLNCrossAttnBlock(d, cfg.n_heads, cfg.d_ff, cfg.dropout)
            for _ in range(cfg.n_dec_layers)
        ])
        self.dec_norm = nn.LayerNorm(d)

        # Per-encounter head: 4 outputs (v1.x) or 6 outputs (v2.0 with monotone p10 <= p50 <= p90)
        self.head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, cfg.n_outputs),
        )

        # Post-hoc temperature scaling scalar for calibrated death probabilities (fitted on val)
        self.register_buffer("death_temp", torch.ones(cfg.n_encounters, dtype=torch.float32))

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        B = batch["global_f"].shape[0]
        device = batch["global_f"].device

        # 1. Run token [B, 1, d]
        c_e = self.char_emb(batch["char_id"].clamp(0, self.char_emb.num_embeddings - 1))
        a_e = self.act_emb(batch["act_id"].clamp(0, self.act_emb.num_embeddings - 1))
        run_parts = _run_inputs(batch, c_e, a_e, self.potion_policy_emb)
        run_tok = self.run_proj(torch.cat(run_parts, dim=-1)).unsqueeze(1)
        run_tok = run_tok + self.type_emb.weight[0]
        run_pad = torch.zeros((B, 1), dtype=torch.bool, device=device)

        # 2. Card tokens [B, Nc, d]
        cid = batch["card_ids"].clamp(0, self.card_emb.num_embeddings - 1)
        cupg = batch["card_upgs"].clamp(0, 3)
        cench = batch["card_enchs"].clamp(0, self.ench_emb.num_embeddings - 1)
        cnt = batch["card_cnts"]  # [B, Nc]
        deck_sz = cnt.sum(dim=1, keepdim=True).clamp(min=1.0)
        cnt_feats = torch.stack([cnt / 5.0, torch.log1p(cnt) / 2.0, cnt / deck_sz], dim=-1)
        card_in = torch.cat(
            [self.card_emb(cid), self.upg_emb(cupg), self.ench_emb(cench), batch["card_static"], cnt_feats],
            dim=-1,
        )
        if not self.training:
            nc_cur = card_in.shape[1]
            nc_canon = 48 if nc_cur <= 48 else (((nc_cur + 47) // 48) * 48)
            card_tok = (
                self.card_proj(F.pad(card_in, (0, 0, 0, nc_canon - nc_cur)))[:, :nc_cur]
                if nc_cur < nc_canon
                else self.card_proj(card_in)
            ) + self.type_emb.weight[1]
        else:
            card_tok = self.card_proj(card_in) + self.type_emb.weight[1]
        card_pad = batch["card_pad"]

        # 3. Relic tokens [B, Nr, d]
        rid = batch["relic_ids"].clamp(0, self.relic_emb.num_embeddings - 1)
        relic_in = torch.cat([self.relic_emb(rid), batch["relic_cnts"].unsqueeze(-1)], dim=-1)
        relic_tok = self.relic_proj(relic_in) + self.type_emb.weight[2]
        relic_pad = batch["relic_pad"]

        # 4. Potion tokens [B, Np, d]
        pid = batch["potion_ids"].clamp(0, self.potion_emb.num_embeddings - 1)
        pot_tok = self.potion_proj(self.potion_emb(pid)) + self.type_emb.weight[3]
        pot_pad = batch["potion_pad"]

        # Concatenate all public entity tokens
        tokens = torch.cat([run_tok, card_tok, relic_tok, pot_tok], dim=1)
        pad_mask = torch.cat([run_pad, card_pad, relic_pad, pot_pad], dim=1)

        for layer in self.enc_layers:
            tokens = layer(tokens, pad_mask)
        tokens = self.enc_norm(tokens)

        # Condition 24 encounter queries on encoded run token
        q = self.enc_queries.expand(B, -1, -1) + tokens[:, :1, :]
        for dlayer in self.dec_layers:
            q = dlayer(q, tokens, pad_mask)
        q = self.dec_norm(q)

        raw = self.head(q)  # [B, E, 4 or 6]
        death_logit_raw = raw[..., 0]
        death_logit = death_logit_raw / self.death_temp.clamp(min=0.25, max=4.0)
        p_death = torch.sigmoid(death_logit)
        surv_mean_hp = F.softplus(raw[..., 1]) * 15.0

        if self.cfg.n_outputs >= 6:
            # Structural quantile monotonicity: 0 <= surv_p10_hp <= surv_p50_hp <= surv_p90_hp
            surv_p10_hp = F.softplus(raw[..., 2]) * 10.0
            surv_p50_hp = surv_p10_hp + F.softplus(raw[..., 3]) * 10.0
            surv_p90_hp = surv_p50_hp + F.softplus(raw[..., 4]) * 10.0
            mean_pots = F.softplus(raw[..., 5])
            return {
                "death_logit_raw": death_logit_raw,
                "death_logit": death_logit,
                "p_death": p_death,
                "surv_mean_hp": surv_mean_hp,
                "surv_p10_hp": surv_p10_hp,
                "surv_p50_hp": surv_p50_hp,
                "surv_p90_hp": surv_p90_hp,
                "mean_pots": mean_pots,
            }

        # v1.x 4-head compatibility: guarantee surv_p90_hp >= surv_mean_hp
        surv_p90_hp = surv_mean_hp + F.softplus(raw[..., 2]) * 10.0
        mean_pots = F.softplus(raw[..., 3])

        return {
            "death_logit_raw": death_logit_raw,
            "death_logit": death_logit,
            "p_death": p_death,
            "surv_mean_hp": surv_mean_hp,
            "surv_p90_hp": surv_p90_hp,
            "mean_pots": mean_pots,
        }


ARRIVAL_FEAT_DIM = GLOBAL_DIM + 4 + 8 + 8  # 44


class ArrivalHPHead(nn.Module):
    """Lightweight calibrated predictor for (expected_boss_door_hp_frac, route_wipe_prob).

    v2.3 dual-mode extension (backward-compatible with v2.1/v2.2 checkpoints):
      - unclipped_residual=True models door_hp_frac >= 1/max_hp without clamping at 1.0 (allowing mid-act Max HP growth: max_hp + delta).
      - h_final_dim=384 adds a zero-initialized residual projection from SpireNet h_final[:, 0] gated by has_h_final in {0, 1},
        supporting both Pure-Coach mode (has_h_final=0 / h_final=None) and Whitebox Fusion mode (has_h_final=1) in one head.
    """

    def __init__(
        self,
        in_dim: int = ARRIVAL_FEAT_DIM,
        hidden: int = 128,
        dropout: float = 0.10,
        *,
        unclipped_residual: bool = False,
        h_final_dim: int = 0,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.unclipped_residual = bool(unclipped_residual)
        self.h_final_dim = max(0, int(h_final_dim))
        self.in_proj = nn.Sequential(nn.Linear(self.in_dim, self.hidden), nn.LayerNorm(self.hidden), nn.GELU())
        if self.h_final_dim > 0:
            self.h_final_norm: nn.LayerNorm | None = nn.LayerNorm(self.h_final_dim)
            self.h_final_proj: nn.Linear | None = nn.Linear(self.h_final_dim, self.hidden, bias=False)
            self.has_h_proj: nn.Linear | None = nn.Linear(1, self.hidden, bias=False)
            nn.init.zeros_(self.h_final_proj.weight)
            nn.init.zeros_(self.has_h_proj.weight)
        else:
            self.h_final_norm = None
            self.h_final_proj = None
            self.has_h_proj = None
        self.block1 = nn.Sequential(
            nn.Linear(self.hidden, self.hidden), nn.LayerNorm(self.hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(self.hidden, self.hidden)
        )
        self.block2 = nn.Sequential(
            nn.Linear(self.hidden, self.hidden), nn.LayerNorm(self.hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(self.hidden, self.hidden)
        )
        self.out_norm = nn.LayerNorm(self.hidden)
        self.out_head = nn.Linear(self.hidden, 2)  # [door_hp_frac_raw, wipe_logit]
        self.register_buffer("wipe_temp", torch.tensor(1.0, dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        h_final: torch.Tensor | None = None,
        has_h_final: torch.Tensor | float | int | None = None,
    ) -> dict[str, torch.Tensor]:
        B = x.shape[0]
        h = self.in_proj(x)
        if self.h_final_dim > 0 and self.h_final_norm is not None and self.h_final_proj is not None and self.has_h_proj is not None:
            if h_final is not None:
                if has_h_final is None:
                    gate = torch.ones((B, 1), dtype=h.dtype, device=h.device)
                elif isinstance(has_h_final, (int, float)):
                    gate = torch.full((B, 1), float(has_h_final), dtype=h.dtype, device=h.device)
                else:
                    gate = has_h_final.to(device=h.device, dtype=h.dtype).reshape(B, 1)
                if float(gate.detach().max().item()) > 0.0:
                    hf = h_final.to(device=h.device, dtype=h.dtype)
                    if hf.ndim == 1:
                        hf = hf.unsqueeze(0).expand(B, -1)
                    elif hf.shape[0] == 1 and B > 1:
                        hf = hf.expand(B, -1)
                    hf_safe = torch.where(gate > 0.0, torch.nan_to_num(hf, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(hf))
                    h = h + gate * (self.h_final_proj(self.h_final_norm(hf_safe)) + self.has_h_proj(gate))
        h = h + self.block1(h)
        h = h + self.block2(h)
        raw = self.out_head(self.out_norm(h)).float()
        max_hp = (x[:, 1].float() * 100.0).clamp(min=1.0)
        if self.unclipped_residual:
            min_frac = 1.0 / max_hp
            door_hp_frac = min_frac + F.softplus(raw[:, 0])
        else:
            door_hp_frac = torch.sigmoid(raw[:, 0])
        door_hp_delta_from_max = (door_hp_frac - 1.0) * max_hp
        wipe_logit_raw = raw[:, 1]
        wipe_logit = wipe_logit_raw / self.wipe_temp.float().clamp(min=0.25, max=4.0)
        wipe_prob = torch.sigmoid(wipe_logit)
        return {
            "door_hp_frac": door_hp_frac,
            "door_hp_delta_from_max": door_hp_delta_from_max,
            "wipe_logit_raw": wipe_logit_raw,
            "wipe_logit": wipe_logit,
            "wipe_prob": wipe_prob,
        }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@dataclass
class RadarNetV21Config:
    n_cards: int
    n_relics: int
    n_potions: int
    n_enchants: int
    n_chars: int = 16
    n_acts: int = 4
    n_encounters: int = 36
    n_outputs: int = 7
    d_model: int = 256
    n_heads: int = 4
    n_enc_layers: int = 3
    n_dec_layers: int = 2
    d_ff: int = 768
    dropout: float = 0.10
    card_static_dim: int = CARD_STATIC_DIM_V21
    relic_static_dim: int = RELIC_STATIC_DIM_V21
    potion_static_dim: int = POTION_STATIC_DIM_V21
    global_dim: int = GLOBAL_DIM
    use_count_weighted_attn: bool = True
    use_2d_death_temp: bool = True
    n_potion_policies: int = 0  # 0 for v2.1; 3 for v2.2/v2.3 (0=nopot, 1=natural, 2=all_in)
    bounded_low_hp_head: bool = False  # False for v2.1/v2.2; True for v2.3 structural low-HP upper bound (p90 < HP)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CountWeightedMHA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.dropout = float(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        key_log_weight: torch.Tensor | None = None,
        key_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, Lq, D = q.shape
        Lk = k.shape[1]
        H = self.n_heads
        dh = self.head_dim

        qh = self.q_proj(q).view(B, Lq, H, dh).transpose(1, 2)
        kh = self.k_proj(k).view(B, Lk, H, dh).transpose(1, 2)
        vh = self.v_proj(v).view(B, Lk, H, dh).transpose(1, 2)

        if not self.training and (key_weight is not None or key_log_weight is not None):
            # Exact split-invariant float64 multiplicity weighting outside exp():
            # keeps s_max = max_j(q·k_j) bit-invariant under token splitting (c -> c_1 + c_2),
            # eliminating the 0.693 s_max shift of `scores + log(c)` in float32 softmax.
            scale = 1.0 / math.sqrt(float(dh))
            scores = torch.matmul(qh.double(), kh.double().transpose(-2, -1)) * scale
            if key_padding_mask is not None:
                scores = scores.masked_fill(key_padding_mask.view(B, 1, 1, Lk), float("-inf"))
            s_max = scores.amax(dim=-1, keepdim=True)
            s_max = torch.where(torch.isfinite(s_max), s_max, torch.zeros_like(s_max))
            unnorm = torch.exp(scores - s_max)
            if key_padding_mask is not None:
                unnorm = unnorm.masked_fill(key_padding_mask.view(B, 1, 1, Lk), 0.0)
            if key_weight is not None:
                unnorm = unnorm * key_weight.double().view(B, 1, 1, Lk)
            elif key_log_weight is not None:
                unnorm = unnorm * torch.exp(key_log_weight.double()).view(B, 1, 1, Lk)
            attn_w = unnorm / unnorm.sum(dim=-1, keepdim=True).clamp(min=1e-30)
            out = torch.matmul(attn_w, vh.double()).to(dtype=qh.dtype)
            out = out.transpose(1, 2).contiguous().view(B, Lq, D)
            return self.o_proj(out)

        attn_bias: torch.Tensor | None = None
        if key_log_weight is not None or key_padding_mask is not None:
            bias = torch.zeros((B, 1, 1, Lk), dtype=qh.dtype, device=qh.device)
            if key_log_weight is not None:
                bias = bias + key_log_weight.to(dtype=qh.dtype).view(B, 1, 1, Lk)
            if key_padding_mask is not None:
                bias = bias.masked_fill(key_padding_mask.view(B, 1, 1, Lk), float("-inf"))
            attn_bias = bias.expand(B, 1, Lq, Lk)

        out = F.scaled_dot_product_attention(
            qh, kh, vh,
            attn_mask=attn_bias,
            dropout_p=(self.dropout if self.training else 0.0),
        )
        out = out.transpose(1, 2).contiguous().view(B, Lq, D)
        return self.o_proj(out)


class PreLNEncoderBlockV21(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = CountWeightedMHA(d_model, n_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor,
        key_log_weight: torch.Tensor | None = None,
        key_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.drop1(self.attn(h, h, h, key_padding_mask=key_padding_mask, key_log_weight=key_log_weight, key_weight=key_weight))
        x = x + self.ff(self.norm2(x))
        return x


class PreLNCrossAttnBlockV21(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = CountWeightedMHA(d_model, n_heads, dropout=dropout)
        self.drop_c = nn.Dropout(dropout)

        self.norm_s = nn.LayerNorm(d_model)
        self.self_attn = CountWeightedMHA(d_model, n_heads, dropout=dropout)
        self.drop_s = nn.Dropout(dropout)

        self.norm_f = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_padding_mask: torch.Tensor,
        kv_log_weight: torch.Tensor | None = None,
        kv_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = q + self.drop_c(
            self.cross_attn(
                self.norm_q(q),
                self.norm_kv(kv),
                self.norm_kv(kv),
                key_padding_mask=kv_padding_mask,
                key_log_weight=kv_log_weight,
                key_weight=kv_weight,
            )
        )
        sh = self.norm_s(q)
        q = q + self.drop_s(self.self_attn(sh, sh, sh))
        q = q + self.ff(self.norm_f(q))
        return q


class RadarNetV21(nn.Module):
    """Exact split-invariant Count-Weighted Set Transformer + full static catalog + 2D per-act temp + 7th head."""

    def __init__(self, cfg: RadarNetV21Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.type_emb = nn.Embedding(4, d)

        self.char_emb = nn.Embedding(cfg.n_chars + 4, 32)
        self.act_emb = nn.Embedding(cfg.n_acts + 2, 32)
        n_pp = max(0, int(getattr(cfg, "n_potion_policies", 0) or 0))
        if n_pp > 0:
            self.potion_policy_emb: nn.Embedding | None = nn.Embedding(n_pp, 16)
            run_in_dim = cfg.global_dim + 64 + 16
        else:
            self.potion_policy_emb = None
            run_in_dim = cfg.global_dim + 64
        self.run_proj = nn.Sequential(
            nn.Linear(run_in_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        self.card_emb = nn.Embedding(cfg.n_cards + 16, 128, padding_idx=0)
        self.upg_emb = nn.Embedding(4, 16)
        self.ench_emb = nn.Embedding(cfg.n_enchants + 8, 24, padding_idx=0)
        self.card_proj = nn.Sequential(
            nn.Linear(128 + 16 + 24 + cfg.card_static_dim + 3, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        self.relic_emb = nn.Embedding(cfg.n_relics + 16, 128, padding_idx=0)
        r_in_dim = 128 + 1 + max(0, int(cfg.relic_static_dim))
        self.relic_proj = nn.Sequential(
            nn.Linear(r_in_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        self.potion_emb = nn.Embedding(cfg.n_potions + 16, 96, padding_idx=0)
        p_in_dim = 96 + max(0, int(cfg.potion_static_dim))
        self.potion_proj = nn.Sequential(
            nn.Linear(p_in_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        self.enc_layers = nn.ModuleList([
            PreLNEncoderBlockV21(d, cfg.n_heads, cfg.d_ff, cfg.dropout)
            for _ in range(cfg.n_enc_layers)
        ])
        self.enc_norm = nn.LayerNorm(d)

        self.enc_queries = nn.Parameter(torch.randn(1, cfg.n_encounters, d) * 0.02)
        self.dec_layers = nn.ModuleList([
            PreLNCrossAttnBlockV21(d, cfg.n_heads, cfg.d_ff, cfg.dropout)
            for _ in range(cfg.n_dec_layers)
        ])
        self.dec_norm = nn.LayerNorm(d)

        self.head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, cfg.n_outputs),
        )
        self.register_buffer("death_temp", torch.ones(cfg.n_encounters, dtype=torch.float32))
        self.register_buffer("death_temp_2d", torch.ones((cfg.n_acts, cfg.n_encounters), dtype=torch.float32))

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        B = batch["global_f"].shape[0]
        device = batch["global_f"].device

        act_clamped = batch["act_id"].clamp(0, self.cfg.n_acts - 1)
        c_e = self.char_emb(batch["char_id"].clamp(0, self.char_emb.num_embeddings - 1))
        a_e = self.act_emb(act_clamped)
        run_parts = _run_inputs(batch, c_e, a_e, self.potion_policy_emb)
        run_tok = self.run_proj(torch.cat(run_parts, dim=-1)).unsqueeze(1)
        run_tok = run_tok + self.type_emb.weight[0]
        run_pad = torch.zeros((B, 1), dtype=torch.bool, device=device)

        cid = batch["card_ids"].clamp(0, self.card_emb.num_embeddings - 1)
        cupg = batch["card_upgs"].clamp(0, 3)
        cench = batch["card_enchs"].clamp(0, self.ench_emb.num_embeddings - 1)
        cnt = batch["card_cnts"]
        card_pad = batch["card_pad"]
        valid_cnt = cnt.masked_fill(card_pad, 0.0)
        deck_sz = valid_cnt.sum(dim=1, keepdim=True).clamp(min=1.0)
        tot_cnt = batch.get("card_total_cnts", cnt)
        cnt_feats = torch.stack([tot_cnt / 5.0, torch.log1p(tot_cnt) / 2.0, tot_cnt / deck_sz], dim=-1)
        card_in = torch.cat(
            [self.card_emb(cid), self.upg_emb(cupg), self.ench_emb(cench), batch["card_static"], cnt_feats],
            dim=-1,
        )
        if not self.training:
            # Multiset total card multiplicity M_cards = sum_i m_i is strictly invariant under any homogeneous split
            # (L_unique <= L_split <= M_cards), keeping MKL/oneDNN SGEMM row-blocking micro-kernels identical without over-padding.
            nc_cur = card_in.shape[1]
            nc_canon = max(nc_cur, int(torch.round(valid_cnt.sum(dim=1)).amax().item()))
            card_tok = (
                self.card_proj(F.pad(card_in, (0, 0, 0, nc_canon - nc_cur)))[:, :nc_cur]
                if nc_cur < nc_canon
                else self.card_proj(card_in)
            ) + self.type_emb.weight[1]
        else:
            nc_canon = card_in.shape[1]
            card_tok = self.card_proj(card_in) + self.type_emb.weight[1]

        rid = batch["relic_ids"].clamp(0, self.relic_emb.num_embeddings - 1)
        r_parts = [self.relic_emb(rid), batch["relic_cnts"].unsqueeze(-1)]
        if self.cfg.relic_static_dim > 0 and "relic_static" in batch:
            r_parts.append(batch["relic_static"])
        elif self.cfg.relic_static_dim > 0:
            r_parts.append(torch.zeros((B, rid.shape[1], self.cfg.relic_static_dim), dtype=card_tok.dtype, device=device))
        relic_tok = self.relic_proj(torch.cat(r_parts, dim=-1)) + self.type_emb.weight[2]
        relic_pad = batch["relic_pad"]

        pid = batch["potion_ids"].clamp(0, self.potion_emb.num_embeddings - 1)
        p_parts = [self.potion_emb(pid)]
        if self.cfg.potion_static_dim > 0 and "potion_static" in batch:
            p_parts.append(batch["potion_static"])
        elif self.cfg.potion_static_dim > 0:
            p_parts.append(torch.zeros((B, pid.shape[1], self.cfg.potion_static_dim), dtype=card_tok.dtype, device=device))
        pot_tok = self.potion_proj(torch.cat(p_parts, dim=-1)) + self.type_emb.weight[3]
        pot_pad = batch["potion_pad"]

        tokens = torch.cat([run_tok, card_tok, relic_tok, pot_tok], dim=1)
        pad_mask = torch.cat([run_pad, card_pad, relic_pad, pot_pad], dim=1)

        key_log_w: torch.Tensor | None = None
        key_w: torch.Tensor | None = None
        if self.cfg.use_count_weighted_attn:
            run_lw = torch.zeros((B, 1), dtype=torch.float32, device=device)
            card_lw = torch.log(cnt.clamp(min=1.0))
            rel_lw = torch.zeros((B, relic_tok.shape[1]), dtype=torch.float32, device=device)
            pot_lw = torch.zeros((B, pot_tok.shape[1]), dtype=torch.float32, device=device)
            key_log_w = torch.cat([run_lw, card_lw, rel_lw, pot_lw], dim=1)
            key_w = torch.cat(
                [
                    torch.ones((B, 1), dtype=torch.float32, device=device),
                    cnt.clamp(min=0.0).float(),
                    torch.ones((B, relic_tok.shape[1]), dtype=torch.float32, device=device),
                    torch.ones((B, pot_tok.shape[1]), dtype=torch.float32, device=device),
                ],
                dim=1,
            )

        # Multiset-invariant SGEMM sequence length (1 + M_cards + n_relics + n_potions) during eval() so MKL/oneDNN
        # uses identical row-blocking micro-kernels regardless of whether homogeneous card copies are merged or split.
        if not self.training:
            L_cur = tokens.shape[1]
            L_canon = max(L_cur, 1 + nc_canon + relic_tok.shape[1] + pot_tok.shape[1])
            if L_cur < L_canon:
                pad_n = L_canon - L_cur
                tokens = F.pad(tokens, (0, 0, 0, pad_n), value=0.0)
                pad_mask = F.pad(pad_mask, (0, pad_n), value=True)
                if key_log_w is not None:
                    key_log_w = F.pad(key_log_w, (0, pad_n), value=0.0)
                if key_w is not None:
                    key_w = F.pad(key_w, (0, pad_n), value=0.0)

        for layer in self.enc_layers:
            tokens = layer(tokens, pad_mask, key_log_weight=key_log_w, key_weight=key_w)
        tokens = self.enc_norm(tokens)

        q = self.enc_queries.expand(B, -1, -1) + tokens[:, :1, :]
        for dlayer in self.dec_layers:
            q = dlayer(q, tokens, pad_mask, kv_log_weight=key_log_w, kv_weight=key_w)
        q = self.dec_norm(q)

        raw = self.head(q).float()
        death_logit_raw = raw[..., 0]
        if self.cfg.use_2d_death_temp:
            temp = self.death_temp_2d[act_clamped].float().clamp(min=0.25, max=4.0)
        else:
            temp = self.death_temp.float().clamp(min=0.25, max=4.0)
        death_logit = death_logit_raw / temp
        p_death = torch.sigmoid(death_logit)
        u_mean = F.softplus(raw[..., 1]) * 15.0
        u_p10 = F.softplus(raw[..., 2]) * 10.0
        u_p50 = u_p10 + F.softplus(raw[..., 3]) * 10.0
        u_p90 = u_p50 + F.softplus(raw[..., 4]) * 10.0
        if getattr(self.cfg, "bounded_low_hp_head", False):
            # W2-03 structural survival-truncation upper bound:
            # In any surviving fight starting at cur_hp >= 1, loss <= max(0, cur_hp - 1) < cur_hp.
            # Smooth monotone mapping f_ub(u) = ub * tanh(u / ub_safe) has slope 1 at u=0 (warm-start friendly)
            # and guarantees 0 <= p10 <= p50 <= p90 <= ub <= max(0, cur_hp - 1) < cur_hp identically in FP32!
            cur_hp = (batch["global_f"][:, 0:1].float() * 100.0).clamp(min=1.0)
            ub = (cur_hp - 1.0).clamp(min=0.0)
            ub_safe = ub.clamp(min=1e-6)
            surv_mean_hp = ub * torch.tanh(u_mean / ub_safe)
            surv_p10_hp = ub * torch.tanh(u_p10 / ub_safe)
            surv_p50_hp = ub * torch.tanh(u_p50 / ub_safe)
            surv_p90_hp = ub * torch.tanh(u_p90 / ub_safe)
        else:
            surv_mean_hp = u_mean
            surv_p10_hp = u_p10
            surv_p50_hp = u_p50
            surv_p90_hp = u_p90
        mean_pots = F.softplus(raw[..., 5])
        out = {
            "death_logit_raw": death_logit_raw,
            "death_logit": death_logit,
            "p_death": p_death,
            "surv_mean_hp": surv_mean_hp,
            "surv_p10_hp": surv_p10_hp,
            "surv_p50_hp": surv_p50_hp,
            "surv_p90_hp": surv_p90_hp,
            "mean_pots": mean_pots,
        }
        if self.cfg.n_outputs >= 7:
            uncond_rem = torch.sigmoid(raw[..., 6])
            out["exp_rem_hp_frac"] = uncond_rem
            out["uncond_rem_hp_frac"] = uncond_rem
        return out


def is_v21_checkpoint(ck: dict[str, Any]) -> bool:
    cfg = ck.get("model_config") or {}
    return bool(
        cfg.get("use_count_weighted_attn", False)
        or cfg.get("use_2d_death_temp", False)
        or int(cfg.get("relic_static_dim", 0) or 0) > 0
        or int(cfg.get("card_static_dim", CARD_STATIC_DIM) or CARD_STATIC_DIM) >= 40
    )


def load_radar_model_from_ckpt(ck: dict[str, Any], device: torch.device) -> nn.Module:
    cfg_dict = dict(ck["model_config"])
    if is_v21_checkpoint(ck):
        cfg = RadarNetV21Config(**cfg_dict)
        m: nn.Module = RadarNetV21(cfg).to(device).eval()
    else:
        cfg = RadarNetConfig(**cfg_dict)
        m = RadarNet(cfg).to(device).eval()
    m.load_state_dict(ck["model_state_dict"])
    return m
