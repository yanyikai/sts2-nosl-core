"""Route B Stage 2 P0 Combat-Focused Learner Overlay for SpireNet v2.1.

Non-invasively extends spire.learner.Learner with four combat-focused mechanisms
without modifying upstream SpireHost binaries, Segment/IPC formats, or CUDA Graph kernels:
  1. Combat confident_keep exemption (config: confident_exempt_kinds includes Kind.COMBAT=2).
  2. Split adv_norm (normalize combat vs non-combat advantages independently).
  3. High-P(Win) combat entropy decay (linear decay from 1.0 at P<=0.70 to ent_min_scale at P>=0.90).
  4. Isolated micro-stream tie-breaker r_tie (strict P_entry>=0.90 gate, c_pot=0.30,
     uses frozen S49 anchor_net for exact unbiased P_entry & hp_pred_entry, modifies ONLY
     pf[:, C_ADV] and NEVER touches rb.returns / V(s) / non-combat / P<0.90 steps).
  5. Optional macro protection: either freeze bottom K/8 transformer blocks + embeddings
     (keep_top_blocks=2 or 4) OR differential macro/combat KL anchor to frozen S49 teacher.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

try:
    from spire.learner import Learner, PPOConfig, Prepared
    from spire.rollout import RolloutBatch
    from spire.schema import ActionCol, G, Kind, Verb
    from spire.tokenize import Ent, SampleBlock, batch_to
    from spire.trainstep import PF_COLS
    _HAS_SPIRE = True
except ImportError:  # Pure NumPy/PyTorch unit tests can import P0Config/compute_p0_transforms without spire installed
    Learner = object  # type: ignore[assignment,misc]
    PPOConfig = Prepared = RolloutBatch = SampleBlock = Any  # type: ignore[assignment,misc]
    ActionCol = G = Kind = Verb = Ent = PF_COLS = batch_to = None  # type: ignore[assignment]
    _HAS_SPIRE = False


@dataclass(frozen=True)
class P0Config:
    enabled: bool = True
    # P0-2: split adv_norm for combat vs non-combat
    split_adv_norm: bool = True
    # P0-3: high-P(Win) combat entropy decay
    ent_decay_enabled: bool = True
    ent_p_lo: float = 0.70
    ent_p_hi: float = 0.90
    ent_min_scale: float = 0.15
    # P0-4: isolated micro-stream tie-breaker r_tie (ONLY modifies adv, NEVER returns)
    tie_enabled: bool = True
    tie_p_gate: float = 0.90
    tie_p_ramp: float = 0.08
    tie_beta: float = 0.10
    tie_c_pot: float = 0.30
    tie_lambda: float = 0.95
    tie_clip: float = 0.10
    tie_center: bool = True
    tie_center_min_group: int = 8
    # P0-5: macro protection
    keep_top_blocks: int | None = 2  # None = full 19M; 2 = freeze bot 6/8; 4 = freeze bot 4/8
    # Strict verification assertions (run on every update; cheap O(N) numpy checks)
    strict_asserts: bool = True


def apply_freeze(net: nn.Module, keep_top_blocks: int | None) -> dict[str, Any]:
    """Freeze bottom layers + embeddings if keep_top_blocks is set; else unfreeze all."""
    if keep_top_blocks is None:
        for p in net.parameters():
            p.requires_grad_(True)
    else:
        for p in net.parameters():
            p.requires_grad_(False)
        n_blocks = len(net.blocks)
        start = max(0, n_blocks - keep_top_blocks)
        for i in range(start, n_blocks):
            for p in net.blocks[i].parameters():
                p.requires_grad_(True)
        for attr in ("out_norm", "act_refs", "act_ctx", "act_score", "act_score_combat", "val_dist", "value_head", "aux_head"):
            mod = getattr(net, attr, None)
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad_(True)
    tot = sum(p.numel() for p in net.parameters())
    trn = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return {
        "total_params": tot,
        "trainable_params": trn,
        "trainable_pct": round(100.0 * trn / max(1, tot), 2),
    }


def compute_p0_transforms(
    raw_adv: np.ndarray,
    base_ent: np.ndarray,
    pol: np.ndarray,
    combat: np.ndarray,
    hp_post: np.ndarray,
    hp_mask: np.ndarray,
    env_id: np.ndarray,
    episode_uid: np.ndarray,
    combat_id: np.ndarray,
    used_potion: np.ndarray,
    pwin_entry_per_step: np.ndarray,
    hp_pred_entry_per_step: np.ndarray,
    p0: P0Config,
    adv_norm: bool = True,
    room_type: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Pure, unit-testable NumPy core for P0-2 (split adv_norm), P0-3 (entropy decay), P0-4 (isolated r_tie).

    Returns (new_adv, new_ent, diagnostics). NEVER touches returns or value targets.
    """
    n = len(raw_adv)
    adv = raw_adv.astype(np.float64).copy()
    ent = base_ent.astype(np.float32).copy()

    tie_delta = np.zeros(n, dtype=np.float64)
    combats_total = 0
    combats_survived = 0
    combats_gated = 0
    gated_pots_sum = 0
    gated_dhp_sum = 0.0
    gated_raw_ties: list[float] = []
    gated_centered_ties: list[float] = []

    # Group ALL steps sharing (env_id, episode_uid, combat_id) with combat_id >= 0 & combat
    # (handles non-contiguous segments of the same combat cleanly!)
    c_idx = np.flatnonzero(combat & (combat_id >= 0))
    if p0.enabled and p0.tie_enabled and len(c_idx) > 0:
        by_combat: dict[tuple[int, int, int], list[int]] = {}
        ev_l = env_id[c_idx].tolist()
        ep_l = episode_uid[c_idx].tolist()
        cid_l = combat_id[c_idx].tolist()
        for pos, ev, ep, cid in zip(c_idx.tolist(), ev_l, ep_l, cid_l):
            by_combat.setdefault((ev, ep, cid), []).append(pos)

        # Pass 1: filter strictly survived & P_entry >= tie_p_gate combats and collect raw net_tie
        gated_records: list[tuple[np.ndarray, float, float, int]] = []
        for key, idxs in by_combat.items():
            sl = np.asarray(idxs, dtype=np.int64)
            combats_total += 1
            # Combat survived iff hp_mask is True AND hp_post > 0 (RolloutStore sets hp_mask=True, hp_post=0 on death!)
            if (not bool(hp_mask[sl[0]])) or (float(hp_post[sl[0]]) <= 0.0):
                continue
            combats_survived += 1
            p_ent = float(pwin_entry_per_step[sl[0]])
            if p_ent < p0.tie_p_gate:
                continue
            combats_gated += 1
            gate = min(1.0, max(0.0, (p_ent - p0.tie_p_gate) / max(p0.tie_p_ramp, 1e-6)))
            hp_aft = float(hp_post[sl[0]])
            hp_exp = float(hp_pred_entry_per_step[sl[0]])
            dhp = hp_aft - hp_exp
            pots = int(used_potion[sl].sum())
            gated_pots_sum += pots
            gated_dhp_sum += dhp
            net_tie = dhp - p0.tie_c_pot * float(pots)
            rt = int(room_type[sl[0]]) if room_type is not None else -1
            gated_records.append((sl, gate, net_tie, rt))
            gated_raw_ties.append(net_tie)

        # Pass 2: optional batch centering (per room_type when group >= tie_center_min_group, else global gated mean)
        global_mean = float(np.mean(gated_raw_ties)) if gated_raw_ties else 0.0
        rt_means: dict[int, float] = {}
        if p0.tie_center and room_type is not None and gated_records:
            by_rt: dict[int, list[float]] = {}
            for _, _, nt, rt in gated_records:
                by_rt.setdefault(rt, []).append(nt)
            for rt, vals in by_rt.items():
                if len(vals) >= p0.tie_center_min_group:
                    rt_means[rt] = float(np.mean(vals))

        for sl, gate, net_tie, rt in gated_records:
            if p0.tie_center:
                adj_tie = net_tie - rt_means.get(rt, global_mean)
            else:
                adj_tie = net_tie
            gated_centered_ties.append(adj_tie)
            t_len = len(sl)
            # Discount backwards from combat end: last step gets lambda^0 = 1.0
            exps = np.arange(t_len - 1, -1, -1, dtype=np.float64)
            step_delta = p0.tie_beta * gate * adj_tie * (p0.tie_lambda ** exps)
            step_delta = np.clip(step_delta, -p0.tie_clip, p0.tie_clip)
            tie_delta[sl] = step_delta

        if p0.strict_asserts:
            # Hard invariants: ZERO r_tie outside combat, ZERO r_tie below p_gate, ZERO r_tie on dead/incomplete combats
            assert np.all(tie_delta[~combat] == 0.0), "P0 violation: non-combat step received r_tie"
            assert np.all(tie_delta[pwin_entry_per_step < p0.tie_p_gate] == 0.0), "P0 violation: P < gate received r_tie"
            assert np.all(tie_delta[(~hp_mask) | (hp_post <= 0.0)] == 0.0), "P0 violation: dead/incomplete combat received r_tie"

        adv += tie_delta

    # P0-2: Split advantage normalization (combat vs non-combat)
    adv_c_raw_std = float(adv[pol & combat].std()) if int((pol & combat).sum()) > 1 else 0.0
    adv_m_raw_std = float(adv[pol & ~combat].std()) if int((pol & ~combat).sum()) > 1 else 0.0
    if adv_norm:
        if p0.enabled and p0.split_adv_norm:
            m_c = pol & combat
            m_m = pol & ~combat
            if int(m_c.sum()) >= 32:
                ac = adv[m_c]
                adv[m_c] = (ac - ac.mean()) / (ac.std() + 1e-8)
            elif int(pol.sum()) > 1:
                ap = adv[pol]
                adv[m_c] = (adv[m_c] - ap.mean()) / (ap.std() + 1e-8)
            if int(m_m.sum()) >= 32:
                am = adv[m_m]
                adv[m_m] = (am - am.mean()) / (am.std() + 1e-8)
            elif int(pol.sum()) > 1:
                ap = adv[pol]
                adv[m_m] = (adv[m_m] - ap.mean()) / (ap.std() + 1e-8)
            # Zero out non-policy steps cleanly
            adv[~pol] = 0.0
        elif int(pol.sum()) > 1:
            ap = adv[pol]
            adv = (adv - ap.mean()) / (ap.std() + 1e-8)

    # P0-3: High-P(Win) combat entropy decay (leaves non-combat ent_coef untouched!)
    if p0.enabled and p0.ent_decay_enabled and len(c_idx) > 0:
        p_vals = pwin_entry_per_step[combat]
        span = max(p0.ent_p_hi - p0.ent_p_lo, 1e-6)
        frac = np.clip((p_vals - p0.ent_p_lo) / span, 0.0, 1.0)
        scale = 1.0 - (1.0 - p0.ent_min_scale) * frac
        ent[combat] = (ent[combat].astype(np.float64) * scale).astype(np.float32)

    high_c = combat & (pwin_entry_per_step >= p0.tie_p_gate)
    low_c = combat & (pwin_entry_per_step < p0.ent_p_lo)
    diag = {
        "p0_combats_total": float(combats_total),
        "p0_combats_survived": float(combats_survived),
        "p0_combats_gated": float(combats_gated),
        "p0_gated_frac": round(combats_gated / max(1, combats_survived), 4),
        "p0_gated_mean_dhp": round(gated_dhp_sum / max(1, combats_gated), 4),
        "p0_gated_mean_pots": round(gated_pots_sum / max(1, combats_gated), 4),
        "p0_gated_raw_tie_mean": round(float(np.mean(gated_raw_ties)), 4) if gated_raw_ties else 0.0,
        "p0_gated_centered_tie_mean": round(float(np.mean(gated_centered_ties)), 5) if gated_centered_ties else 0.0,
        "p0_tie_abs_mean": round(float(np.abs(tie_delta[high_c]).mean()), 5) if int(high_c.sum()) > 0 else 0.0,
        "p0_tie_mean": round(float(tie_delta[high_c].mean()), 5) if int(high_c.sum()) > 0 else 0.0,
        "p0_adv_combat_raw_std": round(adv_c_raw_std, 5),
        "p0_adv_macro_raw_std": round(adv_m_raw_std, 5),
        "p0_adv_combat_norm_std": round(float(adv[pol & combat].std()), 4) if int((pol & combat).sum()) > 1 else 0.0,
        "p0_adv_macro_norm_std": round(float(adv[pol & ~combat].std()), 4) if int((pol & ~combat).sum()) > 1 else 0.0,
        "p0_ent_combat_highp": round(float(ent[high_c].mean()), 6) if int(high_c.sum()) > 0 else 0.0,
        "p0_ent_combat_lowp": round(float(ent[low_c].mean()), 6) if int(low_c.sum()) > 0 else 0.0,
    }
    return adv.astype(np.float32), ent, diag


def extract_used_potion_mask(blk: SampleBlock, actions: np.ndarray, verb_slot: int) -> np.ndarray:
    """Vectorized extraction of whether the chosen action on each step is Verb.USE_POTION."""
    n = len(actions)
    assert len(blk.counts) == n, (len(blk.counts), n)
    act_row_idx = blk.row0[:-1] + blk.counts[:, :3].sum(axis=1) + actions
    chosen_verb = blk.raw[act_row_idx, verb_slot]
    return chosen_verb == int(Verb.USE_POTION)


def extract_room_types(blk: SampleBlock, room_slot: int) -> np.ndarray:
    """Vectorized extraction of GLOBAL[G.ROOM_TYPE] vocab id from each sample's Ent.GLOBAL row."""
    g_idx = blk.row0[:-1]
    assert np.all(blk.types[g_idx] == int(Ent.GLOBAL)), "Expected Ent.GLOBAL at row0 of every sample"
    return blk.raw[g_idx, room_slot].astype(np.int32)


class P0CombatLearner(Learner):
    """Drop-in Learner subclass implementing Route B P0 with frozen S49 anchor_net."""

    def __init__(
        self,
        *args: Any,
        p0_cfg: P0Config = P0Config(),
        anchor_net: nn.Module | None = None,
        macro_kl_coef: float = 0.0,
        combat_kl_coef: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.p0_cfg = p0_cfg
        self.anchor_net = anchor_net
        if self.anchor_net is not None:
            self.anchor_net = self.anchor_net.to(self.device).eval().requires_grad_(False)
        self._verb_slot = self.tokenizer.layout.slot(Ent.ACTION, ActionCol.VERB)
        self._room_slot = self.tokenizer.layout.slot(Ent.GLOBAL, G.ROOM_TYPE)
        self._col_adv = PF_COLS.index("adv")
        self._col_ent = PF_COLS.index("ent_coef")
        self._col_ret = PF_COLS.index("ret")
        self._col_combat = PF_COLS.index("combat")
        self._macro_kl_coef = float(macro_kl_coef)
        self._combat_kl_coef = float(combat_kl_coef)
        self._last_p0_diag: dict[str, float] = {}
        self._macro_kl_opt: torch.optim.Optimizer | None = None
        if self._macro_kl_coef > 0.0 and self.anchor_net is not None:
            trn_params = [p for p in self.model.parameters() if p.requires_grad]
            if trn_params:
                # One accumulated AdamW step per update (~1/18 of PPO's ~18 minibatch steps -> ~5.5% weight)
                # Scales gently with macro_kl_coef relative to baseline 0.05.
                lr_kl = float(self.cfg.lr) * min(2.0, max(0.2, self._macro_kl_coef / 0.05))
                self._macro_kl_opt = torch.optim.AdamW(trn_params, lr=lr_kl, weight_decay=0.0, eps=self.cfg.adam_eps)

    def _apply_macro_kl_anchor(
        self,
        blk: SampleBlock,
        pol: np.ndarray,
        combat: np.ndarray,
        max_samples: int = 4096,
        micro_batch: int = 256,
    ) -> dict[str, float]:
        """Fast post-PPO exact KL(pi_S49 || pi_student) anchor on non-combat policy steps ONLY.

        Keeps MicroStepper's teacher=None so async pipeline=True and allow_lookahead=True stay active
        at full ~2,000 samples/s speed, while explicitly anchoring macro logits to frozen S49 and logging
        exact p0_macro_kl and p0_macro_agree. Preserves persistent .grad buffer addresses for CUDA Graphs.
        """
        from spire.kickstart import kick_terms

        t0 = time.perf_counter()
        m_idx = np.flatnonzero(pol & (~combat))
        if len(m_idx) == 0 or self.anchor_net is None or self._macro_kl_opt is None:
            return {"p0_macro_n": 0.0, "p0_macro_kl": 0.0, "p0_macro_agree": 1.0, "p0_macro_kl_ms": 0.0}
        if len(m_idx) > max_samples:
            m_idx = self.rng.choice(m_idx, size=max_samples, replace=False)

        trn_params = [p for p in self.model.parameters() if p.requires_grad]
        ptrs_before = [p.grad.data_ptr() for p in trn_params if p.grad is not None] if self.p0_cfg.strict_asserts else []

        # In-place zero (NEVER set_to_none=True: captured CUDA Graphs hold .grad data_ptr addresses!)
        self._macro_kl_opt.zero_grad(set_to_none=False)
        self.model.train()
        self.anchor_net.eval()

        total_n = float(len(m_idx))
        kl_sum = 0.0
        agree_sum = 0.0
        for lo in range(0, len(m_idx), micro_batch):
            sub = m_idx[lo : lo + micro_batch]
            samps = [blk[int(i)] for i in sub]
            b = batch_to(self.tokenizer.collate(samps), self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.autocast):
                out = self.model(b)
                with torch.no_grad():
                    t_out = self.anchor_net(b)
            kl, _, agree = kick_terms(
                out["logits"].float(),
                out["value"].float(),
                t_out["logits"].float(),
                t_out["value"].float(),
                eps=None,
            )
            loss_chunk = kl.sum() / total_n
            loss_chunk.backward()
            with torch.no_grad():
                kl_sum += float(kl.sum().item())
                agree_sum += float(agree.float().sum().item())

        gn = torch.nn.utils.clip_grad_norm_(trn_params, self.cfg.grad_clip)
        if torch.isfinite(gn):
            self._macro_kl_opt.step()
            # Keep EMA gently synced with the anchored weights
            alpha = 1.0 - float(self.cfg.ema_decay)
            with torch.no_grad():
                for pe, pm in zip(self.ema.parameters(), self.model.parameters()):
                    pe.data.lerp_(pm.data, alpha)
            if self.publisher is not None:
                self.publish()
        self._macro_kl_opt.zero_grad(set_to_none=False)

        if self.p0_cfg.strict_asserts and ptrs_before:
            ptrs_after = [p.grad.data_ptr() for p in trn_params if p.grad is not None]
            assert ptrs_after == ptrs_before, "Macro KL anchor replaced persistent .grad buffers!"

        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "p0_macro_n": total_n,
            "p0_macro_kl": round(kl_sum / max(1.0, total_n), 5),
            "p0_macro_agree": round(agree_sum / max(1.0, total_n), 4),
            "p0_macro_kl_ms": round(ms, 2),
        }

    @torch.no_grad()
    def _eval_combat_entries(
        self,
        blk: SampleBlock,
        rb: RolloutBatch,
        combat: np.ndarray,
        micro_batch: int = 256,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Run frozen anchor_net (or EMA fallback) ONLY on combat entry frames (~1.5% of batch).

        Returns (pwin_entry_per_step, hp_pred_entry_per_step, anchor_ms).
        """
        t0 = time.perf_counter()
        n = len(rb)
        pwin_step = np.zeros(n, dtype=np.float32)
        hp_pred_step = np.zeros(n, dtype=np.float32)

        c_idx = np.flatnonzero(combat & (rb.combat_id >= 0))
        if len(c_idx) == 0:
            return pwin_step, hp_pred_step, 0.0

        by_combat: dict[tuple[int, int, int], list[int]] = {}
        ev_l = rb.env_id[c_idx].tolist()
        ep_l = rb.episode_uid[c_idx].tolist()
        cid_l = rb.combat_id[c_idx].tolist()
        for pos, ev, ep, cid in zip(c_idx.tolist(), ev_l, ep_l, cid_l):
            by_combat.setdefault((ev, ep, cid), []).append(pos)
        groups = list(by_combat.values())
        entry_indices = [g[0] for g in groups]

        eval_model = self.anchor_net if self.anchor_net is not None else self.ema
        eval_model.eval()
        pwin_entries = np.empty(len(entry_indices), dtype=np.float32)
        hp_entries = np.empty(len(entry_indices), dtype=np.float32)
        for lo in range(0, len(entry_indices), micro_batch):
            sub_idx = entry_indices[lo : lo + micro_batch]
            samps = [blk[i] for i in sub_idx]
            b = batch_to(self.tokenizer.collate(samps), self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.autocast):
                out = eval_model(b)
            pw = torch.sigmoid(out["pwin_logit"].float()).cpu().numpy()
            hp = out["hp_pred"].float().clamp(0.0, 1.0).cpu().numpy()
            pwin_entries[lo : lo + len(sub_idx)] = pw
            hp_entries[lo : lo + len(sub_idx)] = hp

        for k, idxs in enumerate(groups):
            sl = np.asarray(idxs, dtype=np.int64)
            pwin_step[sl] = pwin_entries[k]
            hp_pred_step[sl] = hp_entries[k]

        anchor_ms = (time.perf_counter() - t0) * 1000.0
        return pwin_step, hp_pred_step, anchor_ms

    def update_prepared(self, prepared: Prepared) -> dict[str, Any]:
        if self.p0_cfg.enabled and prepared.blk is not None and prepared.cols is not None:
            rb = prepared.rb
            blk = prepared.blk
            pf, pi, masks = prepared.cols
            pf = pf.copy()
            ret_before = pf[:, self._col_ret].copy() if self.p0_cfg.strict_asserts else None

            pol = masks["pol"]
            combat = pf[:, self._col_combat] > 0.5
            # Recompute un-normalized raw policy advantages directly from rb (never touches rb.returns!)
            raw_adv = self._policy_advantages(rb, prepared.plan_teach_bonus)
            base_ent = self._ent_coef(rb)
            used_pot = extract_used_potion_mask(blk, rb.actions, self._verb_slot)
            room_type = extract_room_types(blk, self._room_slot)
            pwin_step, hp_pred_step, anchor_ms = self._eval_combat_entries(blk, rb, combat)

            new_adv, new_ent, diag = compute_p0_transforms(
                raw_adv=raw_adv,
                base_ent=base_ent,
                pol=pol,
                combat=combat,
                hp_post=rb.hp_post,
                hp_mask=rb.hp_mask,
                env_id=rb.env_id,
                episode_uid=rb.episode_uid,
                combat_id=rb.combat_id,
                used_potion=used_pot,
                pwin_entry_per_step=pwin_step,
                hp_pred_entry_per_step=hp_pred_step,
                p0=self.p0_cfg,
                adv_norm=self.cfg.adv_norm,
                room_type=room_type,
            )
            pf[:, self._col_adv] = new_adv
            pf[:, self._col_ent] = new_ent
            if self.p0_cfg.strict_asserts and ret_before is not None:
                assert np.array_equal(pf[:, self._col_ret], ret_before), "P0 violation: returns column modified!"
            diag["p0_anchor_ms"] = round(anchor_ms, 2)
            self._last_p0_diag = diag
            prepared = Prepared(
                prepared.segments,
                prepared.consume_version,
                prepared.rb,
                prepared.blk,
                prepared.temps,
                prepared.tempered,
                prepared.reference,
                (pf, pi, masks),
                prepared.buckets,
                prepared.sizes,
                prepared.critic,
                prepared.time_prep,
                prepared.rloo,
                prepared.shaping_scale,
                prepared.plan_teach_bonus,
            )

        metrics = super().update_prepared(prepared)
        if self._macro_kl_coef > 0.0 and prepared.blk is not None and prepared.cols is not None:
            pf_post, _, masks_post = prepared.cols
            m_diag = self._apply_macro_kl_anchor(prepared.blk, masks_post["pol"], pf_post[:, self._col_combat] > 0.5)
            self._last_p0_diag.update(m_diag)
        if self._last_p0_diag:
            metrics.update(self._last_p0_diag)
        return metrics
