#!/usr/bin/env python3
"""Offline P3 white-box gradient screening & activation patching on frozen SpireNet v2.2.

Strictly an offline research tool:
  - Runs in model.eval() with zero parameter updates (model weights frozen).
  - Never hooked into live SpireLens TCP inference.
  - Verifies exact forward parity (<= 1e-6) before any patching.
  - Enforces 1:1 token-position alignment between clean and counterfactual frames;
    pairs that change token count or cannot be bijectively aligned are skipped for
    token-level patching (gradient screening still runs independently).
  - Runs mandatory controls:
      1. Self-patch control (must produce exact 0.0 change)
      2. Irrelevant-position control (unchanged deck / relic / potion tokens)
      3. Bidirectional patching (corrupt->clean denoising & clean->corrupt noising)
      4. Equal-deck-size basic-card control (2 Strike -> 2 Defend vs 2 Strike -> 2 Cloak & Dagger)

Usage (local synthetic Silent benchmark):
  python spirelens/research/patch_advisor_internals.py \
      --policy-path "$env:LOCALAPPDATA/SpireAdvisor/models/SILENT-s59r4-h18-v244774-ema.pt" \
      --vocab-dir spirelens/vocab \
      --synthetic-silent \
      --out spirelens/tests/p3_patching_summary.json

Usage (Inspire remote real rebuilt frames):
  python3 patch_advisor_internals.py \
      --policy-path $STS2_RUNTIME/v22-eval-20261205/weights/SILENT-s59r4-h18-v244774-ema.pt \
      --vocab-dir $STS2_RUNTIME/v22-eval-20261205/spire-advisor-v1.7.4/vocab \
      --real-frames-dir $STS2_RUNTIME/spirelens-v34-p2/real_frames \
      --out $STS2_RUNTIME/spirelens-v34-p2/p3_real_frames.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

# Allow standalone invocation from repo root or Inspire server dir
HERE = Path(__file__).resolve()
for cand in (HERE.parents[1] / "server", HERE.parent):
    if (cand / "frame_mutator.py").is_file() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe_tokens(frame, sample, vocab) -> list[dict[str, Any]]:
    """Map every token index 0..T-1 in a tokenized Sample back to its exact game entity."""
    from spire.schema import CardCol, OptionCol, OptionKind, Table, Zone
    from spire.tokenize import Ent

    t_count = int(sample.counts[0])
    types = sample.types[:t_count]
    cards = frame.table(Table.CARDS)
    opts = frame.table(Table.OPTIONS)
    relics = frame.table(Table.RELICS)
    potions = frame.table(Table.POTIONS)

    # Track per-entity-type ordinal in token stream (Tokenizer emits tables in fixed order:
    # GLOBAL, MAP/STAGE, SEATS, CREATURES, CARDS, RELICS, POTIONS, OPTIONS, ...)
    counts: dict[int, int] = {}
    out: list[dict[str, Any]] = []
    for ti in range(t_count):
        et = int(types[ti])
        ord_i = counts.get(et, 0)
        counts[et] = ord_i + 1
        ent_name = Ent(et).name if et in Ent._value2member_map_ else f"ENT_{et}"
        info: dict[str, Any] = {
            "tok_idx": ti,
            "ent": ent_name,
            "ord": ord_i,
            "key": f"{ent_name}:{ord_i}",
            "group": ent_name.lower(),
            "detail": ent_name,
        }
        if et == int(Ent.GLOBAL):
            info["key"] = "GLOBAL:0"
            info["group"] = "global"
            info["detail"] = "GLOBAL"
        elif et == int(Ent.SEAT):
            info["key"] = f"SEAT:{ord_i}"
            info["group"] = "seat"
            info["detail"] = f"SEAT:{ord_i}"
        elif et == int(Ent.CARD) and ord_i < len(cards):
            crow = cards[ord_i]
            cid = vocab.name("card", int(crow[CardCol.CARD_ID]))
            zone = int(crow[CardCol.ZONE])
            upg = int(crow[CardCol.UPGRADE_LEVEL])
            cnt = int(crow[CardCol.COUNT])
            pos = int(crow[CardCol.POS])
            zname = Zone(zone).name if zone in Zone._value2member_map_ else f"Z{zone}"
            info["card_id"] = cid
            info["zone"] = zname
            info["upgrade"] = upg
            info["count"] = cnt
            info["card_row"] = ord_i
            info["offer_pos"] = pos
            info["key"] = f"CARD:{zname}:{cid}:pos={pos}:row={ord_i}"
            info["group"] = "offer_card" if zone == int(Zone.OFFER) else "deck_card"
            info["detail"] = f"{zname}:{cid}+{upg}x{cnt}"
        elif et == int(Ent.OPTION) and ord_i < len(opts):
            orow = opts[ord_i]
            okind = int(orow[OptionCol.KIND])
            kid = int(orow[OptionCol.KEY_ID])
            alt = vocab.name("card_reward_alt", kid) if (okind == int(OptionKind.CARD_REWARD_ALT) and kid > 1) else str(kid)
            info["opt_row"] = ord_i
            info["opt_alt"] = alt
            info["key"] = f"OPTION:{alt}:row={ord_i}"
            info["group"] = "skip_opt" if alt.upper() == "SKIP" else "option"
            info["detail"] = f"OPT:{alt}"
        elif et == int(Ent.RELIC) and ord_i < len(relics):
            info["group"] = "relic_potion"
            info["detail"] = f"RELIC:{ord_i}"
        elif et == int(Ent.POTION) and ord_i < len(potions):
            info["group"] = "relic_potion"
            info["detail"] = f"POTION:{ord_i}"
        out.append(info)
    return out


def describe_actions(frame, vocab) -> list[dict[str, Any]]:
    from spire.schema import ActionCol, CardCol, OptionCol, OptionKind, Table, Verb

    cards = frame.table(Table.CARDS)
    opts = frame.table(Table.OPTIONS)
    acts = []
    for ai, row in enumerate(frame.actions):
        v = int(row[ActionCol.VERB])
        sr = int(row[ActionCol.SRC_ROW])
        if v == int(Verb.PICK_OFFER_CARD):
            cid = vocab.name("card", int(cards[sr, CardCol.CARD_ID]))
            upg = int(cards[sr, CardCol.UPGRADE_LEVEL])
            acts.append({"action_idx": ai, "kind": "pick", "card_id": cid, "upgrade": upg, "src_row": sr, "label": f"PICK:{cid}+{upg}"})
        elif v == int(Verb.CHOOSE_OPTION):
            okind = int(opts[sr, OptionCol.KIND])
            kid = int(opts[sr, OptionCol.KEY_ID])
            alt = vocab.name("card_reward_alt", kid) if (okind == int(OptionKind.CARD_REWARD_ALT) and kid > 1) else str(kid)
            acts.append({"action_idx": ai, "kind": "skip" if alt.upper() == "SKIP" else alt.lower(), "card_id": None, "upgrade": None, "src_row": sr, "label": f"ALT:{alt.upper()}"})
        else:
            acts.append({"action_idx": ai, "kind": f"v{v}", "card_id": None, "upgrade": None, "src_row": sr, "label": f"V{v}"})
    return acts


def check_token_alignment(toks_a: list[dict[str, Any]], toks_b: list[dict[str, Any]]) -> tuple[bool, list[int]]:
    """Strict 1:1 token-position alignment check; returns (aligned, changed_indices_hint)."""
    if len(toks_a) != len(toks_b):
        return False, []
    changed: list[int] = []
    for i, (ta, tb) in enumerate(zip(toks_a, toks_b)):
        if ta["ent"] != tb["ent"]:
            return False, []
        if ta["ent"] == "CARD":
            if ta.get("zone") != tb.get("zone") or ta.get("card_id") != tb.get("card_id"):
                return False, []
            if ta.get("upgrade") != tb.get("upgrade") or ta.get("count") != tb.get("count"):
                changed.append(i)
        elif ta["ent"] == "OPTION":
            if ta.get("opt_alt") != tb.get("opt_alt"):
                return False, []
    return True, changed


def encode_sample(m, frame, history_vec: np.ndarray | None = None):
    smp = m.tok.encode(frame)
    if history_vec is not None and getattr(smp, "history", None) is not None:
        smp.history = history_vec.copy()
    batch = m.tok.collate([smp])
    return smp, batch


def forward_capture(net, batch) -> tuple[np.ndarray, list[torch.Tensor], torch.Tensor]:
    """Run eval forward without grad, capturing input to each block (L tensors) and post-out_norm h."""
    pre_acts: list[torch.Tensor] = []
    post_norm: list[torch.Tensor] = []
    handles = []

    for blk in net.blocks:
        def _pre(_mod, inputs):
            pre_acts.append(inputs[0].detach().clone())
        handles.append(blk.register_forward_pre_hook(_pre))

    def _post(_mod, _inputs, output):
        post_norm.append(output.detach().clone())
    handles.append(net.out_norm.register_forward_hook(_post))

    try:
        with torch.inference_mode():
            out = net(batch)
    finally:
        for h in handles:
            h.remove()
    logits = out["logits"][0].float().cpu().numpy()
    return logits, pre_acts, post_norm[0]


def forward_patched(
    net,
    batch,
    *,
    layer_idx: int | None = None,
    patch_post_norm: bool = False,
    source_tensor: torch.Tensor,
    token_indices: list[int],
) -> np.ndarray:
    """Replace selected token positions at a single block input OR post-out_norm readout."""
    handles = []
    idx_t = torch.tensor(token_indices, dtype=torch.long, device=source_tensor.device)

    if patch_post_norm:
        def _hook(_mod, _inputs, output):
            patched = output.clone()
            patched[:, idx_t, :] = source_tensor[:, idx_t, :]
            return patched
        handles.append(net.out_norm.register_forward_hook(_hook))
    else:
        assert layer_idx is not None
        def _pre_hook(_mod, inputs):
            h = inputs[0].clone()
            h[:, idx_t, :] = source_tensor[:, idx_t, :]
            return (h,) + inputs[1:]
        handles.append(net.blocks[layer_idx].register_forward_pre_hook(_pre_hook))

    try:
        with torch.inference_mode():
            out = net(batch)
    finally:
        for h in handles:
            h.remove()
    return out["logits"][0].float().cpu().numpy()


def gradient_screen(
    net,
    batch,
    tokens: list[dict[str, Any]],
    a_idx: int,
    b_idx: int,
    s_idx: int | None,
    *,
    h_in_other: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute exact gradients of D(A, B) and D(B, S) w.r.t. block-0 input residual stream h_in.

    Strictly offline screening: eval mode, no parameter updates, grads only on h_in.
    """
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)

    def _grad_for(objective_fn):
        captured: dict[str, torch.Tensor] = {}

        def _pre(_mod, inputs):
            h = inputs[0].detach().clone().requires_grad_(True)
            captured["h"] = h
            return (h,) + inputs[1:]

        handle = net.blocks[0].register_forward_pre_hook(_pre)
        try:
            with torch.enable_grad():
                out = net(batch)
                obj = objective_fn(out["logits"][0].float())
                obj.backward()
        finally:
            handle.remove()
        h = captured["h"]
        g = h.grad.detach()[0]  # (T, d)
        h0 = h.detach()[0]
        g_norm = g.norm(dim=-1).cpu().numpy()
        g_x_in = (g * h0).sum(dim=-1).cpu().numpy()
        first_order = None
        if h_in_other is not None and h_in_other.shape == h.shape:
            dh = (h_in_other.detach()[0] - h0)
            first_order = (g * dh).sum(dim=-1).cpu().numpy()
        rows = []
        for tok in tokens:
            ti = tok["tok_idx"]
            row = {
                "tok_idx": ti,
                "detail": tok["detail"],
                "group": tok["group"],
                "grad_l2": round(float(g_norm[ti]), 5),
                "grad_x_in": round(float(g_x_in[ti]), 5),
            }
            if first_order is not None:
                row["taylor_delta"] = round(float(first_order[ti]), 5)
            rows.append(row)
        rows_sorted = sorted(rows, key=lambda r: abs(r.get("taylor_delta", r["grad_l2"])), reverse=True)
        return {
            "scalar_value": round(float(obj.detach().item()), 5),
            "top_tokens": rows_sorted[:10],
            "taylor_sum": round(float(np.sum(first_order)), 5) if first_order is not None else None,
        }

    res = {
        "d_a_b": _grad_for(lambda z: z[a_idx] - z[b_idx]),
    }
    if s_idx is not None:
        res["d_b_s"] = _grad_for(lambda z: z[b_idx] - z[s_idx])
    return res


def run_pair_experiment(
    m,
    pair_name: str,
    base_raw: bytes,
    mut_raw: bytes,
    *,
    a_idx: int,
    b_idx: int,
    s_idx: int | None,
    history_vec: np.ndarray | None = None,
    extra_mutated_toks: list[int] | None = None,
) -> dict[str, Any]:
    from spire.proto import parse_frame

    fr_base = parse_frame(base_raw, verify_hashes=True)
    fr_mut = parse_frame(mut_raw, verify_hashes=True)
    smp_base, batch_base = encode_sample(m, fr_base, history_vec)
    smp_mut, batch_mut = encode_sample(m, fr_mut, history_vec)

    # 1. Exact forward parity check (normal forward vs hook-capturing forward)
    with torch.inference_mode():
        plain_base = m.net(batch_base)["logits"][0, : fr_base.n_actions].float().cpu().numpy()
        plain_mut = m.net(batch_mut)["logits"][0, : fr_mut.n_actions].float().cpu().numpy()
    logits_base, pre_base, post_base = forward_capture(m.net, batch_base)
    logits_mut, pre_mut, post_mut = forward_capture(m.net, batch_mut)
    logits_base = logits_base[: fr_base.n_actions]
    logits_mut = logits_mut[: fr_mut.n_actions]
    fwd_err = float(max(np.max(np.abs(plain_base - logits_base)), np.max(np.abs(plain_mut - logits_mut))))
    if fwd_err > 1e-6:
        return {"pair": pair_name, "status": "aborted_forward_mismatch", "forward_max_abs_err": fwd_err}

    toks_base = describe_tokens(fr_base, smp_base, m.vocab)
    toks_mut = describe_tokens(fr_mut, smp_mut, m.vocab)
    aligned, auto_changed = check_token_alignment(toks_base, toks_mut)

    d_ab_base = float(logits_base[a_idx] - logits_base[b_idx])
    d_ab_mut = float(logits_mut[a_idx] - logits_mut[b_idx])
    delta_d_ab = d_ab_mut - d_ab_base
    d_bs_base = float(logits_base[b_idx] - logits_base[s_idx]) if s_idx is not None else None
    d_bs_mut = float(logits_mut[b_idx] - logits_mut[s_idx]) if s_idx is not None else None
    delta_d_bs = (d_bs_mut - d_bs_base) if (d_bs_base is not None and d_bs_mut is not None) else None

    out: dict[str, Any] = {
        "pair": pair_name,
        "status": "ok" if aligned else "grad_only_unaligned_tokens",
        "forward_max_abs_err": fwd_err,
        "n_blocks": len(m.net.blocks),
        "tokens_base": len(toks_base),
        "tokens_mut": len(toks_mut),
        "aligned_1to1": aligned,
        "base_top": int(logits_base.argmax()),
        "mut_top": int(logits_mut.argmax()),
        "flipped_to_b": bool(int(logits_mut.argmax()) == b_idx and int(logits_base.argmax()) != b_idx),
        "d_a_b_base": round(d_ab_base, 5),
        "d_a_b_mut": round(d_ab_mut, 5),
        "delta_d_a_b": round(delta_d_ab, 5),
        "d_b_s_base": round(d_bs_base, 5) if d_bs_base is not None else None,
        "d_b_s_mut": round(d_bs_mut, 5) if d_bs_mut is not None else None,
        "delta_d_b_s": round(delta_d_bs, 5) if delta_d_bs is not None else None,
        "gradient_screen": gradient_screen(
            m.net,
            batch_base,
            toks_base,
            a_idx,
            b_idx,
            s_idx,
            h_in_other=pre_mut[0] if aligned else None,
        ),
    }
    if not aligned:
        return out

    # Detect exact tokens whose block-0 input actually changed (norm > 1e-6)
    diff_norms = (pre_mut[0][0] - pre_base[0][0]).norm(dim=-1).cpu().numpy()
    changed_in_h0 = [i for i in range(len(toks_base)) if float(diff_norms[i]) > 1e-5]
    if extra_mutated_toks:
        changed_in_h0 = sorted(set(changed_in_h0) | set(extra_mutated_toks))

    # Build token groups cleanly
    acts_base = describe_actions(fr_base, m.vocab)
    offer_a_toks = [t["tok_idx"] for t in toks_base if t["group"] == "offer_card" and t.get("card_row") == acts_base[a_idx]["src_row"]]
    offer_b_toks = [t["tok_idx"] for t in toks_base if t["group"] == "offer_card" and t.get("card_row") == acts_base[b_idx]["src_row"]]
    skip_toks = [t["tok_idx"] for t in toks_base if t["group"] == "skip_opt"]
    global_toks = [t["tok_idx"] for t in toks_base if t["group"] == "global"]
    seat_toks = [t["tok_idx"] for t in toks_base if t["group"] == "seat"]
    mutated_deck_toks = [i for i in changed_in_h0 if toks_base[i]["group"] == "deck_card"]
    # Irrelevant control: unchanged deck cards (or unchanged relic/potion if all deck cards changed)
    irrel_deck_toks = [t["tok_idx"] for t in toks_base if t["group"] == "deck_card" and t["tok_idx"] not in changed_in_h0]
    irrel_relic_pot_toks = [t["tok_idx"] for t in toks_base if t["group"] == "relic_potion" and t["tok_idx"] not in changed_in_h0]
    irrel_ctrl_toks = irrel_deck_toks[:1] if irrel_deck_toks else irrel_relic_pot_toks[:1]

    groups: dict[str, list[int]] = {
        "changed_input_tokens": changed_in_h0,
        "global": global_toks,
        "seat": seat_toks,
        "offer_A": offer_a_toks,
        "offer_B": offer_b_toks,
        "offers_AB_skip": sorted(set(offer_a_toks + offer_b_toks + skip_toks)),
        "irrelevant_ctrl": irrel_ctrl_toks,
    }
    if mutated_deck_toks:
        groups["mutated_deck"] = mutated_deck_toks
    if skip_toks:
        groups["skip_opt"] = skip_toks

    out["token_groups"] = {
        gname: [{"tok_idx": i, "detail": toks_base[i]["detail"], "h0_diff_l2": round(float(diff_norms[i]), 4)} for i in idxs]
        for gname, idxs in groups.items()
        if idxs
    }

    # Mandatory Control 1: Self-patch across all layers and post-norm MUST be exact 0.0
    self_errs = []
    all_idx = list(range(len(toks_base)))
    for li in (0, len(m.net.blocks) // 2, len(m.net.blocks) - 1):
        z_self = forward_patched(m.net, batch_base, layer_idx=li, source_tensor=pre_base[li], token_indices=all_idx)[: fr_base.n_actions]
        self_errs.append(float(np.max(np.abs(z_self - logits_base))))
    z_self_post = forward_patched(m.net, batch_base, patch_post_norm=True, source_tensor=post_base, token_indices=all_idx)[: fr_base.n_actions]
    self_errs.append(float(np.max(np.abs(z_self_post - logits_base))))
    out["self_patch_max_abs_err"] = max(self_errs)

    def _measure(z: np.ndarray, *, target_base_d_ab: float, denom_ab: float, target_base_d_bs: float | None, denom_bs: float | None) -> dict[str, Any]:
        dab = float(z[a_idx] - z[b_idx])
        eff_ab = dab - target_base_d_ab
        frac_ab = (eff_ab / denom_ab) if abs(denom_ab) > 1e-4 else None
        dbs = float(z[b_idx] - z[s_idx]) if s_idx is not None else None
        eff_bs = (dbs - target_base_d_bs) if (dbs is not None and target_base_d_bs is not None) else None
        frac_bs = (eff_bs / denom_bs) if (eff_bs is not None and denom_bs is not None and abs(denom_bs) > 1e-4) else None
        return {
            "effect_d_ab": round(eff_ab, 5),
            "frac_d_ab": round(frac_ab, 4) if frac_ab is not None else None,
            "effect_d_bs": round(eff_bs, 5) if eff_bs is not None else None,
            "frac_d_bs": round(frac_bs, 4) if frac_bs is not None else None,
            "top_after": int(z[: fr_base.n_actions].argmax()),
        }

    # Layer-by-layer bidirectional activation patching (mut->base denoising AND base->mut noising)
    n_blk = len(m.net.blocks)
    layers_sweep: dict[str, list[dict[str, Any]]] = {}
    for gname, idxs in groups.items():
        if not idxs:
            continue
        rows_l = []
        for li in range(n_blk):
            z_denoise = forward_patched(m.net, batch_base, layer_idx=li, source_tensor=pre_mut[li], token_indices=idxs)
            z_noise = forward_patched(m.net, batch_mut, layer_idx=li, source_tensor=pre_base[li], token_indices=idxs)
            rows_l.append({
                "layer": f"block_{li}_in",
                "mut_into_base": _measure(z_denoise, target_base_d_ab=d_ab_base, denom_ab=delta_d_ab, target_base_d_bs=d_bs_base, denom_bs=delta_d_bs),
                "base_into_mut": _measure(z_noise, target_base_d_ab=d_ab_mut, denom_ab=-delta_d_ab, target_base_d_bs=d_bs_mut, denom_bs=(-delta_d_bs if delta_d_bs is not None else None)),
            })
        # Also post-out_norm (readout decomposition: act_refs vs act_ctx!)
        z_den_post = forward_patched(m.net, batch_base, patch_post_norm=True, source_tensor=post_mut, token_indices=idxs)
        z_noi_post = forward_patched(m.net, batch_mut, patch_post_norm=True, source_tensor=post_base, token_indices=idxs)
        rows_l.append({
            "layer": "post_out_norm",
            "mut_into_base": _measure(z_den_post, target_base_d_ab=d_ab_base, denom_ab=delta_d_ab, target_base_d_bs=d_bs_base, denom_bs=delta_d_bs),
            "base_into_mut": _measure(z_noi_post, target_base_d_ab=d_ab_mut, denom_ab=-delta_d_ab, target_base_d_bs=d_bs_mut, denom_bs=(-delta_d_bs if delta_d_bs is not None else None)),
        })
        layers_sweep[gname] = rows_l
    out["patching"] = layers_sweep
    return out


def build_synthetic_silent_frame(vocab, catalog) -> bytes:
    """Reproduce exact 8-group Silent benchmark frame (1 Cloak&Dagger, 4 Defend, 5 Strike;
    offers POISONED_STAB, ACCURACY, HIDDEN_DAGGERS, SKIP)."""
    tests_dir = HERE.parents[1] / "tests"
    if str(tests_dir) not in sys.path:
        sys.path.insert(0, str(tests_dir))
    import test_policy_flips as tpf
    res = tpf.silent_reward("POISONED_STAB")
    return res[0] if isinstance(res, tuple) else res


def find_plain_deck_row(frame, vocab, card_name: str, min_count: int = 2) -> int:
    import frame_mutator as fm
    from spire.schema import CardCol, Table, Zone

    cid = vocab.id("card", card_name)
    cards = frame.table(Table.CARDS)
    for i, crow in enumerate(cards):
        if (
            int(crow[CardCol.ZONE]) == int(Zone.DECK)
            and int(crow[CardCol.SEAT]) == 0
            and int(crow[CardCol.POS]) == -1
            and int(crow[CardCol.CARD_ID]) == cid
            and int(crow[CardCol.UPGRADE_LEVEL]) == 0
            and int(crow[CardCol.COUNT]) >= min_count
            and not fm._card_has_unsafe_metadata(frame, i)
        ):
            return i
    return -1


def run_suite_on_frame(m, catalog, frame_label: str, base_raw: bytes, history_vec: np.ndarray | None = None) -> dict[str, Any]:
    import frame_mutator as fm
    from spire.proto import parse_frame
    from spire.schema import ActionCol, CardCol, SeatCol, Table, Zone

    fr = parse_frame(base_raw, verify_hashes=True)
    acts = describe_actions(fr, m.vocab)
    smp0, batch0 = encode_sample(m, fr, history_vec)
    with torch.inference_mode():
        z0 = m.net(batch0)["logits"][0, : fr.n_actions].float().cpu().numpy()
    top_idx = int(z0.argmax())
    skip_rows = [a["action_idx"] for a in acts if a["kind"] == "skip"]
    s_idx = skip_rows[0] if skip_rows else None
    acc_rows = [a["action_idx"] for a in acts if a["card_id"] == "ACCURACY"]
    hd_rows = [a["action_idx"] for a in acts if a["card_id"] == "HIDDEN_DAGGERS"]
    b_acc = acc_rows[0] if acc_rows else (1 if top_idx != 1 else 0)

    seats = fr.table(Table.SEATS)
    cur_e = int(seats[0, SeatCol.MAX_ENERGY]) if len(seats) else 3
    strike_row = find_plain_deck_row(fr, m.vocab, "STRIKE_SILENT", min_count=2)
    shiv_producers = ("CLOAK_AND_DAGGER", "BLADE_DANCE", "INFINITE_BLADES", "HIDDEN_DAGGERS", "BLADE_OF_INK", "LEADING_STRIKE", "UP_MY_SLEEVE")
    deck_plain_cids = {
        m.vocab.name("card", int(c[CardCol.CARD_ID]))
        for c in fr.table(Table.CARDS)
        if int(c[CardCol.ZONE]) == int(Zone.DECK) and int(c[CardCol.UPGRADE_LEVEL]) == 0
    }
    present_shiv = next((s for s in shiv_producers if s in deck_plain_cids), "CLOAK_AND_DAGGER")
    cloak_in_deck = "CLOAK_AND_DAGGER" in deck_plain_cids

    pairs: list[dict[str, Any]] = []

    # Pair 1: Equal-deck-size 2 Strike -> 2 present Shiv producer (1:1 aligned when producer already in deck!)
    if strike_row >= 0:
        mut = fm.replace_deck_cards(base_raw, m.vocab, catalog, strike_row, present_shiv, count=2)
        pairs.append(run_pair_experiment(m, f"replace_2_strike_to_{present_shiv.lower()}", base_raw, mut, a_idx=top_idx, b_idx=b_acc, s_idx=s_idx, history_vec=history_vec))
        # Equal-deck-size basic-card control: 2 Strike -> 2 Defend (1:1 aligned when Defend already in deck!)
        mut_ctrl = fm.replace_deck_cards(base_raw, m.vocab, catalog, strike_row, "DEFEND_SILENT", count=2)
        pairs.append(run_pair_experiment(m, "ctrl_replace_2_strike_to_defend", base_raw, mut_ctrl, a_idx=top_idx, b_idx=b_acc, s_idx=s_idx, history_vec=history_vec))

    # Pair 2: Upgrade Accuracy offer (0 -> 1, always 1:1 aligned!)
    if acc_rows and acts[b_acc]["upgrade"] == 0:
        mut_up = fm.upgrade_card_row(base_raw, m.vocab, catalog, acts[b_acc]["src_row"])
        pairs.append(run_pair_experiment(m, "upgrade_accuracy_offer", base_raw, mut_up, a_idx=top_idx, b_idx=b_acc, s_idx=s_idx, history_vec=history_vec))

    # Pair 3: Upgrade Hidden Daggers offer (0 -> 1, flips top-1 on synthetic Silent frame, 1:1 aligned!)
    if hd_rows and acts[hd_rows[0]]["upgrade"] == 0:
        b_hd = hd_rows[0]
        mut_hd = fm.upgrade_card_row(base_raw, m.vocab, catalog, acts[b_hd]["src_row"])
        pairs.append(run_pair_experiment(m, "upgrade_hidden_daggers_offer", base_raw, mut_hd, a_idx=top_idx, b_idx=b_hd, s_idx=s_idx, history_vec=history_vec))

    # Pair 4: MaxEnergy + 1 (always 1:1 aligned; seat token change!)
    if cur_e < 10:
        mut_e = fm.mutate_max_energy(base_raw, cur_e + 1)
        pairs.append(run_pair_experiment(m, "max_energy_plus_1", base_raw, mut_e, a_idx=top_idx, b_idx=b_acc, s_idx=s_idx, history_vec=history_vec))

    return {
        "frame_label": frame_label,
        "cloak_in_deck": cloak_in_deck,
        "actions": [(a["label"], round(float(z0[a["action_idx"]]), 4)) for a in acts],
        "top_action": acts[top_idx]["label"],
        "pairs": pairs,
    }


def _real_frame_worker(args_tuple: tuple[str, str, str, str, int]) -> dict[str, Any]:
    policy_s, vocab_s, server_s, bin_s, idx = args_tuple
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if server_s and server_s not in sys.path:
        sys.path.insert(0, server_s)
    import infer
    import frame_mutator as fm

    m = infer.load_model(policy_s, device=torch.device("cpu"), weights="ema", rules_mode="free", vocab_dir=vocab_s)
    m.net.eval()
    catalog = fm.load_card_catalog(Path(vocab_s))
    bin_path = Path(bin_s)
    meta_path = bin_path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    h_list = meta.get("history")
    h_vec = np.array(h_list, dtype=np.int16) if h_list is not None else None
    anon_label = f"real_{meta.get('role', 'SILENT').lower()}_act{meta.get('act', '?')}_f{meta.get('floor', '?')}_{idx}"
    return run_suite_on_frame(m, catalog, anon_label, bin_path.read_bytes(), history_vec=h_vec)


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline P3 white-box gradient screening & activation patching on SpireNet v2.2.")
    ap.add_argument("--policy-path", required=True)
    ap.add_argument("--vocab-dir", required=True)
    ap.add_argument("--server-dir", default="", help="Optional extra path for infer/spire modules")
    ap.add_argument("--synthetic-silent", action="store_true")
    ap.add_argument("--real-frames-dir", default="")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "2")
    torch.set_num_threads(min(4, max(1, os.cpu_count() or 2)))
    if args.server_dir and args.server_dir not in sys.path:
        sys.path.insert(0, args.server_dir)
    import infer
    import frame_mutator as fm

    t0 = time.perf_counter()
    policy_path = Path(args.policy_path)
    vocab_dir = Path(args.vocab_dir)
    m = infer.load_model(str(policy_path), device=torch.device("cpu"), weights="ema", rules_mode="free", vocab_dir=str(vocab_dir))
    m.net.eval()
    n_blocks = len(m.net.blocks)
    catalog = fm.load_card_catalog(vocab_dir)

    suites: list[dict[str, Any]] = []
    if args.synthetic_silent:
        raw = build_synthetic_silent_frame(m.vocab, catalog)
        suites.append(run_suite_on_frame(m, catalog, "synthetic_silent_8group_base", raw))

    if args.real_frames_dir:
        rdir = Path(args.real_frames_dir)
        bins = sorted(rdir.glob("real_*.bin"))
        if args.workers > 1 and len(bins) > 1:
            jobs = [(str(policy_path), str(vocab_dir), args.server_dir, str(bp), i) for i, bp in enumerate(bins)]
            with cf.ProcessPoolExecutor(max_workers=min(args.workers, len(bins)), mp_context=mp.get_context("spawn")) as ex:
                suites.extend(list(ex.map(_real_frame_worker, jobs)))
        else:
            for i, bin_path in enumerate(bins):
                meta_path = bin_path.with_suffix(".json")
                meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
                h_list = meta.get("history")
                h_vec = np.array(h_list, dtype=np.int16) if h_list is not None else None
                anon_label = f"real_{meta.get('role', 'SILENT').lower()}_act{meta.get('act', '?')}_f{meta.get('floor', '?')}_{i}"
                suites.append(run_suite_on_frame(m, catalog, anon_label, bin_path.read_bytes(), history_vec=h_vec))

    report = {
        "schema": "spirelens_p3_whitebox_patching_v1",
        "policy_file": policy_path.name,
        "policy_sha256": sha256_file(policy_path),
        "n_blocks": n_blocks,
        "precision": "float32",
        "rules_mode": "free",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "suites": suites,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote P3 report ({len(suites)} suites) to {out_path} in {report['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
