#!/usr/bin/env python3
"""[模型归因] Isolated public-input sensitivity and visible shop price gaps.

Works on ANY mounted Slot-1 decision policy (SpireNet v2.2, future v2.3, Mainline A
fine-tuned checkpoints, or cleanly reports pure-coach mode when Slot 1 is empty).
Mutates ONLY public fields inside copied SpireHost binary frames (recomputing FNV-1a
table hashes). A stateless forward pass cannot verify a live policy change.
Price thresholds use the unmodified shop observation and no model scores.
"""
from __future__ import annotations

import struct
from typing import Any, Callable, Protocol

import numpy as np

from radar_dataset import ACT_ENCOUNTERS
from radar_engine import ENCOUNTER_ZH
from ux_guard import NO_POTION_PROCURE_RELICS
from spire.proto import Frame, parse_frame
from spire.schema import (
    ActionCol,
    CardCol,
    DIR_OFFSET,
    DIR_STRIDE,
    FNV_OFFSET_BASIS,
    FNV_PRIME,
    G,
    GLOBAL_OFFSET,
    ItemZone,
    Kind,
    OptionCol,
    OptionFlag,
    OptionKind,
    PotionCol,
    RelicCol,
    SeatCol,
    Table,
    Verb,
    WORD,
    Zone,
)

_I32 = struct.Struct("<i")


def _fnv1a_i32(raw: bytes | memoryview) -> int:
    h = FNV_OFFSET_BASIS
    for b in raw:
        h = ((h ^ b) * FNV_PRIME) & 0xFFFFFFFF
    return h - (1 << 32) if h >= (1 << 31) else h


def _patch_table_hash(buf: bytearray, table_id: int) -> None:
    """Recompute the FNV-1a checksum in TABLEDIR for a mutated fixed-size table."""
    dir_entry_off = DIR_OFFSET + table_id * DIR_STRIDE * WORD
    n_rows, n_cols, byte_off = struct.unpack_from("<iii", buf, dir_entry_off + WORD)
    n_bytes = n_rows * n_cols * WORD
    h = _fnv1a_i32(memoryview(buf)[byte_off : byte_off + n_bytes])
    _I32.pack_into(buf, dir_entry_off + 4 * WORD, h)


def _clone_mutate_global(raw_bytes: bytes, g_slot: int, new_val: int) -> Frame:
    buf = bytearray(raw_bytes)
    _I32.pack_into(buf, GLOBAL_OFFSET + int(g_slot) * WORD, int(new_val))
    return parse_frame(bytes(buf))


def _clone_mutate_seat(raw_bytes: bytes, seat_col: int, new_val: int) -> Frame:
    buf = bytearray(raw_bytes)
    dir_off = DIR_OFFSET + int(Table.SEATS) * DIR_STRIDE * WORD
    n_rows, n_cols, byte_off = struct.unpack_from("<iii", buf, dir_off + WORD)
    if n_rows > 0 and 0 <= int(seat_col) < n_cols:
        _I32.pack_into(buf, byte_off + int(seat_col) * WORD, int(new_val))
        _patch_table_hash(buf, int(Table.SEATS))
    return parse_frame(bytes(buf))


def _clone_clear_potions(raw_bytes: bytes) -> Frame | None:
    """Cleanly delete all owned seat-0 potions via frame_mutator (zero phantom ZONE=0 rows)."""
    from frame_mutator import clear_owned_potions
    try:
        mut = clear_owned_potions(raw_bytes)
    except ValueError:
        return None
    return parse_frame(mut, verify_hashes=True) if mut is not None else None


def _clone_remove_one_potion(raw_bytes: bytes, target_potion_id: int) -> Frame | None:
    """Cleanly delete one matching owned seat-0 potion row via frame_mutator."""
    from frame_mutator import remove_potion_by_id
    try:
        mut = remove_potion_by_id(raw_bytes, target_potion_id)
    except ValueError:
        return None
    return parse_frame(mut, verify_hashes=True) if mut is not None else None


def _clone_remove_one_relic(raw_bytes: bytes, target_relic_id: int) -> Frame | None:
    """Cleanly delete one matching owned seat-0 relic row via frame_mutator."""
    from frame_mutator import remove_relic_by_id
    try:
        mut = remove_relic_by_id(raw_bytes, target_relic_id)
    except ValueError:
        return None
    return parse_frame(mut, verify_hashes=True) if mut is not None else None


def _clone_remove_one_deck_card(raw_bytes: bytes, target_card_id: int) -> Frame | None:
    """Cleanly decrement or delete one removable Zone.DECK card copy via frame_mutator."""
    from frame_mutator import remove_deck_card_by_id
    try:
        mut = remove_deck_card_by_id(raw_bytes, target_card_id, count=1)
    except ValueError:
        return None
    return parse_frame(mut, verify_hashes=True) if mut is not None else None


def _clone_remove_deck_row(raw_bytes: bytes, row_idx: int) -> Frame | None:
    """Cleanly decrement or delete one removable Zone.DECK card copy at exact row_idx."""
    from frame_mutator import remove_deck_cards
    try:
        mut = remove_deck_cards(raw_bytes, row_idx, count=1)
    except ValueError:
        return None
    return parse_frame(mut, verify_hashes=True) if mut is not None else None


class PolicyScorer(Protocol):
    """Minimal model-agnostic interface required from any Slot-1 policy."""

    def score_frames_batch(self, frames: list[Frame]) -> tuple[np.ndarray, np.ndarray]:
        """Return (logits [B, max_actions], p_win [B])."""
        ...


def shop_price_thresholds(frame: Frame, state: dict[str, Any], vocab: Any, engine: Any,
                          lang: str = "zh") -> dict[str, Any]:
    """Only an arithmetic shortfall against this shop's visible, already discounted prices.

    OPTIONS contains inventory. ACTIONS contains the currently executable subset.
    No action index or prediction is fabricated for a row absent from ACTIONS.
    """
    en = (lang or "").lower().startswith("en")
    unavailable = {"status": "unavailable", "gold": None, "summary": "", "details": "", "thresholds": []}
    def visible_name(category, idx):
        try:
            return vocab.name(category, int(idx)) if idx > 1 else ""
        except (IndexError, KeyError):
            return ""

    if (not frame.is_obs or frame.kind != Kind.SHOP or frame.gvals[G.SHOP_FLAGS]
            or frame.gvals[G.IN_COMBAT] or frame.gvals[G.ASCENSION] != 10
            or frame.gvals[G.N_SEATS] != 1 or frame.elided
            or visible_name("enum:GameMode", frame.gvals[G.GAME_MODE]) != "Standard"):
        return unavailable
    seats = frame.table(Table.SEATS)
    if len(seats) != 1 or seats[0, SeatCol.SEAT] != 0:
        return unavailable
    gold = int(seats[0, SeatCol.GOLD])
    if gold < 0 or state.get("gold") != gold:
        return unavailable

    options = frame.table(Table.OPTIONS)
    legal_rows = {int(a[ActionCol.SRC_ROW]) for a in frame.table(Table.ACTIONS)
                  if a[ActionCol.VERB] == Verb.CHOOSE_OPTION and a[ActionCol.SRC_TABLE] == Table.OPTIONS}
    owned_pots = sum(1 for p in frame.table(Table.POTIONS)
                     if p[PotionCol.SEAT] == 0 and p[PotionCol.ZONE] == ItemZone.OWNED)
    potion_blocked = (owned_pots >= int(seats[0, SeatCol.POTION_SLOTS])
                      or any(r[RelicCol.SEAT] == 0 and r[RelicCol.ZONE] == ItemZone.OWNED
                             and visible_name("relic", r[RelicCol.RELIC_ID]) in NO_POTION_PROCURE_RELICS
                             for r in frame.table(Table.RELICS)))
    thresholds = []
    for oi, opt in enumerate(options):
        if opt[OptionCol.KIND] != OptionKind.SHOP_ENTRY or opt[OptionCol.SEAT] != 0:
            continue
        flags, price, pos = (int(opt[k]) for k in (OptionCol.FLAGS, OptionCol.PRICE, OptionCol.POS))
        if (not flags & OptionFlag.STOCKED or flags & (OptionFlag.LOCKED | OptionFlag.IS_PROCEED)
                or price < 0 or pos < 0):
            continue
        # Detect stale masks (e.g. only Seat.GOLD was modified). EnoughGold is
        # independent of potion space and the presence of a removable card.
        if bool(flags & OptionFlag.AFFORDABLE) != (price <= gold) or (oi in legal_rows and price > gold):
            return unavailable
        if price <= gold:
            continue
        section = visible_name("shop_section", opt[OptionCol.KEY_ID])
        tab, idx = int(opt[OptionCol.REF_TABLE]), int(opt[OptionCol.REF_ROW])
        if section == "CARD_REMOVAL":
            if tab != -1 or idx != -1 or engine.pick_best_default_removal(state) is None:
                continue
            kind, item_id, name = "removal", section, "Card removal" if en else "删牌服务"
        else:
            if section in ("CHARACTER_CARD", "COLORLESS_CARD"):
                kind, expected, col, zone = "card", Table.CARDS, CardCol, Zone.OFFER
            elif section == "RELIC":
                kind, expected, col, zone = "relic", Table.RELICS, RelicCol, ItemZone.OFFER
            elif section == "POTION" and not potion_blocked:
                kind, expected, col, zone = "potion", Table.POTIONS, PotionCol, ItemZone.OFFER
            else:
                continue
            if tab != expected or not 0 <= idx < len(frame.table(expected)):
                continue
            row = frame.table(expected)[idx]
            position = PotionCol.SLOT if kind == "potion" else col.POS
            if row[col.ZONE] != zone or row[col.SEAT] != 0 or row[position] != pos:
                continue
            item_col = {"card": CardCol.CARD_ID, "relic": RelicCol.RELIC_ID, "potion": PotionCol.POTION_ID}[kind]
            item_id = visible_name(kind, row[item_col])
            if not item_id:
                continue
            if kind == "card":
                name = engine.card_label(item_id, int(row[CardCol.UPGRADE_LEVEL]), lang=lang)
            elif kind == "relic":
                name = engine.relic_label(item_id, lang=lang)
            else:
                name = engine.potion_label(item_id, lang=lang)
        thresholds.append({"opt_row": oi, "pos": pos, "item_kind": kind, "item_id": item_id,
                           "display_name": name, "price": price, "gold_gap": price - gold})
    if not thresholds:
        return {**unavailable, "status": "none", "gold": gold}
    thresholds.sort(key=lambda t: (t["gold_gap"], t["pos"]))
    lines = [(f"{t['display_name']} · {t['price']}G · {t['gold_gap']}G short" if en
              else f"{t['display_name']} · 标价 {t['price']}G · 还差 {t['gold_gap']}G") for t in thresholds]
    note = ("Price gaps only. Purchase eligibility and Advisor choices need a new shop observation."
            if en else "只比较当前标价。能否购买、策略会选什么，需等商店刷新后复核。")
    return {"status": "price_only", "gold": gold, "summary": lines[0],
            "details": "\n".join([note, *lines]), "thresholds": thresholds}


def _shop_sensitivity(frame, live_logits, labels, scorer, probes, en):
    """Keep inventory, gold and the allowed rows fixed. Compare like-for-like stateless scores."""
    note = ("HP input only, with current shop actions fixed. No purchase or policy change verified."
            if en else "固定当前商店动作，只测血量对分数的影响。没有验证新购买资格或策略改选。")
    out = {"mode": "isolated_scores", "scope": "fixed_shop_actions", "n_tested": 0,
           "verified_flips": [], "isolated_rank_changes": [], "top_drivers": [], "bullets": [note]}
    # OptionalPolicySlot.infer_single encodes disallowed rows as -1e9.
    keep = np.flatnonzero(np.isfinite(live_logits) & (live_logits > -1e9))
    if len(keep) < 2 or len(live_logits) != frame.n_actions or not probes:
        return out
    batch, _ = scorer.score_frames_batch([frame, *(f for _, _, f in probes)])
    batch = np.asarray(batch, dtype=np.float64)
    if batch.ndim != 2 or batch.shape[0] != len(probes) + 1 or batch.shape[1] < frame.n_actions:
        return out
    scores = batch[:, keep]
    if not np.isfinite(scores).all():
        return out
    left, right = np.argsort(-scores[0], kind="stable")[:2]
    i, j = int(keep[left]), int(keep[right])
    a, b = (labels[k] if k < len(labels) else f"#{k}" for k in (i, j))
    margin = float(scores[0, left] - scores[0, right])
    drivers = []
    for (key, text, _), values in zip(probes, scores[1:]):
        new = float(values[left] - values[right])
        drivers.append({"perturbation": key, "condition_zh": text, "base_margin": round(margin, 3),
                        "new_margin": round(new, 3), "delta_margin": round(new - margin, 3)})
    drivers.sort(key=lambda d: -abs(d["delta_margin"]))
    out.update(n_tested=len(drivers), top_drivers=drivers, top1_idx=i, top1_label=a,
               top2_idx=j, top2_label=b, base_margin=round(margin, 3))
    for d in drivers[:2]:
        change, text = d["delta_margin"], d["condition_zh"]
        out["bullets"].append(f"{text} → [{a}] vs [{b}] score gap {change:+.2f}" if en
                              else f"{text} → [{a}] 相对 [{b}] 的分差变化 {change:+.2f}")
    return out


def run_minimal_perturbation_attribution(
    raw_frame_bytes: bytes,
    base_frame: Frame,
    base_logits: np.ndarray,
    action_labels: list[str],
    vocab: Any,
    scorer: PolicyScorer | None,
    card_title_fn: Callable[[str], str] | None = None,
    enc_title_fn: Callable[[str], str] | None = None,
    relic_title_fn: Callable[[str], str] | None = None,
    potion_title_fn: Callable[[str], str] | None = None,
    card_meta_by_name: dict[str, Any] | None = None,
    priority_card_ids: list[str] | None = None,
    lang: str = "zh",
) -> dict[str, Any]:
    """Report isolated input sensitivity, without asserting a live preference reversal."""
    is_en = (lang or "zh").strip().lower().startswith("en")
    tag_attr = "[Attribution]" if is_en else "[模型归因]"
    if scorer is None:
        return {
            "mode": "pure_coach",
            "verified_flips": [],
            "top_drivers": [],
            "bullets": [
                (
                    f"{tag_attr} Pure-Coach Mode (Slot 1 unmounted); advice comes purely from independent RadarNet & exact mechanics."
                    if is_en
                    else f"{tag_attr} 当前为纯教练模式（槽位 1 未挂载主策略），建议完全由独立 RadarNet 与精确机制生成。"
                )
            ],
        }

    n_act = int(base_frame.n_actions)
    if n_act < 2:
        return {
            "mode": "single_action",
            "verified_flips": [],
            "top_drivers": [],
            "bullets": [
                f"{tag_attr} Single legal action available; no attribution comparison needed."
                if is_en
                else f"{tag_attr} 当前仅存在单一合法动作，无需归因对比。"
            ],
        }

    logits_1d = np.asarray(base_logits[:n_act], dtype=np.float64)
    order = np.argsort(logits_1d)[::-1]
    a1, a2 = int(order[0]), int(order[1])
    base_margin = float(logits_1d[a1] - logits_1d[a2])
    a1_lbl = action_labels[a1] if a1 < len(action_labels) else (f"Action#{a1}" if is_en else f"动作#{a1}")
    a2_lbl = action_labels[a2] if a2 < len(action_labels) else (f"Action#{a2}" if is_en else f"动作#{a2}")

    # Changes to gold, inventory, or deck can alter the SHOP action table and prices.
    # Stop after HP probes there, including for a malformed observation with no seat.
    pert_specs: list[tuple[str, str, Frame]] = []
    seat = base_frame.table(Table.SEATS)
    shop = base_frame.kind == Kind.SHOP
    if shop and (len(seat) != 1 or base_frame.gvals[G.SHOP_FLAGS] or base_frame.elided
                 or raw_frame_bytes != base_frame.payload):
        return _shop_sensitivity(base_frame, logits_1d, action_labels, scorer, [], is_en)
    if len(seat) > 0:
        hp = int(seat[0, SeatCol.HP])
        max_hp = int(seat[0, SeatCol.MAX_HP])
        gold = int(seat[0, SeatCol.GOLD])
        if hp > 20:
            new_hp = max(5, hp - 15)
            pert_specs.append((
                "hp_minus_15",
                f"HP were 15 lower ({hp}→{new_hp})" if is_en else f"当前血量降低 15 点（{hp}→{new_hp}）",
                _clone_mutate_seat(raw_frame_bytes, int(SeatCol.HP), new_hp),
            ))
        if hp > 35:
            new_hp2 = max(5, int(round(hp * 0.5)))
            pert_specs.append((
                "hp_half",
                f"HP were halved ({hp}→{new_hp2})" if is_en else f"当前血量减半（{hp}→{new_hp2}）",
                _clone_mutate_seat(raw_frame_bytes, int(SeatCol.HP), new_hp2),
            ))
        if hp <= max_hp - 15:
            new_hp_up = min(max_hp, hp + 20)
            pert_specs.append((
                "hp_plus_20",
                f"HP increased ({hp}→{new_hp_up})" if is_en else f"当前血量增加（{hp}→{new_hp_up}）",
                _clone_mutate_seat(raw_frame_bytes, int(SeatCol.HP), new_hp_up),
            ))
        if shop:
            return _shop_sensitivity(base_frame, logits_1d, action_labels, scorer, pert_specs, is_en)
        if gold >= 100:
            pert_specs.append((
                "gold_minus_100",
                f"Gold were 100 lower ({gold}→{gold-100})" if is_en else f"金币减少 100（{gold}→{gold-100}）",
                _clone_mutate_seat(raw_frame_bytes, int(SeatCol.GOLD), gold - 100),
            ))
        else:
            pert_specs.append((
                "gold_plus_150",
                f"Gold were 150 higher ({gold}→{gold+150})" if is_en else f"金币增加 150（{gold}→{gold+150}）",
                _clone_mutate_seat(raw_frame_bytes, int(SeatCol.GOLD), gold + 150),
            ))

    # Clear owned potions (all-potions + up to 2 individual distinct potions)
    f_nopot = _clone_clear_potions(raw_frame_bytes)
    if f_nopot is not None:
        pert_specs.append((
            "clear_potions",
            "potion belt were empty" if is_en else "清空当前药水（无药兜底）",
            f_nopot,
        ))
        pt = base_frame.table(Table.POTIONS)
        seen_pots: list[tuple[int, str]] = []
        for i in range(len(pt)):
            if int(pt[i, PotionCol.ZONE]) == int(ItemZone.OWNED) and int(pt[i, PotionCol.SEAT]) == 0:
                pid = int(pt[i, PotionCol.POTION_ID])
                if pid > 1 and pid not in {x[0] for x in seen_pots}:
                    seen_pots.append((pid, vocab.name("potion", pid)))
        if len(seen_pots) >= 2:
            for pid, pnm in seen_pots[:2]:
                f_rm_p = _clone_remove_one_potion(raw_frame_bytes, pid)
                if f_rm_p is not None:
                    pdisp = potion_title_fn(pnm) if callable(potion_title_fn) else pnm
                    pert_specs.append((
                        f"rm_potion_{pnm}",
                        f"belt lacked [{pdisp}]" if is_en else f"缺少药水 [{pdisp}]",
                        f_rm_p,
                    ))

    # Remove up to 3 owned relics (prioritizing non-starter relics so key build-around relics get tested!)
    rt = base_frame.table(Table.RELICS)
    starter_relics = {
        "BURNING_BLOOD", "RING_OF_THE_SNAKE", "CRACKED_CORE",
        "DIVINE_RIGHT", "BOUND_PHYLACTERY", "BOUNCING_CAP",
    }
    owned_rels: list[tuple[int, int, str]] = []
    seen_rel_ids: set[int] = set()
    for i in range(len(rt)):
        if int(rt[i, RelicCol.ZONE]) == int(ItemZone.OWNED) and int(rt[i, RelicCol.SEAT]) == 0:
            rid = int(rt[i, RelicCol.RELIC_ID])
            if rid > 1 and rid not in seen_rel_ids:
                seen_rel_ids.add(rid)
                rnm = vocab.name("relic", rid)
                prio = 1 if rnm in starter_relics else 0
                owned_rels.append((prio, rid, rnm))
    owned_rels.sort(key=lambda x: (x[0], x[2]))
    for _, rid, rnm in owned_rels[:3]:
        f_rm_r = _clone_remove_one_relic(raw_frame_bytes, rid)
        if f_rm_r is not None:
            rdisp = relic_title_fn(rnm) if callable(relic_title_fn) else rnm
            pert_specs.append((
                f"rm_relic_{rnm}",
                f"relic [{rdisp}] were absent" if is_en else f"缺少遗物 [{rdisp}]",
                f_rm_r,
            ))

    # Swap visible Act Boss to each of the other 2 legal bosses of the current act
    act_nm = vocab.name("act", int(base_frame.gvals[G.ACT_ID]))
    cur_boss_id = int(base_frame.gvals[G.BOSS_ENCOUNTER])
    cur_boss_nm = vocab.name("encounter", cur_boss_id) if cur_boss_id > 1 else ""
    if act_nm in ACT_ENCOUNTERS and cur_boss_nm in ACT_ENCOUNTERS[act_nm]["bosses"]:
        for alt_b in ACT_ENCOUNTERS[act_nm]["bosses"]:
            if alt_b != cur_boss_nm:
                alt_id = vocab.id("encounter", alt_b)
                if alt_id > 1:
                    b_disp = enc_title_fn(alt_b) if callable(enc_title_fn) else ENCOUNTER_ZH.get(alt_b, alt_b)
                    pert_specs.append((
                        f"boss_{alt_b}",
                        f"visible Act Boss were {b_disp}" if is_en else f"本幕可见 Boss 换为 {b_disp}",
                        _clone_mutate_global(raw_frame_bytes, int(G.BOSS_ENCOUNTER), alt_id),
                    ))

    # Remove up to 3 high-impact non-basic removable cards from Zone.DECK (never Eternal / unremovable cards)
    from frame_mutator import card_referenced_rows, is_eternal_card_row
    ct = base_frame.table(Table.CARDS)
    ref_card_rows = card_referenced_rows(base_frame)
    prio_rank = {str(c): idx for idx, c in enumerate(priority_card_ids or [])}
    deck_cands: list[tuple[int, int, str, int]] = []
    seen_card_variants: set[tuple[int, int]] = set()
    basic_skip = {
        "BASH", "NEUTRALIZE", "SURVIVOR", "ZAP", "DUALCAST",
        "FALLING_STAR", "VENERATE", "BODYGUARD", "UNLEASH", "FOOLISH_SHOT",
    }
    for i in range(len(ct)):
        if (
            int(ct[i, CardCol.ZONE]) == int(Zone.DECK)
            and int(ct[i, CardCol.SEAT]) == 0
            and int(ct[i, CardCol.POS]) == -1
            and int(ct[i, CardCol.COUNT]) > 0
        ):
            if is_eternal_card_row(ct[i]):
                continue
            if int(ct[i, CardCol.COUNT]) == 1 and i in ref_card_rows:
                continue
            cid = int(ct[i, CardCol.CARD_ID])
            upg = int(ct[i, CardCol.UPGRADE_LEVEL])
            if cid <= 1 or (cid, upg) in seen_card_variants:
                continue
            cnm = vocab.name("card", cid)
            if cnm.startswith(("STRIKE", "DEFEND")) or cnm in basic_skip:
                continue
            seen_card_variants.add((cid, upg))
            score = 50
            if cnm in prio_rank:
                score -= (40 - min(30, prio_rank[cnm]))
            if card_meta_by_name and cnm in card_meta_by_name:
                meta = card_meta_by_name[cnm]
                rar = str(meta.get("rarity", "")).upper()
                ctp = str(meta.get("type", "")).upper()
                if rar == "RARE":
                    score -= 18
                elif rar == "UNCOMMON":
                    score -= 8
                if ctp == "POWER":
                    score -= 10
            if upg >= 1:
                score -= 5
            deck_cands.append((score, i, cnm, upg))
    deck_cands.sort(key=lambda x: (x[0], x[2], -x[3]))
    for _, row_i, cnm, upg in deck_cands[:3]:
        f_rm = _clone_remove_deck_row(raw_frame_bytes, row_i)
        if f_rm is not None:
            base_disp = card_title_fn(cnm) if card_title_fn else cnm
            disp = f"{base_disp}+" if upg >= 1 and not str(base_disp).endswith("+") else base_disp
            suf = f"_{upg}" if upg >= 1 else ""
            pert_specs.append((
                f"rm_card_{cnm}{suf}",
                f"deck lacked [{disp}]" if is_en else f"牌库中缺少 [{disp}]",
                f_rm,
            ))

    if not pert_specs:
        return {
            "mode": "no_legal_perturbation",
            "verified_flips": [],
            "top_drivers": [],
            "bullets": [
                f"{tag_attr} No legal public perturbation available for this screen."
                if is_en
                else f"{tag_attr} 当前局面无可构造的合法公开微调项。"
            ],
        }

    # Single batched forward pass on the mounted Slot-1 policy
    pert_frames = [x[2] for x in pert_specs]
    p_logits_all, _ = scorer.score_frames_batch(pert_frames)

    from advisor_explain import extract_action_identities
    base_identities = extract_action_identities(base_frame, vocab)
    base_key_by_row = {it["row"]: it["semantic_key"] for it in base_identities}

    flips: list[dict[str, Any]] = []
    drivers: list[dict[str, Any]] = []
    for idx, (pkey, cond_txt, pf) in enumerate(pert_specs):
        p_n_act = int(pf.n_actions)
        pl = np.asarray(p_logits_all[idx, :p_n_act], dtype=np.float64)
        if p_n_act == n_act:
            m_a1, m_a2 = a1, a2
            mut_to_base = {r: r for r in range(p_n_act)}
        else:
            # Align surviving actions by semantic identity (e.g. after cleanly removing potion actions)
            p_ids = extract_action_identities(pf, vocab)
            key_to_mut: dict[str, int] = {}
            mut_to_base = {}
            base_by_key = {k: r for r, k in base_key_by_row.items()}
            for it in p_ids:
                sk = it["semantic_key"]
                key_to_mut.setdefault(sk, it["row"])
                if sk in base_by_key:
                    mut_to_base[it["row"]] = base_by_key[sk]
            m_a1 = key_to_mut.get(base_key_by_row.get(a1, ""), -1)
            m_a2 = key_to_mut.get(base_key_by_row.get(a2, ""), -1)
            if m_a1 < 0 or m_a2 < 0:
                continue
        new_top_mut = int(np.argmax(pl))
        new_top = mut_to_base.get(new_top_mut, new_top_mut)
        new_margin_a1_a2 = float(pl[m_a1] - pl[m_a2])
        delta_margin = new_margin_a1_a2 - base_margin
        entry = {
            "perturbation": pkey,
            "condition_zh": cond_txt,
            "flipped": new_top != a1,
            "new_top_idx": new_top,
            "new_top_label": action_labels[new_top] if new_top < len(action_labels) else (f"Action#{new_top}" if is_en else f"动作#{new_top}"),
            "base_margin": round(base_margin, 3),
            "new_margin": round(new_margin_a1_a2, 3),
            "delta_margin": round(delta_margin, 3),
        }
        drivers.append(entry)
        if new_top != a1:
            flips.append(entry)

    # Sort flips by minimal/cleanest magnitude, drivers by absolute logit shift
    flips.sort(key=lambda x: abs(x["delta_margin"]))
    drivers.sort(key=lambda x: abs(x["delta_margin"]), reverse=True)

    # This scorer sees isolated tensors, without the live history and decision guards.
    bullets = [("Isolated input test. Scores can move without a change in the live choice."
                if is_en else "单帧输入实验，未重放策略历史和决策约束。分数变化不等于实际改选。")]
    for row in drivers[:2]:
        change = row["delta_margin"]
        condition = row["condition_zh"]
        bullets.append((f"{condition} → score gap change for [{a1_lbl}] vs [{a2_lbl}] {change:+.2f}"
                        if is_en else f"{condition} → [{a1_lbl}] 相对 [{a2_lbl}] 的分差变化 {change:+.2f}"))

    return {
        "mode": "isolated_scores",
        "top1_idx": a1,
        "top1_label": a1_lbl,
        "top2_idx": a2,
        "top2_label": a2_lbl,
        "base_margin": round(base_margin, 3),
        "n_tested": len(pert_specs),
        "verified_flips": [],
        "isolated_rank_changes": flips,
        "top_drivers": drivers[:3],
        "bullets": bullets,
    }
