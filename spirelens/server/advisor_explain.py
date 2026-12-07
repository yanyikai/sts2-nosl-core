"""P0/P1 Advisor decision audit, action identity alignment, and pairwise score-gap helpers.

Explains why the mounted Advisor policy prefers A over a player-focused option B,
how B compares to legal Skip S, and what verified public-input change flips the
top choice — without inventing motives, using banned-action sentinels as score
differences, or equating policy share changes with run win-rate gains.
"""
from __future__ import annotations

import hashlib
import math
import struct
from collections import Counter
from typing import Any

from spire.proto import Frame
from spire.schema import (
    ActionCol,
    CardCol,
    G,
    H,
    HEADER_VOLATILE,
    Kind,
    OptionCol,
    OptionKind,
    PotionCol,
    Table,
    Verb,
    WORD,
)

_NEAR_TIE_PROB = 0.01
_NEAR_TIE_LOGIT = 0.05

_RULE_REASON_TEXT: dict[str, tuple[str, str]] = {
    "cycle_loop": ("防循环规则屏蔽该动作", "Blocked by cycle-ban rule"),
    "commit_select_cancel": ("防循环规则禁止中途取消", "Cancel blocked by commit-select rule"),
    "removal_rule": ("删牌规则固定了唯一合法动作", "Fixed by the removal rule"),
    "reward_relic_before_card": ("规则要求先领取影响加牌的遗物", "Rule requires claiming the card-hook relic first"),
    "dominated_potion_discard": ("规则屏蔽了无收益弃药动作", "Dominated potion discard masked by rule"),
    "cycle_ban": ("防循环规则屏蔽了该动作", "Masked by cycle-ban"),
    "ux_guard:reward_relic_order": ("UXGuard 要求先领遗物再开牌奖", "UXGuard: claim relic before card reward"),
    "ux_guard:reward_reopen": ("UXGuard 屏蔽了重复打开已跳过的牌奖", "UXGuard: blocked reopening skipped card reward"),
    "ux_guard:pointless_potion_discard": ("UXGuard 屏蔽了无收益弃药", "UXGuard: blocked pointless potion discard"),
    "ux_guard:poison_lethal": ("UXGuard 判定毒伤必杀并改选结束回合", "UXGuard: safe Poison lethal forced End Turn"),
    "ux_guard:trial_double_down": ("UXGuard 屏蔽了会循环的事件选项", "UXGuard: blocked looping Trial option"),
}


def canonical_frame_fingerprint(frame_bytes: bytes) -> str:
    """Stable SHA-256 prefix over public frame bytes, zeroing volatile header words.

    Matches C# FrameSource.CanonicalFingerprint() byte-for-byte.
    """
    if not frame_bytes:
        return ""
    buf = bytearray(frame_bytes)
    if len(buf) >= 16 * WORD:
        for slot in HEADER_VOLATILE:
            struct.pack_into("<i", buf, int(slot) * WORD, 0)
    return hashlib.sha256(buf).hexdigest()[:24]


def room_key_of(frame: Frame) -> tuple[int, ...]:
    """Matches CycleBan / PublicHistory room scoping."""
    g = frame.gvals
    return (
        int(frame.episode_id),
        int(g[G.ACT_INDEX]),
        int(g[G.TOTAL_FLOOR]),
        int(g[G.CUR_ROW]),
        int(g[G.CUR_COL]),
        int(g[G.ROOM_TYPE]),
    )


def format_rule_reason(code: str, en: bool) -> str:
    if not code:
        return ""
    if code in _RULE_REASON_TEXT:
        zh_t, en_t = _RULE_REASON_TEXT[code]
        return en_t if en else zh_t
    if code.startswith("ux_guard:"):
        base = code.split(":", 2)[:2]
        key = ":".join(base)
        if key in _RULE_REASON_TEXT:
            zh_t, en_t = _RULE_REASON_TEXT[key]
            return en_t if en else zh_t
    return f"Rule restriction ({code})" if en else f"规则限制（{code}）"


def extract_action_identities(
    frame: Frame,
    vocab: Any,
    action_labels: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Build canonical per-row action identities for same-frame & cross-frame alignment."""
    acts = frame.table(Table.ACTIONS)
    cards = frame.table(Table.CARDS)
    opts = frame.table(Table.OPTIONS)
    pots = frame.table(Table.POTIONS)

    # First pass: collect raw descriptors so duplicate cards get deterministic copy ordinals.
    prelim: list[dict[str, Any]] = []
    take_positions: dict[tuple[str, int, str], list[tuple[int, int]]] = {}
    take_pos_counts: Counter[tuple[str, int, str, int]] = Counter()

    for row in range(len(acts)):
        verb = int(acts[row, ActionCol.VERB])
        src_table = int(acts[row, ActionCol.SRC_TABLE])
        src_row = int(acts[row, ActionCol.SRC_ROW])
        tgt_row = int(acts[row, ActionCol.TGT_ROW])
        aux = int(acts[row, ActionCol.AUX])
        verb_name = Verb(verb).name if verb in Verb._value2member_map_ else str(verb)
        label = action_labels[row] if (action_labels is not None and row < len(action_labels)) else ""

        item: dict[str, Any] = {
            "row": row,
            "verb": verb,
            "verb_name": verb_name,
            "src_table": src_table,
            "src_row": src_row,
            "tgt_row": tgt_row,
            "aux": aux,
            "kind": "other",
            "card_id": "",
            "upgrade": 0,
            "enchantment": "",
            "offer_pos": -1,
            "copy_ordinal": 0,
            "option_key": "",
            "option_pos": -1,
            "potion_slot": -1,
            "potion_id": "",
            "label": label,
            "ambiguous_duplicate": False,
            "semantic_key": f"v{verb}:t{src_table}:r{src_row}:tr{tgt_row}:a{aux}",
        }

        if verb == int(Verb.PICK_OFFER_CARD) and src_table == int(Table.CARDS) and 0 <= src_row < len(cards):
            c = cards[src_row]
            cid = vocab.name("card", int(c[CardCol.CARD_ID]))
            upg = int(c[CardCol.UPGRADE_LEVEL])
            eid = int(c[CardCol.ENCHANT_ID])
            ench = vocab.name("enchantment", eid) if eid > 1 else ""
            pos = int(c[CardCol.POS])
            item.update(kind="take", card_id=cid, upgrade=upg, enchantment=ench, offer_pos=pos)
            take_positions.setdefault((cid, upg, ench), []).append((pos, row))
            take_pos_counts[(cid, upg, ench, pos)] += 1
        elif verb == int(Verb.SKIP):
            item.update(kind="skip", option_key="SKIP", semantic_key="alt:SKIP")
        elif verb == int(Verb.CHOOSE_OPTION) and src_table == int(Table.OPTIONS) and 0 <= src_row < len(opts):
            o = opts[src_row]
            okind = int(o[OptionCol.KIND])
            opos = int(o[OptionCol.POS])
            key_id = int(o[OptionCol.KEY_ID])
            if okind == int(OptionKind.CARD_REWARD_ALT):
                alt = vocab.name("card_reward_alt", key_id) if key_id > 1 else str(key_id)
                kind = alt.lower() if alt in ("SKIP", "REROLL", "SACRIFICE") else "alternative"
                item.update(kind=kind, option_key=alt, option_pos=opos,
                            semantic_key="alt:SKIP" if alt == "SKIP" else f"alt:{alt}:pos={opos}")
            else:
                item.update(kind="option", option_key=f"{okind}:{key_id}", option_pos=opos,
                            semantic_key=f"opt:{okind}:{key_id}:pos={opos}")
        elif verb == int(Verb.DISCARD_POTION) and src_table == int(Table.POTIONS) and 0 <= src_row < len(pots):
            p = pots[src_row]
            slot = int(p[PotionCol.SLOT])
            pid = vocab.name("potion", int(p[PotionCol.POTION_ID])) if int(p[PotionCol.POTION_ID]) > 1 else ""
            item.update(kind="discard_potion", potion_slot=slot, potion_id=pid,
                        semantic_key=f"discard_potion:slot={slot}:{pid}")

        prelim.append(item)

    # Assign deterministic copy_ordinal for take offers and flag duplicate-position collisions.
    for sig, pairs in take_positions.items():
        pairs.sort()
        cid, upg, ench = sig
        for ord_idx, (pos, row) in enumerate(pairs):
            it = prelim[row]
            it["copy_ordinal"] = ord_idx
            it["duplicate_count"] = len(pairs)
            if take_pos_counts[(cid, upg, ench, pos)] > 1:
                it["ambiguous_duplicate"] = True
                it["semantic_key"] = f"take:{cid}+{upg}:{ench}:pos={pos}:dup={ord_idx}"
            else:
                it["semantic_key"] = f"take:{cid}+{upg}:{ench}:pos={pos}"

    return prelim


def align_action_identities(
    base_ids: list[dict[str, Any]],
    probe_ids: list[dict[str, Any]],
    *,
    required_rows: list[int] | None = None,
    expected_key_overrides: dict[int, str] | None = None,
) -> tuple[dict[int, int] | None, dict[str, Any]]:
    """Map base action rows uniquely onto probe action rows by semantic identity.

    Refuses alignment (returns None) whenever any required row is missing,
    collides ambiguously, or carries an unresolved duplicate-position ambiguity.
    Separately flags ``candidate_set_changed`` when the offer/alternative set differs.
    """
    overrides = expected_key_overrides or {}
    req = list(range(len(base_ids))) if required_rows is None else list(required_rows)

    probe_by_key: dict[str, list[int]] = {}
    for p in probe_ids:
        probe_by_key.setdefault(p["semantic_key"], []).append(int(p["row"]))

    mapping: dict[int, int] = {}
    unaligned: list[int] = []
    ambiguous: list[int] = []
    for br in req:
        if not (0 <= br < len(base_ids)):
            unaligned.append(br)
            continue
        b_item = base_ids[br]
        if b_item.get("ambiguous_duplicate"):
            ambiguous.append(br)
            continue
        want_key = overrides.get(br, b_item["semantic_key"])
        matches = probe_by_key.get(want_key, [])
        if len(matches) == 1:
            pr = matches[0]
            if probe_ids[pr].get("ambiguous_duplicate"):
                ambiguous.append(br)
            else:
                mapping[br] = pr
        elif len(matches) > 1:
            ambiguous.append(br)
        else:
            unaligned.append(br)

    base_reward_keys = {
        overrides.get(i["row"], i["semantic_key"])
        for i in base_ids
        if i["kind"] in ("take", "skip", "reroll", "sacrifice", "alternative")
    }
    probe_reward_keys = {
        i["semantic_key"]
        for i in probe_ids
        if i["kind"] in ("take", "skip", "reroll", "sacrifice", "alternative")
    }
    candidate_set_changed = base_reward_keys != probe_reward_keys

    # Also enforce bijective mapping (no two base rows mapped to the same probe row).
    if len(set(mapping.values())) != len(mapping):
        return None, {
            "aligned": False,
            "reason": "non_bijective_alignment",
            "unaligned_rows": unaligned,
            "ambiguous_rows": ambiguous,
            "candidate_set_changed": candidate_set_changed,
        }

    if unaligned or ambiguous:
        return None, {
            "aligned": False,
            "reason": "ambiguous_action_identity" if ambiguous else "missing_action_identity",
            "unaligned_rows": unaligned,
            "ambiguous_rows": ambiguous,
            "candidate_set_changed": candidate_set_changed,
        }

    return mapping, {
        "aligned": True,
        "reason": "ok",
        "reordered": any(br != pr for br, pr in mapping.items()),
        "candidate_set_changed": candidate_set_changed,
    }


def collect_rule_reasons(pol_res: dict[str, Any], en: bool = False) -> dict[int, dict[str, str]]:
    """Build per-action-row restriction reasons from AdvisorEngine status without sentinel values."""
    status = pol_res.get("status") or {}
    out: dict[int, dict[str, str]] = {}
    cyc_reasons = status.get("cycle_ban_reasons") or {}
    for row_k, code in cyc_reasons.items():
        r = int(row_k)
        out[r] = {"source": "cycle_ban", "code": str(code), "text": format_rule_reason(str(code), en)}
    for b_row in status.get("banned_rows") or ():
        r = int(b_row)
        if r not in out:
            out[r] = {"source": "cycle_ban", "code": "cycle_ban", "text": format_rule_reason("cycle_ban", en)}
    ux_event = status.get("ux_guard_event") or pol_res.get("ux_guard_event")
    ux_reason = status.get("ux_guard_reason") or pol_res.get("ux_guard_reason")
    for b_row in status.get("ux_guard_banned_rows") or ():
        r = int(b_row)
        code = f"ux_guard:{ux_event}" if ux_event else "ux_guard"
        if ux_reason:
            code_full = f"{code}:{ux_reason}"
        else:
            code_full = code
        out[r] = {"source": "ux_guard", "code": code_full, "text": format_rule_reason(code, en)}
    return out


def verify_external_alignment(
    pol_res: dict[str, Any],
    frame_fingerprint: str,
    action_identities: list[dict[str, Any]],
    external_advisor: dict[str, Any] | None,
    *,
    prev_action_status: str,
    client_action_tracking: str,
    trackers_reset: bool,
    is_fresh_room: bool,
    reconnected: bool,
    en: bool,
) -> dict[str, Any]:
    """Classify local-vs-external alignment honestly. Never claim 'aligned' without frame verification."""
    ext = external_advisor if isinstance(external_advisor, dict) else {}
    ext_active = bool(ext.get("active", False))
    local_top = int(pol_res.get("top_action_idx", -1))
    local_legal = sorted(int(a["row"]) for a in (pol_res.get("actions") or ()) if not a.get("banned"))
    local_model_file = str(pol_res.get("model_file") or "")
    local_model_sha = str(pol_res.get("model_sha256") or "")

    # Action tracking status first (internal state fidelity).
    if reconnected:
        tracking = "reconnected"
    elif is_fresh_room:
        tracking = "fresh_room"
    elif prev_action_status == "recorded":
        tracking = "tracked_executed"
    elif prev_action_status == "banned_executed":
        tracking = "player_took_banned_action"
    elif prev_action_status == "out_of_range":
        tracking = "invalid_prev_action"
    elif client_action_tracking in ("untraceable", "ambiguous_duplicate", "screen_switch_untraceable"):
        tracking = client_action_tracking
    elif trackers_reset or prev_action_status == "missing":
        tracking = "untraceable"
    else:
        tracking = "fresh_room"

    # External Advisor verification path.
    if ext_active:
        ext_fp = ext.get("frame_fingerprint")
        ext_top = ext.get("top_action_idx")
        ext_cands = ext.get("candidates")
        ext_model_file = ext.get("model_file")
        ext_model_sha = ext.get("model_sha256")

        has_top = isinstance(ext_top, int) and not isinstance(ext_top, bool)
        has_fp = isinstance(ext_fp, str) and bool(ext_fp)

        if not has_top or not has_fp:
            return {
                "alignment": "same_weights_recompute",
                "alignment_label": "Same-weights recompute" if en else "同权重复算",
                "alignment_reason": "external_unobservable",
                "alignment_note": (
                    "External Advisor candidates are not frame-verifiable; recomputed locally with the same weights."
                    if en
                    else "外部 Advisor 逐帧候选不可观测，当前按同权重复算展示。"
                ),
                "action_tracking": tracking,
                "external_active": True,
                "external_conflict": False,
                "external_top_action_idx": ext_top if has_top else None,
            }

        if ext_fp != frame_fingerprint:
            return {
                "alignment": "same_weights_recompute",
                "alignment_label": "Same-weights recompute" if en else "同权重复算",
                "alignment_reason": "external_frame_mismatch",
                "alignment_note": (
                    "External Advisor frame fingerprint differs from the current observation; treated as local recompute."
                    if en
                    else "外部 Advisor 帧指纹与当前公开帧不一致，降级为同权重复算。"
                ),
                "action_tracking": tracking,
                "external_active": True,
                "external_conflict": False,
                "external_top_action_idx": ext_top,
            }

        # Same verified frame fingerprint: check model, candidate set, and top action!
        if ext_model_sha and local_model_sha and str(ext_model_sha).lower() != local_model_sha.lower():
            return {
                "alignment": "conflict",
                "alignment_label": "Top choice conflict" if en else "首选冲突",
                "alignment_reason": "external_model_sha_mismatch",
                "alignment_note": (
                    "External Advisor uses a different weight file than local Slot 1; stopped generating reasons."
                    if en
                    else "外部 Advisor 与本地权重不一致，已停止为外部推荐生成理由。"
                ),
                "action_tracking": tracking,
                "external_active": True,
                "external_conflict": True,
                "external_top_action_idx": ext_top,
            }
        if ext_model_file and local_model_file and str(ext_model_file) != local_model_file:
            return {
                "alignment": "conflict",
                "alignment_label": "Top choice conflict" if en else "首选冲突",
                "alignment_reason": "external_model_file_mismatch",
                "alignment_note": (
                    "External Advisor uses a different checkpoint; stopped generating reasons."
                    if en
                    else "外部 Advisor 使用了不同权重文件，已停止为外部推荐生成理由。"
                ),
                "action_tracking": tracking,
                "external_active": True,
                "external_conflict": True,
                "external_top_action_idx": ext_top,
            }

        if isinstance(ext_cands, list):
            ext_legal = sorted(
                int(c["action_idx"])
                for c in ext_cands
                if isinstance(c, dict) and isinstance(c.get("action_idx"), int) and not c.get("banned", False)
            )
            if ext_legal != local_legal:
                return {
                    "alignment": "conflict",
                    "alignment_label": "Top choice conflict" if en else "首选冲突",
                    "alignment_reason": "external_candidates_mismatch",
                    "alignment_note": (
                        "External Advisor legal candidates differ from local recompute; stopped generating reasons."
                        if en
                        else "外部 Advisor 与本地复算的合法候选集不一致，已停止为外部推荐生成理由。"
                    ),
                    "action_tracking": tracking,
                    "external_active": True,
                    "external_conflict": True,
                    "external_top_action_idx": ext_top,
                }
        else:
            # Candidate list missing -> cannot verify candidates frame-by-frame.
            if ext_top != local_top:
                return {
                    "alignment": "conflict",
                    "alignment_label": "Top choice conflict" if en else "首选冲突",
                    "alignment_reason": "external_top_conflict",
                    "alignment_note": (
                        "External Advisor top choice conflicts with local recompute; stopped generating reasons."
                        if en
                        else "外部 Advisor 与本地复算首选冲突，已停止为外部推荐生成理由。"
                    ),
                    "action_tracking": tracking,
                    "external_active": True,
                    "external_conflict": True,
                    "external_top_action_idx": ext_top,
                }
            return {
                "alignment": "same_weights_recompute",
                "alignment_label": "Same-weights recompute" if en else "同权重复算",
                "alignment_reason": "external_candidates_unverified",
                "alignment_note": (
                    "External Advisor candidate list not provided; cannot confirm full alignment."
                    if en
                    else "缺少外部 Advisor 候选列表，无法逐帧核对对齐，按同权重复算展示。"
                ),
                "action_tracking": tracking,
                "external_active": True,
                "external_conflict": False,
                "external_top_action_idx": ext_top,
            }

        if ext_top != local_top:
            return {
                "alignment": "conflict",
                "alignment_label": "Top choice conflict" if en else "首选冲突",
                "alignment_reason": "external_top_conflict",
                "alignment_note": (
                    "External Advisor top choice conflicts with local recompute; stopped generating reasons."
                    if en
                    else "外部 Advisor 与本地复算首选冲突，已停止为外部推荐生成理由。"
                ),
                "action_tracking": tracking,
                "external_active": True,
                "external_conflict": True,
                "external_top_action_idx": ext_top,
            }

        return {
            "alignment": "aligned",
            "alignment_label": "Aligned" if en else "已对齐",
            "alignment_reason": "frame_and_candidates_verified",
            "alignment_note": (
                "Verified frame fingerprint, legal candidates, and top choice against external Advisor."
                if en
                else "已逐帧核对外部 Advisor 的公开帧、合法候选与最终首选。"
            ),
            "action_tracking": tracking,
            "external_active": True,
            "external_conflict": False,
            "external_top_action_idx": ext_top,
        }

    # Standalone SpireLens Slot-1 (no external Advisor HUD active).
    if tracking in ("fresh_room", "tracked_executed"):
        return {
            "alignment": "local_policy",
            "alignment_label": "Local policy" if en else "本地策略",
            "alignment_reason": tracking,
            "alignment_note": (
                "Local Slot-1 policy with verified executed-action state."
                if en
                else "本地 Slot-1 策略（已按真实执行状态维护规则跟踪器）。"
            ),
            "action_tracking": tracking,
            "external_active": False,
            "external_conflict": False,
            "external_top_action_idx": None,
        }

    reason_text_zh = {
        "reconnected": "断线重连后缺少本房间前置执行记录，按同权重复算展示。",
        "player_took_banned_action": "玩家执行了规则屏蔽动作，已重置本房间跟踪器并按同权重复算展示。",
        "ambiguous_duplicate": "存在同名同位置重复选项，无法唯一追溯上一步，按同权重复算展示。",
        "screen_switch_untraceable": "同类界面连续切换未追溯到具体执行动作，按同权重复算展示。",
    }.get(tracking, "当前房间缺少可追溯的已执行动作上下文，按同权重复算展示。")
    reason_text_en = {
        "reconnected": "Reconnected mid-room without full executed-action history; showing same-weights recompute.",
        "player_took_banned_action": "A rule-masked action was executed; trackers reset to same-weights recompute.",
        "ambiguous_duplicate": "Duplicate action identity prevented unique previous-action tracking; showing same-weights recompute.",
        "screen_switch_untraceable": "Consecutive same-screen switch could not be uniquely traced; showing same-weights recompute.",
    }.get(tracking, "Missing traceable executed-action context in this room; showing same-weights recompute.")
    return {
        "alignment": "same_weights_recompute",
        "alignment_label": "Same-weights recompute" if en else "同权重复算",
        "alignment_reason": tracking,
        "alignment_note": reason_text_en if en else reason_text_zh,
        "action_tracking": tracking,
        "external_active": False,
        "external_conflict": False,
        "external_top_action_idx": None,
    }


def build_policy_audit(
    pol_res: dict[str, Any],
    frame_bytes: bytes,
    frame: Frame,
    vocab: Any,
    action_identities: list[dict[str, Any]],
    *,
    external_advisor: dict[str, Any] | None = None,
    client_action_tracking: str = "",
    is_fresh_room: bool = True,
    reconnected: bool = False,
    en: bool = False,
) -> dict[str, Any]:
    """Assemble strictly JSON-safe P0 audit record (no memory objects or underscore keys)."""
    fp = canonical_frame_fingerprint(frame_bytes)
    status = pol_res.get("status") or {}
    actions = pol_res.get("actions") or []
    rule_reasons = collect_rule_reasons(pol_res, en=en)

    legal_rows = sorted(int(a["row"]) for a in actions if not a.get("banned"))
    banned_rows = sorted(int(a["row"]) for a in actions if a.get("banned"))
    raw_top = int(pol_res.get("raw_top_row", pol_res.get("top_action_idx", -1)))
    post_cycle_top = int(pol_res.get("post_cycle_top_row", pol_res.get("top_action_idx", -1)))
    final_top = int(pol_res.get("final_top_row", pol_res.get("top_action_idx", -1)))
    rule_changed = bool(status.get("rule_changed_choice", final_top != raw_top))

    rule_change_text = ""
    if rule_changed:
        ux_ev = status.get("ux_guard_event") or pol_res.get("ux_guard_event")
        if status.get("ux_guard_changed_choice") and ux_ev:
            rule_change_text = format_rule_reason(f"ux_guard:{ux_ev}", en)
        elif raw_top in rule_reasons:
            rule_change_text = rule_reasons[raw_top]["text"]
        else:
            rule_change_text = "Rule masking changed the top choice" if en else "规则屏蔽改变了原始首选"

    align = verify_external_alignment(
        pol_res,
        fp,
        action_identities,
        external_advisor,
        prev_action_status=str(pol_res.get("prev_action_status", "none")),
        client_action_tracking=client_action_tracking,
        trackers_reset=bool(pol_res.get("trackers_reset", False)),
        is_fresh_room=is_fresh_room,
        reconnected=reconnected,
        en=en,
    )

    return {
        "model_file": str(pol_res.get("model_file") or ""),
        "model_sha256": str(pol_res.get("model_sha256") or ""),
        "model_version": pol_res.get("model_version"),
        "model_character": pol_res.get("model_character"),
        "vocab_hash": f"0x{int(frame.vocab_hash) & 0xFFFFFFFF:08x}",
        "catalog_hash": f"0x{int(frame.catalog_hash) & 0xFFFFFFFF:08x}",
        "reset_flags": int(pol_res.get("reset_flags", 0)),
        "protocol_n_tables": int(frame.header[int(H.N_TABLES)]),
        "frame_fingerprint": fp,
        "precision": str(pol_res.get("precision", "float32")),
        "device": str(pol_res.get("device", "")),
        "public_history": bool(pol_res.get("public_history", False)),
        "cycle_ban": bool(pol_res.get("cycle_ban", False)),
        "rules_mode": str(pol_res.get("rules_mode", "free")),
        "ux_guard_enabled": bool(pol_res.get("ux_guard_enabled", True)),
        "trackers_reset": bool(pol_res.get("trackers_reset", False)),
        "legal_rows": legal_rows,
        "banned_rows": banned_rows,
        "cycle_banned_rows": [int(r) for r in (status.get("banned_rows") or ())],
        "ux_guard_banned_rows": [int(r) for r in (status.get("ux_guard_banned_rows") or ())],
        "ux_guard_event": status.get("ux_guard_event"),
        "ux_guard_reason": status.get("ux_guard_reason"),
        "removal_rule": bool(status.get("removal_rule", False)),
        "rule_row": status.get("rule_row"),
        "raw_top_action_idx": raw_top,
        "post_cycle_top_action_idx": post_cycle_top,
        "final_top_action_idx": final_top,
        "rule_changed_choice": rule_changed,
        "rule_change_text": rule_change_text,
        "rule_reasons": {str(k): v for k, v in rule_reasons.items()},
        **align,
    }


def compute_action_gaps(
    actions: list[dict[str, Any]],
    identities: list[dict[str, Any]],
    *,
    top_action_idx: int,
    rule_reasons: dict[int, dict[str, str]] | None = None,
    en: bool = False,
) -> dict[str, Any]:
    """Compute exact raw logit gaps D(A,B), D(B,S), D(A,S) for all reward candidates.

    Never uses sentinel mask values (-1e9 / -inf) as score differences.
    Deduplicates when A == S or B == S, and omits S comparisons when no legal Skip exists.
    """
    reasons = rule_reasons or {}
    by_row = {int(a["row"]): a for a in actions}
    rank_pos: dict[int, int] = {}
    legal_pos = 0
    for a in actions:
        r = int(a["row"])
        if not a.get("banned"):
            legal_pos += 1
            rank_pos[r] = legal_pos

    top_a = by_row.get(top_action_idx)
    if top_a is None or top_a.get("banned"):
        return {
            "top_action_idx": top_action_idx,
            "skip_action_idx": None,
            "skip_banned": False,
            "skip_ban_reason": "",
            "a_is_skip": False,
            "d_a_s": None,
            "by_action": {},
        }

    z_a = float(top_a["logit"])
    p_a = float(top_a["prob"])

    # Locate SKIP action (either Verb.SKIP or CARD_REWARD_ALT:SKIP).
    skip_rows = [int(it["row"]) for it in identities if it["kind"] == "skip"]
    skip_idx: int | None = None
    skip_banned = False
    skip_ban_reason = ""
    if len(skip_rows) == 1:
        sr = skip_rows[0]
        sa = by_row.get(sr)
        if sa is not None:
            if sa.get("banned"):
                skip_banned = True
                skip_ban_reason = reasons.get(sr, {}).get("text") or ("Skip is restricted by rule" if en else "跳过被规则限制")
            else:
                skip_idx = sr

    z_s = float(by_row[skip_idx]["logit"]) if skip_idx is not None else None
    a_is_skip = skip_idx is not None and top_action_idx == skip_idx
    d_a_s = round(z_a - z_s, 5) if (z_s is not None and not a_is_skip and math.isfinite(z_a) and math.isfinite(z_s)) else None

    by_action: dict[str, dict[str, Any]] = {}
    for it in identities:
        row = int(it["row"])
        if it["kind"] not in ("take", "skip", "reroll", "sacrifice", "alternative"):
            continue
        act = by_row.get(row)
        if act is None:
            continue
        banned = bool(act.get("banned", False))
        z_b = float(act["logit"])
        p_b = float(act["prob"])
        if banned:
            reason_info = reasons.get(row) or {}
            by_action[str(row)] = {
                "action_idx": row,
                "kind": it["kind"],
                "label": it.get("label", ""),
                "banned": True,
                "ban_code": reason_info.get("code", "rule_masked"),
                "ban_reason": reason_info.get("text") or ("Restricted by rule" if en else "被规则屏蔽"),
                "rank": None,
                "share": 0.0,
                "raw_logit": round(z_b, 5) if math.isfinite(z_b) else None,
                "d_a_b": None,
                "d_b_s": None,
                "d_a_s": d_a_s,
                "is_top": False,
                "is_skip": (row in skip_rows),
                "a_is_skip": a_is_skip,
                "near_tie_with_a": False,
                "exact_tie_with_a": False,
            }
            continue

        is_top = (row == top_action_idx)
        is_skip = (skip_idx is not None and row == skip_idx)
        d_a_b = 0.0 if is_top else (round(z_a - z_b, 5) if (math.isfinite(z_a) and math.isfinite(z_b)) else None)
        d_b_s = (
            None
            if (z_s is None or is_skip or not (math.isfinite(z_b) and math.isfinite(z_s)))
            else round(z_b - z_s, 5)
        )
        near_tie = (not is_top) and (abs(p_a - p_b) < _NEAR_TIE_PROB or (d_a_b is not None and abs(d_a_b) < _NEAR_TIE_LOGIT))
        exact_tie = (not is_top) and (d_a_b is not None and abs(d_a_b) < 1e-6)
        by_action[str(row)] = {
            "action_idx": row,
            "kind": it["kind"],
            "label": it.get("label", ""),
            "banned": False,
            "ban_code": "",
            "ban_reason": "",
            "rank": rank_pos.get(row),
            "share": round(p_b, 6),
            "raw_logit": round(z_b, 5) if math.isfinite(z_b) else None,
            "d_a_b": d_a_b,
            "d_b_s": d_b_s,
            "d_a_s": d_a_s,
            "is_top": is_top,
            "is_skip": is_skip,
            "a_is_skip": a_is_skip,
            "near_tie_with_a": near_tie,
            "exact_tie_with_a": exact_tie,
        }

    return {
        "top_action_idx": top_action_idx,
        "skip_action_idx": skip_idx,
        "skip_banned": skip_banned,
        "skip_ban_reason": skip_ban_reason,
        "a_is_skip": a_is_skip,
        "d_a_s": d_a_s,
        "by_action": by_action,
    }


def classify_probe_outcome(
    *,
    a_base: int,
    b_base: int,
    s_base: int | None,
    top_after_base: int,
    z_a_base: float,
    z_b_base: float,
    z_s_base: float | None,
    z_a_after: float,
    z_b_after: float,
    z_s_after: float | None,
    rank_b_after: int | None,
    share_b_after: float,
) -> dict[str, Any]:
    """Compare probe raw logits against baseline for fixed (A, B, S) without overclaiming.

    Strictly distinguishes:
      - switched_to_b: B actually became #1
      - beat_a_third_won: B beat A (z_E(B) > z_E(A)), but a third action C took #1
      - third_overtook: C took #1 while B still trails A
      - closed_gap_no_switch: A stays #1 and D(A,B) narrowed
      - unchanged_or_widened: A stays #1 and D(A,B) stayed flat or widened
    """
    d_ab_0 = z_a_base - z_b_base
    d_ab_1 = z_a_after - z_b_after
    dd_ab = d_ab_1 - d_ab_0

    d_bs_0 = None if (z_s_base is None or s_base == b_base) else (z_b_base - z_s_base)
    d_bs_1 = None if (z_s_after is None or s_base == b_base) else (z_b_after - z_s_after)
    dd_bs = None if (d_bs_0 is None or d_bs_1 is None) else (d_bs_1 - d_bs_0)

    d_as_0 = None if (z_s_base is None or s_base == a_base) else (z_a_base - z_s_base)
    d_as_1 = None if (z_s_after is None or s_base == a_base) else (z_a_after - z_s_after)
    dd_as = None if (d_as_0 is None or d_as_1 is None) else (d_as_1 - d_as_0)

    if b_base == a_base:
        outcome = "stayed_top" if top_after_base == a_base else "lost_top"
    elif top_after_base == b_base:
        outcome = "switched_to_b"
    elif top_after_base != a_base and z_b_after > z_a_after:
        outcome = "beat_a_third_won"
    elif top_after_base != a_base:
        outcome = "third_overtook"
    elif dd_ab < -1e-4:
        outcome = "closed_gap_no_switch"
    else:
        outcome = "unchanged_or_widened"

    return {
        "outcome": outcome,
        "top_after_action_idx": top_after_base,
        "rank_b_after": rank_b_after,
        "share_b_after": round(float(share_b_after), 6),
        "d_a_b": round(d_ab_1, 5),
        "delta_d_a_b": round(dd_ab, 5),
        "d_b_s": round(d_bs_1, 5) if d_bs_1 is not None else None,
        "delta_d_b_s": round(dd_bs, 5) if dd_bs is not None else None,
        "d_a_s": round(d_as_1, 5) if d_as_1 is not None else None,
        "delta_d_a_s": round(dd_as, 5) if dd_as is not None else None,
    }


def format_share(share: float) -> str:
    if 0.0 < share < 0.00001:
        return "<0.001%"
    if 0.0 < share < 0.01:
        return f"{share:.3%}"
    return f"{share:.1%}"
