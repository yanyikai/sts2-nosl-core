"""Bounded, human-readable state renderer, legal-action formatter, and safe combat queue verifier.

Converts strict NoSL RefereeView JSON payloads into compact structured text
suitable for both LLMs and human audit, with zero hidden information leakage.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import re
from typing import Any


TAG_RE = re.compile(r"\[/?[a-zA-Z0-9_=#-]+\]")


def clean_text(text: Any, limit: int = 180) -> str:
    if text is None:
        return ""
    s = str(text).replace("\r\n", " ").replace("\n", " ")
    s = TAG_RE.sub("", s)
    s = " ".join(s.split())
    if len(s) > limit:
        return s[: limit - 3] + "..."
    return s


@dataclass(frozen=True)
class IndexedAction:
    choice_id: int
    action: str
    args: dict[str, Any]
    label: str
    choose: dict[str, Any] | None = None


def summarize_pile(cards: list[dict[str, Any]] | None) -> str:
    if not cards:
        return "(empty)"
    counts: Counter[str] = Counter()
    for card in cards:
        name = card.get("name") or str(card.get("id", "?")).removeprefix("CARD.")
        if card.get("upgraded"):
            name = f"{name}+"
        counts[name] += 1
    parts = [f"{name} x{n}" if n > 1 else name for name, n in sorted(counts.items())]
    return ", ".join(parts)


def format_powers(powers: list[dict[str, Any]] | None, include_desc: bool = False) -> str:
    if not powers:
        return "none"
    parts = []
    for p in powers:
        name = p.get("name") or str(p.get("id", "?")).removeprefix("POWER.")
        amt = p.get("display_amount") if p.get("display_amount") is not None else p.get("amount")
        entry = f"{name}({amt})" if amt is not None else name
        if include_desc and p.get("description"):
            entry += f": {clean_text(p['description'], 80)}"
        parts.append(entry)
    return "; ".join(parts)


def format_intents(enemy: dict[str, Any]) -> str:
    intents = enemy.get("intents") or []
    if not intents:
        return "Unknown/None"
    parts = []
    for it in intents:
        itype = str(it.get("type", "?"))
        dmg = it.get("damage")
        hits = it.get("hits")
        cards = it.get("card_count")
        if dmg is not None:
            if hits is not None and hits > 1:
                parts.append(f"{itype} {dmg}x{hits} (total {dmg * hits})")
            else:
                parts.append(f"{itype} {dmg}")
        elif cards is not None:
            parts.append(f"{itype} ({cards} cards)")
        else:
            parts.append(itype)
    return " + ".join(parts)


def summarize_map_paths(obs: dict[str, Any], horizon: int = 5) -> str:
    """Summarize reachable map graph from current_coord or choices (public info only)."""
    mp = obs.get("map")
    if not isinstance(mp, dict):
        return ""
    rows = mp.get("rows") or []
    nodes: dict[tuple[int, int], dict[str, Any]] = {}
    for row_list in rows:
        if not isinstance(row_list, list):
            continue
        for node in row_list:
            if isinstance(node, dict) and "col" in node and "row" in node:
                nodes[(int(node["col"]), int(node["row"]))] = node

    boss = mp.get("boss") or {}
    boss2 = mp.get("second_boss") or {}
    lines = []
    boss_str = boss.get("name") or boss.get("id") or "?"
    if boss2:
        boss2_str = boss2.get("name") or boss2.get("id") or "?"
        lines.append(f"Act Bosses (A10 Double Boss): 1st={boss_str}, 2nd={boss2_str}")
    else:
        lines.append(f"Act Boss: {boss_str}")

    if obs.get("decision") != "map_select":
        return "\n".join(lines)

    choices = obs.get("choices") or []
    for c in choices:
        coord = (int(c["col"]), int(c["row"]))
        ntype = c.get("type", "?")
        # BFS to compute reachable room-type counts within `horizon` steps and to Act end.
        visited = {coord}
        frontier = {coord}
        near_counts: Counter[str] = Counter()
        for depth in range(horizon):
            nxt: set[tuple[int, int]] = set()
            for cur in frontier:
                node = nodes.get(cur)
                if not node:
                    continue
                if depth > 0:
                    near_counts[str(node.get("type", "?"))] += 1
                for ch in node.get("children") or []:
                    ch_coord = (int(ch["col"]), int(ch["row"]))
                    if ch_coord not in visited:
                        visited.add(ch_coord)
                        nxt.add(ch_coord)
            frontier = nxt
            if not frontier:
                break
        # Full reachability to top of act for strategic elite/rest/shop bounds.
        all_seen = set(visited)
        q = list(frontier)
        while q:
            cur = q.pop()
            node = nodes.get(cur)
            if not node:
                continue
            for ch in node.get("children") or []:
                ch_coord = (int(ch["col"]), int(ch["row"]))
                if ch_coord not in all_seen:
                    all_seen.add(ch_coord)
                    q.append(ch_coord)
        total_counts = Counter(str(nodes[pos].get("type", "?")) for pos in all_seen if pos in nodes)
        near_str = ", ".join(f"{k}:{v}" for k, v in sorted(near_counts.items())) or "act end"
        tot_str = ", ".join(
            f"{k}:{total_counts[k]}"
            for k in ("Elite", "RestSite", "Shop", "Unknown", "Monster", "Treasure")
            if total_counts.get(k)
        )
        lines.append(
            f"  Branch ({coord[0]},{coord[1]}) [{ntype}] -> next {horizon} floors reachable: {{{near_str}}} | rest-of-act reachable nodes: {{{tot_str}}}"
        )
    return "\n".join(lines)


def build_indexed_actions(obs: dict[str, Any]) -> list[IndexedAction]:
    """Build deterministic numbered legal actions with human-readable labels."""
    decision = obs.get("decision", "")
    raw_legal = obs.get("legal_actions") or []

    hand_by_idx = {int(c["index"]): c for c in (obs.get("hand") or []) if "index" in c}
    enemy_by_idx = {int(e["index"]): e for e in (obs.get("enemies") or []) if "index" in e}
    potion_by_idx = {
        int(p.get("index", p.get("slot", i))): p
        for i, p in enumerate((obs.get("player") or {}).get("potions") or [])
    }
    option_by_idx = {int(o["index"]): o for o in (obs.get("options") or []) if "index" in o}
    card_by_idx = {int(c["index"]): c for c in (obs.get("cards") or []) if "index" in c}
    alt_by_idx = {int(a["index"]): a for a in (obs.get("alternatives") or []) if "index" in a}
    relic_by_idx = {int(r["index"]): r for r in (obs.get("relics") or []) if "index" in r}
    shop_pot_by_idx = {int(p["index"]): p for p in (obs.get("potions") or []) if "index" in p}
    reward_by_idx = {int(r["index"]): r for r in (obs.get("rewards") or []) if "index" in r}
    choice_map = {(int(c["col"]), int(c["row"])): c for c in (obs.get("choices") or []) if "col" in c}

    indexed: list[IndexedAction] = []
    for i, entry in enumerate(raw_legal):
        act = str(entry.get("action", ""))
        args = dict(entry.get("args") or {})
        choose = entry.get("choose")

        if act == "play_card":
            cidx = int(args["card_index"])
            card = hand_by_idx.get(cidx, {})
            cname = card.get("name") or str(card.get("id", cidx))
            if card.get("upgraded"):
                cname += "+"
            cost = card.get("cost", "?")
            if "target_index" in args:
                tidx = int(args["target_index"])
                en = enemy_by_idx.get(tidx, {})
                ename = en.get("name") or f"Enemy#{tidx}"
                label = f"Play [{cidx}] {cname} (cost {cost}) -> Target [{tidx}] {ename} (HP {en.get('hp','?')}, Blk {en.get('block',0)})"
            else:
                label = f"Play [{cidx}] {cname} (cost {cost})"
        elif act == "end_turn":
            label = "End Turn"
        elif act == "use_potion":
            pidx = int(args["potion_index"])
            pot = potion_by_idx.get(pidx, {})
            pname = pot.get("name") or pot.get("entry") or f"Potion#{pidx}"
            if "target_index" in args:
                tidx = int(args["target_index"])
                en = enemy_by_idx.get(tidx, {})
                label = f"Use Potion [{pidx}] {pname} -> Target [{tidx}] {en.get('name', tidx)}"
            else:
                label = f"Use Potion [{pidx}] {pname}"
        elif act == "discard_potion":
            pidx = int(args["potion_index"])
            pot = potion_by_idx.get(pidx, {})
            pname = pot.get("name") or pot.get("entry") or f"Potion#{pidx}"
            label = f"Discard Potion [{pidx}] {pname}"
        elif act == "select_map_node":
            coord = (int(args["col"]), int(args["row"]))
            ch = choice_map.get(coord, {})
            label = f"Move to ({coord[0]},{coord[1]}) [{ch.get('type', '?')}]"
        elif act == "choose_option":
            oidx = int(args["option_index"])
            opt = option_by_idx.get(oidx, {})
            title = opt.get("title") or opt.get("name") or opt.get("label") or opt.get("option_id") or f"Option {oidx}"
            desc = clean_text(opt.get("description"), 120)
            warn = " [WILL KILL PLAYER]" if opt.get("will_kill_player") else ""
            label = f"Choose [{oidx}] {title}{warn}" + (f" — {desc}" if desc else "")
        elif act == "select_card_reward":
            cidx = int(args["card_index"])
            card = card_by_idx.get(cidx, {})
            cname = card.get("name") or str(card.get("id", cidx))
            if card.get("upgraded"):
                cname += "+"
            label = f"Take Card [{cidx}] {cname} (cost {card.get('cost','?')}, {card.get('type','?')})"
        elif act == "card_reward_alternative":
            aidx = int(args["alternative_index"])
            alt = alt_by_idx.get(aidx, {})
            label = f"Alternative [{aidx}] {alt.get('name') or alt.get('id', aidx)}"
        elif act == "skip_card_reward":
            label = "Skip Card Reward"
        elif act == "buy_card":
            cidx = int(args["card_index"])
            card = card_by_idx.get(cidx, {})
            cname = card.get("name") or str(card.get("id", cidx))
            if card.get("upgraded"):
                cname += "+"
            label = f"Buy Card [{cidx}] {cname} ({card.get('cost','?')}g)"
        elif act == "buy_relic":
            ridx = int(args["relic_index"])
            rel = relic_by_idx.get(ridx, {})
            label = f"Buy Relic [{ridx}] {rel.get('name', ridx)} ({rel.get('cost','?')}g)"
        elif act == "buy_potion":
            pidx = int(args["potion_index"])
            pot = shop_pot_by_idx.get(pidx, {})
            label = f"Buy Potion [{pidx}] {pot.get('name', pidx)} ({pot.get('cost','?')}g)"
        elif act == "remove_card":
            label = f"Pay {obs.get('card_removal_cost', '?')}g to Remove a Card"
        elif act == "leave_room":
            label = "Leave Room"
        elif act == "take_reward":
            ridx = int(args["reward_index"])
            rw = reward_by_idx.get(ridx, {})
            label = f"Take Reward [{ridx}] {rw.get('type','?')}: {rw.get('name') or rw.get('amount') or rw.get('id','')}"
        elif act == "skip_reward":
            ridx = int(args["reward_index"])
            rw = reward_by_idx.get(ridx, {})
            label = f"Skip Reward [{ridx}] {rw.get('type','?')}: {rw.get('name') or rw.get('amount') or rw.get('id','')}"
        elif act == "proceed":
            label = "Proceed (leave remaining rewards)" if decision == "rewards" else "Proceed"
        elif act == "potion_swap":
            if "discard_slot" in args:
                slot = int(args["discard_slot"])
                pot = potion_by_idx.get(slot, {})
                label = f"Discard slot [{slot}] ({pot.get('name', slot)}) to take new potion"
            else:
                label = "Decline new potion (keep current belt)"
        elif act == "select_cards" and isinstance(choose, dict):
            label = (
                f"Select between {choose.get('min')} and {choose.get('max')} card index(es) "
                f"from {choose.get('from')} (return JSON field select_indices)"
            )
        elif act == "skip_select":
            label = "Skip/Cancel Card Selection"
        elif act == "select_bundle":
            label = f"Select Bundle [{args.get('bundle_index')}]"
        else:
            label = f"{act} {json.dumps(args, ensure_ascii=False)}" if args else act

        indexed.append(IndexedAction(i, act, args, label, choose=choose))
    return indexed


def auto_trivial_action(obs: dict[str, Any], indexed: list[IndexedAction], auto_gold: bool = True) -> tuple[str, dict[str, Any], str] | None:
    """Lossless deterministic advancement for forced single-choice or pure-gold reward steps."""
    if len(indexed) == 1 and indexed[0].choose is None:
        a = indexed[0]
        return a.action, a.args, "forced_single_action"

    if auto_gold and obs.get("decision") == "rewards":
        rewards = obs.get("rewards") or []
        for rw in rewards:
            rtype = str(rw.get("type", "")).lower()
            if rtype in ("gold", "stolen_gold"):
                ridx = int(rw["index"])
                for a in indexed:
                    if a.action == "take_reward" and a.args.get("reward_index") == ridx:
                        return a.action, a.args, "auto_take_gold"
        if not rewards:
            for a in indexed:
                if a.action == "proceed":
                    return a.action, a.args, "auto_empty_rewards_proceed"
    return None


def render_observation(
    obs: dict[str, Any],
    indexed: list[IndexedAction],
    *,
    run_notes: str = "",
    allow_turn_queue: bool = True,
    max_queue_len: int = 6,
) -> str:
    """Render a strict-NoSL bounded structured prompt block for the current decision."""
    decision = str(obs.get("decision", "unknown"))
    ctx = obs.get("context") or {}
    player = obs.get("player") or {}
    act = ctx.get("act", obs.get("act", "?"))
    act_name = ctx.get("act_name", obs.get("act_name", ""))
    floor = ctx.get("total_floor", ctx.get("floor", obs.get("floor", "?")))
    room_type = ctx.get("room_type", "")

    lines: list[str] = []
    lines.append(
        f"=== STS2 v0.114.0 A10 | {player.get('name', 'Ironclad')} | "
        f"Act {act} ({act_name}) Floor {floor} ({room_type}) | Screen: {decision} ==="
    )
    lines.append(
        f"Player: HP {player.get('hp','?')}/{player.get('max_hp','?')} | "
        f"Gold {player.get('gold','?')} | Deck {player.get('deck_size', len(player.get('deck') or []))} cards | "
        f"Potion Slots {player.get('potion_slots','?')}"
    )

    # Relics
    relics = player.get("relics") or []
    if relics:
        r_parts = []
        for r in relics:
            rname = r.get("name") or str(r.get("id", "?")).removeprefix("RELIC.")
            cnt = r.get("counter")
            cnt_s = f"[{cnt}]" if cnt is not None and cnt >= 0 else ""
            desc = clean_text(r.get("description"), 90)
            r_parts.append(f"{rname}{cnt_s}: {desc}" if desc else f"{rname}{cnt_s}")
        lines.append("Relics: " + " | ".join(r_parts))

    # Potions
    potions = player.get("potions") or []
    if potions:
        p_parts = []
        for p in potions:
            slot = p.get("index", p.get("slot", "?"))
            pname = p.get("name") or p.get("entry") or "?"
            pdesc = clean_text(p.get("description"), 90)
            p_parts.append(f"[{slot}] {pname}: {pdesc}" if pdesc else f"[{slot}] {pname}")
        lines.append("Potions: " + " | ".join(p_parts))
    else:
        lines.append("Potions: (none)")

    # Bosses & map summary
    map_summary = summarize_map_paths(obs, horizon=5)
    if map_summary:
        lines.append(map_summary)

    # Screen-specific body
    if decision == "combat_play":
        lines.append(
            f"\n--- COMBAT (Round {obs.get('round','?')}, Encounter: {obs.get('encounter_id','?')}) ---"
        )
        lines.append(
            f"Energy: {obs.get('energy','?')}/{obs.get('max_energy','?')} | "
            f"Player Block: {player.get('block', 0)} | "
            f"Player Powers: {format_powers(obs.get('player_powers'), include_desc=True)}"
        )
        lines.append("Enemies:")
        for e in obs.get("enemies") or []:
            lines.append(
                f"  [{e.get('index')}] {e.get('name', e.get('id','?'))}: "
                f"HP {e.get('hp','?')}/{e.get('max_hp','?')}, Block {e.get('block',0)} | "
                f"Intent: {format_intents(e)} | Powers: {format_powers(e.get('powers'), include_desc=True)}"
            )
        lines.append("Hand:")
        for c in obs.get("hand") or []:
            cname = (c.get("name") or str(c.get("id", "?"))) + ("+" if c.get("upgraded") else "")
            playable = "PLAYABLE" if c.get("can_play") else "unplayable"
            kw = f" [{', '.join(c['keywords'])}]" if c.get("keywords") else ""
            lines.append(
                f"  [{c.get('index')}] {cname} | Cost {c.get('cost','?')} | {c.get('type','?')} | "
                f"{playable}{kw} | {clean_text(c.get('description'), 140)}"
            )
        lines.append(
            f"Draw Pile ({obs.get('draw_pile_count', len(obs.get('draw_pile') or []))}, order hidden): "
            f"{summarize_pile(obs.get('draw_pile'))}"
        )
        lines.append(
            f"Discard Pile ({obs.get('discard_pile_count', len(obs.get('discard_pile') or []))}): "
            f"{summarize_pile(obs.get('discard_pile'))}"
        )
        if obs.get("exhaust_pile"):
            lines.append(
                f"Exhaust Pile ({obs.get('exhaust_pile_count', len(obs.get('exhaust_pile') or []))}): "
                f"{summarize_pile(obs.get('exhaust_pile'))}"
            )
    else:
        # Out-of-combat (or mid-combat card_select): include deck summary so macro choices are informed.
        lines.append(f"\nFull Deck ({len(player.get('deck') or [])} cards): {summarize_pile(player.get('deck'))}")
        if obs.get("combat") and isinstance(obs["combat"], dict):
            cb = obs["combat"]
            lines.append(
                f"[Embedded Combat] Round {cb.get('round','?')} | Energy {cb.get('energy','?')}/{cb.get('max_energy','?')} | "
                f"Hand: {summarize_pile(cb.get('hand'))}"
            )
        if decision == "event_choice":
            lines.append(f"\n--- EVENT: {obs.get('event_name', '?')} ---")
            if obs.get("description"):
                lines.append(clean_text(obs["description"], 300))
            for o in obs.get("options") or []:
                locked = " [LOCKED]" if o.get("is_locked") else ""
                lines.append(
                    f"  Option [{o.get('index')}] {o.get('title') or o.get('name') or o.get('option_id')}{locked}: "
                    f"{clean_text(o.get('description'), 180)}"
                )
        elif decision == "card_reward":
            lines.append("\n--- CARD REWARD ---")
            for c in obs.get("cards") or []:
                cname = (c.get("name") or str(c.get("id", "?"))) + ("+" if c.get("upgraded") else "")
                lines.append(
                    f"  Card [{c.get('index')}] {cname} | Cost {c.get('cost','?')} | {c.get('type','?')} ({c.get('rarity','?')}) | "
                    f"{clean_text(c.get('description'), 160)}"
                )
        elif decision == "card_select":
            lines.append(
                f"\n--- CARD SELECT (prompt={obs.get('prompt_key','')}, source={obs.get('source','')}, "
                f"pick {obs.get('min_select',1)}..{obs.get('max_select',1)}, cancelable={obs.get('cancelable',False)}) ---"
            )
            for c in obs.get("cards") or []:
                cname = (c.get("name") or str(c.get("id", "?"))) + ("+" if c.get("upgraded") else "")
                upg = ""
                if isinstance(c.get("after_upgrade"), dict):
                    au = c["after_upgrade"]
                    upg = f" => UPGRADE: cost {au.get('cost','?')}, {clean_text(au.get('description'), 100)}"
                lines.append(
                    f"  [{c.get('index')}] {cname} | Cost {c.get('cost','?')} | {clean_text(c.get('description'), 120)}{upg}"
                )
        elif decision == "shop":
            lines.append(f"\n--- SHOP (Gold={player.get('gold','?')}, Card Removal={obs.get('card_removal_cost','?')}g) ---")
            for c in obs.get("cards") or []:
                if c.get("is_stocked"):
                    cname = (c.get("name") or str(c.get("id", "?"))) + ("+" if c.get("upgraded") else "")
                    sale = " [SALE]" if c.get("on_sale") else ""
                    lines.append(
                        f"  Card [{c.get('index')}] {cname} ({c.get('cost','?')}g{sale}) | {clean_text(c.get('description'), 130)}"
                    )
            for r in obs.get("relics") or []:
                if r.get("is_stocked"):
                    lines.append(
                        f"  Relic [{r.get('index')}] {r.get('name','?')} ({r.get('cost','?')}g) | {clean_text(r.get('description'), 130)}"
                    )
            for p in obs.get("potions") or []:
                if p.get("is_stocked"):
                    lines.append(
                        f"  Potion [{p.get('index')}] {p.get('name','?')} ({p.get('cost','?')}g) | {clean_text(p.get('description'), 130)}"
                    )
        elif decision == "rest_site":
            lines.append("\n--- REST SITE ---")
            for o in obs.get("options") or []:
                dis = "" if o.get("is_enabled", True) else " [DISABLED]"
                lines.append(
                    f"  Option [{o.get('index')}] {o.get('title') or o.get('name') or o.get('option_id')}{dis}: "
                    f"{clean_text(o.get('description'), 140)}"
                )
        elif decision == "rewards":
            lines.append("\n--- REWARDS ---")
            for rw in obs.get("rewards") or []:
                lines.append(
                    f"  Reward [{rw.get('index')}] {rw.get('type','?')}: {rw.get('name') or rw.get('amount') or rw.get('id','')} "
                    f"{clean_text(rw.get('description'), 120)}"
                )
        elif decision == "potion_swap":
            lines.append(f"\n--- POTION BELT FULL: Incoming Potion = {obs.get('potion', '?')} ---")

    if run_notes:
        lines.append(f"\n--- YOUR BOUNDED RUN NOTES ---\n{clean_text(run_notes, 400)}")

    lines.append("\n--- LEGAL ACTIONS ---")
    for a in indexed:
        lines.append(f"  [{a.choice_id}] {a.label}")

    # Output format instruction
    has_card_select = any(a.choose is not None for a in indexed)
    lines.append("\n--- RESPONSE FORMAT (STRICT JSON ONLY) ---")
    if has_card_select:
        lines.append(
            'Return JSON: {"choice_id": <int>, "select_indices": [<int>, ...], "reason": "<brief>", "notes": "<optional <=250 chars>"}. '
            'If choosing skip_select, omit select_indices or pass [].'
        )
    elif decision == "combat_play" and allow_turn_queue:
        lines.append(
            f'Return JSON: {{"choice_id": <int>, "combat_queue": [{{"action": "play_card"|"use_potion"|"end_turn", "card_index": <int>, "target_index": <int>, "potion_index": <int>}}, ...], "reason": "<brief>", "notes": "<optional>"}}. '
            f'You MUST set "choice_id" for the immediate next legal action. Optionally provide "combat_queue" (1 to {max_queue_len} deterministic steps starting with that same first action) using the CURRENT hand indices shown above (do NOT manually adjust card_index for shifts; the referee remaps indices and immediately aborts the queue on draw/random/enemy changes).'
        )
    else:
        lines.append(
            'Return JSON: {"choice_id": <int>, "reason": "<brief>", "notes": "<optional <=250 chars>"}.'
        )
    return "\n".join(lines)


def combat_snapshot_signature(obs: dict[str, Any]) -> dict[str, Any]:
    """Capture visible hand & enemy structure to detect random/draw/death interrupts for action queues."""
    return {
        "decision": obs.get("decision"),
        "round": obs.get("round"),
        "draw_pile_count": obs.get("draw_pile_count"),
        "hand_ids": [(c.get("index"), c.get("id"), c.get("upgraded"), c.get("cost")) for c in (obs.get("hand") or [])],
        "enemy_slots": [(e.get("index"), e.get("combat_id"), e.get("id")) for e in (obs.get("enemies") or [])],
    }


def can_continue_combat_queue(prev_sig: dict[str, Any], new_obs: dict[str, Any], played_action: str) -> tuple[bool, str]:
    """Return whether a deterministic combat queue may safely advance without re-querying the LLM."""
    if new_obs.get("decision") != "combat_play":
        return False, "left_combat_play"
    if played_action == "end_turn":
        return False, "turn_ended"
    new_sig = combat_snapshot_signature(new_obs)
    if new_sig["round"] != prev_sig["round"]:
        return False, "round_changed"
    if new_sig["draw_pile_count"] != prev_sig["draw_pile_count"]:
        return False, "draw_pile_changed"
    if new_sig["enemy_slots"] != prev_sig["enemy_slots"]:
        return False, "enemy_roster_changed"
    # Hand must strictly shrink by the played card (no newly drawn or generated cards).
    if played_action == "play_card" and len(new_sig["hand_ids"]) >= len(prev_sig["hand_ids"]):
        return False, "hand_did_not_shrink"
    return True, "ok"


def match_legal_command(
    obs: dict[str, Any],
    indexed: list[IndexedAction],
    action: str,
    args: dict[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    """Validate an action/args pair against the current legal_actions."""
    for item in indexed:
        if item.action != action:
            continue
        if item.choose is not None:
            continue
        if item.args == args:
            return item.action, item.args
    return None
