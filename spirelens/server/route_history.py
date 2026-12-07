"""Empirical, joint map outcomes. Never modifies route DP scores or policy preferences."""
from __future__ import annotations

import gzip
import json
import math
import zlib
from functools import lru_cache
from pathlib import Path

from spire.schema import ActionCol, G, Kind, MapNodeCol, SeatCol, Table, Verb
from spire.vocab import CHARACTERS


TABLE = Path(__file__).resolve().parents[1] / "models" / "route_history.json.gz"
NODES = {"Monster": "普通怪", "Elite": "精英", "Boss": "Boss", "Unknown": "问号",
         "Treasure": "宝箱", "RestSite": "火堆", "Shop": "商店", "Ancient": "先古"}
MIN_N, MIN_DOOR = 60, 40


@lru_cache(maxsize=1)
def _read(path, stamp, size):
    # The file can be replaced by a workshop update. Do not cache missing files.
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def _load(frame):
    st = TABLE.stat()
    data = _read(TABLE, st.st_mtime_ns, st.st_size)
    if (not isinstance(data, dict) or data.get("schema") != 1 or data.get("game") != "v0.114.0"
            or data.get("source") != "observed_next_node"
            or data.get("ascension") != 10 or data.get("vocab_hash") != (int(frame.vocab_hash) & 0xffffffff)
            or not isinstance(data.get("rows"), dict)
            or any(type(data.get(k)) is not int for k in ("min_n", "min_door"))):
        return None
    return data


def _context(frame, state, vocab):
    g = frame.gvals
    if (frame.kind != Kind.MAP or g[G.KIND] != Kind.MAP or g[G.IN_COMBAT] or state.get("post_boss_next_act")
            or vocab.game_version != "v0.114.0" or (vocab.hash & 0xffffffff) != (int(frame.vocab_hash) & 0xffffffff)
            or g[G.N_SEATS] != 1 or len(frame.table(Table.SEATS)) != 1
            or g[G.ASCENSION] != 10 or state.get("ascension") != 10
            or vocab.name("enum:GameMode", int(g[G.GAME_MODE])) != "Standard"):
        return None
    char = state["character"]
    act, floor = state["act_index"] + 1, state["act_floor"]
    stage = state["bosses_won"] - state["act_index"]
    hp, maximum = state["hp"], state["max_hp"]
    seat = frame.table(Table.SEATS)[0]
    if (char not in CHARACTERS or char != vocab.name("character", int(seat[SeatCol.CHARACTER_ID]))
            or (state["act_index"], floor, state["bosses_won"], hp, maximum) !=
               (g[G.ACT_INDEX], g[G.ACT_FLOOR], g[G.BOSSES_WON], seat[SeatCol.HP], seat[SeatCol.MAX_HP])
            or act not in (1, 2, 3) or floor < 0 or not 0 < hp <= maximum
            or (stage != 0 and (act != 3 or stage != 1))):
        return None
    return char, act, stage, floor // 4, min(3, hp * 4 // maximum), int(bool(state["potions"]))


def _node(frame, branch, vocab):
    """Reject the DP's synthetic adjacency fallback and any stale/reordered action."""
    actions, nodes = frame.table(Table.ACTIONS), frame.table(Table.MAP_NODES)
    ai = branch["action_idx"]
    if type(ai) is not int or not 0 <= ai < len(actions):
        return None
    action = actions[ai]
    i = int(action[ActionCol.SRC_ROW])
    if (action[ActionCol.VERB] != Verb.TRAVEL or action[ActionCol.SRC_TABLE] != Table.MAP_NODES
            or action[ActionCol.SEAT] != 0 or not 0 <= i < len(nodes)):
        return None
    node = nodes[i]
    point = vocab.name("enum:MapPointType", int(node[MapNodeCol.POINT_TYPE]))
    if (point not in NODES or branch["point_type"] != point.upper()
            or node[MapNodeCol.ROW] != branch["node_row"] or node[MapNodeCol.COL] != branch["node_col"]):
        return None
    return point


def _rates(row, data):
    if not isinstance(row, dict) or not all(type(row.get(k)) is int for k in
            ("n", "reach", "clear", "hp_n", "hp_lo", "hp_med", "hp_hi")):
        return None
    n, reach, clear = row["n"], row["reach"], row["clear"]
    if (n < max(MIN_N, data["min_n"]) or not 0 <= clear <= reach <= n
            or not max(MIN_DOOR, data["min_door"]) <= row["hp_n"] <= reach
            or not 0 < row["hp_lo"] <= row["hp_med"] <= row["hp_hi"]):
        return None
    # All three rates come from this one cohort. In particular, the unconditional
    # clear rate is the direct count, not a product of independent predictions.
    out = {k: row[k] for k in ("n", "reach", "clear", "hp_n", "hp_lo", "hp_med", "hp_hi")}
    for tag, rate in (("reach", reach/n), ("after", clear/reach), ("clear", clear/n)):
        ci = row.get(tag + "_ci")
        if (not isinstance(ci, list) or len(ci) != 2
                or not all(type(x) in (float, int) and math.isfinite(x) for x in ci)
                or not 0 <= ci[0] <= ci[1] <= 1 or rate < ci[0] - .0001 or rate > ci[1] + .0001):
            return None
        out[tag + "_rate"] = round(rate, 6)
        out[tag + "_ci"] = ci.copy()
    return out


def _lookup(context, point, data, en):
    char, act, stage, band, hp, pots = context
    for level, (life, belt) in enumerate(((hp, pots), (hp, "*"), ("L" if hp < 2 else "H", "*"), ("*", "*"))):
        key = f"{char}|{act}|{stage}|{point}|{band}|{life}|{belt}"
        stats = _rates(data["rows"].get(key), data)
        if stats:
            break
    else:
        return {"status": "sparse", "line": "Too few comparable runs." if en else "同类历史样本不足。"}

    hp_band = ("<25%", "25–<50%", "50–<75%", "75–100%")[hp]
    half = "<50%" if hp < 2 else "≥50%"
    if en:
        conditions = (f"{hp_band} HP, " + ("with potions" if pots else "no potions"),
                      f"{hp_band} HP, any belt", f"broader HP range {half}, any belt", "any HP and belt")[level]
        match = f"Act {act}, floors {band*4}–{band*4+3}, {point} · {conditions}"
    else:
        conditions = (f"血量 {hp_band}，" + ("有药" if pots else "无药"),
                      f"血量 {hp_band}，不限药水", f"放宽到血量 {half}，不限药水", "不限血量和药水")[level]
        match = f"第{act}幕 {band*4}–{band*4+3} 层，{NODES[point]} · {conditions}"
    n, reach, clear = stats["n"], stats["reach"], stats["clear"]
    door = ("second Boss" if stage else "next Boss") if en else ("第二个 Boss" if stage else "下个 Boss")
    hp = f"{stats['hp_lo']}/{stats['hp_med']}/{stats['hp_hi']}"

    def interval(tag):
        lo, hi = stats[tag + "_ci"]
        return f"{lo:.1%}–{hi:.1%}"

    if en:
        line = f"Historical act clears {clear}/{n} ({clear/n:.1%})"
        detail = (f"Reached {door} {reach}/{n} ({reach/n:.1%}) · Cleared act if reached {clear}/{reach} ({clear/reach:.1%})\n"
                  f"First-turn HP P20/50/80 {hp} (n={stats['hp_n']})\n"
                  f"95% Wilson intervals · Reach {interval('reach')} · If reached {interval('after')} · Act {interval('clear')}")
    else:
        line = f"历史过幕 {clear}/{n} 局（{clear/n:.1%}）"
        detail = (f"到达{door} {reach}/{n}（{reach/n:.1%}）· 抵达后过幕 {clear}/{reach}（{clear/reach:.1%}）\n"
                  f"首回合血量 P20/50/80 为 {hp}（{stats['hp_n']} 局）\n"
                  f"95% Wilson 区间 · 抵达 {interval('reach')} · 抵达后 {interval('after')} · 过幕 {interval('clear')}")
    return dict(status="ok", key=key, match_level=level, match=match, line=line, detail=detail, **stats)


def with_route_history(frame, state, map_routes, lang, vocab):
    """Decorate only legal, visible travel options. Keep the cached map and its scores intact."""
    en = (lang or "zh").lower().startswith("en")
    unavailable = "Route history unavailable." if en else "路线历史对照不可用。"
    if not map_routes or not map_routes.get("is_map_decision") or not map_routes.get("branches"):
        return map_routes
    result = dict(map_routes, branches=[dict(b) for b in map_routes["branches"]])
    context = None
    try:
        context = _context(frame, state, vocab)
        data = _load(frame) if context else None
    except (OSError, EOFError, zlib.error, TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError):
        data = None
    matched = set()
    for branch in result["branches"]:
        history = {"status": "unavailable", "line": unavailable}
        if data is not None:
            try:
                point = _node(frame, branch, vocab)
                if point:
                    history = _lookup(context, point, data, en)
                if history["status"] == "ok":
                    matched.add(history["key"])
            except (KeyError, TypeError, ValueError, IndexError, AttributeError, ArithmeticError):
                pass
        branch["history"] = history
    scope = ("Same character, act, floor band and next node type. Each run counts once per group. "
             "Later forks and decks vary. Historical association only, not a causal effect or your odds."
             if en else "同职业、同幕、同层段和同类下一节点，每组每局只计一次。后续分叉和牌组不同，历史关联不能证明因果，也不是本局胜率。")
    if context and context[1] == 3:
        scope += (" Act clear requires both bosses." if en else " 第三幕须击败双 Boss 才算过幕。")
    result["history"] = dict(groups=len(matched), scope=scope if matched else (
        ("Too few comparable runs." if en else "同类历史样本不足。") if data is not None else unavailable))
    return result
