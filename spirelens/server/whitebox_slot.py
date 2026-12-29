"""Slot 3 White-Box Interpretability Runtime Manager for SpireLens v4.x (T14 Base Shell & SHA-256 Gate).

Design invariants:
  1. Zero third-party SpireNet weights redistributed (``contains_third_party_spirenet_weights == False``).
  2. Pure read-only teaching advisor (``affects_gameplay == False``).
  3. Zero extra Transformer trunk forward passes: hooks ``h_final[:, 0]`` (input to ``net.act_ctx``,
     after ``out_norm``, ``mech_post_delta``, ``plan_post_emb``, and ``fc1_post_tok``), ``refs_3d`` /
     ``act_refs_out`` (around ``net.act_refs``), and ``a_final`` (input to ``net.act_score``) during
     Slot 1's single primary forward pass (< 1 ms overhead), ignoring any secondary UXGuard pre-inferences.
  4. Strict SHA-256 gate: activates ONLY when Slot 1 is mounted AND ``slot1_sha256`` matches the active
     character's ``target_slot1_sha256`` in ``models/whitebox/manifest_sha256.json`` AND all 9 on-disk
     Slot-3 accessory files for that character pass SHA-256 verification.
  5. 100% silent fallback: when Slot 1 is unmounted (Pure-Coach Mode), mismatched/updated, or Slot-3
     files are absent/corrupt, returns a clean dormant status dict with zero exceptions.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import time
from typing import Any, Callable, Iterator

import numpy as np
import torch

from spire.proto import check_frame, fnv1a32, parse_frame
from spire.schema import (
    ActionCol,
    DATA_OFFSET,
    DIR_STRIDE,
    G,
    H,
    ItemZone,
    Kind,
    MapEdgeCol,
    MapNodeCol,
    MapNodeFlag,
    MapNodeState,
    N_COLS,
    N_TABLES,
    OptionCol,
    OptionFlag,
    OptionKind,
    PUB_MAP_NODE_ODDS_TABLE,
    PubMapNodeOddsCol,
    ROUTE_N_COLS,
    ROUTE_TABLE,
    RefCategory,
    RefCol,
    RelicCol,
    Table,
    Verb,
    WORD,
)


_T_ACTIONS = int(Table.ACTIONS)
_T_MAP_NODES = int(Table.MAP_NODES)
_AC_VERB = int(ActionCol.VERB)
_AC_SRC_TABLE = int(ActionCol.SRC_TABLE)
_AC_SRC_ROW = int(ActionCol.SRC_ROW)
_V_TRAVEL = int(Verb.TRAVEL)
_MN_POINT_TYPE = int(MapNodeCol.POINT_TYPE)
_MN_STATE = int(MapNodeCol.STATE)
_MNS_REACHABLE = int(MapNodeState.REACHABLE)
_PMNO_OWNER = int(PubMapNodeOddsCol.OWNER_MAP_NODE_ROW)
_PMNO_MON = int(PubMapNodeOddsCol.PROB_MONSTER)
_PMNO_ELI = int(PubMapNodeOddsCol.PROB_ELITE)
_PMNO_TRE = int(PubMapNodeOddsCol.PROB_TREASURE)
_PMNO_SHP = int(PubMapNodeOddsCol.PROB_SHOP)
_PMNO_EVT = int(PubMapNodeOddsCol.PROB_EVENT)


_MIN_PUZZLE_SYNERGY_LIFT = 0.30
_COLD_ID_PREMIUM_THRESHOLD = -1.00
_COLD_SYNERGY_UNLOCK_THRESHOLD = 0.45

# Exact 8-point Gauss-Legendre quadrature nodes and weights on [0, 1] (symmetric: n[i] + n[7-i] == 1.0)
_GL8_NODES_01 = np.array(
    [
        0.019855071751231884,
        0.10166676129318663,
        0.2372337950418355,
        0.4082826787521751,
        0.5917173212478249,
        0.7627662049581645,
        0.8983332387068134,
        0.9801449282487681,
    ],
    dtype=np.float64,
)
_GL8_WEIGHTS_01 = np.array(
    [
        0.05061426814518813,
        0.11119051722668723,
        0.15685332293894364,
        0.181341891689181,
        0.181341891689181,
        0.15685332293894364,
        0.11119051722668723,
        0.05061426814518813,
    ],
    dtype=np.float64,
)
_PERSONA_CANONICAL_ORDER: tuple[str, ...] = (
    "balanced_v22",
    "cautious_survival",
    "archetype_specialist",
    "blindspot_guarded",
)

# Canonical v1 44-column concept order from t06_train_pcbm_head.py (14 syn + 19 short + 11 long)
DEFAULT_V1_CONCEPT_NAMES_44: tuple[str, ...] = (
    # synergy_mech [0:14]
    "hard_delta_deck_size",
    "hard_delta_avg_cost",
    "hard_delta_n_aoe",
    "hard_delta_n_power",
    "hard_delta_n_upgraded",
    "hard_delta_synergy_links",
    "hard_delta_copies_owned",
    "hard_ev_delta_card_gain_rem",
    "hard_ev_delta_upg_trans",
    "hard_ev_delta_relic_pot",
    "hard_rest_delta_smith_val",
    "hard_choice_delta_stat_val",
    "d_id_prem",
    "d_prior",
    # short_term_risk [14:33]
    "hard_delta_hp_frac",
    "hard_delta_gold_norm",
    "hard_delta_p_t1_block",
    "hard_delta_p_t1_attack",
    "hard_delta_p_t1_brick2",
    "hard_map_delta_e_combats",
    "hard_map_delta_dist_rest",
    "hard_map_delta_pmno_monster",
    "hard_ev_delta_hp_effect",
    "hard_ev_delta_gold_effect",
    "hard_ev_delta_curse_risk",
    "hard_ev_delta_leave",
    "hard_rest_delta_eff_heal",
    "hard_shop_delta_afford_val",
    "soft_delta_act_weighted_risk",
    "soft_delta_top_elite_p_death",
    "soft_delta_top_elite_hp_loss",
    "soft_delta_5d_t1",
    "soft_delta_5d_sustain",
    # long_term_boss [33:44]
    "hard_map_delta_e_elites",
    "hard_map_delta_forced_elites",
    "hard_map_delta_e_rests",
    "hard_map_delta_e_shops",
    "soft_delta_boss_p_death",
    "soft_delta_boss_hp_loss",
    "soft_delta_act3_boss_pass",
    "soft_delta_5d_burst",
    "soft_delta_5d_endgame",
    "soft_map_delta_arrival_door_hp",
    "soft_map_delta_arrival_wipe_prob",
)

# W2-01: 12 orthogonal readable sub-clusters (4 per main bar; partition is exhaustive & disjoint within each bar)
PCBM_SUBCLUSTER_SPECS: tuple[dict[str, Any], ...] = (
    # Bar 0: synergy_mech (indices 0..3)
    {
        "idx": 0,
        "bar": "synergy_mech",
        "key": "syn_card_relic_resonance",
        "label_zh": "卡牌/遗物 1+1>2 配合",
        "label_en": "1+1>2 Card & Relic Synergy",
        "cols": frozenset({
            "hard_delta_synergy_links",
            "hard_ev_delta_relic_pot",
            "d_relic_id_prem",
            "d_card_relic_synergy",
            "d_held_relic_unlock",
        }),
    },
    {
        "idx": 1,
        "bar": "synergy_mech",
        "key": "syn_archetype_core",
        "label_zh": "单卡强度与构筑核心",
        "label_en": "Card Strength & Core Fit",
        "cols": frozenset({
            "hard_delta_n_aoe",
            "hard_delta_n_power",
            "hard_choice_delta_stat_val",
            "d_id_prem",
            "d_prior",
            "d_archetype_completion",
        }),
    },
    {
        "idx": 2,
        "bar": "synergy_mech",
        "key": "syn_deck_curve",
        "label_zh": "牌组精简与费用曲线",
        "label_en": "Deck Trim & Cost Curve",
        "cols": frozenset({
            "hard_delta_deck_size",
            "hard_delta_avg_cost",
            "hard_delta_copies_owned",
            "hard_ev_delta_card_gain_rem",
            "d_cost_curve_sat",
            "d_copy_diminishing",
        }),
    },
    {
        "idx": 3,
        "bar": "synergy_mech",
        "key": "syn_upgrade_smith",
        "label_zh": "升级/锻造收益",
        "label_en": "Upgrade & Smith Gain",
        "cols": frozenset({
            "hard_delta_n_upgraded",
            "hard_ev_delta_upg_trans",
            "hard_rest_delta_smith_val",
        }),
    },
    # Bar 1: short_term_risk (indices 4..7)
    {
        "idx": 4,
        "bar": "short_term_risk",
        "key": "short_t1_setup",
        "label_zh": "首抽启动与防卡手",
        "label_en": "Turn-1 Setup & Anti-Brick",
        "cols": frozenset({
            "hard_delta_p_t1_block",
            "hard_delta_p_t1_attack",
            "hard_delta_p_t1_brick2",
            "hard_ev_delta_curse_risk",
            "soft_delta_5d_t1",
        }),
    },
    {
        "idx": 5,
        "bar": "short_term_risk",
        "key": "short_elite_survival",
        "label_zh": "本幕精英防暴毙",
        "label_en": "Act Elite Survival",
        "cols": frozenset({
            "soft_delta_act_weighted_risk",
            "soft_delta_top_elite_p_death",
            "soft_delta_top_elite_hp_loss",
        }),
    },
    {
        "idx": 6,
        "bar": "short_term_risk",
        "key": "short_hp_sustain",
        "label_zh": "即时血线与火堆回血",
        "label_en": "HP Buffer & Rest Heal",
        "cols": frozenset({
            "hard_delta_hp_frac",
            "hard_ev_delta_hp_effect",
            "hard_rest_delta_eff_heal",
            "soft_delta_5d_sustain",
        }),
    },
    {
        "idx": 7,
        "bar": "short_term_risk",
        "key": "short_route_event_safety",
        "label_zh": "路线/问号短期避险",
        "label_en": "Route/Event Safety & Gold",
        "cols": frozenset({
            "hard_delta_gold_norm",
            "hard_map_delta_e_combats",
            "hard_map_delta_dist_rest",
            "hard_map_delta_pmno_monster",
            "hard_ev_delta_gold_effect",
            "hard_ev_delta_leave",
            "hard_shop_delta_afford_val",
        }),
    },
    # Bar 2: long_term_boss (indices 8..11)
    {
        "idx": 8,
        "bar": "long_term_boss",
        "key": "long_act_boss",
        "label_zh": "本幕 Boss 对局",
        "label_en": "Act Boss Matchup",
        "cols": frozenset({
            "soft_delta_boss_p_death",
            "soft_delta_boss_hp_loss",
            "soft_delta_5d_burst",
            "d_act_boss_counter",
            "d_boss_multi_hit_counter",
            "d_boss_aoe_counter",
            "d_boss_scaling_counter",
        }),
    },
    {
        "idx": 9,
        "bar": "long_term_boss",
        "key": "long_act3_ceiling",
        "label_zh": "第 3 幕双 Boss 上限",
        "label_en": "Act 3 Dual-Boss Ceiling",
        "cols": frozenset({
            "soft_delta_act3_boss_pass",
            "soft_delta_5d_endgame",
        }),
    },
    {
        "idx": 10,
        "bar": "long_term_boss",
        "key": "long_elite_dev_route",
        "label_zh": "精英遗物发育路线",
        "label_en": "Elite Relic & Shop/Rest Path",
        "cols": frozenset({
            "hard_map_delta_e_elites",
            "hard_map_delta_forced_elites",
            "hard_map_delta_e_rests",
            "hard_map_delta_e_shops",
        }),
    },
    {
        "idx": 11,
        "bar": "long_term_boss",
        "key": "long_door_hp_reserve",
        "label_zh": "见 Boss 前血量储备",
        "label_en": "Boss Door HP Reserve",
        "cols": frozenset({
            "soft_map_delta_arrival_door_hp",
            "soft_map_delta_arrival_wipe_prob",
        }),
    },
)
_BAR_TO_SUBCLUSTER_RANGE: dict[str, tuple[int, int]] = {
    "synergy_mech": (0, 4),
    "short_term_risk": (4, 8),
    "long_term_boss": (8, 12),
}
_SUBCLUSTER_META_ZH: list[dict[str, Any]] = [
    {"idx": int(sc["idx"]), "bar": sc["bar"], "key": sc["key"], "label": sc["label_zh"]}
    for sc in PCBM_SUBCLUSTER_SPECS
]
_SUBCLUSTER_META_EN: list[dict[str, Any]] = [
    {"idx": int(sc["idx"]), "bar": sc["bar"], "key": sc["key"], "label": sc["label_en"]}
    for sc in PCBM_SUBCLUSTER_SPECS
]
_SUBCLUSTER_KEYS: tuple[str, ...] = tuple(str(sc["key"]) for sc in PCBM_SUBCLUSTER_SPECS)
_SUBCLUSTER_KEY_TO_IDX: dict[str, int] = {str(sc["key"]): int(sc["idx"]) for sc in PCBM_SUBCLUSTER_SPECS}
_SUBCLUSTER_LABELS_ZH: tuple[str, ...] = tuple(str(sc["label_zh"]) for sc in PCBM_SUBCLUSTER_SPECS)
_SUBCLUSTER_LABELS_EN: tuple[str, ...] = tuple(str(sc["label_en"]) for sc in PCBM_SUBCLUSTER_SPECS)

# W2-02 / W2-05: Canonical 5x3 dual-dimension relic tag labels & deterministic catalog classifier
RELIC_EXCLUDED_SINGLEPLAYER_IDS: frozenset[str] = frozenset({
    "CIRCLET",
    "DEPRECATED_RELIC",
    "MASSIVE_SCROLL",
})
RELIC_SOURCE_TAG_LABELS: dict[str, tuple[str, str]] = {
    "ancient_boss": ("先古/Boss", "Ancient/Boss"),
    "shop_exclusive": ("商店专属", "Shop"),
    "regular_drop": ("常规掉落", "Regular"),
    "event_special": ("事件专属", "Event"),
    "starter": ("初始衍生", "Starter"),
}
RELIC_EVAL_MODE_LABELS: dict[str, tuple[str, str]] = {
    "aura_combat_deck": ("常驻光环", "Combat/Deck Aura"),
    "instant_on_pickup": ("拾取即刻", "Instant Pickup"),
    "macro_rule_economy": ("局外经济/路线", "Macro/Economy"),
}
_BBCODE_TAG_RE = re.compile(r"\[/?[a-zA-Z0-9_=#]+\]")
_MACRO_RELIC_TEXT_RE = re.compile(
    r"Rest Site|Merchant|\bShop\b|\bGold\b|\?\s*room|Unknown\s*room|card reward|"
    r"Elites? drop|Potions? always appear|Whenever you Rest|Whenever you add a|Whenever you enter a",
    re.IGNORECASE,
)
_COMBAT_RELIC_TEXT_RE = re.compile(
    r"start of (?:each|your|\d+\w*) (?:combat|turn)|end of your turn|"
    r"Whenever you (?:play|discard|Exhaust|draw|shuffle|lose HP in combat|apply|Dislodge)|"
    r"Whenever Osty|deal double damage|Block is not removed|persists across turns",
    re.IGNORECASE,
)
_EXPLICIT_MACRO_RELIC_IDS: frozenset[str] = frozenset({
    "JUZU_BRACELET",
    "TINY_CHEST",
    "MEMBERSHIP_CARD",
    "THE_COURIER",
    "SMILING_MASK",
    "MEAL_TICKET",
    "MAW_BANK",
    "GOLDEN_IDOL",
    "AMETHYST_AUBERGINE",
    "BOWLER_HAT",
    "DRAGON_FRUIT",
    "ECTOPLASM",
    "SOZU",
    "SHOVEL",
    "REGAL_PILLOW",
    "PEACE_PIPE",
    "GIRYA",
    "DREAM_CATCHER",
    "STONE_HUMIDIFIER",
    "TINY_MAILBOX",
    "ETERNAL_FEATHER",
    "VENERABLE_TEA_SET",
    "FAKE_VENERABLE_TEA_SET",
    "BLACK_STAR",
    "WHITE_STAR",
    "WHITE_BEAST_STATUE",
    "DRIFTWOOD",
    "DINGY_RUG",
    "WING_CHARM",
    "MOLTEN_EGG",
    "TOXIC_EGG",
    "FROZEN_EGG",
    "BOOK_OF_FIVE_RINGS",
    "BING_BONG",
    "WAR_HAMMER",
    "WONGOS_MYSTERY_TICKET",
    "SWORD_OF_STONE",
    "FUR_COAT",
    "SILKEN_TRESS",
})
# Ancient relics whose description starts with "Upon pickup, ..." AND also installs an ongoing combat/macro hook
_HYBRID_ONGOING_UPON_PICKUP_IDS: frozenset[str] = frozenset({
    "BIIIG_HUG",
    "FUR_COAT",
    "SILKEN_TRESS",
})
_RELIC_OFFER_SCREEN_KINDS: frozenset[str] = frozenset({
    "SHOP",
    "BUNDLE",
    "EVENT",
    "TREASURE",
    "REWARD",
})


def classify_relic_dual_tags(relic_id: str, relic_meta: dict[str, Any] | None) -> tuple[str, bool, str]:
    """Return ``(source_tag, is_class_exclusive, eval_mode_tag)`` per Section 3 dual-tag protocol."""
    rm = relic_meta or {}
    rarity = str(rm.get("rarity") or "")
    is_cls = rm.get("character") is not None and str(rm.get("character") or "") != ""
    if rarity == "Ancient":
        source_tag = "ancient_boss"
    elif rarity == "Shop":
        source_tag = "shop_exclusive"
    elif rarity == "Event":
        source_tag = "event_special"
    elif rarity == "Starter":
        source_tag = "starter"
    else:
        source_tag = "regular_drop"

    txt = _BBCODE_TAG_RE.sub("", str(rm.get("text") or "")).strip()
    is_pure_text_upon_pickup = (
        txt.lower().startswith("upon pickup")
        and relic_id not in _HYBRID_ONGOING_UPON_PICKUP_IDS
    )
    if bool(rm.get("has_upon_pickup_effect", False)) or is_pure_text_upon_pickup:
        eval_mode_tag = "instant_on_pickup"
    elif relic_id in _EXPLICIT_MACRO_RELIC_IDS:
        eval_mode_tag = "macro_rule_economy"
    else:
        if txt and _MACRO_RELIC_TEXT_RE.search(txt) and not _COMBAT_RELIC_TEXT_RE.search(txt):
            eval_mode_tag = "macro_rule_economy"
        else:
            eval_mode_tag = "aura_combat_deck"
    return source_tag, bool(is_cls), eval_mode_tag


def format_relic_source_label(source_tag: str, is_class_exclusive: bool, *, is_en: bool) -> str:
    zh, en = RELIC_SOURCE_TAG_LABELS.get(source_tag, ("常规掉落", "Regular"))
    base = en if is_en else zh
    if is_class_exclusive and source_tag == "regular_drop":
        return f"{base}·Class" if is_en else f"{base}·本职"
    return base


def format_relic_eval_mode_label(eval_mode_tag: str, *, is_en: bool) -> str:
    zh, en = RELIC_EVAL_MODE_LABELS.get(eval_mode_tag, ("常驻光环", "Combat/Deck Aura"))
    return en if is_en else zh


def _exact_gelu_np(x: np.ndarray) -> np.ndarray:
    """Fast tanh-accurate float32 GELU in pure NumPy (zero PyTorch tensor conversion overhead)."""
    xf = x.astype(np.float32, copy=False)
    q = np.float32(0.79788456) * (xf + np.float32(0.044715) * xf * xf * xf)
    return np.float32(0.5) * xf * (np.float32(1.0) + np.tanh(np.clip(q, np.float32(-15.0), np.float32(15.0))))


def _erf_gelu_f32_np(x: np.ndarray) -> np.ndarray:
    """Exact erf-based float32 GELU in pure NumPy (Abramowitz & Stegun 7.1.26, max err < 5e-7 vs torch.nn.functional.gelu)."""
    xf = x.astype(np.float32, copy=False)
    z = xf * np.float32(0.70710678)
    az = np.abs(z)
    t = np.float32(1.0) / (np.float32(1.0) + np.float32(0.3275911) * az)
    poly = (
        (
            (
                ((np.float32(1.061405429) * t - np.float32(1.453152027)) * t) + np.float32(1.421413741)
            )
            * t
            - np.float32(0.284496736)
        )
        * t
        + np.float32(0.254829592)
    ) * t
    erf_z = np.sign(z) * (np.float32(1.0) - poly * np.exp(-az * az))
    return np.float32(0.5) * xf * (np.float32(1.0) + erf_z)


def _i32_fnv(raw_b: bytes) -> int:
    h32 = fnv1a32(raw_b)
    return h32 - (1 << 32) if h32 >= (1 << 31) else h32


def recompute_map_route_table(mnodes: np.ndarray, medges: np.ndarray, vocab: Any) -> np.ndarray:
    """Bit-exact Python port of SpireHost ObsEncoder.Calc.cs::CalcRoute() (12-col Table 19 ROUTE)."""
    n = int(mnodes.shape[0])
    if n == 0:
        return np.zeros((0, ROUTE_N_COLS), dtype="<i4")

    c_rest = vocab.id("enum:MapPointType", "RestSite")
    c_shop = vocab.id("enum:MapPointType", "Shop")
    c_elite = vocab.id("enum:MapPointType", "Elite")
    c_monster = vocab.id("enum:MapPointType", "Monster")
    c_unk = vocab.id("enum:MapPointType", "Unknown")

    boss = -1
    second = -1
    r_type = [0] * n
    out_deg = [0] * n
    for i in range(n):
        fl = int(mnodes[i, MapNodeCol.FLAGS])
        if fl & int(MapNodeFlag.BOSS):
            if boss >= 0:
                raise ValueError("calc: two BOSS map nodes")
            boss = i
        if fl & int(MapNodeFlag.SECOND_BOSS):
            if second >= 0:
                raise ValueError("calc: two SECOND_BOSS map nodes")
            second = i
        r_type[i] = int(mnodes[i, MapNodeCol.POINT_TYPE])
    if boss < 0:
        raise ValueError("calc: no BOSS map node")

    children: list[list[int]] = [[] for _ in range(n)]
    boss_to_second = False
    for k in range(int(medges.shape[0])):
        u = int(medges[k, MapEdgeCol.FROM_NODE_ROW])
        v = int(medges[k, MapEdgeCol.TO_NODE_ROW])
        if not (0 <= u < n and 0 <= v < n):
            raise ValueError(f"calc: MAP_EDGES ({u}->{v}) outside {n} nodes")
        out_deg[u] += 1
        children[u].append(v)
        if u == boss and v == second:
            boss_to_second = True

    for i in range(n):
        if out_deg[i] == 0 and i != boss and i != second:
            children[i].append(boss)
        if i == boss and second >= 0 and not boss_to_second:
            children[i].append(second)

    color = [0] * n
    order: list[int] = []
    for root in range(n):
        if color[root] != 0:
            continue
        stack = [[root, 0]]
        color[root] = 1
        while stack:
            v, it_idx = stack[-1]
            if it_idx < len(children[v]):
                c = children[v][it_idx]
                stack[-1][1] += 1
                if color[c] == 1:
                    raise ValueError(f"calc: map graph cycle through {c}")
                if color[c] == 0:
                    color[c] = 1
                    stack.append([c, 0])
                continue
            color[v] = 2
            order.append(v)
            stack.pop()

    route_inf = 1_000_000_000
    r_boss = [route_inf] * n
    r_rest = [route_inf] * n
    r_shop = [route_inf] * n
    r_erest = [route_inf] * n
    r_frest = [route_inf] * n
    r_eboss = [route_inf] * n
    r_fboss = [route_inf] * n
    r_reach = [0] * n

    def _rplus(m_val: int, add: int) -> int:
        return route_inf if m_val >= route_inf else (m_val + add)

    def _rout(m_val: int) -> int:
        return -1 if m_val >= route_inf else m_val

    for v in order:
        tp = r_type[v]
        is_rest = tp == c_rest
        is_shop = tp == c_shop
        is_elite = tp == c_elite
        is_fight = is_elite or (tp == c_monster)
        mb = mr = ms = mer = mfr = meb = mfb = route_inf
        mask = 0
        for c in children[v]:
            if r_boss[c] < mb:
                mb = r_boss[c]
            if r_rest[c] < mr:
                mr = r_rest[c]
            if r_shop[c] < ms:
                ms = r_shop[c]
            if r_erest[c] < mer:
                mer = r_erest[c]
            if r_frest[c] < mfr:
                mfr = r_frest[c]
            if r_eboss[c] < meb:
                meb = r_eboss[c]
            if r_fboss[c] < mfb:
                mfb = r_fboss[c]
            mask |= r_reach[c]
        ev = 1 if is_elite else 0
        fv = 1 if is_fight else 0
        target = (v == boss) or (v == second)
        r_boss[v] = 0 if target else _rplus(mb, 1)
        r_eboss[v] = 0 if target else _rplus(meb, ev)
        r_fboss[v] = 0 if target else _rplus(mfb, fv)
        r_rest[v] = 0 if is_rest else _rplus(mr, 1)
        r_shop[v] = 0 if is_shop else _rplus(ms, 1)
        r_erest[v] = 0 if is_rest else _rplus(mer, ev)
        r_frest[v] = 0 if is_rest else _rplus(mfr, fv)
        r_reach[v] = mask | (1 << v)

    rest_mask = shop_mask = elite_mask = unk_mask = 0
    for i in range(n):
        if i == boss or i == second:
            continue
        bit = 1 << i
        tp = r_type[i]
        if tp == c_rest:
            rest_mask |= bit
        elif tp == c_shop:
            shop_mask |= bit
        elif tp == c_elite:
            elite_mask |= bit
        elif tp == c_unk:
            unk_mask |= bit

    rows_out: list[list[int]] = []
    for i in range(n):
        if int(mnodes[i, MapNodeCol.STATE]) != int(MapNodeState.REACHABLE):
            continue
        if r_boss[i] >= route_inf:
            raise ValueError(f"calc: BOSS unreachable from REACHABLE map node {i}")
        rm = r_reach[i]
        rows_out.append(
            [
                i,
                r_boss[i],
                _rout(r_rest[i]),
                _rout(r_shop[i]),
                _rout(r_erest[i]),
                _rout(r_frest[i]),
                r_eboss[i],
                r_fboss[i],
                (rm & rest_mask).bit_count(),
                (rm & shop_mask).bit_count(),
                (rm & elite_mask).bit_count(),
                (rm & unk_mask).bit_count(),
            ]
        )

    if not rows_out:
        return np.zeros((0, ROUTE_N_COLS), dtype="<i4")
    return np.asarray(rows_out, dtype="<i4")


def _pack_map_state_frame(
    orig_frame: Any,
    new_mnodes: np.ndarray,
    new_route: np.ndarray,
    new_pmno: np.ndarray,
) -> bytes:
    """Repack v1 tables + updated ROUTE (Table 19) & PUB_MAP_NODE_ODDS (Table 25) with full hash verification."""
    tables = [orig_frame.table(t).copy() for t in range(N_TABLES)]
    tables[int(Table.MAP_NODES)] = np.ascontiguousarray(new_mnodes, dtype="<i4")
    gvals = np.array(orig_frame.gvals, dtype="<i4", copy=True)

    v1_bytes: list[bytes] = []
    dir_arr = np.zeros((N_TABLES, DIR_STRIDE), dtype="<i4")
    cur_off = DATA_OFFSET
    for tid in range(N_TABLES):
        arr = np.ascontiguousarray(tables[tid], dtype="<i4")
        raw_b = arr.tobytes()
        dir_arr[tid, 0] = tid
        dir_arr[tid, 1] = arr.shape[0]
        dir_arr[tid, 2] = int(N_COLS[tid])
        dir_arr[tid, 3] = cur_off
        dir_arr[tid, 4] = _i32_fnv(raw_b)
        v1_bytes.append(raw_b)
        cur_off += len(raw_b)

    new_x0 = cur_off
    orig_hdr = np.array(orig_frame.header, dtype="<i4", copy=True)
    orig_hdr[int(H.FLAGS)] = int(orig_hdr[int(H.FLAGS)]) & ~4  # Clear FrameFlag.ELIDED on full repacked frame
    n_tab_total = int(orig_hdr[int(H.N_TABLES)])
    trailer_bytes = bytearray()

    if n_tab_total > N_TABLES:
        old_x0 = DATA_OFFSET + sum(
            int(r) * int(c) * WORD for r, c in zip(orig_frame.rows, N_COLS) if int(r) > 0
        )
        raw_payload = bytes(orig_frame.payload)
        pos = old_x0
        dir_sz = DIR_STRIDE * WORD
        while pos < len(raw_payload):
            tid, nr, nc, _off, _h = struct.unpack_from("<5i", raw_payload, pos)
            data_len = nr * nc * WORD
            new_off = new_x0 + len(trailer_bytes) + dir_sz
            if tid == ROUTE_TABLE:
                arr = (
                    np.zeros((0, nc), dtype="<i4")
                    if int(new_route.shape[0]) == 0
                    else np.ascontiguousarray(new_route, dtype="<i4")
                )
            elif tid == PUB_MAP_NODE_ODDS_TABLE:
                if int(new_pmno.shape[0]) == 0:
                    arr = np.zeros((0, nc), dtype="<i4")
                else:
                    arr = np.ascontiguousarray(new_pmno, dtype="<i4")
                    if arr.ndim == 2 and arr.shape[1] < nc:
                        pad = np.zeros((arr.shape[0], nc), dtype="<i4")
                        pad[:, : arr.shape[1]] = arr
                        arr = pad
            else:
                chunk = raw_payload[pos + dir_sz : pos + dir_sz + data_len]
                arr = (
                    np.frombuffer(chunk, dtype="<i4").reshape(nr, nc).copy()
                    if nr > 0
                    else np.zeros((0, nc), dtype="<i4")
                )
            raw_t = np.ascontiguousarray(arr, dtype="<i4").tobytes()
            trailer_bytes.extend(struct.pack("<5i", tid, arr.shape[0], nc, new_off, _i32_fnv(raw_t)))
            trailer_bytes.extend(raw_t)
            pos += dir_sz + data_len

    total_bytes = DATA_OFFSET + sum(len(b) for b in v1_bytes) + len(trailer_bytes)
    orig_hdr[int(H.FRAME_BYTES)] = total_bytes
    orig_hdr[int(H.N_ACTIONS)] = int(tables[int(Table.ACTIONS)].shape[0])

    out = bytearray()
    out.extend(orig_hdr.tobytes())
    out.extend(gvals.tobytes())
    out.extend(dir_arr.tobytes())
    for b in v1_bytes:
        out.extend(b)
    out.extend(trailer_bytes)
    raw = bytes(out)
    parsed = parse_frame(raw, verify_hashes=True)
    check_frame(parsed)
    return raw


def build_map_2state_expansion_frames(
    orig_frame: Any,
    all_unk_nodes: list[int],
    vocab: Any,
) -> tuple[bytes, bytes] | None:
    """Construct protocol-consistent (Monster, Event) expanded binary frames across all reachable Unknown nodes."""
    if not all_unk_nodes:
        return None
    mnodes0 = orig_frame.table(Table.MAP_NODES)
    medges0 = orig_frame.table(Table.MAP_EDGES)
    route0 = orig_frame.route
    pmno0 = orig_frame.pub_map_node_odds
    if route0 is None or pmno0 is None or len(mnodes0) == 0:
        return None
    try:
        re_rt0 = recompute_map_route_table(mnodes0, medges0, vocab)
        if not np.array_equal(re_rt0, route0):
            return None
        monster_pt_id = vocab.id("enum:MapPointType", "Monster")
        all_unk_set = set(all_unk_nodes)

        # Frame 1: Monster (symmetrically resolve all choice-floor Unknown nodes to Monster)
        mn_m = mnodes0.copy()
        for u_node in all_unk_nodes:
            mn_m[u_node, MapNodeCol.POINT_TYPE] = int(monster_pt_id)
        rt_m = recompute_map_route_table(mn_m, medges0, vocab)
        keep_mask = np.array(
            [int(pmno0[ri, PubMapNodeOddsCol.OWNER_MAP_NODE_ROW]) not in all_unk_set for ri in range(len(pmno0))],
            dtype=np.bool_,
        )
        pm_m = pmno0[keep_mask].copy()
        raw_monster = _pack_map_state_frame(orig_frame, mn_m, rt_m, pm_m)

        # Frame 2: Event (keep Unknown point type with PMNO = [0, 0, 0, 0, 10000] = 100% pure Event)
        mn_e = mnodes0.copy()
        rt_e = recompute_map_route_table(mn_e, medges0, vocab)
        pm_e = pmno0.copy()
        for ri in range(len(pm_e)):
            if int(pm_e[ri, PubMapNodeOddsCol.OWNER_MAP_NODE_ROW]) in all_unk_set:
                pm_e[ri, PubMapNodeOddsCol.PROB_MONSTER : PubMapNodeOddsCol.PROB_EVENT + 1] = [0, 0, 0, 0, 10000]
        raw_event = _pack_map_state_frame(orig_frame, mn_e, rt_e, pm_e)
        return raw_monster, raw_event
    except Exception:
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


@contextmanager
def capture_single_forward(net: Any, *, n_actions: int) -> Iterator[dict[str, Any]]:
    """Temporarily hook ``net`` during one ``OptionalPolicySlot.infer_single`` call.

    Captures ONLY the first completed forward pass (the primary frame's forward, never overwritten by
    ``UXGuard._preinfer_card_reward`` hypothetical follow-up forwards) and removes all hooks on exit.
    """
    box: dict[str, Any] = {
        "captured": False,
        "h_final_0": None,
        "act_ctx_out": None,
        "refs_3d": None,
        "act_refs_out": None,
        "a_final": None,
    }
    cur: dict[str, Any] = {}
    handles: list[Any] = []

    def _on_act_ctx(_mod: Any, inp: tuple[Any, ...], out: Any) -> None:
        if box["captured"] or not inp or not torch.is_tensor(inp[0]):
            return
        # Note: in SpireNet._forward, ``self.act_refs(refs)`` runs BEFORE ``self.act_ctx(h[:, 0])`` inside
        # ``P_act + self.act_refs(refs) + self.act_ctx(h[:, 0])``, so do NOT clear ``cur`` here!
        cur["h_final_0"] = inp[0][0].detach().float().cpu().numpy().copy()
        if torch.is_tensor(out):
            cur["act_ctx_out"] = out[0].detach().float().cpu().numpy().copy()

    def _on_act_refs(_mod: Any, inp: tuple[Any, ...], out: Any) -> None:
        if box["captured"] or not inp or not torch.is_tensor(inp[0]):
            return
        n_keep = max(1, int(n_actions))
        cur["refs_3d"] = inp[0][:n_keep].detach().float().cpu().numpy().copy()
        if torch.is_tensor(out):
            cur["act_refs_out"] = out[:n_keep].detach().float().cpu().numpy().copy()

    def _on_act_score_pre(_mod: Any, inp: tuple[Any, ...]) -> None:
        if box["captured"] or not inp or not torch.is_tensor(inp[0]):
            return
        n_keep = max(1, int(n_actions))
        af = inp[0][:n_keep].detach().float().cpu().numpy().copy()
        if "h_final_0" in cur and "act_refs_out" in cur:
            box["h_final_0"] = cur["h_final_0"]
            box["act_ctx_out"] = cur.get("act_ctx_out")
            box["refs_3d"] = cur.get("refs_3d")
            box["act_refs_out"] = cur["act_refs_out"]
            box["a_final"] = af
            box["captured"] = True
            cur.clear()

    try:
        if (
            net is not None
            and hasattr(net, "act_ctx")
            and hasattr(net, "act_refs")
            and hasattr(net, "act_score")
        ):
            handles.append(net.act_ctx.register_forward_hook(_on_act_ctx))
            handles.append(net.act_refs.register_forward_hook(_on_act_refs))
            handles.append(net.act_score.register_forward_pre_hook(_on_act_score_pre))
        yield box
    finally:
        for h in handles:
            try:
                h.remove()
            except Exception:
                pass


class WhiteboxSlot3Manager:
    """Thread-safe (caller-locked under SpireLensRuntime.lock) Slot-3 white-box accessory manager."""

    def __init__(self, whitebox_dir: str | Path | None) -> None:
        self.whitebox_dir: Path | None = Path(whitebox_dir).resolve() if whitebox_dir is not None else None
        self.manifest_path: Path | None = (
            self.whitebox_dir / "manifest_sha256.json" if self.whitebox_dir is not None else None
        )
        self.available: bool = False
        self.unavailable_reason: str = "manifest_missing"
        self.manifest: dict[str, Any] = {}
        self.manifest_sha256: str = ""
        self._role_bundles: dict[str, dict[str, Any]] = {}
        self._role_errors: dict[str, str] = {}
        self._net_head_cache: dict[str, dict[str, Any]] = {}
        self._loc_title_cache: dict[tuple[Any, ...], tuple[dict[str, str], dict[str, str]]] = {}
        self._unk_pt_id_cache: dict[int, int] = {}
        self._fast_loc_re: Any = None
        self._fast_loc_nl: Any = None
        self._fast_loc_cards: Any = None
        self._fast_loc_relics: Any = None
        self._fast_loc_glang: str = ""
        self._fast_loc_en: bool = False
        self._fast_loc_pair: tuple[dict[str, str], dict[str, str]] | None = None
        self._load_manifest()

    def _load_manifest(self) -> None:
        if self.manifest_path is None or not self.manifest_path.is_file():
            self.available = False
            self.unavailable_reason = "manifest_missing"
            return
        try:
            raw_bytes = self.manifest_path.read_bytes()
            mf = json.loads(raw_bytes.decode("utf-8"))
            if (
                not isinstance(mf, dict)
                or mf.get("schema") != "spirelens_slot3_manifest_v1"
                or mf.get("contains_third_party_spirenet_weights") is not False
                or mf.get("affects_gameplay") is not False
                or not isinstance(mf.get("by_role"), dict)
                or not isinstance(mf.get("files"), dict)
            ):
                self.available = False
                self.unavailable_reason = "invalid_manifest_contract"
                return
            self.manifest = mf
            self.manifest_sha256 = hashlib.sha256(raw_bytes).hexdigest().lower()
            self.available = True
            self.unavailable_reason = ""
        except Exception:
            self.available = False
            self.unavailable_reason = "manifest_parse_error"

    def supported_characters(self) -> list[str]:
        if not self.available:
            return []
        return sorted(str(k).upper() for k in self.manifest.get("by_role", {}).keys())

    def target_sha256_for_role(self, role: str) -> str:
        if not self.available:
            return ""
        info = (self.manifest.get("by_role") or {}).get(role.upper())
        if not isinstance(info, dict):
            return ""
        return str(info.get("target_slot1_sha256", "")).strip().lower()

    def _get_role_bundle(self, role: str) -> tuple[dict[str, Any] | None, str]:
        ch = role.upper()
        if ch in self._role_bundles:
            return self._role_bundles[ch], ""
        if ch in self._role_errors:
            return None, self._role_errors[ch]
        if not self.available or self.whitebox_dir is None:
            return None, self.unavailable_reason or "manifest_missing"

        role_meta = (self.manifest.get("by_role") or {}).get(ch)
        files_meta = self.manifest.get("files") or {}
        if not isinstance(role_meta, dict) or not isinstance(role_meta.get("assets"), dict):
            self._role_errors[ch] = "unsupported_character"
            return None, self._role_errors[ch]

        assets_cfg: dict[str, str] = role_meta["assets"]
        verified_paths: dict[str, Path] = {}
        for comp_key, fname in assets_cfg.items():
            f_entry = files_meta.get(fname)
            fpath = self.whitebox_dir / str(fname)
            if not isinstance(f_entry, dict) or not fpath.is_file():
                self._role_errors[ch] = f"missing_slot3_asset:{fname}"
                return None, self._role_errors[ch]
            expected_sha = str(f_entry.get("sha256", "")).strip().lower()
            expected_bytes = int(f_entry.get("bytes", -1))
            if fpath.stat().st_size != expected_bytes or _sha256_file(fpath) != expected_sha:
                self._role_errors[ch] = f"slot3_asset_sha256_mismatch:{fname}"
                return None, self._role_errors[ch]
            verified_paths[comp_key] = fpath

        try:
            with np.load(verified_paths["synergy_causal"], allow_pickle=False) as syn_z:
                synergy_data = {k: syn_z[k].copy() for k in syn_z.files}
            relic_synergy_data: dict[str, Any] | None = None
            if "relic_synergy_causal" in verified_paths:
                with np.load(verified_paths["relic_synergy_causal"], allow_pickle=False) as rel_z:
                    relic_synergy_data = {k: rel_z[k].copy() for k in rel_z.files}
            archetype_subspace_data: dict[str, Any] | None = None
            if "archetype_subspace" in verified_paths:
                with np.load(verified_paths["archetype_subspace"], allow_pickle=False) as arch_z:
                    archetype_subspace_data = {k: arch_z[k].copy() for k in arch_z.files}
            pc_head = torch.load(verified_paths["pc_head"], map_location="cpu", weights_only=True)
            sae_mod_dict = torch.load(verified_paths["sae_mod_dict"], map_location="cpu", weights_only=True)
            sae_named = json.loads(verified_paths["sae_named"].read_text(encoding="utf-8"))
            map_lora = torch.load(verified_paths["map_pmno_lora"], map_location="cpu", weights_only=True)
            combat_micro = torch.load(verified_paths["combat_micro"], map_location="cpu", weights_only=True)
            persona_presets = json.loads(verified_paths["persona_presets"].read_text(encoding="utf-8"))
        except Exception:
            self._role_errors[ch] = "slot3_asset_load_error"
            return None, self._role_errors[ch]

        def _decode_vocab_cat(v_raw_cat: Any) -> dict[int, str]:
            if isinstance(v_raw_cat, list):
                return {i: str(nm) for i, nm in enumerate(v_raw_cat) if nm is not None}
            if isinstance(v_raw_cat, dict):
                if "names" in v_raw_cat and isinstance(v_raw_cat["names"], list):
                    return {i: str(nm) for i, nm in enumerate(v_raw_cat["names"]) if nm is not None}
                if "entries" in v_raw_cat and isinstance(v_raw_cat["entries"], list):
                    return {i: str(nm) for i, nm in enumerate(v_raw_cat["entries"]) if nm is not None}
                if "id_to_name" in v_raw_cat:
                    id2n = v_raw_cat["id_to_name"]
                    return (
                        {i: str(nm) for i, nm in enumerate(id2n) if nm is not None}
                        if isinstance(id2n, list)
                        else {int(i): str(nm) for i, nm in id2n.items()}
                    )
                if "name_to_id" in v_raw_cat:
                    return {int(v): str(k) for k, v in v_raw_cat["name_to_id"].items()}
                if v_raw_cat:
                    _fk, fv = next(iter(v_raw_cat.items()))
                    return (
                        {int(v): str(k) for k, v in v_raw_cat.items()}
                        if isinstance(fv, int)
                        else {int(k): str(v) for k, v in v_raw_cat.items()}
                    )
            return {}

        cat_card_meta: dict[str, dict[str, Any]] = {}
        cat_relic_meta: dict[str, dict[str, Any]] = {}
        if self.whitebox_dir is not None:
            for cand_root in (self.whitebox_dir.parent, self.whitebox_dir.parent.parent):
                cat_p = cand_root / "vocab" / "catalog.json"
                vocab_p = cand_root / "vocab" / "vocab.json"
                if cat_p.is_file() and vocab_p.is_file():
                    try:
                        v_cats = json.loads(vocab_p.read_text(encoding="utf-8"))["categories"]
                        c_cats = json.loads(cat_p.read_text(encoding="utf-8"))["categories"]
                        id2c = _decode_vocab_cat(v_cats.get("card"))
                        for cid_s, levels in (c_cats.get("card") or {}).items():
                            cn = id2c.get(int(cid_s), "")
                            if cn and levels:
                                cat_card_meta[cn] = levels[0] if isinstance(levels, list) else levels
                        id2r = _decode_vocab_cat(v_cats.get("relic"))
                        for rid_s, r_obj in (c_cats.get("relic") or {}).items():
                            rn = id2r.get(int(rid_s), "")
                            if rn and r_obj:
                                cat_relic_meta[rn] = r_obj[0] if isinstance(r_obj, list) else r_obj
                        break
                    except Exception:
                        cat_card_meta = {}
                        cat_relic_meta = {}

        syn_names = [str(x) for x in synergy_data["card_names"]]
        syn_card_to_idx = {nm: idx for idx, nm in enumerate(syn_names)}
        syn_mat = synergy_data["synergy_matrix"].astype(np.float32, copy=False)
        syn_mat_T = np.ascontiguousarray(syn_mat.T)
        syn_160 = np.ascontiguousarray(np.vstack([syn_mat, syn_mat_T]), dtype=np.float32)
        syn_pair_gain = np.ascontiguousarray(np.maximum(0.0, syn_mat) + 0.5 * np.maximum(0.0, syn_mat_T))
        syn_signed_pair = np.ascontiguousarray(syn_mat + 0.5 * syn_mat_T)
        syn_partner_eff_rows: list[list[float]] = np.where(syn_mat >= -0.05, syn_signed_pair, 0.0).tolist()
        syn_eval_valid = np.asarray(synergy_data["eval_frame_counts"] > 0, dtype=np.bool_)
        orig_m = synergy_data["orig_margin_vs_skip"]
        pre_relic_vecs: dict[str, np.ndarray] = {}
        pre_relic_rows: dict[str, list[float]] = {}
        relic_causal_index: dict[str, dict[str, Any]] = {}

        # Populate default dual-tag catalog index for all reachable singleplayer relics of character `ch`
        for rid_cat, rmeta_cat in cat_relic_meta.items():
            if rid_cat in RELIC_EXCLUDED_SINGLEPLAYER_IDS or rid_cat.startswith("<"):
                continue
            r_char = rmeta_cat.get("character")
            if r_char is not None and str(r_char).upper() not in ("", ch):
                continue
            stag, is_cls, emode = classify_relic_dual_tags(rid_cat, rmeta_cat)
            relic_causal_index[rid_cat] = {
                "relic_id": rid_cat,
                "source_tag": stag,
                "is_class_exclusive": is_cls,
                "eval_mode_tag": emode,
                "is_instant_pickup": (emode == "instant_on_pickup"),
                "intrinsic_id_premium": 0.0,
                "offer_count": 0,
                "delta_pwin_logit": 0.0,
                "instant_net_gain": 0.0,
                "macro_turn_score": 0.0,
                "card_vec_rows": None,
                "has_true_causal": False,
            }

        if relic_synergy_data is not None and "relic_names" in relic_synergy_data and "card_relic_matrix" in relic_synergy_data:
            # W2-02 / W2-05: True weight-derived 80x273 card-relic synergy & dual-tag telemetry
            r_names_z = [str(x) for x in relic_synergy_data["relic_names"]]
            r_cnames_z = [str(x) for x in relic_synergy_data.get("card_names", syn_names)]
            cr_mat_raw = np.asarray(relic_synergy_data["card_relic_matrix"], dtype=np.float32)
            if r_cnames_z != syn_names and cr_mat_raw.shape[0] == len(r_cnames_z):
                rc_to_i = {nm: idx for idx, nm in enumerate(r_cnames_z)}
                aligned_cr = np.zeros((len(syn_names), len(r_names_z)), dtype=np.float32)
                for ci_s, cnm_s in enumerate(syn_names):
                    src_ci = rc_to_i.get(cnm_s, -1)
                    if src_ci >= 0:
                        aligned_cr[ci_s] = cr_mat_raw[src_ci]
                cr_mat = aligned_cr
            else:
                cr_mat = cr_mat_raw

            stags_z = [str(x) for x in relic_synergy_data["source_tags"]] if "source_tags" in relic_synergy_data else []
            cls_z = relic_synergy_data["is_class_exclusive"].tolist() if "is_class_exclusive" in relic_synergy_data else []
            emodes_z = [str(x) for x in relic_synergy_data["eval_mode_tags"]] if "eval_mode_tags" in relic_synergy_data else []
            inst_z = relic_synergy_data["is_instant_pickup"].tolist() if "is_instant_pickup" in relic_synergy_data else []
            id_prem_z = relic_synergy_data["learned_relic_id_premium"].tolist() if "learned_relic_id_premium" in relic_synergy_data else []
            off_cnt_z = relic_synergy_data["relic_offer_counts"].tolist() if "relic_offer_counts" in relic_synergy_data else []
            dpwin_z = relic_synergy_data["delta_pwin_logit"].tolist() if "delta_pwin_logit" in relic_synergy_data else []
            inst_gain_z = relic_synergy_data["instant_net_gain"].tolist() if "instant_net_gain" in relic_synergy_data else []
            macro_sc_z = relic_synergy_data["macro_turn_score"].tolist() if "macro_turn_score" in relic_synergy_data else []

            for ri_z, rid_z in enumerate(r_names_z):
                fb_stag, fb_cls, fb_emode = classify_relic_dual_tags(rid_z, cat_relic_meta.get(rid_z))
                stag_i = stags_z[ri_z] if ri_z < len(stags_z) and stags_z[ri_z] else fb_stag
                cls_i = bool(cls_z[ri_z]) if ri_z < len(cls_z) else fb_cls
                emode_i = emodes_z[ri_z] if ri_z < len(emodes_z) and emodes_z[ri_z] else fb_emode
                is_inst_i = bool(inst_z[ri_z]) if ri_z < len(inst_z) else (emode_i == "instant_on_pickup")
                col_vec = np.zeros(len(syn_names), dtype=np.float32) if is_inst_i else np.ascontiguousarray(cr_mat[:, ri_z], dtype=np.float32)
                col_list = col_vec.tolist()
                relic_causal_index[rid_z] = {
                    "relic_id": rid_z,
                    "source_tag": stag_i,
                    "is_class_exclusive": cls_i,
                    "eval_mode_tag": emode_i,
                    "is_instant_pickup": is_inst_i,
                    "intrinsic_id_premium": float(id_prem_z[ri_z]) if ri_z < len(id_prem_z) else 0.0,
                    "offer_count": int(off_cnt_z[ri_z]) if ri_z < len(off_cnt_z) else 0,
                    "delta_pwin_logit": float(dpwin_z[ri_z]) if ri_z < len(dpwin_z) else 0.0,
                    "instant_net_gain": float(inst_gain_z[ri_z]) if ri_z < len(inst_gain_z) else 0.0,
                    "macro_turn_score": float(macro_sc_z[ri_z]) if ri_z < len(macro_sc_z) else 0.0,
                    "card_vec_rows": col_list,
                    "has_true_causal": True,
                }
                if (not is_inst_i) and stag_i != "starter" and float(np.max(col_vec, initial=0.0)) > 0.02:
                    pre_relic_vecs[rid_z] = col_vec
                    pre_relic_rows[rid_z] = col_list

        # Precompile T06/W2-01 PCBM-h 12-subcluster & 3-bar linear CAV matrices (384, 12) + OrthogonalResidualMLP (< 0.2 ms)
        strategic_kinds = [str(k) for k in pc_head.get("strategic_kinds", ())]
        kind_to_idx = {kn: idx for idx, kn in enumerate(strategic_kinds)}
        gs_base = pc_head.get("group_slices_base") or {}
        sl_syn = gs_base.get("synergy_mech", [0, 14])
        sl_short = gs_base.get("short_term_risk", [14, 33])
        sl_long = gs_base.get("long_term_boss", [33, 44])
        raw_cnames = pc_head.get("base_concept_names") or pc_head.get("concept_names")
        v_12clusters_by_kind: dict[str, torch.Tensor] = {}
        v_3bars_by_kind: dict[str, torch.Tensor] = {}
        wc_map = pc_head.get("W_C_by_kind") or {}
        wh_map = pc_head.get("W_head_by_kind") or {}
        pre_sub12_map = pc_head.get("subcluster_vectors_by_kind") or {}
        for kn in strategic_kinds:
            if kn in pre_sub12_map and torch.is_tensor(pre_sub12_map[kn]) and pre_sub12_map[kn].shape[1] == 12:
                v12 = pre_sub12_map[kn].detach().float().cpu().contiguous()
                v_syn = v12[:, 0:4].sum(dim=1)
                v_sh = v12[:, 4:8].sum(dim=1)
                v_lg = v12[:, 8:12].sum(dim=1)
                v_12clusters_by_kind[kn] = v12
                v_3bars_by_kind[kn] = torch.stack([v_syn, v_sh, v_lg], dim=1).contiguous()
            elif kn in wc_map and kn in wh_map:
                wc_t = wc_map[kn].detach().float().cpu()
                wh_t = wh_map[kn].detach().float().cpu()
                m_cols = int(wc_t.shape[0])
                d_dim = int(wc_t.shape[1])
                if isinstance(raw_cnames, (list, tuple)) and len(raw_cnames) == m_cols:
                    cnames = [str(x) for x in raw_cnames]
                elif m_cols == len(DEFAULT_V1_CONCEPT_NAMES_44):
                    cnames = list(DEFAULT_V1_CONCEPT_NAMES_44)
                else:
                    cnames = [f"col_{ci}" for ci in range(m_cols)]

                col_vecs = wc_t * wh_t.unsqueeze(1)  # (M_c, d_model)
                sub_cols: list[torch.Tensor] = [torch.zeros(d_dim, dtype=torch.float32) for _ in range(12)]
                for bar_name, sl_pair, c_lo, c_hi in (
                    ("synergy_mech", sl_syn, 0, 4),
                    ("short_term_risk", sl_short, 4, 8),
                    ("long_term_boss", sl_long, 8, 12),
                ):
                    i0 = max(0, min(m_cols, int(sl_pair[0])))
                    i1 = max(i0, min(m_cols, int(sl_pair[1])))
                    for ci in range(i0, i1):
                        cn_i = cnames[ci]
                        assigned = -1
                        for sc_idx in range(c_lo, c_hi):
                            if cn_i in PCBM_SUBCLUSTER_SPECS[sc_idx]["cols"]:
                                assigned = sc_idx
                                break
                        if assigned < 0:
                            assigned = c_lo  # Guarantee 100% within-bar sum conservation for any unknown future column
                        sub_cols[assigned] = sub_cols[assigned] + col_vecs[ci]

                v12 = torch.stack(sub_cols, dim=1).contiguous()  # (d_model, 12)
                v_syn = v12[:, 0:4].sum(dim=1)
                v_sh = v12[:, 4:8].sum(dim=1)
                v_lg = v12[:, 8:12].sum(dim=1)
                v_12clusters_by_kind[kn] = v12
                v_3bars_by_kind[kn] = torch.stack([v_syn, v_sh, v_lg], dim=1).contiguous()

        res_sd = pc_head.get("residual_mlp_cav_state_dict") or {}
        res_mlp_compiled: dict[str, torch.Tensor] | None = None
        if all(k in res_sd for k in ("kind_emb.weight", "fc1.weight", "fc1.bias", "fc2.weight")):
            fc1_w_T_full = res_sd["fc1.weight"].detach().float().cpu().t().contiguous()
            fc1_b_t = res_sd["fc1.bias"].detach().float().cpu().contiguous()
            ke_w_t = res_sd["kind_emb.weight"].detach().float().cpu().contiguous()
            d_m = int(pc_head.get("d_model", 384))
            if int(fc1_w_T_full.shape[0]) == 2 * d_m + int(ke_w_t.shape[1]):
                w_a_T = fc1_w_T_full[:d_m].contiguous()
                w_h_T = fc1_w_T_full[d_m : 2 * d_m].contiguous()
                w_k_T = fc1_w_T_full[2 * d_m :].contiguous()
                ke_plus_b = (ke_w_t @ w_k_T + fc1_b_t.unsqueeze(0)).contiguous()
                res_mlp_compiled = {
                    "fc1_w_a_T": w_a_T,
                    "fc1_w_h_T": w_h_T,
                    "fc1_w_h": w_h_T.t().contiguous(),
                    "fc1_ke_b": ke_plus_b,
                    "fc2_w": res_sd["fc2.weight"].detach().float().cpu().reshape(-1).contiguous(),
                }
            else:
                res_mlp_compiled = {
                    "kind_emb": ke_w_t,
                    "fc1_w_T": fc1_w_T_full,
                    "fc1_b": fc1_b_t,
                    "fc2_w": res_sd["fc2.weight"].detach().float().cpu().reshape(-1).contiguous(),
                }

        # Prewarm oneDNN micro-kernels once at bundle load so first live frame has zero cold JIT stall
        v_12_plus_fc1_by_kind: dict[str, torch.Tensor] = {}
        if res_mlp_compiled is not None and "fc1_w_a_T" in res_mlp_compiled:
            for kn_f, v12_f in v_12clusters_by_kind.items():
                if v12_f.shape[0] == res_mlp_compiled["fc1_w_a_T"].shape[0]:
                    v_12_plus_fc1_by_kind[kn_f] = torch.cat([v12_f, res_mlp_compiled["fc1_w_a_T"]], dim=1).contiguous()
        if res_mlp_compiled is not None:
            with torch.no_grad():
                if "fc1_w_a_T" in res_mlp_compiled:
                    _wa = torch.zeros((4, int(res_mlp_compiled["fc1_w_a_T"].shape[0])), dtype=torch.float32)
                    _wh = torch.zeros((int(res_mlp_compiled["fc1_w_h_T"].shape[0]),), dtype=torch.float32)
                    _ = (
                        torch.nn.functional.gelu(
                            _wa @ res_mlp_compiled["fc1_w_a_T"]
                            + (_wh @ res_mlp_compiled["fc1_w_h_T"] + res_mlp_compiled["fc1_ke_b"][0])
                        )
                        @ res_mlp_compiled["fc2_w"]
                    )
                else:
                    _wx = torch.zeros((4, int(res_mlp_compiled["fc1_w_T"].shape[0])), dtype=torch.float32)
                    _ = torch.nn.functional.gelu(_wx @ res_mlp_compiled["fc1_w_T"] + res_mlp_compiled["fc1_b"]) @ res_mlp_compiled["fc2_w"]
                _wa3 = torch.zeros((4, 384), dtype=torch.float32)
                _ = _wa3 @ torch.zeros((384, 3), dtype=torch.float32)
                _ = _wa3 @ torch.zeros((384, 12), dtype=torch.float32)
                if v_12_plus_fc1_by_kind:
                    _ = _wa3 @ next(iter(v_12_plus_fc1_by_kind.values()))
        # Precompile W2-01 self-consistent read-only coach persona presets:
        #   z_i^(p) = z_raw,i + (gamma_syn - 1)*phi_syn,i + (gamma_short - 1)*phi_short,i + (gamma_long - 1)*phi_long,i
        #   (residual multiplier locked to 1.0 so weighted ledger bar delta == persona logit delta identically!)
        d_model_pc = int(pc_head.get("d_model", 384))
        raw_personas = (persona_presets.get("personas") or {}) if isinstance(persona_presets, dict) else {}
        compiled_personas: list[dict[str, Any]] = []
        ordered_pkeys = [pk for pk in _PERSONA_CANONICAL_ORDER if pk in raw_personas] + [
            pk for pk in raw_personas.keys() if pk not in _PERSONA_CANONICAL_ORDER
        ]
        for pk in ordered_pkeys:
            pcfg = raw_personas.get(pk)
            if not isinstance(pcfg, dict):
                continue
            bm = pcfg.get("bar_multipliers") or {}
            default_bm = {
                "synergy_mech": float(bm.get("synergy_mech", 1.0)),
                "short_term_risk": float(bm.get("short_term_risk", 1.0)),
                "long_term_boss": float(bm.get("long_term_boss", 1.0)),
                "residual": 1.0,
            }
            bm_by_kind_raw = pcfg.get("bar_multipliers_by_kind") or {}
            bm_by_kind: dict[str, dict[str, float]] = {}
            if isinstance(bm_by_kind_raw, dict):
                for kn_k, k_bm in bm_by_kind_raw.items():
                    if isinstance(k_bm, dict):
                        bm_by_kind[str(kn_k)] = {
                            "synergy_mech": float(k_bm.get("synergy_mech", default_bm["synergy_mech"])),
                            "short_term_risk": float(k_bm.get("short_term_risk", default_bm["short_term_risk"])),
                            "long_term_boss": float(k_bm.get("long_term_boss", default_bm["long_term_boss"])),
                            "residual": 1.0,
                        }
            def _parse_sub_mults(raw_sm: Any) -> dict[str, float]:
                out_sm: dict[str, float] = {}
                if isinstance(raw_sm, dict):
                    for sk, sv in raw_sm.items():
                        sk_s = str(sk)
                        if sk_s in _SUBCLUSTER_KEY_TO_IDX:
                            out_sm[sk_s] = float(sv)
                return out_sm

            default_sm = _parse_sub_mults(pcfg.get("subcluster_multipliers"))
            sm_by_kind_raw = pcfg.get("subcluster_multipliers_by_kind") or {}
            sm_by_kind: dict[str, dict[str, float]] = {}
            if isinstance(sm_by_kind_raw, dict):
                for kn_k, k_sm in sm_by_kind_raw.items():
                    parsed_k = _parse_sub_mults(k_sm)
                    if parsed_k:
                        sm_by_kind[str(kn_k)] = parsed_k

            app_set = set(str(x) for x in (pcfg.get("apply_kinds") or ()))
            # W2-01: CARD_REWARD formally enables cautious_survival ("保命优先") so CARD_REWARD has >= 3 active perspectives
            if str(pk) == "cautious_survival" and app_set and not bool(pcfg.get("exclude_card_reward", False)):
                app_set.add("CARD_REWARD")
            is_guardrail_only = str(pk) == "blindspot_guarded"
            compiled_personas.append(
                {
                    "key": str(pk),
                    "label_zh": str(pcfg.get("label_zh", pk)),
                    "label_en": str(pcfg.get("label_en", pk)),
                    "apply_kinds": frozenset(app_set),
                    "require_out_of_combat": bool(pcfg.get("require_out_of_combat", False)),
                    "enable_map_guardrail": bool(is_guardrail_only and pcfg.get("enable_map_guardrail", False)),
                    "enable_combat_micro": bool(is_guardrail_only and pcfg.get("enable_combat_micro", False)),
                    "bar_multipliers": default_bm,
                    "bar_multipliers_by_kind": bm_by_kind,
                    "subcluster_multipliers": default_sm,
                    "subcluster_multipliers_by_kind": sm_by_kind,
                }
            )
        with torch.no_grad():
            if v_12clusters_by_kind:
                _ = torch.zeros((4, d_model_pc), dtype=torch.float32) @ next(iter(v_12clusters_by_kind.values()))

        # Precompile T07/T09/W2-07 compact TopK SAE indicator sub-dictionary (single-latent & Group-L1 <=8 multi-latent)
        sae_b_pre: np.ndarray | None = None
        sae_w_enc_T: np.ndarray | None = None
        sae_b_enc: np.ndarray | None = None
        lat_to_pos: dict[int, int] = {}
        compiled_sae_indicators: list[dict[str, Any]] = []
        sae_f1_gate = max(0.80, float((sae_named or {}).get("f1_admission_gate", 0.80))) if isinstance(sae_named, dict) else 0.80
        if isinstance(sae_mod_dict, dict) and all(
            k in sae_mod_dict for k in ("selected_latent_indices", "b_pre", "W_enc_sub", "b_enc_sub")
        ):
            sel_latents = [int(x) for x in (sae_mod_dict.get("selected_latent_indices") or ())]
            lat_to_pos = {lat: pos for pos, lat in enumerate(sel_latents)}
            sae_b_pre = np.ascontiguousarray(sae_mod_dict["b_pre"].detach().float().cpu().numpy(), dtype=np.float32)
            w_sub_np = sae_mod_dict["W_enc_sub"].detach().float().cpu().numpy()
            sae_w_enc_T = np.ascontiguousarray(w_sub_np.T, dtype=np.float32)
            sae_b_enc = np.ascontiguousarray(sae_mod_dict["b_enc_sub"].detach().float().cpu().numpy(), dtype=np.float32)
            if (
                sae_b_pre.ndim == 1
                and sae_w_enc_T.shape == (sae_b_pre.shape[0], len(sel_latents))
                and sae_b_enc.shape == (len(sel_latents),)
                and isinstance(sae_named, dict)
            ):
                seen_single_latents: set[int] = set()
                seen_concepts: set[str] = set()
                for raw_ind in sae_named.get("admitted_indicators") or ():
                    if not isinstance(raw_ind, dict):
                        continue
                    if raw_ind.get("dedup_suppressed_by") is not None:
                        continue
                    cid_raw = str(raw_ind.get("concept_id") or "").strip()
                    if cid_raw and cid_raw in seen_concepts:
                        continue

                    # Support v2 Group-L1 multi-latent (K_sub <= 8) OR v1 single-latent readers
                    raw_lats = raw_ind.get("latent_indices")
                    raw_wts = raw_ind.get("latent_weights")
                    is_multi = isinstance(raw_lats, list) and len(raw_lats) > 0 and isinstance(raw_wts, list) and len(raw_lats) == len(raw_wts)
                    if is_multi:
                        if len(raw_lats) > 8:
                            continue
                        metric_kind = str(raw_ind.get("metric_kind", "f1")).lower()
                        f1_val = float(raw_ind.get("sae_group_wb_val_f1", raw_ind.get("sae_single_latent_wb_val_f1", 0.0)))
                        f1_topk32 = float(raw_ind.get("sae_full_topk32_wb_val_f1", f1_val))
                        r2_val = float(raw_ind.get("sae_group_wb_val_r2", 0.0))
                        auroc_val = float(raw_ind.get("sae_group_wb_val_auroc", 0.0))
                        passes_gate = (
                            (f1_val >= sae_f1_gate and f1_topk32 >= sae_f1_gate)
                            or (metric_kind in ("r2", "auroc", "continuous") and (r2_val >= 0.70 or auroc_val >= 0.90))
                        )
                        if not passes_gate:
                            continue
                        pairs_lw = [
                            (int(li), float(wi))
                            for li, wi in zip(raw_lats, raw_wts)
                            if int(li) in lat_to_pos and math.isfinite(float(wi)) and abs(float(wi)) > 1e-8
                        ]
                        if not pairs_lw:
                            continue
                        tau_val = float(raw_ind.get("activation_threshold", 0.0))
                        if not math.isfinite(tau_val) or tau_val <= 0.0:
                            continue
                        bias_val = float(raw_ind.get("bias", 0.0))
                        if not math.isfinite(bias_val):
                            bias_val = 0.0
                        prim_lat = max(pairs_lw, key=lambda t: abs(t[1]))[0]
                        lat_tuple = tuple(p[0] for p in pairs_lw)
                        pos_tuple = tuple(int(lat_to_pos[p[0]]) for p in pairs_lw)
                        wt_tuple = tuple(p[1] for p in pairs_lw)
                        sort_qual = f1_val if f1_val >= sae_f1_gate else max(f1_val, r2_val, auroc_val)
                        if cid_raw:
                            seen_concepts.add(cid_raw)
                        compiled_sae_indicators.append(
                            {
                                "concept_id": cid_raw or f"group_{prim_lat}",
                                "name_zh": str(raw_ind.get("name_zh") or cid_raw or f"潜变量组#{prim_lat}"),
                                "name_en": str(raw_ind.get("name_en") or cid_raw or f"LatentGroup#{prim_lat}"),
                                "target_source": str(raw_ind.get("target_source", "internal_model_belief")),
                                "strip_badge_candidate": bool(raw_ind.get("strip_badge_candidate", False)),
                                "is_multi_latent": len(pos_tuple) > 1,
                                "latent_idx": prim_lat,
                                "latent_indices": list(lat_tuple),
                                "sub_pos": pos_tuple[0],
                                "sub_positions": pos_tuple,
                                "sub_weights": wt_tuple,
                                "bias": bias_val,
                                "threshold": tau_val,
                                "metric_kind": metric_kind,
                                "wb_val_f1": f1_val,
                                "wb_val_r2": r2_val,
                                "wb_val_auroc": auroc_val,
                                "topk32_wb_val_f1": f1_topk32,
                                "sort_quality": sort_qual,
                                "probe_wb_val_f1": float(raw_ind.get("supervised_probe_wb_val_f1_upper_bound", sort_qual)),
                            }
                        )
                    else:
                        if raw_ind.get("mod_eligible_f1_ge_080") is not True:
                            continue
                        f1_single = float(raw_ind.get("sae_single_latent_wb_val_f1", 0.0))
                        f1_topk32 = float(raw_ind.get("sae_full_topk32_wb_val_f1", 0.0))
                        if f1_single < sae_f1_gate or f1_topk32 < sae_f1_gate:
                            continue
                        lat_idx = int(raw_ind.get("best_latent_idx", -1))
                        if lat_idx not in lat_to_pos or lat_idx in seen_single_latents:
                            continue
                        tau_val = float(raw_ind.get("activation_threshold", 0.0))
                        if not math.isfinite(tau_val) or tau_val <= 0.0:
                            continue
                        seen_single_latents.add(lat_idx)
                        if cid_raw:
                            seen_concepts.add(cid_raw)
                        spos = int(lat_to_pos[lat_idx])
                        compiled_sae_indicators.append(
                            {
                                "concept_id": cid_raw or f"latent_{lat_idx}",
                                "name_zh": str(raw_ind.get("name_zh") or cid_raw or f"潜变量#{lat_idx}"),
                                "name_en": str(raw_ind.get("name_en") or cid_raw or f"Latent#{lat_idx}"),
                                "target_source": str(raw_ind.get("target_source", "external_game_state")),
                                "strip_badge_candidate": bool(raw_ind.get("strip_badge_candidate", False)),
                                "is_multi_latent": False,
                                "latent_idx": lat_idx,
                                "latent_indices": [lat_idx],
                                "sub_pos": spos,
                                "sub_positions": (spos,),
                                "sub_weights": (1.0,),
                                "bias": 0.0,
                                "threshold": tau_val,
                                "metric_kind": "f1",
                                "wb_val_f1": f1_single,
                                "wb_val_r2": 0.0,
                                "wb_val_auroc": 0.0,
                                "topk32_wb_val_f1": f1_topk32,
                                "probe_wb_val_f1": float(raw_ind.get("supervised_probe_wb_val_f1_upper_bound", 0.0)),
                            }
                        )

        n_sub_sae = int(sae_b_enc.shape[0]) if isinstance(sae_b_enc, np.ndarray) else 0
        n_comp_inds = len(compiled_sae_indicators)
        sae_ind_w_T = np.zeros((max(1, n_sub_sae), n_comp_inds), dtype=np.float64)
        sae_ind_bias = np.zeros((n_comp_inds,), dtype=np.float64)
        sae_ind_taus: list[float] = []
        sae_ind_prios: list[int] = []
        sae_ind_neg_f1s: list[float] = []
        sae_ind_cids: list[str] = []
        sae_ind_tmpls_zh: list[dict[str, Any]] = []
        sae_ind_tmpls_en: list[dict[str, Any]] = []
        for ii, ind in enumerate(compiled_sae_indicators):
            sae_ind_bias[ii] = float(ind.get("bias", 0.0))
            if "sub_positions" in ind and "sub_weights" in ind:
                for spos_i, sw_i in zip(ind["sub_positions"], ind["sub_weights"]):
                    sae_ind_w_T[int(spos_i), ii] += float(sw_i)
            else:
                sae_ind_w_T[int(ind["sub_pos"]), ii] = 1.0
            tau_f = float(ind["threshold"])
            tsrc = str(ind["target_source"])
            if tsrc == "internal_model_belief":
                lbl_zh, lbl_en, prio_i = "内部信念", "Internal Belief", 0
            elif tsrc == "archetype_subspace":
                lbl_zh, lbl_en, prio_i = "构筑流派", "Archetype", 0
            else:
                lbl_zh, lbl_en, prio_i = "局面表征", "State Latent", 1
            lat_ids = tuple(ind.get("latent_indices") or (int(ind["latent_idx"]),))
            f1_f = float(ind["wb_val_f1"])
            sort_q = float(ind.get("sort_quality", f1_f))
            cid_s = str(ind["concept_id"])
            sae_ind_taus.append(tau_f)
            sae_ind_prios.append(prio_i)
            sae_ind_neg_f1s.append(-sort_q)
            sae_ind_cids.append(cid_s)
            base_common = {
                "concept_id": cid_s,
                "name_zh": ind["name_zh"],
                "name_en": ind["name_en"],
                "target_source": tsrc,
                "strip_badge_candidate": bool(ind["strip_badge_candidate"]),
                "is_multi_latent": bool(ind.get("is_multi_latent", False)),
                "k_latents": len(lat_ids),
                "latent_idx": int(ind["latent_idx"]),
                "latent_indices": list(lat_ids),
                "metric_kind": str(ind.get("metric_kind", "f1")),
                "activation": 0.0,
                "threshold": round(tau_f, 5),
                "confidence_ratio": 0.0,
                "wb_val_f1": round(f1_f, 4),
                "wb_val_r2": round(float(ind.get("wb_val_r2", 0.0)), 4),
                "wb_val_auroc": round(float(ind.get("wb_val_auroc", 0.0)), 4),
                "topk32_wb_val_f1": round(float(ind["topk32_wb_val_f1"]), 4),
                "probe_wb_val_f1": round(float(ind["probe_wb_val_f1"]), 4),
            }
            t_zh = dict(base_common)
            t_zh["label"] = ind["name_zh"]
            t_zh["source_label"] = lbl_zh
            t_en = dict(base_common)
            t_en["label"] = ind["name_en"]
            t_en["source_label"] = lbl_en
            sae_ind_tmpls_zh.append(t_zh)
            sae_ind_tmpls_en.append(t_en)
        sae_ind_fast = (
            np.ascontiguousarray(sae_ind_w_T, dtype=np.float64),
            np.ascontiguousarray(sae_ind_bias, dtype=np.float64),
            tuple(sae_ind_taus),
            tuple(sae_ind_prios),
            tuple(sae_ind_neg_f1s),
            tuple(sae_ind_cids),
            tuple(sae_ind_tmpls_zh),
            tuple(sae_ind_tmpls_en),
        )

        # Precompile W2-02 / W2-07 Group-L1 multi-latent archetype subspace readers (admitted iff wb_val R^2>=0.70 or AUROC>=0.90)
        compiled_archetypes: list[dict[str, Any]] = []
        if archetype_subspace_data is not None and "archetype_ids" in archetype_subspace_data:
            a_ids = [str(x) for x in archetype_subspace_data["archetype_ids"]]
            a_zh = [str(x) for x in archetype_subspace_data.get("archetype_names_zh", a_ids)]
            a_en = [str(x) for x in archetype_subspace_data.get("archetype_names_en", a_ids)]
            a_cnames = [str(x) for x in archetype_subspace_data.get("card_names", syn_names)]
            a_rnames = [str(x) for x in archetype_subspace_data.get("relic_names", ())]
            a_cw = np.asarray(archetype_subspace_data.get("card_weights", np.zeros((len(a_ids), len(a_cnames)))), dtype=np.float32)
            a_rw = np.asarray(archetype_subspace_data.get("relic_weights", np.zeros((len(a_ids), len(a_rnames)))), dtype=np.float32)
            a_lats = np.asarray(archetype_subspace_data.get("sae_latent_indices", np.full((len(a_ids), 1), -1)), dtype=np.int64)
            a_lwts = np.asarray(archetype_subspace_data.get("sae_latent_weights", np.zeros_like(a_lats, dtype=np.float32)), dtype=np.float32)
            a_lbias = np.asarray(archetype_subspace_data.get("sae_bias", np.zeros(len(a_ids), dtype=np.float32)), dtype=np.float32)
            a_scale = np.asarray(archetype_subspace_data.get("sae_norm_scale", np.ones(len(a_ids), dtype=np.float32)), dtype=np.float32)
            a_dscale = np.asarray(archetype_subspace_data.get("deck_norm_scale", np.full(len(a_ids), 3.0, dtype=np.float32)), dtype=np.float32)
            a_r2 = np.asarray(archetype_subspace_data.get("wb_val_r2", np.zeros(len(a_ids), dtype=np.float32)), dtype=np.float32)
            a_auc = np.asarray(archetype_subspace_data.get("wb_val_auroc", np.zeros(len(a_ids), dtype=np.float32)), dtype=np.float32)
            a_adm = (
                archetype_subspace_data["admitted_mask"].astype(np.bool_)
                if "admitted_mask" in archetype_subspace_data
                else np.ones(len(a_ids), dtype=np.bool_)
            )
            for gi, aid in enumerate(a_ids):
                r2_g = float(a_r2[gi]) if gi < len(a_r2) else 0.0
                auc_g = float(a_auc[gi]) if gi < len(a_auc) else 0.0
                if not bool(a_adm[gi]) or (r2_g < 0.70 and auc_g < 0.90):
                    continue
                pos_w_pairs: list[tuple[int, int, float]] = []
                if gi < a_lats.shape[0]:
                    for kj in range(min(8, int(a_lats.shape[1]))):
                        lid = int(a_lats[gi, kj])
                        lw = float(a_lwts[gi, kj])
                        if lid in lat_to_pos and math.isfinite(lw) and abs(lw) > 1e-8:
                            pos_w_pairs.append((lid, int(lat_to_pos[lid]), lw))
                cw_map = {
                    a_cnames[ci]: float(a_cw[gi, ci])
                    for ci in range(min(len(a_cnames), int(a_cw.shape[1]) if a_cw.ndim == 2 else 0))
                    if float(a_cw[gi, ci]) > 0.05
                }
                rw_map = {
                    a_rnames[ri]: float(a_rw[gi, ri])
                    for ri in range(min(len(a_rnames), int(a_rw.shape[1]) if a_rw.ndim == 2 else 0))
                    if float(a_rw[gi, ri]) > 0.05 and a_rnames[ri] not in RELIC_EXCLUDED_SINGLEPLAYER_IDS
                }
                compiled_archetypes.append(
                    {
                        "archetype_id": aid,
                        "name_zh": a_zh[gi] if gi < len(a_zh) else aid,
                        "name_en": a_en[gi] if gi < len(a_en) else aid,
                        "card_weights": cw_map,
                        "relic_weights": rw_map,
                        "core_cards_ranked": sorted(cw_map.items(), key=lambda kv: (-kv[1], kv[0])),
                        "core_relics_ranked": sorted(rw_map.items(), key=lambda kv: (-kv[1], kv[0])),
                        "latent_indices": [p[0] for p in pos_w_pairs],
                        "sub_positions": tuple(p[1] for p in pos_w_pairs),
                        "sub_weights": tuple(p[2] for p in pos_w_pairs),
                        "sae_bias": float(a_lbias[gi]) if gi < len(a_lbias) else 0.0,
                        "sae_norm_scale": max(1e-4, float(a_scale[gi]) if gi < len(a_scale) else 1.0),
                        "deck_norm_scale": max(0.5, float(a_dscale[gi]) if gi < len(a_dscale) else 3.0),
                        "wb_val_r2": r2_g,
                        "wb_val_auroc": auc_g,
                    }
                )

        arch_core_cards: dict[str, frozenset[str]] = {
            str(a["archetype_id"]): frozenset(cnm for cnm, wv in a["card_weights"].items() if float(wv) >= 0.18)
            for a in compiled_archetypes
        }

        # Precompile T11 Map PMNO LoRA (< 0.05 ms) and T08 Combat Micro HP-Saving Head (< 0.05 ms) for T18
        lora_compiled: dict[str, Any] | None = None
        if isinstance(map_lora, dict) and all(k in map_lora for k in ("W_A", "W_B", "w_pmno")):
            sc = float(map_lora.get("scale", 1.0))
            w_a_np = np.ascontiguousarray(map_lora["W_A"].detach().float().cpu().numpy().T, dtype=np.float32)
            w_b_np = np.ascontiguousarray(map_lora["W_B"].detach().float().cpu().numpy().reshape(-1) * sc, dtype=np.float32)
            w_p_np = np.ascontiguousarray(map_lora["w_pmno"].detach().float().cpu().numpy().reshape(-1) * sc, dtype=np.float32)
            d_in_lora = int(map_lora.get("d_in", 390))
            d_act_lora = max(0, d_in_lora - 6)
            lora_compiled = {
                "d_in": d_in_lora,
                "d_act": d_act_lora,
                "gate_pmno_min": max(0.35, float(map_lora.get("gate_pmno_min", 0.35))),
                "w_a_T": w_a_np,
                "w_a_act_T": np.ascontiguousarray(w_a_np[:d_act_lora], dtype=np.float32) if w_a_np.shape[0] == d_in_lora else None,
                "w_a_pmno_T_list": w_a_np[d_act_lora:].tolist() if w_a_np.shape[0] == d_in_lora else [],
                "w_b": w_b_np,
                "w_b_list": w_b_np.tolist(),
                "w_pmno": w_p_np,
                "w_pmno_list": w_p_np.tolist(),
            }

        cm_compiled: dict[str, Any] | None = None
        if isinstance(combat_micro, dict) and all(k in combat_micro for k in ("W1", "b1", "W2")):
            cm_alpha = float(combat_micro.get("alpha", 0.0))
            cm_en = bool(combat_micro.get("mod_tip_enabled") is True and cm_alpha > 0.0)
            cm_w1_T_np = np.ascontiguousarray(combat_micro["W1"].detach().float().cpu().numpy().T, dtype=np.float32)
            cm_b1_np = np.ascontiguousarray(combat_micro["b1"].detach().float().cpu().numpy(), dtype=np.float32)
            cm_w2_np = np.ascontiguousarray(combat_micro["W2"].detach().float().cpu().numpy().reshape(-1), dtype=np.float32)
            cm_compiled = {
                "enabled": cm_en,
                "alpha": cm_alpha,
                "min_pwin": max(0.85, float(combat_micro.get("min_pwin", 0.85))),
                "deadband": max(0.0, float(combat_micro.get("deadband", 0.55))),
                "tip_delta_threshold": max(0.0, float(combat_micro.get("tip_delta_threshold", 0.55))),
                "w1_T": cm_w1_T_np,
                "b1": cm_b1_np,
                "b1_list": cm_b1_np.tolist(),
                "w2": cm_w2_np,
                "w2_list": cm_w2_np.tolist(),
            }

        ev_list_py = syn_eval_valid.tolist()
        prem_list_py = [round(float(x), 3) for x in synergy_data["learned_id_premium"].tolist()]
        orig_list_py = [round(float(x), 3) for x in orig_m.tolist()]
        syn_160_T = np.ascontiguousarray(syn_160.T, dtype=np.float32)
        syn_160_T_rows: list[list[float]] = syn_160_T.tolist()
        bundle = {
            "role": ch,
            "target_slot1_sha256": str(role_meta.get("target_slot1_sha256", "")).lower(),
            "synergy_causal": synergy_data,
            "synergy_card_names": syn_names,
            "synergy_card_to_idx": syn_card_to_idx,
            "synergy_160": syn_160,
            "synergy_160_T": syn_160_T,
            "synergy_partner_eff_rows": syn_partner_eff_rows,
            "synergy_eval_valid": syn_eval_valid,
            "synergy_eval_valid_list": ev_list_py,
            "synergy_relic_vecs": pre_relic_vecs,
            "synergy_relic_rows": pre_relic_rows,
            "relic_causal_index": relic_causal_index,
            "relic_synergy_causal": relic_synergy_data,
            "archetype_subspace": archetype_subspace_data,
            "compiled_archetypes": compiled_archetypes,
            "arch_core_cards": arch_core_cards,
            "cat_card_meta": cat_card_meta,
            "cat_relic_meta": cat_relic_meta,
            "synergy_prem_list": prem_list_py,
            "synergy_orig_list": orig_list_py,
            "synergy_fast_tuple": (
                syn_names,
                syn_card_to_idx,
                syn_160_T,
                syn_160_T_rows,
                syn_partner_eff_rows,
                ev_list_py,
                pre_relic_rows,
                prem_list_py,
                orig_list_py,
            ),
            "pc_head": pc_head,
            "pc_kind_to_idx": kind_to_idx,
            "pc_v_3bars_by_kind": v_3bars_by_kind,
            "pc_v_12clusters_by_kind": v_12clusters_by_kind,
            "pc_v_12_plus_fc1_by_kind": v_12_plus_fc1_by_kind,
            "pc_res_mlp": res_mlp_compiled,
            "compiled_personas": compiled_personas,
            "sae_mod_dict": sae_mod_dict,
            "sae_named": sae_named,
            "sae_b_pre": sae_b_pre,
            "sae_w_enc_T": sae_w_enc_T,
            "sae_b_enc": sae_b_enc,
            "sae_f1_gate": sae_f1_gate,
            "compiled_sae_indicators": compiled_sae_indicators,
            "sae_ind_fast": sae_ind_fast,
            "map_pmno_lora": map_lora,
            "lora_compiled": lora_compiled,
            "combat_micro": combat_micro,
            "cm_compiled": cm_compiled,
            "persona_presets": persona_presets,
        }
        self._role_bundles[ch] = bundle
        return bundle, ""

    def slot_status(self, policy_slot: Any | None) -> dict[str, Any]:
        """Public metadata summary for ``hello`` / ``slot_info()`` (no ``_``-prefixed keys)."""
        active_sha = ""
        active_role = ""
        matched = False
        if policy_slot is not None:
            try:
                active_sha = str(policy_slot.ckpt_sha256() or "").lower()
                if policy_slot.engine is not None:
                    active_role = str(policy_slot.engine.model.effective_character or "").upper()
            except Exception:
                active_sha = ""
        if self.available and active_sha:
            mapped_role = str((self.manifest.get("sha256_to_role") or {}).get(active_sha, "")).upper()
            if mapped_role and (not active_role or mapped_role == active_role):
                _, err = self._get_role_bundle(mapped_role)
                matched = (err == "")
                active_role = mapped_role
                if matched and policy_slot is not None and getattr(policy_slot, "engine", None) is not None:
                    try:
                        p_net = getattr(getattr(policy_slot.engine, "model", None), "net", None)
                        self._extract_net_head_params(p_net, f"{mapped_role}:{active_sha}")
                    except Exception:
                        pass
        return {
            "available": bool(self.available),
            "status": "mounted" if matched else ("standby" if self.available else "unavailable"),
            "active_character": active_role or None,
            "slot1_sha256_matched": bool(matched),
            "manifest_sha256_prefix": self.manifest_sha256[:12] if self.manifest_sha256 else "",
            "supported_characters": self.supported_characters(),
            "total_asset_files": int(self.manifest.get("total_asset_files", 0)) if self.available else 0,
            "affects_gameplay": False,
            "contains_third_party_spirenet_weights": False,
        }

    def evaluate_frame(
        self,
        *,
        char_name: str,
        kind_name: str,
        frame: Any,
        state: dict[str, Any],
        pol_res: dict[str, Any] | None,
        policy_out: dict[str, Any],
        radar_out: dict[str, Any],
        radar_eng: Any,
        lang: str = "zh",
    ) -> dict[str, Any]:
        """Evaluate Slot-3 white-box state for the current frame with 100% silent fallback."""
        t0 = time.perf_counter()
        ch = (char_name or "IRONCLAD").upper()
        if not self.available:
            return {
                "active": False,
                "status": "dormant",
                "reason": self.unavailable_reason or "manifest_missing",
                "character": ch,
                "affects_gameplay": False,
            }

        if not policy_out.get("mounted") or not isinstance(pol_res, dict) or not pol_res.get("ok"):
            return {
                "active": False,
                "status": "dormant",
                "reason": "slot1_unmounted",
                "character": ch,
                "affects_gameplay": False,
            }

        if bool((policy_out.get("audit") or {}).get("external_conflict", False)):
            return {
                "active": False,
                "status": "dormant",
                "reason": "external_policy_conflict",
                "character": ch,
                "affects_gameplay": False,
            }

        slot1_sha = str(pol_res.get("model_sha256") or "").strip().lower()
        expected_sha = self.target_sha256_for_role(ch)
        if not slot1_sha or not expected_sha or slot1_sha != expected_sha:
            return {
                "active": False,
                "status": "dormant",
                "reason": "slot1_sha256_mismatch",
                "character": ch,
                "slot1_sha256_prefix": slot1_sha[:12],
                "expected_sha256_prefix": expected_sha[:12],
                "affects_gameplay": False,
            }

        bundle, err = self._get_role_bundle(ch)
        if bundle is None:
            return {
                "active": False,
                "status": "dormant",
                "reason": err or "slot3_bundle_unavailable",
                "character": ch,
                "affects_gameplay": False,
            }

        wb_cap = pol_res.get("_wb_capture")
        if not isinstance(wb_cap, dict) or not wb_cap.get("captured"):
            return {
                "active": False,
                "status": "dormant",
                "reason": "activation_hook_unavailable",
                "character": ch,
                "affects_gameplay": False,
            }

        h_final_0 = wb_cap.get("h_final_0")
        a_final = wb_cap.get("a_final")
        if (
            not isinstance(h_final_0, np.ndarray)
            or not isinstance(a_final, np.ndarray)
            or h_final_0.ndim != 1
            or a_final.ndim != 2
            or not np.all(np.isfinite(h_final_0))
            or not np.all(np.isfinite(a_final))
        ):
            return {
                "active": False,
                "status": "dormant",
                "reason": "nonfinite_or_invalid_activations",
                "character": ch,
                "affects_gameplay": False,
            }

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "active": True,
            "status": "mounted",
            "reason": "sha256_matched",
            "character": ch,
            "screen_kind": str(kind_name),
            "slot1_sha256_prefix": slot1_sha[:12],
            "manifest_sha256_prefix": self.manifest_sha256[:12],
            "affects_gameplay": False,
            "hooks": {
                "d_model": int(h_final_0.shape[0]),
                "n_actions": int(a_final.shape[0]),
                "h_final_l2": round(float(np.linalg.norm(h_final_0)), 4),
                "a_final_mean_l2": round(float(np.linalg.norm(a_final, axis=1).mean()), 4),
            },
            "components_ready": sorted(
                k
                for k in (
                    "synergy_causal",
                    "relic_synergy_causal",
                    "archetype_subspace",
                    "pc_head",
                    "sae_mod_dict",
                    "sae_named",
                    "map_pmno_lora",
                    "combat_micro",
                    "persona_presets",
                )
                if bundle.get(k) is not None
            ),
            "latency_ms": elapsed_ms,
        }

    def compute_wishlist_synergy_puzzle(
        self,
        *,
        char_name: str,
        state: dict[str, Any],
        whitebox_out: dict[str, Any] | None,
        radar_eng: Any,
        lang: str = "zh",
        top_k: int = 3,
    ) -> dict[str, Any] | None:
        """Compute < 0.05 ms weight-intrinsic causal synergy puzzle recommendations (T15).

        Strictly gated on ``whitebox_out["active"] is True`` (Slot 1 mounted + SHA-256 matched).
        Uses ``synergy_causal_<CHAR>.npz`` where ``S[x, y] = ΔD(offer x vs skip | +1 deck y vs +1 basic)``
        and ``learned_id_premium[x] = -id_zero_delta_skip[x]``.
        """
        if not isinstance(whitebox_out, dict) or not whitebox_out.get("active"):
            return None
        t0 = time.perf_counter()
        ch = (char_name or str(state.get("character", "IRONCLAD"))).upper()
        bundle = self._role_bundles.get(ch)
        if bundle is None:
            bundle, _ = self._get_role_bundle(ch)
            if bundle is None:
                return None

        (
            card_names,
            card_to_idx,
            syn_160_T,
            syn_160_T_rows,
            partner_eff_rows,
            ev_py,
            pre_relic_rows,
            prem_list,
            orig_list,
        ) = bundle["synergy_fast_tuple"]
        n_pool = len(card_names)
        is_en = (lang[0] in ("e", "E")) if isinstance(lang, str) and lang else False

        cnt_arr = [0] * n_pool
        owned_idxs: list[int] = []
        all_wt_one = True
        deck_in = state.get("deck")
        if deck_in:
            _c2i_get = card_to_idx.get
            _oi_append = owned_idxs.append
            for entry in deck_in:
                if entry:
                    ci = _c2i_get(entry[0])
                    if ci is not None:
                        cnt = entry[3]
                        if cnt > 0:
                            prev_c = cnt_arr[ci]
                            new_c = prev_c + cnt
                            cnt_arr[ci] = new_c
                            if prev_c == 0:
                                _oi_append(ci)
                            if new_c > 1:
                                all_wt_one = False

        relic_contribs: list[tuple[str, list[float]]] = []
        relic_rows_only: list[list[float]] = []
        relics_in = state.get("relics")
        if relics_in:
            seen_rel: set[str] = set()
            _pr_get = pre_relic_rows.get
            for r_entry in relics_in:
                if r_entry:
                    rid = r_entry[0]
                    if rid and rid not in seen_rel:
                        seen_rel.add(rid)
                        r_row = _pr_get(rid)
                        if r_row is not None:
                            relic_contribs.append((rid, r_row))
                            relic_rows_only.append(r_row)

        n_owned = len(owned_idxs)
        n_rel = len(relic_rows_only)
        if n_owned == 0 and n_rel == 0:
            return {
                "available": True,
                "character": ch,
                "held_nonbasic_cards": 0,
                "matched_archetype_relics": 0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
                "affects_gameplay": False,
                "items": [],
                "note": (
                    "Starter deck neutral; unlocks after drafting non-basic cards or build relics."
                    if is_en
                    else "起手基础牌暂无流派偏向，抓入核心牌或流派遗物后自动点亮。"
                ),
            }

        has_owned = n_owned > 0
        if has_owned:
            if all_wt_one:
                if n_owned == 1:
                    both_py: list[float] | None = syn_160_T_rows[owned_idxs[0]]
                elif n_owned <= 6:
                    acc_160 = list(syn_160_T_rows[owned_idxs[0]])
                    for idx_o in owned_idxs[1:]:
                        r_o = syn_160_T_rows[idx_o]
                        for k_c in range(len(acc_160)):
                            acc_160[k_c] += r_o[k_c]
                    both_py = acc_160
                else:
                    # Fast in-place C-level add without fancy-index 2D matrix copy
                    acc_np = syn_160_T[owned_idxs[0]].copy()
                    for idx_o in owned_idxs[1:]:
                        acc_np += syn_160_T[idx_o]
                    both_py = acc_np.tolist()
            else:
                acc_np = (np.float32(1.0 if cnt_arr[owned_idxs[0]] <= 1 else (1.5 if cnt_arr[owned_idxs[0]] == 2 else 2.0)) * syn_160_T[owned_idxs[0]])
                for idx_o in owned_idxs[1:]:
                    c_o = cnt_arr[idx_o]
                    w_o = np.float32(1.0 if c_o <= 1 else (1.5 if c_o == 2 else 2.0))
                    acc_np += w_o * syn_160_T[idx_o]
                both_py = acc_np.tolist()
        else:
            both_py = None

        # Single-pass CPython scan with inline Top-3 selection (zero dict/slice/list-sort overhead!)
        k_req = 3 if top_k == 3 else max(1, int(top_k))
        r0 = relic_rows_only[0] if n_rel >= 1 else None
        r1 = relic_rows_only[1] if n_rel >= 2 else None
        r2 = relic_rows_only[2] if n_rel >= 3 else None
        if k_req == 3:
            t1_tot, t1_i, t1_dk, t1_rl = -1e300, -1, 0.0, 0.0
            t2_tot, t2_i, t2_dk, t2_rl = -1e300, -1, 0.0, 0.0
            t3_tot, t3_i, t3_dk, t3_rl = -1e300, -1, 0.0, 0.0
            for i in range(n_pool):
                if not ev_py[i] or (has_owned and cnt_arr[i] != 0):
                    continue
                if both_py is not None:
                    fw_i = both_py[i]
                    if fw_i < -0.15:
                        continue
                    rv_i = both_py[i + n_pool]
                    dk_i = ((fw_i if fw_i > 0.0 else 0.0) + 0.5 * (rv_i if rv_i > 0.0 else 0.0)) if fw_i >= -0.05 else 0.0
                else:
                    dk_i = 0.0
                if n_rel == 0:
                    rl_i = 0.0
                elif n_rel == 1:
                    rl_i = r0[i]  # type: ignore[index]
                elif n_rel == 2:
                    rl_i = r0[i] + r1[i]  # type: ignore[index]
                elif n_rel == 3:
                    rl_i = r0[i] + r1[i] + r2[i]  # type: ignore[index]
                else:
                    rl_i = 0.0
                    for r_row in relic_rows_only:
                        rl_i += r_row[i]
                tot_i = dk_i + rl_i
                if tot_i >= _MIN_PUZZLE_SYNERGY_LIFT and tot_i > t3_tot:
                    if tot_i > t1_tot:
                        t3_tot, t3_i, t3_dk, t3_rl = t2_tot, t2_i, t2_dk, t2_rl
                        t2_tot, t2_i, t2_dk, t2_rl = t1_tot, t1_i, t1_dk, t1_rl
                        t1_tot, t1_i, t1_dk, t1_rl = tot_i, i, dk_i, rl_i
                    elif tot_i > t2_tot:
                        t3_tot, t3_i, t3_dk, t3_rl = t2_tot, t2_i, t2_dk, t2_rl
                        t2_tot, t2_i, t2_dk, t2_rl = tot_i, i, dk_i, rl_i
                    else:
                        t3_tot, t3_i, t3_dk, t3_rl = tot_i, i, dk_i, rl_i
            top_cands: list[tuple[float, int, float, float]] = []
            if t1_i >= 0:
                top_cands.append((t1_tot, t1_i, t1_dk, t1_rl))
                if t2_i >= 0:
                    top_cands.append((t2_tot, t2_i, t2_dk, t2_rl))
                    if t3_i >= 0:
                        top_cands.append((t3_tot, t3_i, t3_dk, t3_rl))
        else:
            cands_scored: list[tuple[float, int, float, float]] = []
            for i in range(n_pool):
                if not ev_py[i] or (has_owned and cnt_arr[i] != 0):
                    continue
                if both_py is not None:
                    fw_i = both_py[i]
                    if fw_i < -0.15:
                        continue
                    rv_i = both_py[i + n_pool]
                    dk_i = ((fw_i if fw_i > 0.0 else 0.0) + 0.5 * (rv_i if rv_i > 0.0 else 0.0)) if fw_i >= -0.05 else 0.0
                else:
                    dk_i = 0.0
                rl_i = sum(r_row[i] for r_row in relic_rows_only) if n_rel else 0.0
                tot_i = dk_i + rl_i
                if tot_i >= _MIN_PUZZLE_SYNERGY_LIFT:
                    cands_scored.append((tot_i, i, dk_i, rl_i))
            cands_scored.sort(reverse=True)
            top_cands = cands_scored[:k_req]

        items: list[dict[str, Any]] = []
        card_lbl_cache: dict[str, str] | None = None
        relic_lbl_cache: dict[str, str] | None = None
        if top_cands and radar_eng is not None:
            nl_raw = getattr(radar_eng, "native_loc", None)
            nl_cards = nl_raw.get("cards") if isinstance(nl_raw, dict) else None
            nl_relics = nl_raw.get("relics") if isinstance(nl_raw, dict) else None
            glang = getattr(radar_eng, "native_game_lang", "")
            if (
                self._fast_loc_pair is not None
                and radar_eng is self._fast_loc_re
                and nl_cards is self._fast_loc_cards
                and nl_relics is self._fast_loc_relics
                and is_en == self._fast_loc_en
                and glang == self._fast_loc_glang
            ):
                card_lbl_cache, relic_lbl_cache = self._fast_loc_pair
            else:
                loc_key = (id(radar_eng), glang, id(nl_cards), id(nl_relics), is_en)
                cached_pair = self._loc_title_cache.get(loc_key)
                if cached_pair is None:
                    if len(self._loc_title_cache) >= 8:
                        self._loc_title_cache.pop(next(iter(self._loc_title_cache)), None)
                    cached_pair = ({}, {})
                    self._loc_title_cache[loc_key] = cached_pair
                self._fast_loc_re = radar_eng
                self._fast_loc_cards = nl_cards
                self._fast_loc_relics = nl_relics
                self._fast_loc_glang = glang
                self._fast_loc_en = is_en
                self._fast_loc_pair = cached_pair
                card_lbl_cache, relic_lbl_cache = cached_pair

        for tot_v, xi, dk_v, rl_v in top_cands:
            cid = card_names[xi]
            if card_lbl_cache is not None:
                disp = card_lbl_cache.get(cid)
                if disp is None:
                    disp = radar_eng.card_label(cid, 0, lang=lang)
                    card_lbl_cache[cid] = disp
            else:
                disp = cid
            fw_v = both_py[xi] if both_py is not None else 0.0
            rv_v = both_py[xi + n_pool] if both_py is not None else 0.0
            pr_v = prem_list[xi]
            or_v = orig_list[xi]
            cold_unlock = pr_v <= _COLD_ID_PREMIUM_THRESHOLD and tot_v >= _COLD_SYNERGY_UNLOCK_THRESHOLD

            # Track Top-2 signed net marginal partners without temporary list allocation or lambda sorting (< 0.02 ms!)
            b1_val = 0.0
            b1_k = ""
            b1_id = ""
            b2_val = 0.0
            b2_k = ""
            b2_id = ""
            if has_owned:
                p_row = partner_eff_rows[xi]
                if all_wt_one:
                    for yi in owned_idxs:
                        c_val = p_row[yi]
                        if c_val >= 0.08 and c_val > b2_val:
                            if c_val > b1_val:
                                b2_val, b2_k, b2_id = b1_val, b1_k, b1_id
                                b1_val, b1_k, b1_id = c_val, "card", card_names[yi]
                            else:
                                b2_val, b2_k, b2_id = c_val, "card", card_names[yi]
                else:
                    for yi in owned_idxs:
                        cnt_y = cnt_arr[yi]
                        wy = 1.0 if cnt_y <= 1 else (1.5 if cnt_y == 2 else 2.0)
                        c_val = wy * p_row[yi]
                        if c_val >= 0.08 and c_val > b2_val:
                            if c_val > b1_val:
                                b2_val, b2_k, b2_id = b1_val, b1_k, b1_id
                                b1_val, b1_k, b1_id = c_val, "card", card_names[yi]
                            else:
                                b2_val, b2_k, b2_id = c_val, "card", card_names[yi]
            for rid, r_row in relic_contribs:
                c_val = r_row[xi]
                if c_val >= 0.08:
                    if c_val > b1_val:
                        b2_val, b2_k, b2_id = b1_val, b1_k, b1_id
                        b1_val, b1_k, b1_id = c_val, "relic", rid
                    elif c_val > b2_val:
                        b2_val, b2_k, b2_id = c_val, "relic", rid

            top_partners: list[dict[str, Any]] = []
            relic_idx_map: dict[str, dict[str, Any]] = bundle.get("relic_causal_index") or {}
            for pval, pk, pid in ((b1_val, b1_k, b1_id), (b2_val, b2_k, b2_id)):
                if pval < 0.08:
                    break
                p_entry_out: dict[str, Any]
                if pk == "card":
                    if card_lbl_cache is not None:
                        plbl = card_lbl_cache.get(pid)
                        if plbl is None:
                            plbl = radar_eng.card_label(pid, 0, lang=lang)
                            card_lbl_cache[pid] = plbl
                    else:
                        plbl = pid
                    p_entry_out = {
                        "kind": pk,
                        "id": pid,
                        "display_name": plbl,
                        "lift": round(pval, 3),
                    }
                else:
                    rmeta_p = relic_idx_map.get(pid) or {}
                    stag_p = str(rmeta_p.get("source_tag") or "regular_drop")
                    scls_p = bool(rmeta_p.get("is_class_exclusive", False))
                    slbl_p = format_relic_source_label(stag_p, scls_p, is_en=is_en)
                    if relic_lbl_cache is not None:
                        plbl = relic_lbl_cache.get(pid)
                        if plbl is None:
                            r_lbl = radar_eng.relic_label(pid, lang=lang)
                            plbl = f"[Relic] {r_lbl}" if is_en else f"[遗物] {r_lbl}"
                            relic_lbl_cache[pid] = plbl
                    else:
                        plbl = f"[Relic] {pid}" if is_en else f"[遗物] {pid}"
                    p_entry_out = {
                        "kind": pk,
                        "id": pid,
                        "display_name": plbl,
                        "lift": round(pval, 3),
                        "source_tag": stag_p,
                        "source_label": slbl_p,
                    }
                top_partners.append(p_entry_out)
            if top_partners:
                if len(top_partners) == 1:
                    joined = top_partners[0]["display_name"]
                else:
                    sep = ", " if is_en else "、"
                    joined = f"{top_partners[0]['display_name']}{sep}{top_partners[1]['display_name']}"
                p_summary = f"Synergy w/: {joined}" if is_en else f"联动已持：{joined}"
            else:
                p_summary = ""

            items.append(
                {
                    "card_id": cid,
                    "display_name": disp,
                    "total_synergy_lift": round(tot_v, 3),
                    "deck_synergy_lift": round(dk_v, 3),
                    "relic_synergy_lift": round(rl_v, 3),
                    "forward_pick_lift": round(fw_v, 3),
                    "unlock_owned_lift": round(rv_v, 3),
                    "learned_id_premium": pr_v,
                    "orig_margin_vs_skip": or_v,
                    "is_cold_archetype_unlock": cold_unlock,
                    "partners": top_partners,
                    "partners_summary": p_summary,
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        note = ""
        if not items:
            if n_owned or n_rel:
                note = (
                    "Held cards show no strong unowned synergy unlock yet (threshold >= +0.30)."
                    if is_en
                    else "当前已持卡牌尚未触发明显未持拼图增益（阈值 >= +0.30）。"
                )
            else:
                note = (
                    "Starter deck neutral; unlocks after drafting non-basic cards or build relics."
                    if is_en
                    else "起手基础牌暂无流派偏向，抓入核心牌或流派遗物后自动点亮。"
                )
        return {
            "available": True,
            "character": ch,
            "held_nonbasic_cards": n_owned,
            "matched_archetype_relics": n_rel,
            "latency_ms": elapsed_ms,
            "affects_gameplay": False,
            "note": note,
            "items": items,
        }

    def compute_offer_synergy_matches(
        self,
        *,
        char_name: str,
        state: dict[str, Any],
        whitebox_out: dict[str, Any] | None,
        cf_candidates: list[dict[str, Any]] | None,
        radar_eng: Any,
        lang: str = "zh",
        max_partners: int = 3,
    ) -> dict[str, Any] | None:
        """Compute < 0.02 ms per-offer pure 1+1>2 held card & relic synergy partners for CARD_REWARD / SHOP."""
        if not isinstance(whitebox_out, dict) or not whitebox_out.get("active"):
            return None
        if not cf_candidates:
            return None
        ch = (char_name or str(state.get("character", "IRONCLAD"))).upper()
        bundle = self._role_bundles.get(ch)
        if bundle is None:
            bundle, _ = self._get_role_bundle(ch)
            if bundle is None:
                return None

        (
            card_names,
            card_to_idx,
            _syn_160_T,
            _syn_160_T_rows,
            partner_eff_rows,
            _ev_py,
            pre_relic_rows,
            _prem_list,
            _orig_list,
        ) = bundle["synergy_fast_tuple"]
        n_pool = len(card_names)
        is_en = (lang[0] in ("e", "E")) if isinstance(lang, str) and lang else False

        cnt_arr = [0] * n_pool
        owned_idxs: list[int] = []
        for entry in (state.get("deck") or ()):
            if entry:
                ci = card_to_idx.get(entry[0])
                if ci is not None:
                    cnt = int(entry[3]) if len(entry) > 3 else 1
                    if cnt > 0:
                        if cnt_arr[ci] == 0:
                            owned_idxs.append(ci)
                        cnt_arr[ci] += cnt

        relic_contribs: list[tuple[str, list[float]]] = []
        seen_rel: set[str] = set()
        for r_entry in (state.get("relics") or ()):
            if r_entry:
                rid = str(r_entry[0])
                if rid and rid not in seen_rel:
                    seen_rel.add(rid)
                    r_row = pre_relic_rows.get(rid)
                    if r_row is not None:
                        relic_contribs.append((rid, r_row))

        if not owned_idxs and not relic_contribs:
            return {
                "available": True,
                "character": ch,
                "affects_gameplay": False,
                "by_action": {},
            }

        def _card_disp(cid_s: str) -> str:
            if radar_eng is not None:
                try:
                    return str(radar_eng.card_label(cid_s, 0, lang=lang))
                except Exception:
                    pass
            return cid_s

        def _relic_disp(rid_s: str) -> str:
            if radar_eng is not None:
                try:
                    return str(radar_eng.relic_label(rid_s, lang=lang))
                except Exception:
                    pass
            return rid_s

        by_action: dict[str, dict[str, Any]] = {}
        cap_p = max(1, int(max_partners))
        for cand in cf_candidates:
            if not isinstance(cand, dict) or cand.get("edit_kind") != "add_card":
                continue
            ai = int(cand.get("action_idx", -1))
            cid = str(cand.get("card_id") or "")
            if ai < 0 or not cid:
                continue
            xi = card_to_idx.get(cid)
            if xi is None:
                continue
            p_row = partner_eff_rows[xi]
            scored: list[tuple[float, str, str]] = []
            for yi in owned_idxs:
                cnt_y = cnt_arr[yi]
                wy = 1.0 if cnt_y <= 1 else (1.5 if cnt_y == 2 else 2.0)
                val = wy * float(p_row[yi])
                if val >= 0.12:
                    scored.append((val, "card", card_names[yi]))
            for rid, r_row in relic_contribs:
                val = float(r_row[xi])
                if val >= 0.12:
                    scored.append((val, "relic", rid))
            if not scored:
                continue
            scored.sort(key=lambda t: (-t[0], t[1], t[2]))
            top_p = scored[:cap_p]
            total_lift = sum(t[0] for t in top_p)
            if total_lift < 0.15:
                continue
            partners_out: list[dict[str, Any]] = []
            for val, pk, pid in top_p:
                dname = _card_disp(pid) if pk == "card" else _relic_disp(pid)
                partners_out.append({
                    "kind": pk,
                    "id": pid,
                    "display_name": dname,
                    "lift": round(val, 3),
                })
            sep = ", " if is_en else "、"
            joined = sep.join(p["display_name"] for p in partners_out)
            summary = f"1+1>2 with: {joined}" if is_en else f"1+1>2 配合：{joined}"
            by_action[str(ai)] = {
                "action_idx": ai,
                "card_id": cid,
                "total_lift": round(total_lift, 3),
                "partners": partners_out,
                "summary": summary,
            }

        return {
            "available": True,
            "character": ch,
            "affects_gameplay": False,
            "by_action": by_action,
        }

    def _extract_net_head_params(self, policy_net: Any, cache_key: str) -> dict[str, Any] | None:
        """Cache native-float32 PyTorch CPU analytical weights (avoiding OpenBLAS vs MKL thread contention)."""
        if cache_key and cache_key in self._net_head_cache:
            return self._net_head_cache[cache_key]
        if policy_net is None or not hasattr(policy_net, "act_score") or not hasattr(policy_net, "act_refs"):
            return None
        try:
            w_ref_t = policy_net.act_refs.weight.detach().float().cpu().contiguous()
            if w_ref_t.ndim != 2 or w_ref_t.shape[1] != 3 * w_ref_t.shape[0]:
                return None
            d = int(w_ref_t.shape[0])
            act_sc = policy_net.act_score
            fast_v22: dict[str, Any] | None = None
            if (
                isinstance(act_sc, torch.nn.Sequential)
                and len(act_sc) == 4
                and isinstance(act_sc[0], torch.nn.LayerNorm)
                and isinstance(act_sc[1], torch.nn.Linear)
                and isinstance(act_sc[2], torch.nn.GELU)
                and str(getattr(act_sc[2], "approximate", "none")) == "tanh"
                and isinstance(act_sc[3], torch.nn.Linear)
            ):
                ln0, fc1, gelu2, fc2 = act_sc[0], act_sc[1], act_sc[2], act_sc[3]
                w1 = fc1.weight.detach().float().cpu().contiguous()
                b1 = (
                    fc1.bias.detach().float().cpu().contiguous()
                    if fc1.bias is not None
                    else torch.zeros(w1.shape[0], dtype=torch.float32)
                )
                w2 = fc2.weight.detach().float().cpu().reshape(-1).contiguous()
                b2 = float(fc2.bias.detach().float().cpu().item()) if fc2.bias is not None else 0.0
                ln_w_t = ln0.weight.detach().float().cpu().contiguous() if ln0.weight is not None else None
                ln_b_t = ln0.bias.detach().float().cpu().contiguous() if ln0.bias is not None else None
                w1_gamma_mean = (
                    ((w1 * ln_w_t.unsqueeze(0)).mean(dim=1).contiguous())
                    if ln_w_t is not None
                    else w1.mean(dim=1).contiguous()
                )
                beta_w1_T = (ln_b_t @ w1.t()).contiguous() if ln_b_t is not None else None
                fast_v22 = {
                    "ln_eps": float(ln0.eps),
                    "ln_w": ln_w_t,
                    "ln_b": ln_b_t,
                    "w1": w1,
                    "w1_T": w1.t().contiguous(),
                    "w1_gamma_mean": w1_gamma_mean,
                    "beta_w1_T": beta_w1_T,
                    "b1": b1,
                    "gelu_approx": str(getattr(gelu2, "approximate", "none")),
                    "w2": w2,
                    "w2_exp8": w2.unsqueeze(0).expand(8, int(w2.shape[0])),
                    "b2": b2,
                }

            head_copy = None
            if fast_v22 is None:
                with torch.inference_mode(False):
                    head_copy = copy.deepcopy(act_sc).cpu()
                    for p in head_copy.parameters():
                        p.requires_grad_(False)
                        p.data = torch.tensor(p.detach().cpu().numpy(), dtype=torch.float32, requires_grad=False)
                    head_copy.eval()

            info = {
                "d_model": d,
                "fast_v22": fast_v22,
                "act_score_f32": head_copy,
                "w_ref": w_ref_t,
                "w_ref_T": w_ref_t.t().contiguous(),
                "w_ref_ts": w_ref_t[:, d:].contiguous(),
                "w_ref_ts_T": w_ref_t[:, d:].t().contiguous(),
                "w_ref_tgt_T": w_ref_t[:, d : 2 * d].t().contiguous(),
                "gl8_nodes": torch.tensor(_GL8_NODES_01, dtype=torch.float32),
                "gl8_weights": torch.tensor(_GL8_WEIGHTS_01, dtype=torch.float32),
            }
            if fast_v22 is not None:
                with torch.no_grad():
                    _wp = torch.zeros((8, d), dtype=torch.float32)
                    _ = torch.mv(fast_v22["w1_T"], (info["gl8_weights"] @ (_wp @ fast_v22["w1_T"])))
                    _ = torch.mv(info["w_ref_ts_T"], _wp[0])
                    _ = torch.mv(info["w_ref_tgt_T"], _wp[0])
            if cache_key:
                if len(self._net_head_cache) >= 16:
                    self._net_head_cache.pop(next(iter(self._net_head_cache)), None)
                self._net_head_cache[cache_key] = info
            return info
        except Exception:
            return None

    @staticmethod
    def _eval_act_score_np(a_mat: np.ndarray, head_info: dict[str, Any]) -> np.ndarray:
        """Native float32 forward evaluation of ``policy_net.act_score``."""
        fv = head_info.get("fast_v22")
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(a_mat, dtype=np.float32))
            if fv is not None:
                x_ln = torch.nn.functional.layer_norm(x, (head_info["d_model"],), fv["ln_w"], fv["ln_b"], fv["ln_eps"])
                h1 = x_ln @ fv["w1_T"] + fv["b1"]
                act = torch.nn.functional.gelu(h1, approximate=fv["gelu_approx"])
                return (act @ fv["w2"] + fv["b2"]).numpy().astype(np.float64)
        with torch.inference_mode(False), torch.no_grad():
            a_t = torch.tensor(np.ascontiguousarray(a_mat, dtype=np.float32), dtype=torch.float32)
            return head_info["act_score_f32"](a_t).reshape(-1).detach().numpy().astype(np.float64)

    def _compute_gl8_pathway_pair(
        self,
        *,
        head_info: dict[str, Any] | None,
        a_final: np.ndarray,
        refs_3d: np.ndarray | None,
        act_refs_out: np.ndarray | None = None,
        idx_a: int,
        idx_b: int,
        true_margin_known: float | None = None,
        af_t_pre: torch.Tensor | None = None,
    ) -> dict[str, Any] | None:
        """Exact 8-point Gauss-Legendre physical pathway integral along ``a_B -> a_A`` on PyTorch MKL."""
        if (
            head_info is None
            or not isinstance(refs_3d, np.ndarray)
            or refs_3d.ndim != 2
            or idx_a == idx_b
            or not (0 <= idx_a < a_final.shape[0] and 0 <= idx_b < a_final.shape[0])
            or refs_3d.shape[0] <= max(idx_a, idx_b)
        ):
            return None
        d = int(head_info["d_model"])
        if a_final.shape[1] != d or refs_3d.shape[1] != 3 * d:
            return None

        # Exact Fundamental Theorem of Calculus shortcut: when target/seat refs match and P_act delta is zero,
        # 100% of da_tot lies in da_src, so line integral int_0^1 grad f . da_src dt == f(a_A) - f(a_B) identically!
        has_refs_out = isinstance(act_refs_out, np.ndarray) and act_refs_out.shape == a_final.shape
        same_seat = bool(
            refs_3d.item((idx_a, 2 * d)) == refs_3d.item((idx_b, 2 * d))
            and np.array_equal(refs_3d[idx_a, 2 * d :], refs_3d[idx_b, 2 * d :])
        )
        same_ts = bool(
            same_seat
            and refs_3d.item((idx_a, d)) == refs_3d.item((idx_b, d))
            and np.array_equal(refs_3d[idx_a, d : 2 * d], refs_3d[idx_b, d : 2 * d])
        )
        if true_margin_known is not None and has_refs_out and same_ts:
            assert act_refs_out is not None
            da_np = a_final[idx_a] - a_final[idx_b]
            da_src_np = act_refs_out[idx_a] - act_refs_out[idx_b]
            if float(np.max(np.abs(da_np - da_src_np))) <= 1e-6:
                tm = float(true_margin_known)
                sh_s = 1.0 if abs(tm) > 1e-12 else 0.0
                return {
                    "available": True,
                    "action_a_idx": int(idx_a),
                    "action_b_idx": int(idx_b),
                    "source_entity_ref": round(tm, 5),
                    "direct_action_pact": 0.0,
                    "target_entity_ref": 0.0,
                    "acting_seat_ref": 0.0,
                    "source_share": sh_s,
                    "direct_action_share": 0.0,
                    "target_share": 0.0,
                    "seat_share": 0.0,
                    "gl8_sum": round(tm, 5),
                    "true_margin": round(tm, 5),
                    "identity_abs_err": 0.0,
                }

        fv = head_info.get("fast_v22")
        with torch.no_grad():
            if af_t_pre is not None:
                af_t = af_t_pre
                af_f32 = a_final
            else:
                af_f32 = a_final if (a_final.dtype == np.float32 and a_final.flags.c_contiguous) else np.ascontiguousarray(a_final, dtype=np.float32)
                af_t = torch.from_numpy(af_f32)
            a_a = af_t[idx_a]
            a_b = af_t[idx_b]
            da_tot = a_a - a_b
            pts = a_b.unsqueeze(0) + head_info["gl8_nodes"].unsqueeze(1) * da_tot.unsqueeze(0)  # (8, d)

            if fv is not None:
                x_ln, ln_mean, ln_rstd = torch.ops.aten.native_layer_norm(
                    pts, [d], fv["ln_w"], fv["ln_b"], fv["ln_eps"]
                )
                h1 = torch.nn.functional.linear(x_ln, fv["w1"], fv["b1"])
                g_h1 = torch.ops.aten.gelu_backward(fv["w2_exp8"], h1, approximate=fv["gelu_approx"])
                g_xln = g_h1 @ fv["w1"]
                g_pts, _, _ = torch.ops.aten.native_layer_norm_backward(
                    g_xln,
                    pts,
                    [d],
                    ln_mean,
                    ln_rstd,
                    fv["ln_w"],
                    fv["ln_b"],
                    [True, False, False],
                )
                avg_grad = head_info["gl8_weights"] @ g_pts
                if true_margin_known is not None:
                    true_margin = float(true_margin_known)
                else:
                    z_pair = self._eval_act_score_np(np.stack([af_f32[idx_a], af_f32[idx_b]], axis=0), head_info)
                    true_margin = float(z_pair[0] - z_pair[1])
            else:
                head_f32 = head_info["act_score_f32"]
                with torch.inference_mode(False), torch.enable_grad():
                    pts_g = pts.detach().clone().requires_grad_(True)
                    s_tot = head_f32(pts_g).sum()
                    grad_pts = torch.autograd.grad(s_tot, pts_g)[0].detach()
                    pair_t = torch.stack([a_a.detach().clone(), a_b.detach().clone()], dim=0)
                    z_pair_t = head_f32(pair_t).reshape(-1).detach()
                true_margin = float((z_pair_t[0] - z_pair_t[1]).item())
                avg_grad = head_info["gl8_weights"] @ grad_pts  # (d,)

            ig_sum = float(torch.dot(avg_grad, da_tot).item())
            refs_f32 = refs_3d if (refs_3d.dtype == np.float32 and refs_3d.flags.c_contiguous) else np.ascontiguousarray(refs_3d, dtype=np.float32)
            refs_t = torch.from_numpy(refs_f32)
            if has_refs_out and same_ts:
                assert act_refs_out is not None
                aro_f32 = act_refs_out if (act_refs_out.dtype == np.float32 and act_refs_out.flags.c_contiguous) else np.ascontiguousarray(act_refs_out, dtype=np.float32)
                aro_t = torch.from_numpy(aro_f32)
                c_src = float(torch.dot(avg_grad, aro_t[idx_a] - aro_t[idx_b]).item())
                c_tgt = 0.0
                c_seat = 0.0
            elif has_refs_out and same_seat:
                assert act_refs_out is not None
                aro_f32 = act_refs_out if (act_refs_out.dtype == np.float32 and act_refs_out.flags.c_contiguous) else np.ascontiguousarray(act_refs_out, dtype=np.float32)
                aro_t = torch.from_numpy(aro_f32)
                c_refs_tot = float(torch.dot(avg_grad, aro_t[idx_a] - aro_t[idx_b]).item())
                r_tgt = refs_t[idx_a, d : 2 * d] - refs_t[idx_b, d : 2 * d]
                c_tgt = float(torch.dot(torch.mv(head_info["w_ref_tgt_T"], avg_grad), r_tgt).item())
                c_seat = 0.0
                c_src = c_refs_tot - c_tgt
            elif has_refs_out:
                assert act_refs_out is not None
                aro_f32 = act_refs_out if (act_refs_out.dtype == np.float32 and act_refs_out.flags.c_contiguous) else np.ascontiguousarray(act_refs_out, dtype=np.float32)
                aro_t = torch.from_numpy(aro_f32)
                r_ts = refs_t[idx_a, d:] - refs_t[idx_b, d:]
                c_refs_tot = float(torch.dot(avg_grad, aro_t[idx_a] - aro_t[idx_b]).item())
                g_ts = torch.mv(head_info["w_ref_ts_T"], avg_grad)
                c_tgt, c_seat = (g_ts * r_ts).view(2, d).sum(dim=1).tolist()
                c_src = c_refs_tot - c_tgt - c_seat
            else:
                r_diff = refs_t[idx_a] - refs_t[idx_b]
                g_ref = torch.mv(head_info["w_ref_T"], avg_grad)
                c_src, c_tgt, c_seat = (g_ref * r_diff).view(3, d).sum(dim=1).tolist()
            c_pact = ig_sum - (c_src + c_tgt + c_seat)
        denom = abs(c_src) + abs(c_pact) + abs(c_tgt) + abs(c_seat)
        if denom > 1e-12:
            sh_src = abs(c_src) / denom
            sh_pact = abs(c_pact) / denom
            sh_tgt = abs(c_tgt) / denom
            sh_seat = abs(c_seat) / denom
        else:
            sh_src = sh_pact = sh_tgt = sh_seat = 0.0

        return {
            "available": True,
            "action_a_idx": int(idx_a),
            "action_b_idx": int(idx_b),
            "source_entity_ref": round(c_src, 5),
            "direct_action_pact": round(c_pact, 5),
            "target_entity_ref": round(c_tgt, 5),
            "acting_seat_ref": round(c_seat, 5),
            "source_share": round(sh_src, 4),
            "direct_action_share": round(sh_pact, 4),
            "target_share": round(sh_tgt, 4),
            "seat_share": round(sh_seat, 4),
            "gl8_sum": round(ig_sum, 5),
            "true_margin": round(true_margin, 5),
            "identity_abs_err": round(abs(ig_sum - true_margin), 7),
        }

    @staticmethod
    def _eval_res_mlp_potentials(
        res_mlp: dict[str, torch.Tensor] | None,
        a_final: np.ndarray,
        h_final_0: np.ndarray,
        kind_idx: int,
        af_t_pre: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Evaluate ``OrthogonalResidualMLP.score_single`` on PyTorch MKL (pre-split, zero torch.cat/expand)."""
        n_act = int(a_final.shape[0])
        if res_mlp is None or n_act == 0:
            return np.zeros(n_act, dtype=np.float64)
        with torch.no_grad():
            af_t = af_t_pre if af_t_pre is not None else torch.from_numpy(np.ascontiguousarray(a_final, dtype=np.float32))
            h0_t = torch.from_numpy(np.ascontiguousarray(h_final_0, dtype=np.float32))
            if "fc1_w_a_T" in res_mlp:
                ctx_bias = h0_t @ res_mlp["fc1_w_h_T"] + res_mlp["fc1_ke_b"][int(kind_idx)]
                hidden = torch.nn.functional.gelu(af_t @ res_mlp["fc1_w_a_T"] + ctx_bias.unsqueeze(0))
            else:
                ke_t = res_mlp["kind_emb"][int(kind_idx)].unsqueeze(0).expand(n_act, -1)
                x = torch.cat([af_t, h0_t.unsqueeze(0).expand(n_act, -1), ke_t], dim=1)
                hidden = torch.nn.functional.gelu(x @ res_mlp["fc1_w_T"] + res_mlp["fc1_b"])
            return (hidden @ res_mlp["fc2_w"]).numpy().astype(np.float64)

    def compute_decision_ledger_and_personas(
        self,
        *,
        char_name: str,
        kind_name: str,
        in_combat: bool,
        whitebox_out: dict[str, Any] | None,
        pol_res: dict[str, Any] | None,
        policy_out: dict[str, Any] | None,
        action_labels: list[str] | None,
        policy_net: Any = None,
        lang: str = "zh",
        focus_action_idx: int | None = None,
        guardrail_logit_deltas: dict[int, float] | None = None,
    ) -> dict[str, Any] | None:
        """Compute < 1 ms T16 antisymmetric 3-bar decision ledger, 8-pt GL pathway, and read-only coach personas.

        Strictly gated on ``whitebox_out["active"] is True`` and ``affects_gameplay == False``.
        Macro 3-bar CAV weights (trained on ``G.IN_COMBAT == 0``) are strictly gated off during combat
        (including mid-combat ``CARD_SELECT`` hand discard/exhaust screens).
        """
        if (
            not isinstance(whitebox_out, dict)
            or not whitebox_out.get("active")
            or not isinstance(pol_res, dict)
            or not pol_res.get("ok")
            or not isinstance(policy_out, dict)
            or not policy_out.get("mounted")
        ):
            return None

        ch = (char_name or "IRONCLAD").upper()
        bundle, _ = self._get_role_bundle(ch)
        if bundle is None:
            return None

        wb_cap = pol_res.get("_wb_capture") or {}
        a_final = wb_cap.get("a_final")
        h_final_0 = wb_cap.get("h_final_0")
        refs_3d = wb_cap.get("refs_3d")
        act_refs_out = wb_cap.get("act_refs_out")
        if not isinstance(a_final, np.ndarray) or not isinstance(h_final_0, np.ndarray) or a_final.ndim != 2:
            return None

        slot1_sha = str(pol_res.get("model_sha256") or "")
        head_info = self._extract_net_head_params(policy_net, f"{ch}:{slot1_sha}")
        return self._compute_decision_ledger_and_personas_inner(
            ch=ch,
            kind_name=kind_name,
            in_combat=in_combat,
            bundle=bundle,
            head_info=head_info,
            pol_res=pol_res,
            policy_out=policy_out,
            a_final=a_final,
            h_final_0=h_final_0,
            refs_3d=refs_3d,
            act_refs_out=act_refs_out,
            action_labels=action_labels,
            lang=lang,
            focus_action_idx=focus_action_idx,
            guardrail_logit_deltas=guardrail_logit_deltas,
        )

    def _compute_decision_ledger_and_personas_inner(
        self,
        *,
        ch: str,
        kind_name: str,
        in_combat: bool,
        bundle: dict[str, Any],
        head_info: dict[str, Any] | None,
        pol_res: dict[str, Any],
        policy_out: dict[str, Any],
        a_final: np.ndarray,
        h_final_0: np.ndarray,
        refs_3d: np.ndarray | None,
        act_refs_out: np.ndarray | None,
        action_labels: list[str] | None,
        lang: str,
        focus_action_idx: int | None,
        guardrail_logit_deltas: dict[int, float] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()

        n_act = int(a_final.shape[0])
        is_en = (lang[0] in ("e", "E")) if isinstance(lang, str) and lang else False
        raw_labels = action_labels or ()
        n_raw_lbl = len(raw_labels)
        act_lbls = [
            str(raw_labels[ai]) if (ai < n_raw_lbl and raw_labels[ai]) else (f"Action#{ai}" if is_en else f"动作#{ai}")
            for ai in range(n_act)
        ]

        rl_in = pol_res.get("raw_logits")
        z_raw_list: list[float]
        if isinstance(rl_in, np.ndarray) and rl_in.shape[0] >= n_act:
            cand_zl = rl_in[:n_act].tolist()
            if any(math.isfinite(x) for x in cand_zl):
                z_raw_list = cand_zl
            elif head_info is not None and a_final.shape[1] == head_info["d_model"]:
                z_raw_list = self._eval_act_score_np(a_final, head_info).tolist()
            else:
                z_raw_list = [math.nan] * n_act
        elif head_info is not None and a_final.shape[1] == head_info["d_model"]:
            z_raw_list = self._eval_act_score_np(a_final, head_info).tolist()
        else:
            z_raw_list = [math.nan] * n_act
            for a_row in pol_res.get("actions") or ():
                ri = int(a_row.get("row", -1))
                if 0 <= ri < n_act:
                    z_raw_list[ri] = float(a_row.get("logit", math.nan))

        acts_pol = pol_res.get("actions") or ()
        banned_set = {int(a_row.get("row", -1)) for a_row in acts_pol if a_row.get("banned")} if acts_pol else set()

        _isfinite = math.isfinite
        legal_unbanned = [i for i in range(n_act) if i not in banned_set and _isfinite(z_raw_list[i])]
        if not legal_unbanned:
            return {
                "available": False,
                "reason": "no_legal_actions",
                "affects_gameplay": False,
            }

        # Preserve policy_out candidate ordering for top-1 & runner-up selection
        ordered_cands: list[int] = []
        seen_c: set[int] = set()
        for c_obj in policy_out.get("candidates") or ():
            ai = int(c_obj.get("action_idx", -1))
            if ai in legal_unbanned and ai not in seen_c:
                seen_c.add(ai)
                ordered_cands.append(ai)
        if len(ordered_cands) < len(legal_unbanned):
            for ai in sorted(legal_unbanned, key=lambda idx: -z_raw_list[idx]):
                if ai not in seen_c:
                    seen_c.add(ai)
                    ordered_cands.append(ai)

        top_idx = int(policy_out.get("top_action_idx", ordered_cands[0]))
        if top_idx not in legal_unbanned:
            top_idx = ordered_cands[0]

        runner_up_idx = next((ai for ai in ordered_cands if ai != top_idx), -1)
        comp_idx = (
            int(focus_action_idx)
            if (focus_action_idx is not None and int(focus_action_idx) in legal_unbanned and int(focus_action_idx) != top_idx)
            else runner_up_idx
        )

        # 1) 12-Subcluster + 3-Bar Additive Concept Ledger + 8-pt GL Physical Pathway (out-of-combat strategic kinds)
        v_3bars_map: dict[str, torch.Tensor] = bundle["pc_v_3bars_by_kind"]
        v_12clusters_map: dict[str, torch.Tensor] = bundle["pc_v_12clusters_by_kind"]
        v_12_plus_fc1_map: dict[str, torch.Tensor] = bundle.get("pc_v_12_plus_fc1_by_kind") or {}
        res_mlp_cfg: dict[str, torch.Tensor] | None = bundle["pc_res_mlp"]
        kind_to_idx: dict[str, int] = bundle["pc_kind_to_idx"]
        k_str = str(kind_name)
        af_f32 = a_final if (a_final.dtype == np.float32 and a_final.flags.c_contiguous) else np.ascontiguousarray(a_final, dtype=np.float32)
        af_t_all = torch.from_numpy(af_f32)
        sub12_rows: list[list[float]] | None = None
        bars_rows: list[tuple[float, float, float]] | None = None
        fused_fc1_a_proj: torch.Tensor | None = None
        if (not in_combat) and (k_str in v_12clusters_map) and a_final.shape[1] == int(v_12clusters_map[k_str].shape[0]):
            with torch.no_grad():
                if k_str in v_12_plus_fc1_map and len(legal_unbanned) >= 2 and comp_idx >= 0:
                    fused_out = af_t_all @ v_12_plus_fc1_map[k_str]
                    sub12_rows = fused_out[:, :12].tolist()
                    fused_fc1_a_proj = fused_out[:, 12:]
                else:
                    sub12_rows = (af_t_all @ v_12clusters_map[k_str]).tolist()
            bars_rows = [
                (
                    srow[0] + srow[1] + srow[2] + srow[3],
                    srow[4] + srow[5] + srow[6] + srow[7],
                    srow[8] + srow[9] + srow[10] + srow[11],
                )
                for srow in sub12_rows
            ]

        ledger_out: dict[str, Any]
        if in_combat:
            ledger_out = {"available": False, "reason": "combat_frame"}
        elif k_str not in v_3bars_map or sub12_rows is None or bars_rows is None:
            ledger_out = {"available": False, "reason": "unsupported_screen_kind"}
        elif len(legal_unbanned) < 2 or comp_idx < 0:
            ledger_out = {"available": False, "reason": "single_legal_action"}
        else:
            if fused_fc1_a_proj is not None and res_mlp_cfg is not None and "fc1_w_h" in res_mlp_cfg:
                with torch.no_grad():
                    h0_f32 = h_final_0 if (h_final_0.dtype == np.float32 and h_final_0.flags.c_contiguous) else np.ascontiguousarray(h_final_0, dtype=np.float32)
                    ctx_bias = torch.mv(res_mlp_cfg["fc1_w_h"], torch.from_numpy(h0_f32)) + res_mlp_cfg["fc1_ke_b"][int(kind_to_idx[k_str])]
                    mlp_res_list: list[float] = (
                        torch.nn.functional.gelu(fused_fc1_a_proj + ctx_bias.unsqueeze(0)) @ res_mlp_cfg["fc2_w"]
                    ).tolist()
            else:
                mlp_res_list = self._eval_res_mlp_potentials(
                    res_mlp_cfg, af_f32, h_final_0, kind_to_idx[k_str], af_t_pre=af_t_all
                ).tolist()
            exact_res_list = [
                z_raw_list[ai] - (bars_rows[ai][0] + bars_rows[ai][1] + bars_rows[ai][2])
                for ai in range(n_act)
            ]
            sc_labels = _SUBCLUSTER_LABELS_EN if is_en else _SUBCLUSTER_LABELS_ZH

            def _build_sub_drivers_for_pair(ia: int, ib: int) -> tuple[dict[str, float], dict[str, list[dict[str, Any]]]]:
                assert sub12_rows is not None
                sa, sb = sub12_rows[ia], sub12_rows[ib]
                d_sub = [sa[ci] - sb[ci] for ci in range(12)]
                sub_map: dict[str, float] = dict(zip(_SUBCLUSTER_KEYS, d_sub))
                drivers_by_bar: dict[str, list[dict[str, Any]]] = {}
                for bar_key, (c_lo, _c_hi) in _BAR_TO_SUBCLUSTER_RANGE.items():
                    v0, v1, v2, v3 = abs(d_sub[c_lo]), abs(d_sub[c_lo + 1]), abs(d_sub[c_lo + 2]), abs(d_sub[c_lo + 3])
                    denom_abs = v0 + v1 + v2 + v3
                    inv_denom = 1.0 / (denom_abs if denom_abs > 1e-12 else 1e-12)
                    cands_bar = sorted(
                        (c_lo, c_lo + 1, c_lo + 2, c_lo + 3),
                        key=lambda ci: (-abs(d_sub[ci]), _SUBCLUSTER_KEYS[ci]),
                    )
                    top_drvs: list[dict[str, Any]] = []
                    for ci in cands_bar[:3]:
                        dv = d_sub[ci]
                        if abs(dv) < 1e-6:
                            continue
                        top_drvs.append(
                            {
                                "idx": ci,
                                "key": _SUBCLUSTER_KEYS[ci],
                                "label": sc_labels[ci],
                                "delta": round(dv, 5),
                                "share_of_bar": round(abs(dv) * inv_denom, 4),
                            }
                        )
                    drivers_by_bar[bar_key] = top_drvs
                return sub_map, drivers_by_bar

            def _pair_dict(ia: int, ib: int) -> dict[str, Any]:
                assert bars_rows is not None
                ba, bb = bars_rows[ia], bars_rows[ib]
                d_syn = ba[0] - bb[0]
                d_sh = ba[1] - bb[1]
                d_lg = ba[2] - bb[2]
                d_res = exact_res_list[ia] - exact_res_list[ib]
                d_mlp = mlp_res_list[ia] - mlp_res_list[ib]
                d_tot = z_raw_list[ia] - z_raw_list[ib]
                sub_map, sub_drivers = _build_sub_drivers_for_pair(ia, ib)
                bar_entries = (
                    ("synergy_mech", "牌组配合与机制", "Deck Synergy & Mech", d_syn),
                    ("short_term_risk", "眼前保命与掉血", "Short-Term Survival", d_sh),
                    ("long_term_boss", "后期打 Boss 上限", "Late-Game & Boss Ceiling", d_lg),
                    ("residual", "其他综合考量", "Other Considerations", d_res),
                )
                dom_key, dom_zh, dom_en, dom_val = max(bar_entries, key=lambda t: abs(t[3]))
                return {
                    "action_a_idx": ia,
                    "action_a_label": act_lbls[ia],
                    "action_b_idx": ib,
                    "action_b_label": act_lbls[ib],
                    "delta_logit": round(d_tot, 5),
                    "bars": {
                        "synergy_mech": round(d_syn, 5),
                        "short_term_risk": round(d_sh, 5),
                        "long_term_boss": round(d_lg, 5),
                        "residual": round(d_res, 5),
                    },
                    "sub_clusters": sub_map,
                    "sub_drivers": sub_drivers,
                    "pcbm_mlp_residual": round(d_mlp, 5),
                    "pcbm_pred_margin": round(d_syn + d_sh + d_lg + d_mlp, 5),
                    "dominant_bar_key": dom_key,
                    "dominant_bar_label": dom_en if is_en else dom_zh,
                    "dominant_bar_delta": round(dom_val, 4),
                }

            pair_obj = _pair_dict(top_idx, comp_idx)
            pathway_obj = self._compute_gl8_pathway_pair(
                head_info=head_info,
                a_final=af_f32,
                refs_3d=refs_3d,
                act_refs_out=act_refs_out,
                idx_a=top_idx,
                idx_b=comp_idx,
                true_margin_known=z_raw_list[top_idx] - z_raw_list[comp_idx],
                af_t_pre=af_t_all,
            )
            action_pots: list[dict[str, Any]] = [
                {
                    "action_idx": ai,
                    "label": act_lbls[ai],
                    "logit": z_raw_list[ai],
                    "synergy_mech": bars_rows[ai][0],
                    "short_term_risk": bars_rows[ai][1],
                    "long_term_boss": bars_rows[ai][2],
                    "residual": exact_res_list[ai],
                    "pcbm_mlp_residual": mlp_res_list[ai],
                    "sub_clusters": sub12_rows[ai],
                }
                for ai in ordered_cands[:40]
            ]
            ledger_out = {
                "available": True,
                "screen_kind": k_str,
                "top_action_idx": top_idx,
                "runner_up_action_idx": runner_up_idx,
                "compare_action_idx": comp_idx,
                "sub_cluster_meta": _SUBCLUSTER_META_EN if is_en else _SUBCLUSTER_META_ZH,
                "pair": pair_obj,
                "pathway": pathway_obj,
                "action_potentials": action_pots,
            }

        # 2) W2-01 Self-Consistent Read-Only Persona Comparison (affects_gameplay == False):
        #    z_i^(p) = z_raw,i + (gamma_syn - 1)*phi_syn,i + (gamma_short - 1)*phi_short,i + (gamma_long - 1)*phi_long,i
        _exp = math.exp
        n_leg = len(legal_unbanned)
        z_leg_base = [z_raw_list[ai] for ai in legal_unbanned]
        z_max_b = max(z_leg_base)
        exp_b = [_exp(-60.0 if (zv - z_max_b) < -60.0 else (zv - z_max_b)) for zv in z_leg_base]
        sum_exp_b = sum(exp_b)
        inv_sum_b = 1.0 / (sum_exp_b if sum_exp_b > 1e-12 else 1e-12)
        probs_base = [ev * inv_sum_b for ev in exp_b]
        rank_order_base = sorted(range(n_leg), key=lambda pos: (-z_leg_base[pos], pos))
        base_prob_by_act = {legal_unbanned[pos]: probs_base[pos] for pos in range(n_leg)}
        raw_bal_top_idx = legal_unbanned[rank_order_base[0]]
        bal_eff_top_idx = top_idx if (top_idx != raw_bal_top_idx and top_idx in base_prob_by_act) else raw_bal_top_idx

        personas_list: list[dict[str, Any]] = []
        for p_entry in bundle["compiled_personas"]:
            pkey = p_entry["key"]
            p_lbl = p_entry["label_en"] if is_en else p_entry["label_zh"]
            req_ooc = p_entry["require_out_of_combat"]
            app_kinds = p_entry["apply_kinds"]
            is_app = (pkey == "balanced_v22") or (
                (not req_ooc or not in_combat) and (not app_kinds or k_str in app_kinds)
            )
            eff_bm = (p_entry["bar_multipliers_by_kind"].get(k_str) or p_entry["bar_multipliers"]) if is_app else {
                "synergy_mech": 1.0,
                "short_term_risk": 1.0,
                "long_term_boss": 1.0,
                "residual": 1.0,
            }
            eff_sm: dict[str, float] = (
                dict(p_entry["subcluster_multipliers_by_kind"].get(k_str) or p_entry["subcluster_multipliers"])
                if is_app
                else {}
            )
            g_syn = float(eff_bm["synergy_mech"])
            g_sh = float(eff_bm["short_term_risk"])
            g_lg = float(eff_bm["long_term_boss"])
            dg_syn = g_syn - 1.0
            dg_sh = g_sh - 1.0
            dg_lg = g_lg - 1.0
            sub_deltas: list[tuple[int, float]] = [
                (_SUBCLUSTER_KEY_TO_IDX[sk], float(sv) - 1.0)
                for sk, sv in eff_sm.items()
                if sk in _SUBCLUSTER_KEY_TO_IDX and abs(float(sv) - 1.0) > 1e-12
            ]

            has_concept_reweight = bool(
                is_app
                and bars_rows is not None
                and (
                    abs(dg_syn) > 1e-12
                    or abs(dg_sh) > 1e-12
                    or abs(dg_lg) > 1e-12
                    or (bool(sub_deltas) and sub12_rows is not None)
                )
            )
            has_guard_delta = bool(
                is_app
                and guardrail_logit_deltas
                and (
                    (k_str == "MAP" and p_entry.get("enable_map_guardrail"))
                    or (in_combat and p_entry.get("enable_combat_micro"))
                )
            )
            if has_concept_reweight or has_guard_delta:
                g_map = guardrail_logit_deltas if has_guard_delta else None
                if has_concept_reweight and bars_rows is not None:
                    use_sub = bool(sub_deltas and sub12_rows is not None)
                    if not use_sub:
                        if g_map is None:
                            z_leg_p = [
                                z_raw_list[ai]
                                + dg_syn * bars_rows[ai][0]
                                + dg_sh * bars_rows[ai][1]
                                + dg_lg * bars_rows[ai][2]
                                for ai in legal_unbanned
                            ]
                        else:
                            z_leg_p = [
                                z_raw_list[ai]
                                + dg_syn * bars_rows[ai][0]
                                + dg_sh * bars_rows[ai][1]
                                + dg_lg * bars_rows[ai][2]
                                + float(g_map.get(ai, 0.0))
                                for ai in legal_unbanned
                            ]
                    else:
                        assert sub12_rows is not None
                        if g_map is None:
                            z_leg_p = [
                                z_raw_list[ai]
                                + dg_syn * bars_rows[ai][0]
                                + dg_sh * bars_rows[ai][1]
                                + dg_lg * bars_rows[ai][2]
                                + sum(dsv * sub12_rows[ai][sci] for sci, dsv in sub_deltas)
                                for ai in legal_unbanned
                            ]
                        else:
                            z_leg_p = [
                                z_raw_list[ai]
                                + dg_syn * bars_rows[ai][0]
                                + dg_sh * bars_rows[ai][1]
                                + dg_lg * bars_rows[ai][2]
                                + sum(dsv * sub12_rows[ai][sci] for sci, dsv in sub_deltas)
                                + float(g_map.get(ai, 0.0))
                                for ai in legal_unbanned
                            ]
                else:
                    assert g_map is not None
                    z_leg_p = [z_raw_list[ai] + float(g_map.get(ai, 0.0)) for ai in legal_unbanned]
                z_max_p = max(z_leg_p)
                exp_p = [_exp(-60.0 if (zv - z_max_p) < -60.0 else (zv - z_max_p)) for zv in z_leg_p]
                sum_exp_p = sum(exp_p)
                inv_sum_p = 1.0 / (sum_exp_p if sum_exp_p > 1e-12 else 1e-12)
                probs_p = [ev * inv_sum_p for ev in exp_p]
                rank_order = sorted(range(n_leg), key=lambda pos: (-z_leg_p[pos], pos))
                p_top_pos = rank_order[0]
                p_top_ai = legal_unbanned[p_top_pos]
                p_top_prob = probs_p[p_top_pos]
            else:
                z_leg_p = z_leg_base
                probs_p = probs_base
                rank_order = rank_order_base
                p_top_ai = bal_eff_top_idx
                p_top_prob = base_prob_by_act.get(bal_eff_top_idx, probs_base[rank_order_base[0]])

            shifted = bool(pkey != "balanced_v22" and is_app and p_top_ai != bal_eff_top_idx)
            top_cands_p: list[dict[str, Any]] = [
                {
                    "action_idx": legal_unbanned[r_pos],
                    "label": act_lbls[legal_unbanned[r_pos]],
                    "logit": z_leg_p[r_pos],
                    "prob": round(probs_p[r_pos], 4),
                    "delta_prob": round(probs_p[r_pos] - base_prob_by_act[legal_unbanned[r_pos]], 4),
                }
                for r_pos in rank_order[:4]
            ]

            p_top_lbl = act_lbls[p_top_ai]
            if not is_app:
                scope_note = (
                    "Uses Balanced recommendation on this screen."
                    if is_en
                    else "当前画面保持均衡推荐。"
                )
            elif shifted:
                scope_note = (
                    f"Switches #1 to {p_top_lbl} ({p_top_prob * 100.0:.0f}%)."
                    if is_en
                    else f"切换后改选：{p_top_lbl}（{p_top_prob * 100.0:.0f}%）。"
                )
            else:
                scope_note = (
                    f"Matches Balanced #1: {p_top_lbl} ({p_top_prob * 100.0:.0f}%)."
                    if is_en
                    else f"与均衡推荐一致：{p_top_lbl}（{p_top_prob * 100.0:.0f}%）。"
                )

            personas_list.append(
                {
                    "key": pkey,
                    "label": p_lbl,
                    "applicable": bool(is_app),
                    "top_action_idx": p_top_ai,
                    "top_label": p_top_lbl,
                    "top_prob": round(p_top_prob, 4),
                    "shifted_from_balanced": shifted,
                    "bar_multipliers": {
                        "synergy_mech": g_syn,
                        "short_term_risk": g_sh,
                        "long_term_boss": g_lg,
                        "residual": 1.0,
                    },
                    "subcluster_multipliers": eff_sm,
                    "note": scope_note,
                    "candidates": top_cands_p,
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return {
            "available": True,
            "character": ch,
            "screen_kind": k_str,
            "in_combat": bool(in_combat),
            "affects_gameplay": False,
            "default_persona": "balanced_v22",
            "ledger": ledger_out,
            "personas": personas_list,
            "latency_ms": elapsed_ms,
        }

    def evaluate_sae_indicators(
        self,
        *,
        char_name: str,
        whitebox_out: dict[str, Any] | None,
        pol_res: dict[str, Any] | None,
        lang: str = "zh",
        max_strip_badges: int = 2,
        state: dict[str, Any] | None = None,
        eligible_archetype_ids: set[str] | frozenset[str] | None = None,
    ) -> dict[str, Any] | None:
        """Evaluate ``wb_val F1 >= 0.80`` TopK SAE residual-stream state indicators in ``< 0.05 ms`` (T17).

        Enforces:
          1. Strict ``whitebox_out["active"] == True`` SHA-256 gate (returns ``None`` when dormant).
          2. Exact bit-for-bit parity with ``t09_label_sae_features.py``:
             ``pre_sub = np.maximum(0.0, (h_final_0 - b_pre) @ W_enc_sub.T + b_enc_sub) >= tau``.
          3. Dual-F1 admission gate (both ``sae_single_latent_wb_val_f1 >= 0.80`` and
             ``sae_full_topk32_wb_val_f1 >= 0.80``) + 1-to-1 latent deduplication.
          4. Compact Top-Strip badge cap ``<= 2`` (filtering strictly to ``strip_badge_candidate == True``),
             while exposing all fired ``F1 >= 0.80`` indicators in ``active_indicators`` for Tab 0 & 1-50 floor Recap.
        """
        if not isinstance(whitebox_out, dict) or not whitebox_out.get("active"):
            return None
        if not isinstance(pol_res, dict) or not pol_res.get("ok"):
            return None

        ch = str(whitebox_out.get("character") or char_name or "").upper()
        bundle, err = self._get_role_bundle(ch)
        if bundle is None or err:
            return None

        b_pre: np.ndarray | None = bundle.get("sae_b_pre")
        w_enc_T: np.ndarray | None = bundle.get("sae_w_enc_T")
        b_enc: np.ndarray | None = bundle.get("sae_b_enc")
        compiled_inds: list[dict[str, Any]] = bundle.get("compiled_sae_indicators") or []
        if b_pre is None or w_enc_T is None or b_enc is None:
            return None

        wb_cap = pol_res.get("_wb_capture") if isinstance(pol_res.get("_wb_capture"), dict) else {}
        h0 = wb_cap.get("h_final_0")
        if not isinstance(h0, np.ndarray) or h0.ndim != 1 or h0.shape[0] != b_pre.shape[0]:
            return None

        t0 = time.perf_counter()
        is_en = str(lang or "zh").lower().startswith("en")
        h0_f32 = h0.astype(np.float32, copy=False)
        if not bool(np.all(np.isfinite(h0_f32))):
            return None

        pre_sub_np = np.maximum(np.float32(0.0), (h0_f32 - b_pre) @ w_enc_T + b_enc)
        cap_n = max(0, min(2, int(max_strip_badges)))

        # P1-03 & P2-1 consistency guard: when state or eligible_archetype_ids is supplied, enforce exact parity
        # with `evaluate_archetype_and_relic_resonance` (requiring >= 1 core non-basic card AND Top-2 cutoff!).
        arch_allow_set: set[str] | frozenset[str] | None = eligible_archetype_ids
        if arch_allow_set is None and isinstance(state, dict) and "deck" in state:
            compiled_archs_s: list[dict[str, Any]] = bundle.get("compiled_archetypes") or []
            if compiled_archs_s:
                owned_cc: dict[str, int] = {}
                for e in (state.get("deck") or ()):
                    if e:
                        cnt_e = int(e[3]) if len(e) > 3 else 1
                        if cnt_e > 0:
                            cnm_e = str(e[0])
                            owned_cc[cnm_e] = owned_cc.get(cnm_e, 0) + cnt_e
                owned_ns_rel: list[str] = []
                relic_idx_s: dict[str, dict[str, Any]] = bundle.get("relic_causal_index") or {}
                cat_rm_s: dict[str, dict[str, Any]] = bundle.get("cat_relic_meta") or {}
                seen_rs: set[str] = set()
                for re_it in (state.get("relics") or ()):
                    if re_it:
                        rid_e = str(re_it[0])
                        if rid_e and rid_e not in seen_rs and rid_e not in RELIC_EXCLUDED_SINGLEPLAYER_IDS:
                            seen_rs.add(rid_e)
                            ri_s = relic_idx_s.get(rid_e)
                            st_s = str(ri_s["source_tag"]) if ri_s is not None else classify_relic_dual_tags(rid_e, cat_rm_s.get(rid_e))[0]
                            if st_s != "starter":
                                owned_ns_rel.append(rid_e)
                pre_sub_l = pre_sub_np.tolist()
                sc_list: list[tuple[float, float, str]] = []
                for arch_s in compiled_archs_s:
                    cw_s: dict[str, float] = arch_s["card_weights"]
                    rw_s: dict[str, float] = arch_s["relic_weights"]
                    raw_dsc = 0.0
                    has_cc = False
                    for c_k, cnt_k in owned_cc.items():
                        w_ck = cw_s.get(c_k, 0.0)
                        if w_ck > 0.0:
                            raw_dsc += (1.0 if cnt_k <= 1 else (1.5 if cnt_k == 2 else 2.0)) * w_ck
                            if w_ck >= 0.18:
                                has_cc = True
                    if not has_cc or raw_dsc <= 0.0:
                        continue
                    for r_k in owned_ns_rel:
                        w_rk = rw_s.get(r_k, 0.0)
                        if w_rk > 0.0:
                            raw_dsc += w_rk
                    dk_s = min(1.0, max(0.0, raw_dsc / arch_s["deck_norm_scale"]))
                    if arch_s["sub_positions"]:
                        raw_ss = float(arch_s["sae_bias"])
                        for sp_i, sw_i in zip(arch_s["sub_positions"], arch_s["sub_weights"]):
                            raw_ss += float(sw_i) * float(pre_sub_l[sp_i])
                        sae_s = min(1.0, max(0.0, raw_ss / arch_s["sae_norm_scale"]))
                        c01_s = 0.55 * sae_s + 0.45 * dk_s
                    else:
                        c01_s = dk_s
                    sc_list.append((c01_s, dk_s, str(arch_s["archetype_id"])))
                sc_list.sort(key=lambda t: (-t[0], -t[1], t[2]))
                picked_aids: list[str] = []
                if sc_list and sc_list[0][0] >= 0.16:
                    for c01_s, _dks, aid_s in sc_list[:2]:
                        if c01_s < 0.12 and len(picked_aids) >= 1:
                            break
                        picked_aids.append(aid_s)
                arch_allow_set = frozenset(picked_aids)
            else:
                arch_allow_set = frozenset()

        scored: list[tuple[tuple[int, float, float, str], dict[str, Any]]] = []
        sae_ind_fast = bundle.get("sae_ind_fast")
        if sae_ind_fast is not None and len(compiled_inds) > 0:
            ind_w_T, ind_bias, ind_taus, ind_prios, ind_neg_f1s, ind_cids, tmpls_zh, tmpls_en = sae_ind_fast
            acts_list = (pre_sub_np.astype(np.float64) @ ind_w_T + ind_bias).tolist()
            tmpls = tmpls_en if is_en else tmpls_zh
            for act_val, tau, src_prio, neg_f1, cid_s, tmpl in zip(
                acts_list, ind_taus, ind_prios, ind_neg_f1s, ind_cids, tmpls
            ):
                if act_val <= 0.0 or act_val < tau or not math.isfinite(act_val):
                    continue
                if arch_allow_set is not None and tmpl["target_source"] == "archetype_subspace" and cid_s not in arch_allow_set:
                    continue
                conf_ratio = act_val / (tau if tau > 1e-6 else 1e-6)
                item = tmpl.copy()
                item["latent_indices"] = list(tmpl["latent_indices"])
                item["activation"] = round(act_val, 5)
                item["confidence_ratio"] = round(conf_ratio, 3)
                scored.append(((src_prio, -conf_ratio, neg_f1, cid_s), item))
        else:
            pre_sub = pre_sub_np.tolist()
            for ind in compiled_inds:
                if "sub_positions" in ind and "sub_weights" in ind:
                    act_val = float(ind.get("bias", 0.0))
                    for spos_i, sw_i in zip(ind["sub_positions"], ind["sub_weights"]):
                        act_val += float(sw_i) * float(pre_sub[spos_i])
                else:
                    act_val = float(pre_sub[ind["sub_pos"]])
                tau = float(ind["threshold"])
                if not math.isfinite(act_val) or act_val <= 0.0 or act_val < tau:
                    continue
                tsrc = ind["target_source"]
                if arch_allow_set is not None and tsrc == "archetype_subspace" and str(ind["concept_id"]) not in arch_allow_set:
                    continue
                conf_ratio = act_val / max(1e-6, tau)
                if tsrc == "internal_model_belief":
                    src_lbl = "Internal Belief" if is_en else "内部信念"
                    src_prio = 0
                elif tsrc == "archetype_subspace":
                    src_lbl = "Archetype" if is_en else "构筑流派"
                    src_prio = 0
                else:
                    src_lbl = "State Latent" if is_en else "局面表征"
                    src_prio = 1
                lat_ids = list(ind.get("latent_indices") or [int(ind["latent_idx"])])
                item = {
                    "concept_id": ind["concept_id"],
                    "label": ind["name_en"] if is_en else ind["name_zh"],
                    "name_zh": ind["name_zh"],
                    "name_en": ind["name_en"],
                    "target_source": tsrc,
                    "source_label": src_lbl,
                    "strip_badge_candidate": bool(ind["strip_badge_candidate"]),
                    "is_multi_latent": bool(ind.get("is_multi_latent", False)),
                    "k_latents": len(lat_ids),
                    "latent_idx": int(ind["latent_idx"]),
                    "latent_indices": lat_ids,
                    "metric_kind": str(ind.get("metric_kind", "f1")),
                    "activation": round(act_val, 5),
                    "threshold": round(tau, 5),
                    "confidence_ratio": round(conf_ratio, 3),
                    "wb_val_f1": round(float(ind["wb_val_f1"]), 4),
                    "wb_val_r2": round(float(ind.get("wb_val_r2", 0.0)), 4),
                    "wb_val_auroc": round(float(ind.get("wb_val_auroc", 0.0)), 4),
                    "topk32_wb_val_f1": round(float(ind["topk32_wb_val_f1"]), 4),
                    "probe_wb_val_f1": round(float(ind["probe_wb_val_f1"]), 4),
                }
                sort_key = (src_prio, -conf_ratio, -float(ind["wb_val_f1"]), str(ind["concept_id"]))
                scored.append((sort_key, item))

        scored.sort(key=lambda kv: kv[0])
        active_indicators = [kv[1] for kv in scored]
        strip_badges = [dict(x) for x in active_indicators if x["strip_badge_candidate"]][:cap_n]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return {
            "available": True,
            "character": ch,
            "affects_gameplay": False,
            "f1_gate": round(float(bundle.get("sae_f1_gate", 0.80)), 2),
            "admitted_catalog_count": len(compiled_inds),
            "max_strip_badges": cap_n,
            "strip_badges": strip_badges,
            "active_indicators": active_indicators,
            "latency_ms": elapsed_ms,
        }

    def evaluate_archetype_and_relic_resonance(
        self,
        *,
        char_name: str,
        kind_name: str,
        frame: Any,
        state: dict[str, Any],
        vocab: Any,
        whitebox_out: dict[str, Any] | None,
        pol_res: dict[str, Any] | None,
        radar_eng: Any,
        cf_candidates: list[dict[str, Any]] | None = None,
        action_labels: list[str] | None = None,
        lang: str = "zh",
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Evaluate W2-02 Archetype Completion (`archetype_eval`) & Bi-Directional Relic Resonance (`relic_eval`).

        Strictly gated on ``whitebox_out["active"] is True`` (returns ``(None, None)`` when Slot 3 is dormant).
        """
        if not isinstance(whitebox_out, dict) or not whitebox_out.get("active"):
            return None, None
        if not isinstance(pol_res, dict) or not pol_res.get("ok"):
            return None, None

        t0 = time.perf_counter()
        ch = str(whitebox_out.get("character") or char_name or state.get("character") or "IRONCLAD").upper()
        bundle, err = self._get_role_bundle(ch)
        if bundle is None or err:
            return None, None

        is_en = str(lang or "zh").lower().startswith("en")
        card_names: list[str] = bundle["synergy_card_names"]
        card_to_idx: dict[str, int] = bundle["synergy_card_to_idx"]
        relic_idx_map: dict[str, dict[str, Any]] = bundle.get("relic_causal_index") or {}
        cat_relic_meta: dict[str, dict[str, Any]] = bundle.get("cat_relic_meta") or {}

        def _card_disp(cid_s: str) -> str:
            if radar_eng is not None and hasattr(radar_eng, "card_label"):
                try:
                    return str(radar_eng.card_label(cid_s, 0, lang=lang))
                except Exception:
                    return cid_s
            return cid_s

        def _relic_disp(rid_s: str) -> str:
            if radar_eng is not None and hasattr(radar_eng, "relic_label"):
                try:
                    return str(radar_eng.relic_label(rid_s, lang=lang))
                except Exception:
                    return rid_s
            return rid_s

        # 1) Parse owned non-basic cards and owned relics
        n_pool = len(card_names)
        cnt_arr = [0] * n_pool
        owned_card_idxs: list[int] = []
        owned_card_counts: dict[str, int] = {}
        for entry in state.get("deck") or ():
            if entry:
                cnm = str(entry[0])
                cnt = int(entry[3]) if len(entry) > 3 else 1
                if cnt <= 0:
                    continue
                ci = card_to_idx.get(cnm)
                if ci is not None:
                    if cnt_arr[ci] == 0:
                        owned_card_idxs.append(ci)
                    cnt_arr[ci] += cnt
                    owned_card_counts[cnm] = cnt_arr[ci]

        owned_relic_ids: list[str] = []
        owned_relic_set: set[str] = set()
        owned_nonstarter_relics: list[str] = []
        for r_entry in state.get("relics") or ():
            if r_entry:
                rid = str(r_entry[0])
                if rid and rid not in owned_relic_set and rid not in RELIC_EXCLUDED_SINGLEPLAYER_IDS:
                    owned_relic_set.add(rid)
                    owned_relic_ids.append(rid)
                    rinfo = relic_idx_map.get(rid)
                    stag = str(rinfo["source_tag"]) if rinfo is not None else classify_relic_dual_tags(rid, cat_relic_meta.get(rid))[0]
                    if stag != "starter":
                        owned_nonstarter_relics.append(rid)

        def _copy_wt(cnt_v: int) -> float:
            return 1.0 if cnt_v <= 1 else (1.5 if cnt_v == 2 else 2.0)

        # 2) Compute SAE pre-activations once if available
        b_pre: np.ndarray | None = bundle.get("sae_b_pre")
        w_enc_T: np.ndarray | None = bundle.get("sae_w_enc_T")
        b_enc: np.ndarray | None = bundle.get("sae_b_enc")
        wb_cap = pol_res.get("_wb_capture") if isinstance(pol_res.get("_wb_capture"), dict) else {}
        h0 = wb_cap.get("h_final_0")
        pre_sub: list[float] | None = None
        if (
            b_pre is not None
            and w_enc_T is not None
            and b_enc is not None
            and isinstance(h0, np.ndarray)
            and h0.ndim == 1
            and h0.shape[0] == b_pre.shape[0]
        ):
            h0_f32 = h0.astype(np.float32, copy=False)
            if bool(np.all(np.isfinite(h0_f32))):
                pre_sub = np.maximum(np.float32(0.0), (h0_f32 - b_pre) @ w_enc_T + b_enc).tolist()

        # 3) Archetype Evaluation (`archetype_eval`)
        compiled_archs: list[dict[str, Any]] = bundle.get("compiled_archetypes") or []
        is_starter_only = (len(owned_card_idxs) == 0 and len(owned_nonstarter_relics) == 0)
        top_archs_out: list[dict[str, Any]] = []
        held_engines_out: list[dict[str, Any]] = []
        missing_pieces_out: list[dict[str, Any]] = []
        is_undetermined = is_starter_only

        if not is_starter_only and compiled_archs:
            scored_archs: list[tuple[float, float, float, dict[str, Any]]] = []
            for arch in compiled_archs:
                cw_map: dict[str, float] = arch["card_weights"]
                rw_map: dict[str, float] = arch["relic_weights"]
                raw_deck_sc = 0.0
                has_core_card = False
                for cnm_o, cnt_o in owned_card_counts.items():
                    w_c = cw_map.get(cnm_o, 0.0)
                    if w_c > 0.0:
                        raw_deck_sc += _copy_wt(cnt_o) * w_c
                        if w_c >= 0.18:
                            has_core_card = True
                for rid_o in owned_nonstarter_relics:
                    w_r = rw_map.get(rid_o, 0.0)
                    if w_r > 0.0:
                        raw_deck_sc += w_r
                deck_score = min(1.0, max(0.0, raw_deck_sc / arch["deck_norm_scale"]))

                if pre_sub is not None and arch["sub_positions"]:
                    raw_sae = float(arch["sae_bias"])
                    for sp_i, sw_i in zip(arch["sub_positions"], arch["sub_weights"]):
                        raw_sae += float(sw_i) * float(pre_sub[sp_i])
                    sae_score = min(1.0, max(0.0, raw_sae / arch["sae_norm_scale"]))
                    # Strict zero-component guard (F-03 & P1-03): require >= 1 owned core non-basic card of the
                    # archetype (has_core_card), so a 0-archetype-card starter deck + 1 generic relic never false-fires.
                    comp_01 = (0.55 * sae_score + 0.45 * deck_score) if (raw_deck_sc > 0.0 and has_core_card) else 0.0
                else:
                    sae_score = deck_score
                    comp_01 = deck_score if (raw_deck_sc > 0.0 and has_core_card) else 0.0

                scored_archs.append((comp_01, sae_score, deck_score, arch))

            scored_archs.sort(key=lambda t: (-t[0], -t[2], str(t[3]["archetype_id"])))
            if not scored_archs or scored_archs[0][0] < 0.16:
                is_undetermined = True
            else:
                for comp_01, sae_sc, dk_sc, arch in scored_archs[:2]:
                    if comp_01 < 0.12 and len(top_archs_out) >= 1:
                        break
                    top_archs_out.append(
                        {
                            "archetype_id": arch["archetype_id"],
                            "label": arch["name_en"] if is_en else arch["name_zh"],
                            "name_zh": arch["name_zh"],
                            "name_en": arch["name_en"],
                            "completion_pct": round(comp_01 * 100.0, 1),
                            "sae_score": round(sae_sc, 4),
                            "deck_score": round(dk_sc, 4),
                            "wb_val_r2": round(float(arch["wb_val_r2"]), 4),
                            "wb_val_auroc": round(float(arch["wb_val_auroc"]), 4),
                            "latent_indices": list(arch["latent_indices"]),
                        }
                    )
                lead_archs = [t[3] for t in scored_archs[: max(1, len(top_archs_out))]]
                # Held core engines (cards + non-starter relics)
                eng_cands: list[tuple[float, dict[str, Any]]] = []
                seen_eng: set[tuple[str, str]] = set()
                for li_a, arch in enumerate(lead_archs):
                    mult_a = 1.0 if li_a == 0 else 0.65
                    for cnm_o, cnt_o in owned_card_counts.items():
                        wc = arch["card_weights"].get(cnm_o, 0.0) * mult_a
                        if wc >= 0.18 and ("card", cnm_o) not in seen_eng:
                            seen_eng.add(("card", cnm_o))
                            eng_cands.append(
                                (
                                    wc * _copy_wt(cnt_o),
                                    {
                                        "kind": "card",
                                        "id": cnm_o,
                                        "display_name": _card_disp(cnm_o) + (f" ×{cnt_o}" if cnt_o > 1 else ""),
                                        "role_weight": round(wc, 3),
                                    },
                                )
                            )
                    for rid_o in owned_nonstarter_relics:
                        wr = arch["relic_weights"].get(rid_o, 0.0) * mult_a
                        if wr >= 0.18 and ("relic", rid_o) not in seen_eng:
                            seen_eng.add(("relic", rid_o))
                            rinfo_o = relic_idx_map.get(rid_o) or {}
                            stag_o = str(rinfo_o.get("source_tag") or "regular_drop")
                            scls_o = bool(rinfo_o.get("is_class_exclusive", False))
                            eng_cands.append(
                                (
                                    wr,
                                    {
                                        "kind": "relic",
                                        "id": rid_o,
                                        "display_name": _relic_disp(rid_o),
                                        "role_weight": round(wr, 3),
                                        "source_tag": stag_o,
                                        "source_label": format_relic_source_label(stag_o, scls_o, is_en=is_en),
                                    },
                                )
                            )
                eng_cands.sort(key=lambda kv: (-kv[0], kv[1]["id"]))
                held_engines_out = [kv[1] for kv in eng_cands[:4]]

                # Top-3 missing puzzle pieces (unowned core cards + non-starter aura/macro relics)
                miss_cands: list[tuple[float, dict[str, Any]]] = []
                seen_miss: set[tuple[str, str]] = set()
                for li_a, arch in enumerate(lead_archs):
                    mult_a = 1.0 if li_a == 0 else 0.60
                    for cnm_m, wc_m in arch["core_cards_ranked"][:6]:
                        if cnm_m in owned_card_counts or ("card", cnm_m) in seen_miss:
                            continue
                        sc_m = wc_m * mult_a
                        if sc_m >= 0.20:
                            seen_miss.add(("card", cnm_m))
                            miss_cands.append(
                                (
                                    sc_m,
                                    {
                                        "kind": "card",
                                        "id": cnm_m,
                                        "display_name": _card_disp(cnm_m),
                                        "fit_score": round(sc_m, 3),
                                    },
                                )
                            )
                    for rid_m, wr_m in arch["core_relics_ranked"][:4]:
                        if rid_m in owned_relic_set or ("relic", rid_m) in seen_miss:
                            continue
                        rinfo_m = relic_idx_map.get(rid_m) or {}
                        stag_m = str(rinfo_m.get("source_tag") or "regular_drop")
                        if stag_m == "starter":
                            continue
                        scls_m = bool(rinfo_m.get("is_class_exclusive", False))
                        sc_m = wr_m * mult_a
                        if sc_m >= 0.22:
                            seen_miss.add(("relic", rid_m))
                            miss_cands.append(
                                (
                                    sc_m,
                                    {
                                        "kind": "relic",
                                        "id": rid_m,
                                        "display_name": _relic_disp(rid_m),
                                        "fit_score": round(sc_m, 3),
                                        "source_tag": stag_m,
                                        "source_label": format_relic_source_label(stag_m, scls_m, is_en=is_en),
                                    },
                                )
                            )
                miss_cands.sort(key=lambda kv: (-kv[0], kv[1]["kind"], kv[1]["id"]))
                missing_pieces_out = [kv[1] for kv in miss_cands[:3]]
        else:
            is_undetermined = True

        if is_starter_only:
            arch_status = "Undetermined / Starter Deck" if is_en else "流派未定型 / 过渡期"
            arch_note = (
                "Starter deck has no archetype bias yet; updates automatically once core cards or build relics are drafted."
                if is_en
                else "起手基础牌尚无流派偏向，抓入机制牌或核心遗物后自动评估成型度。"
            )
        elif not compiled_archs:
            arch_status = "Transitional Build" if is_en else "流派过渡期"
            arch_note = (
                "Subspace reader on standby; using direct causal card-relic synergy puzzle below."
                if is_en
                else "当前处于流派过渡期，请结合下方权重协同拼图观察单卡与遗物联动。"
            )
        elif is_undetermined:
            arch_status = "Undetermined / Transitional" if is_en else "流派未定型 / 过渡期"
            arch_note = (
                "Deck is still in early transition (<16% archetype convergence); prioritize survival & flexible value."
                if is_en
                else "当前牌组仍处早期过渡（单一流派收敛度 <16%），宜优先兼顾眼前战力与灵活过渡。"
            )
        else:
            arch_status = top_archs_out[0]["label"] if top_archs_out else ("Formed" if is_en else "流派成型中")
            arch_note = ""

        archetype_eval = {
            "available": True,
            "subspace_mounted": len(compiled_archs) > 0,
            "character": ch,
            "affects_gameplay": False,
            "is_undetermined_starter": bool(is_undetermined),
            "status_label": arch_status,
            "note": arch_note,
            "held_nonbasic_cards": len(owned_card_idxs),
            "held_nonstarter_relics": len(owned_nonstarter_relics),
            "top_archetypes": top_archs_out,
            "held_core_engines": held_engines_out,
            "missing_puzzle_pieces": missing_pieces_out,
        }

        # 4) Bi-Directional Relic Resonance (`relic_eval`):
        #    (a) Helper to score any relic against currently held cards
        def _score_relic_with_deck(rid_q: str) -> dict[str, Any]:
            rinfo = relic_idx_map.get(rid_q)
            if rinfo is None:
                stag_q, scls_q, emode_q = classify_relic_dual_tags(rid_q, cat_relic_meta.get(rid_q))
                id_prem_q = 0.0
                dpwin_q = 0.0
                inst_gain_q = 0.0
                macro_sc_q = 0.0
                cvec_q = (bundle.get("synergy_relic_rows") or {}).get(rid_q)
                is_inst_q = (emode_q == "instant_on_pickup")
                true_causal_q = False
            else:
                stag_q = str(rinfo["source_tag"])
                scls_q = bool(rinfo["is_class_exclusive"])
                emode_q = str(rinfo["eval_mode_tag"])
                is_inst_q = bool(rinfo["is_instant_pickup"])
                id_prem_q = float(rinfo["intrinsic_id_premium"])
                dpwin_q = float(rinfo["delta_pwin_logit"])
                inst_gain_q = float(rinfo["instant_net_gain"])
                macro_sc_q = float(rinfo["macro_turn_score"])
                cvec_q = rinfo.get("card_vec_rows")
                true_causal_q = bool(rinfo.get("has_true_causal", False))

            res_lift = 0.0
            res_cards: list[tuple[float, str]] = []
            if (not is_inst_q) and isinstance(cvec_q, list) and len(cvec_q) == n_pool and owned_card_idxs:
                for ci_o in owned_card_idxs:
                    val_cr = float(cvec_q[ci_o])
                    if val_cr > 0.04:
                        w_cr = _copy_wt(cnt_arr[ci_o]) * val_cr
                        res_lift += w_cr
                        res_cards.append((w_cr, card_names[ci_o]))
                res_cards.sort(key=lambda t: (-t[0], t[1]))

            top_res_cards = [
                {
                    "card_id": cnm_r,
                    "display_name": _card_disp(cnm_r) + (f" ×{owned_card_counts[cnm_r]}" if owned_card_counts.get(cnm_r, 1) > 1 else ""),
                    "lift": round(l_val, 3),
                }
                for l_val, cnm_r in res_cards[:3]
            ]
            if is_inst_q:
                res_sum = (
                    "Instant on-pickup settlement (evaluated via post-pickup state & ID premium, not empty aura)"
                    if is_en
                    else "拾取即刻结算型（按选拿偏置与拾取后状态评估，不计空壳牌组光环）"
                )
            elif top_res_cards:
                sep = ", " if is_en else "、"
                joined_c = sep.join(f"{rc['display_name']} (+{rc['lift']:.2f})" for rc in top_res_cards[:3])
                res_sum = f"Resonates w/ held: {joined_c}" if is_en else f"共振已持：{joined_c}"
            elif emode_q == "macro_rule_economy":
                res_sum = (
                    "Out-of-combat route / economy / rest rule effect"
                    if is_en
                    else "局外路线 / 商店经济 / 火堆规则增益"
                )
            else:
                res_sum = (
                    "General combat value (no strong card-specific lock yet)"
                    if is_en
                    else "通用战斗增益（当前已持牌暂无特化绑定）"
                )

            return {
                "relic_id": rid_q,
                "display_name": _relic_disp(rid_q),
                "source_tag": stag_q,
                "source_label": format_relic_source_label(stag_q, scls_q, is_en=is_en),
                "is_class_exclusive": scls_q,
                "eval_mode_tag": emode_q,
                "eval_mode_label": format_relic_eval_mode_label(emode_q, is_en=is_en),
                "is_instant_pickup": is_inst_q,
                "has_true_causal": true_causal_q,
                "intrinsic_id_premium": round(id_prem_q, 3),
                "delta_pwin_logit": round(dpwin_q, 4),
                "instant_net_gain": round(inst_gain_q, 4),
                "macro_turn_score": round(macro_sc_q, 4),
                "deck_resonance_lift": round(res_lift, 3),
                "resonating_cards": top_res_cards,
                "resonance_summary": res_sum,
            }

        #    (b) Wishlist Top-3 unowned non-starter resonating relics
        wishlist_relics: list[dict[str, Any]] = []
        if owned_card_idxs:
            cand_w_relics: list[tuple[float, float, str]] = []
            for rid_w, rinfo_w in relic_idx_map.items():
                if rid_w in owned_relic_set or rinfo_w["source_tag"] == "starter" or rinfo_w["is_instant_pickup"]:
                    continue
                cvec_w = rinfo_w.get("card_vec_rows")
                if not isinstance(cvec_w, list) or len(cvec_w) != n_pool:
                    continue
                rlift_w = 0.0
                for ci_o in owned_card_idxs:
                    v_cr = float(cvec_w[ci_o])
                    if v_cr > 0.04:
                        rlift_w += _copy_wt(cnt_arr[ci_o]) * v_cr
                if rlift_w >= 0.25:
                    cand_w_relics.append((rlift_w, float(rinfo_w.get("intrinsic_id_premium", 0.0)), rid_w))
            cand_w_relics.sort(key=lambda t: (-t[0], -t[1], t[2]))
            for _, _, rid_top in cand_w_relics[:3]:
                wishlist_relics.append(_score_relic_with_deck(rid_top))

        #    (c) Offered candidate relics on SHOP / BUNDLE / EVENT / TREASURE / REWARD
        offered_relics: list[dict[str, Any]] = []
        k_upper = str(kind_name or "").upper()
        if k_upper in _RELIC_OFFER_SCREEN_KINDS:
            seen_off_rids: set[str] = set()
            off_specs: list[tuple[str, int, int]] = []  # (relic_id, action_idx, price)
            labels_list = list(action_labels or ())

            if frame is not None and vocab is not None:
                try:
                    acts_t = frame.table(Table.ACTIONS)
                    opts_t = frame.table(Table.OPTIONS)
                    rels_t = frame.table(Table.RELICS)
                    refs_t = frame.table(Table.REFS)
                    ev_flags = int(frame.gvals[G.EVENT_FLAGS]) if hasattr(frame, "gvals") else 0
                    for ai_r in range(len(acts_t)):
                        if int(acts_t[ai_r, ActionCol.VERB]) != int(Verb.CHOOSE_OPTION):
                            continue
                        if int(acts_t[ai_r, ActionCol.SRC_TABLE]) != int(Table.OPTIONS):
                            continue
                        orow = int(acts_t[ai_r, ActionCol.SRC_ROW])
                        if not (0 <= orow < len(opts_t)):
                            continue
                        oflags = int(opts_t[orow, OptionCol.FLAGS])
                        if oflags & int(OptionFlag.LOCKED | OptionFlag.LETHAL | OptionFlag.IS_PROCEED):
                            continue
                        okind = int(opts_t[orow, OptionCol.KIND])
                        price_r = max(0, int(opts_t[orow, OptionCol.PRICE]))
                        rtbl = int(opts_t[orow, OptionCol.REF_TABLE])
                        rrow = int(opts_t[orow, OptionCol.REF_ROW])
                        rid_found = ""
                        if rtbl == int(Table.RELICS) and 0 <= rrow < len(rels_t):
                            if k_upper != "EVENT" or ((ev_flags & 2) and not (ev_flags & 4)):
                                rid_found = str(vocab.name("relic", int(rels_t[rrow, RelicCol.RELIC_ID])))
                        elif okind in (int(OptionKind.TREASURE_RELIC), int(OptionKind.BUNDLE)) or (
                            k_upper == "BUNDLE"
                        ):
                            roff = int(opts_t[orow, OptionCol.REF_OFF])
                            rcnt = int(opts_t[orow, OptionCol.REF_CNT])
                            for rf_i in range(max(0, roff), min(len(refs_t), max(0, roff) + max(0, rcnt))):
                                if int(refs_t[rf_i, RefCol.CATEGORY]) == int(RefCategory.RELIC):
                                    rid_found = str(vocab.name("relic", int(refs_t[rf_i, RefCol.VOCAB_ID])))
                                    break
                        if rid_found and rid_found not in RELIC_EXCLUDED_SINGLEPLAYER_IDS and not rid_found.startswith("<"):
                            if rid_found not in seen_off_rids:
                                seen_off_rids.add(rid_found)
                                off_specs.append((rid_found, ai_r, price_r))
                    # Also pick up any explicit ItemZone.OFFER rows in Table.RELICS not yet bound to an action
                    for r_ri in range(len(rels_t)):
                        if int(rels_t[r_ri, RelicCol.ZONE]) == int(ItemZone.OFFER):
                            rid_z = str(vocab.name("relic", int(rels_t[r_ri, RelicCol.RELIC_ID])))
                            if (
                                rid_z
                                and rid_z not in seen_off_rids
                                and rid_z not in RELIC_EXCLUDED_SINGLEPLAYER_IDS
                                and not rid_z.startswith("<")
                            ):
                                seen_off_rids.add(rid_z)
                                off_specs.append((rid_z, -1, 0))
                except Exception:
                    pass

            for cf_c in cf_candidates or ():
                if isinstance(cf_c, dict) and cf_c.get("edit_kind") == "add_relic":
                    rid_c = str(cf_c.get("relic_id") or "")
                    if rid_c and rid_c not in seen_off_rids and rid_c not in RELIC_EXCLUDED_SINGLEPLAYER_IDS:
                        seen_off_rids.add(rid_c)
                        off_specs.append((rid_c, int(cf_c.get("action_idx", -1)), int(cf_c.get("price", 0))))

            for rid_off, ai_off, pr_off in off_specs[:8]:
                scored_r = _score_relic_with_deck(rid_off)
                scored_r["action_idx"] = int(ai_off)
                scored_r["action_label"] = (
                    str(labels_list[ai_off]) if (0 <= ai_off < len(labels_list) and labels_list[ai_off]) else scored_r["display_name"]
                )
                scored_r["price"] = int(pr_off)
                offered_relics.append(scored_r)

        held_tagged = [_score_relic_with_deck(rid_h) for rid_h in owned_nonstarter_relics[:8]]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        archetype_eval["latency_ms"] = elapsed_ms
        relic_eval = {
            "available": True,
            "character": ch,
            "screen_kind": k_upper,
            "affects_gameplay": False,
            "causal_matrix_mounted": bundle.get("relic_synergy_causal") is not None,
            "catalog_relic_count": len(relic_idx_map),
            "held_relics": held_tagged,
            "wishlist_relics": wishlist_relics,
            "offered_relics": offered_relics,
            "latency_ms": elapsed_ms,
        }
        return archetype_eval, relic_eval

    def evaluate_map_pmno_guardrail(
        self,
        *,
        char_name: str,
        kind_name: str,
        frame: Any,
        state: dict[str, Any],
        vocab: Any,
        pol_res: dict[str, Any] | None,
        policy_out: dict[str, Any] | None,
        whitebox_out: dict[str, Any] | None,
        action_labels: list[str] | None,
        score_2frames_fn: Callable[[bytes, bytes], tuple[np.ndarray, np.ndarray] | None] | None = None,
        run_2frame_expansion: bool = True,
        lang: str = "zh",
    ) -> dict[str, Any] | None:
        """Evaluate Map '?' PMNO Fight-Odds Blindspot Guardrail via 2-Frame Protocol Expansion + Slot-3 LoRA (T18-A).

        Cross-version design:
          - Primary guardrail uses exact 2-frame protocol expansion (``Monster`` vs ``Event``, weighted by
            ``p_fight = (prob_monster + prob_elite) / 10000``) over ``Slot 1`` whenever ``policy_out["mounted"]``
            is ``True`` (works across ANY ``Slot 1`` checkpoint version, even if ``Slot 3`` SHA-256 is inactive!).
          - When ``Slot 3`` ``whitebox_out["active"]`` is ``True``, also evaluates ``map_pmno_lora_<CHAR>.pt`` in
            ``< 0.05 ms`` (serving both as Phase-1 instant preview under ``defer_attribution=True`` and as companion
            verification).
        """
        if (
            kind_name != "MAP"
            or frame is None
            or vocab is None
            or not isinstance(policy_out, dict)
            or not policy_out.get("mounted")
            or bool((policy_out.get("audit") or {}).get("external_conflict", False))
            or not isinstance(pol_res, dict)
            or not pol_res.get("ok")
        ):
            return None

        t0 = time.perf_counter()
        is_en = str(lang or "zh").lower().startswith("en")
        ch = str((whitebox_out or {}).get("character") or state.get("character") or char_name or "IRONCLAD").upper()
        wb_active = bool(isinstance(whitebox_out, dict) and whitebox_out.get("active"))
        bundle: dict[str, Any] | None = None
        if wb_active:
            bundle = self._role_bundles.get(ch)
            if bundle is None:
                bundle, _ = self._get_role_bundle(ch)
        lora_cfg = bundle.get("lora_compiled") if isinstance(bundle, dict) else None
        gate_min = float(lora_cfg["gate_pmno_min"]) if isinstance(lora_cfg, dict) else 0.35

        t_list = getattr(frame, "tables", None)
        if isinstance(t_list, list):
            acts_t = t_list[_T_ACTIONS]
            mnodes = t_list[_T_MAP_NODES]
        else:
            acts_t = frame.table(_T_ACTIONS)
            mnodes = frame.table(_T_MAP_NODES)
        if acts_t is None or mnodes is None:
            return None
        n_act = int(acts_t.shape[0])
        n_mn = int(mnodes.shape[0])
        if n_act < 2 or n_mn == 0:
            return {
                "available": True,
                "evaluated": False,
                "reason": "single_action",
                "guardrail_triggered": False,
                "affects_gameplay": False,
            }

        _isfinite = math.isfinite
        rl_in = pol_res.get("raw_logits")
        z_raw: list[float] | None = None
        if isinstance(rl_in, np.ndarray) and rl_in.shape[0] >= n_act:
            cand_z: list[float] = rl_in[:n_act].tolist()
            if any(_isfinite(x) for x in cand_z):
                z_raw = cand_z
        if z_raw is None:
            z_raw = [math.nan] * n_act
            for a_row in pol_res.get("actions") or ():
                ri = int(a_row.get("row", -1))
                if 0 <= ri < n_act:
                    z_raw[ri] = float(a_row.get("logit", math.nan))

        acts_pol = pol_res.get("actions") or ()
        banned_set = {int(a.get("row", -1)) for a in acts_pol if a.get("banned")} if acts_pol else None
        acts_rows = acts_t.tolist()
        travel_actions: list[int] = []
        travel_node_by_act: dict[int, int] = {}
        for ai in range(n_act):
            if (banned_set is not None and ai in banned_set) or not _isfinite(z_raw[ai]):
                continue
            arow_i = acts_rows[ai]
            if arow_i[_AC_VERB] == _V_TRAVEL and arow_i[_AC_SRC_TABLE] == _T_MAP_NODES:
                mr = arow_i[_AC_SRC_ROW]
                if 0 <= mr < n_mn:
                    travel_actions.append(ai)
                    travel_node_by_act[ai] = mr

        if len(travel_actions) < 2:
            return {
                "available": True,
                "evaluated": False,
                "reason": "single_travel_branch",
                "guardrail_triggered": False,
                "affects_gameplay": False,
            }

        vid_key = id(vocab)
        unk_pt_id = self._unk_pt_id_cache.get(vid_key)
        if unk_pt_id is None:
            unk_pt_id = int(vocab.id("enum:MapPointType", "Unknown"))
            self._unk_pt_id_cache[vid_key] = unk_pt_id

        pmno_map: dict[int, tuple[float, float, float]] = {}
        pub_rows = getattr(frame, "pub_rows", None)
        pub_off = getattr(frame, "pub_off", None)
        if pub_rows is not None and pub_off is not None and len(pub_rows) > 4 and pub_rows[4] > 0:
            n_pm, o_pm = pub_rows[4], pub_off[4]
            pm_words: list[int] = frame.words[o_pm : o_pm + n_pm * 7].tolist()
            for base_i in range(0, n_pm * 7, 7):
                nr = pm_words[base_i + _PMNO_OWNER]
                p0 = pm_words[base_i + _PMNO_MON]
                p1 = pm_words[base_i + _PMNO_ELI]
                p2 = pm_words[base_i + _PMNO_TRE]
                p3 = pm_words[base_i + _PMNO_SHP]
                p4 = pm_words[base_i + _PMNO_EVT]
                s5 = p0 + p1 + p2 + p3 + p4
                if s5 > 0:
                    inv_s5 = 1.0 / s5
                    pmno_map[nr] = (p0 * inv_s5, p1 * inv_s5, p3 * inv_s5)
        else:
            pmno = frame.pub_map_node_odds
            if pmno is not None and len(pmno) > 0:
                for prow in pmno.tolist():
                    nr = prow[_PMNO_OWNER]
                    p0 = prow[_PMNO_MON]
                    p1 = prow[_PMNO_ELI]
                    p2 = prow[_PMNO_TRE]
                    p3 = prow[_PMNO_SHP]
                    p4 = prow[_PMNO_EVT]
                    s5 = p0 + p1 + p2 + p3 + p4
                    if s5 > 0:
                        inv_s5 = 1.0 / s5
                        pmno_map[nr] = (p0 * inv_s5, p1 * inv_s5, p3 * inv_s5)

        _mn_item = mnodes.item
        unk_pf_by_act: dict[int, float] = {}
        branch_pmno_info: list[tuple[float, float, float, float]] = []
        max_pf = 0.0
        for ai in travel_actions:
            mr = travel_node_by_act[ai]
            pm_v, pe_v, ps_v = pmno_map.get(mr, (0.0, 0.0, 0.0))
            if _mn_item((mr, _MN_POINT_TYPE)) == unk_pt_id:
                pf_raw = pm_v + pe_v
                pf_clamped = 1.0 if pf_raw > 1.0 else (0.0 if pf_raw < 0.0 else pf_raw)
                unk_pf_by_act[ai] = pf_clamped
                if pf_clamped > max_pf:
                    max_pf = pf_clamped
                branch_pmno_info.append((1.0, pm_v, pe_v, ps_v))
            else:
                branch_pmno_info.append((0.0, pm_v, pe_v, ps_v))

        if not unk_pf_by_act or max_pf < gate_min:
            return {
                "available": True,
                "evaluated": False,
                "reason": "pmno_below_gate",
                "character": ch,
                "max_unknown_p_fight": round(max_pf, 4),
                "gate_pmno_min": round(gate_min, 2),
                "guardrail_triggered": False,
                "affects_gameplay": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }

        labels = action_labels or ()
        n_labels = len(labels)

        raw_top_idx = int(policy_out.get("top_action_idx", -1))
        if raw_top_idx not in travel_actions:
            return {
                "available": True,
                "evaluated": False,
                "reason": "top_action_non_travel",
                "character": ch,
                "max_unknown_p_fight": round(max_pf, 4),
                "gate_pmno_min": round(gate_min, 2),
                "guardrail_triggered": False,
                "affects_gameplay": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }
        slot1_top_idx = raw_top_idx
        slot1_top_is_unk = slot1_top_idx in unk_pf_by_act
        p_fight_eff = unk_pf_by_act[slot1_top_idx] if slot1_top_is_unk else max_pf
        if slot1_top_is_unk and p_fight_eff < gate_min:
            return {
                "available": True,
                "evaluated": False,
                "reason": "selected_unknown_pmno_below_gate",
                "character": ch,
                "max_unknown_p_fight": round(max_pf, 4),
                "effective_p_fight": round(p_fight_eff, 4),
                "gate_pmno_min": round(gate_min, 2),
                "guardrail_triggered": False,
                "affects_gameplay": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }
        hp_raw = float(state.get("hp", 50)) / max(1.0, float(state.get("max_hp", 80)))
        hp_frac = 1.0 if hp_raw > 1.0 else (0.0 if hp_raw < 0.0 else hp_raw)
        one_minus_hp = 1.0 - hp_frac

        # 1) Fast < 0.05 ms Slot-3 MapPmnoLoRA evaluation when Slot-3 SHA-256 is active
        lora_top_idx: int | None = None
        lora_deltas: dict[int, float] = {}
        wb_cap = pol_res.get("_wb_capture")
        a_final = wb_cap.get("a_final") if isinstance(wb_cap, dict) else None
        if (
            wb_active
            and isinstance(lora_cfg, dict)
            and isinstance(a_final, np.ndarray)
            and a_final.ndim == 2
            and a_final.shape[0] >= n_act
            and a_final.shape[1] + 6 == lora_cfg["d_in"]
            and lora_cfg["w_a_act_T"] is not None
        ):
            if len(travel_actions) == n_act:
                af_sub = a_final[:n_act] if a_final.dtype == np.float32 else a_final[:n_act].astype(np.float32)
            else:
                af_sub = a_final[travel_actions]
                if af_sub.dtype != np.float32:
                    af_sub = af_sub.astype(np.float32)
            act_proj_list = (af_sub @ lora_cfg["w_a_act_T"]).tolist()
            w_ap_list: list[list[float]] = lora_cfg["w_a_pmno_T_list"]
            w0, w1, w2, w3, w4, w5 = w_ap_list[0], w_ap_list[1], w_ap_list[2], w_ap_list[3], w_ap_list[4], w_ap_list[5]
            w_b_list: list[float] = lora_cfg["w_b_list"]
            w_p_list: list[float] = lora_cfg["w_pmno_list"]
            wp0, wp1, wp2, wp3, wp4, wp5 = w_p_list[0], w_p_list[1], w_p_list[2], w_p_list[3], w_p_list[4], w_p_list[5]
            n_rank = len(w_b_list)
            _tanh = math.tanh
            best_lora_score = -1e300
            if n_rank == 8:
                wb0, wb1, wb2, wb3, wb4, wb5, wb6, wb7 = (
                    w_b_list[0], w_b_list[1], w_b_list[2], w_b_list[3],
                    w_b_list[4], w_b_list[5], w_b_list[6], w_b_list[7],
                )
                for bi, ai in enumerate(travel_actions):
                    f0, f1, f2, f4 = branch_pmno_info[bi]
                    f3 = (f1 + f2) * one_minus_hp
                    f5 = hp_frac
                    arow = act_proj_list[bi]
                    dz_val = (
                        f0 * wp0 + f1 * wp1 + f2 * wp2 + f3 * wp3 + f4 * wp4 + f5 * wp5
                        + _tanh(arow[0] + f0 * w0[0] + f1 * w1[0] + f2 * w2[0] + f3 * w3[0] + f4 * w4[0] + f5 * w5[0]) * wb0
                        + _tanh(arow[1] + f0 * w0[1] + f1 * w1[1] + f2 * w2[1] + f3 * w3[1] + f4 * w4[1] + f5 * w5[1]) * wb1
                        + _tanh(arow[2] + f0 * w0[2] + f1 * w1[2] + f2 * w2[2] + f3 * w3[2] + f4 * w4[2] + f5 * w5[2]) * wb2
                        + _tanh(arow[3] + f0 * w0[3] + f1 * w1[3] + f2 * w2[3] + f3 * w3[3] + f4 * w4[3] + f5 * w5[3]) * wb3
                        + _tanh(arow[4] + f0 * w0[4] + f1 * w1[4] + f2 * w2[4] + f3 * w3[4] + f4 * w4[4] + f5 * w5[4]) * wb4
                        + _tanh(arow[5] + f0 * w0[5] + f1 * w1[5] + f2 * w2[5] + f3 * w3[5] + f4 * w4[5] + f5 * w5[5]) * wb5
                        + _tanh(arow[6] + f0 * w0[6] + f1 * w1[6] + f2 * w2[6] + f3 * w3[6] + f4 * w4[6] + f5 * w5[6]) * wb6
                        + _tanh(arow[7] + f0 * w0[7] + f1 * w1[7] + f2 * w2[7] + f3 * w3[7] + f4 * w4[7] + f5 * w5[7]) * wb7
                    )
                    lora_deltas[ai] = dz_val
                    sc_ai = z_raw[ai] + dz_val
                    if sc_ai > best_lora_score:
                        best_lora_score = sc_ai
                        lora_top_idx = ai
            else:
                for bi, ai in enumerate(travel_actions):
                    f0, f1, f2, f4 = branch_pmno_info[bi]
                    f3 = (f1 + f2) * one_minus_hp
                    f5 = hp_frac
                    arow = act_proj_list[bi]
                    dz_val = f0 * wp0 + f1 * wp1 + f2 * wp2 + f3 * wp3 + f4 * wp4 + f5 * wp5
                    for rk in range(n_rank):
                        dz_val += _tanh(arow[rk] + f0 * w0[rk] + f1 * w1[rk] + f2 * w2[rk] + f3 * w3[rk] + f4 * w4[rk] + f5 * w5[rk]) * w_b_list[rk]
                    lora_deltas[ai] = dz_val
                    sc_ai = z_raw[ai] + dz_val
                    if sc_ai > best_lora_score:
                        best_lora_score = sc_ai
                        lora_top_idx = ai
            if lora_deltas:
                l_mean = sum(lora_deltas.values()) / float(len(lora_deltas))
                for ai_k in travel_actions:
                    lora_deltas[ai_k] -= l_mean

        # 2) Exact 2-Frame Protocol Expansion (Monster vs Event) on Slot 1 (cross-version zero mismatch!)
        exp2_top_idx: int | None = None
        exp2_deltas: dict[int, float] = {}
        exp2_scores_centered: dict[int, float] = {}
        if run_2frame_expansion and score_2frames_fn is not None:
            st_col = mnodes[:, _MN_STATE].tolist()
            pt_col_all = mnodes[:, _MN_POINT_TYPE].tolist()
            all_unk_nodes = [nr for nr in range(n_mn) if st_col[nr] == _MNS_REACHABLE and pt_col_all[nr] == unk_pt_id]
            pair_frames = build_map_2state_expansion_frames(frame, all_unk_nodes, vocab)
            if pair_frames is not None:
                scored_2 = score_2frames_fn(pair_frames[0], pair_frames[1])
                if (
                    scored_2 is not None
                    and len(scored_2) == 2
                    and isinstance(scored_2[0], np.ndarray)
                    and isinstance(scored_2[1], np.ndarray)
                    and scored_2[0].shape[0] >= n_act
                    and scored_2[1].shape[0] >= n_act
                ):
                    zm_tr = [float(scored_2[0][ai]) for ai in travel_actions]
                    ze_tr = [float(scored_2[1][ai]) for ai in travel_actions]
                    if all(_isfinite(v) for v in zm_tr) and all(_isfinite(v) for v in ze_tr):
                        n_tr = float(len(travel_actions))
                        zm_mean = sum(zm_tr) / n_tr
                        ze_mean = sum(ze_tr) / n_tr
                        zo_tr = [z_raw[ai] for ai in travel_actions]
                        zo_mean = sum(zo_tr) / n_tr
                        best_exp2 = -1e300
                        for bi, ai in enumerate(travel_actions):
                            z2f_v = p_fight_eff * (zm_tr[bi] - zm_mean) + (1.0 - p_fight_eff) * (ze_tr[bi] - ze_mean)
                            exp2_scores_centered[ai] = z2f_v
                            exp2_deltas[ai] = z2f_v - (zo_tr[bi] - zo_mean)
                            if z2f_v > best_exp2:
                                best_exp2 = z2f_v
                                exp2_top_idx = ai

        if exp2_top_idx is not None:
            mode = "protocol_2frame_exact"
            guarded_top_idx = exp2_top_idx
            active_deltas = exp2_deltas
        elif lora_top_idx is not None:
            mode = "lora_fast_preview"
            guarded_top_idx = lora_top_idx
            active_deltas = lora_deltas
        else:
            mode = "pending_2frame_expansion"
            guarded_top_idx = slot1_top_idx
            active_deltas = {}

        triggered = bool(slot1_top_is_unk and p_fight_eff >= gate_min and guarded_top_idx != slot1_top_idx)
        z_guard_tr = [z_raw[ai] + float(active_deltas.get(ai, 0.0)) for ai in travel_actions]
        zg_max = max(z_guard_tr)
        _exp = math.exp
        eg = [_exp(-60.0 if (zv - zg_max) < -60.0 else (zv - zg_max)) for zv in z_guard_tr]
        eg_sum = sum(eg)
        g_pos = travel_actions.index(guarded_top_idx)
        s_pos = travel_actions.index(slot1_top_idx)
        guarded_prob = eg[g_pos] / (eg_sum if eg_sum > 1e-12 else 1e-12)
        orig_margin = z_raw[slot1_top_idx] - z_raw[guarded_top_idx]
        guarded_margin = z_guard_tr[g_pos] - z_guard_tr[s_pos]
        margin_shift = orig_margin + guarded_margin  # total swing against the ? branch

        s1_lbl = str(labels[slot1_top_idx]) if (0 <= slot1_top_idx < n_labels and labels[slot1_top_idx]) else (
            f"Route#{slot1_top_idx}" if is_en else f"路线#{slot1_top_idx}"
        )
        gd_lbl = s1_lbl if guarded_top_idx == slot1_top_idx else (
            str(labels[guarded_top_idx]) if (0 <= guarded_top_idx < n_labels and labels[guarded_top_idx]) else (
                f"Route#{guarded_top_idx}" if is_en else f"路线#{guarded_top_idx}"
            )
        )
        pf_i = int(p_fight_eff * 100.0 + 0.5)
        hp_i = int(hp_frac * 100.0 + 0.5)
        prob_i = int(guarded_prob * 100.0 + 0.5)
        if mode == "protocol_2frame_exact":
            mode_tag_zh, mode_tag_en = "2帧精确协议展开", "2-Frame Exact Protocol"
        elif mode == "lora_fast_preview":
            mode_tag_zh, mode_tag_en = "Slot-3 LoRA快评", "Slot-3 LoRA Preview"
        else:
            mode_tag_zh, mode_tag_en = "待2帧精确协议展开", "Pending 2-Frame Protocol"
        if mode == "pending_2frame_expansion":
            headline = ""
            detail = (
                "Awaiting 2-frame exact '?' protocol verification..."
                if is_en
                else "正在等待 2 帧精确协议展开核验问号出怪率…"
            )
        elif triggered:
            headline = (
                f"▲ '?' Blindspot Guardrail ({pf_i}% fight odds): switches to {gd_lbl}"
                if is_en
                else f"▲ 问号盲区护栏（出怪率 {pf_i}%）：建议改走 {gd_lbl}"
            )
            detail = (
                f"{mode_tag_en}: base policy treats '?' as 0-fight ({s1_lbl}); "
                f"accounting for {pf_i}% Monster/Elite odds at {hp_i}% HP flips #1 to "
                f"{gd_lbl} ({prob_i}%, Δmargin {guarded_margin:+.2f})."
                if is_en
                else f"{mode_tag_zh}：原策略将 `?` 当作 0 战斗（原选 {s1_lbl}）；"
                f"计入当前 {pf_i}% 出怪率（现血量 {hp_i}%）后重算翻选为 "
                f"{gd_lbl}（{prob_i}%，净优势 +{guarded_margin:.2f}）。"
            )
        elif not slot1_top_is_unk:
            headline = ""
            detail = (
                f"{mode_tag_en}: base #1 {s1_lbl} is a non-'?' node (adjacent '?' fight odds {pf_i}%); guardrail not triggered."
                if is_en
                else f"{mode_tag_zh}：原首选 {s1_lbl} 非问号节点（旁路问号出怪率 {pf_i}%），未触发盲区改选护栏。"
            )
        else:
            headline = ""
            detail = (
                f"{mode_tag_en}: verified against {pf_i}% '?' fight odds; #1 {s1_lbl} holds."
                if is_en
                else f"{mode_tag_zh}：已核对 {pf_i}% 问号出怪率，首选 {s1_lbl} 未翻转。"
            )

        return {
            "available": True,
            "evaluated": mode != "pending_2frame_expansion",
            "mode": mode,
            "character": ch,
            "affects_gameplay": False,
            "gate_pmno_min": round(gate_min, 2),
            "max_unknown_p_fight": round(max_pf, 4),
            "effective_p_fight": round(p_fight_eff, 4),
            "hp_frac": round(hp_frac, 4),
            "guardrail_triggered": triggered,
            "slot1_top_action_idx": slot1_top_idx,
            "slot1_top_label": s1_lbl,
            "slot1_top_is_unknown": slot1_top_is_unk,
            "guarded_top_action_idx": guarded_top_idx,
            "guarded_top_label": gd_lbl,
            "guarded_top_prob": round(guarded_prob, 4),
            "lora_top_action_idx": lora_top_idx,
            "protocol_2frame_top_action_idx": exp2_top_idx,
            "expected_margin_shift": round(margin_shift, 4),
            "guarded_margin_over_slot1": round(guarded_margin, 4),
            "logit_deltas": {str(ai): round(float(dv), 5) for ai, dv in active_deltas.items()} if triggered else {},
            "warning_headline": headline,
            "warning_detail": detail,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    def evaluate_combat_micro_tip(
        self,
        *,
        char_name: str,
        kind_name: str,
        whitebox_out: dict[str, Any] | None,
        pol_res: dict[str, Any] | None,
        policy_out: dict[str, Any] | None,
        action_labels: list[str] | None,
        dominance_ok_fn: Callable[[int], bool] | None = None,
        lang: str = "zh",
    ) -> dict[str, Any] | None:
        """Evaluate de-confounded High-P(Win) Combat Micro HP-Saving Tip in ``< 0.05 ms`` (T18-B).

        Strict safety gates:
          1. ``whitebox_out["active"] == True`` AND ``kind_name == "COMBAT"``.
          2. ``combat_micro["mod_tip_enabled"] is True`` (passed held-out ``wb_val`` CRN + Layer-0 dominance gain
             with zero regression -> ``IRONCLAD`` enabled; other 5 classes strictly disabled).
          3. ``p_win >= min_pwin`` (``0.85``).
          4. Pairwise raw scorer improvement ``>= tip_delta_threshold`` (``0.55``) after ``0.55`` deadband flips ``#1``,
             and candidate action passes ``dominance_ok_fn`` (never recommends a Layer-0 dominated blunder).
        """
        if not isinstance(whitebox_out, dict) or not whitebox_out.get("active"):
            return None
        if kind_name != "COMBAT":
            return None
        if (
            not isinstance(policy_out, dict)
            or not policy_out.get("mounted")
            or bool((policy_out.get("audit") or {}).get("external_conflict", False))
            or not isinstance(pol_res, dict)
            or not pol_res.get("ok")
        ):
            return None

        ch = str(whitebox_out.get("character") or char_name or "").upper()
        bundle, err = self._get_role_bundle(ch)
        if bundle is None or err:
            return None
        cm_cfg = bundle.get("cm_compiled")
        if not isinstance(cm_cfg, dict):
            return None

        t0 = time.perf_counter()
        if not cm_cfg["enabled"]:
            return {
                "available": True,
                "character": ch,
                "enabled_for_role": False,
                "tip_triggered": False,
                "reason": "role_gate_disabled",
                "affects_gameplay": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }

        p_win = float(policy_out.get("p_win") if policy_out.get("p_win") is not None else pol_res.get("p_win", 0.0))
        min_pwin = float(cm_cfg["min_pwin"])
        if p_win < min_pwin:
            return {
                "available": True,
                "character": ch,
                "enabled_for_role": True,
                "tip_triggered": False,
                "reason": "pwin_below_threshold",
                "p_win": round(p_win, 4),
                "min_pwin": round(min_pwin, 2),
                "affects_gameplay": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }

        wb_cap = pol_res.get("_wb_capture") if isinstance(pol_res.get("_wb_capture"), dict) else {}
        a_final = wb_cap.get("a_final")
        if not isinstance(a_final, np.ndarray) or a_final.ndim != 2 or a_final.shape[1] != int(cm_cfg["w1_T"].shape[0]):
            return None

        n_act = int(a_final.shape[0])
        _isfinite = math.isfinite
        rl_in = pol_res.get("raw_logits")
        z_raw: list[float] | None = None
        if isinstance(rl_in, np.ndarray) and rl_in.shape[0] >= n_act:
            cand_z = [float(x) for x in rl_in[:n_act].tolist()]
            if any(_isfinite(x) for x in cand_z):
                z_raw = cand_z
        if z_raw is None:
            z_raw = [math.nan] * n_act
            for a_row in pol_res.get("actions") or ():
                ri = int(a_row.get("row", -1))
                if 0 <= ri < n_act:
                    z_raw[ri] = float(a_row.get("logit", math.nan))

        acts_pol = pol_res.get("actions") or ()
        banned_set = {int(a.get("row", -1)) for a in acts_pol if a.get("banned")} if acts_pol else set()
        legal_unbanned = [i for i in range(n_act) if i not in banned_set and _isfinite(z_raw[i])]
        if len(legal_unbanned) < 2:
            return {
                "available": True,
                "character": ch,
                "enabled_for_role": True,
                "tip_triggered": False,
                "reason": "single_legal_action",
                "p_win": round(p_win, 4),
                "min_pwin": round(min_pwin, 2),
                "affects_gameplay": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }

        slot1_top_idx = int(policy_out.get("top_action_idx", legal_unbanned[0]))
        if slot1_top_idx not in legal_unbanned:
            slot1_top_idx = max(legal_unbanned, key=lambda ai: z_raw[ai])

        af_leg = (
            a_final.astype(np.float32, copy=False)
            if len(legal_unbanned) == n_act
            else a_final[legal_unbanned].astype(np.float32, copy=False)
        )
        pre_mat: list[list[float]] = (af_leg @ cm_cfg["w1_T"]).tolist()
        b1_list: list[float] = cm_cfg["b1_list"]
        w2_list: list[float] = cm_cfg["w2_list"]
        n_hid = len(b1_list)
        _erf = math.erf
        _inv_sqrt2 = 0.7071067811865475

        deadband = float(cm_cfg["deadband"])
        alpha = float(cm_cfg["alpha"])
        raw_s_map: dict[int, float] = {}
        dz_db_map: dict[int, float] = {}
        comb_z_map: dict[int, float] = {}
        for bi, ai in enumerate(legal_unbanned):
            prow = pre_mat[bi]
            s_val = 0.0
            for hk in range(n_hid):
                hv = prow[hk] + b1_list[hk]
                s_val += 0.5 * hv * (1.0 + _erf(hv * _inv_sqrt2)) * w2_list[hk]
            raw_s_map[ai] = s_val
            if deadband > 0.0:
                abs_s = -s_val if s_val < 0.0 else s_val
                if abs_s <= deadband:
                    dz_v = 0.0
                else:
                    dz_v = (abs_s - deadband) if s_val > 0.0 else -(abs_s - deadband)
            else:
                dz_v = s_val
            dz_db_map[ai] = dz_v
            comb_z_map[ai] = z_raw[ai] + alpha * dz_v

        ranked_micro = sorted(legal_unbanned, key=lambda ai: -comb_z_map[ai])
        micro_top_idx = slot1_top_idx
        for cand_ai in ranked_micro:
            if cand_ai == slot1_top_idx:
                micro_top_idx = slot1_top_idx
                break
            if dominance_ok_fn is not None and not bool(dominance_ok_fn(cand_ai)):
                continue
            micro_top_idx = cand_ai
            break

        raw_delta = float(raw_s_map[micro_top_idx] - raw_s_map[slot1_top_idx])
        comb_gain = float(comb_z_map[micro_top_idx] - comb_z_map[slot1_top_idx])
        tip_thresh = float(cm_cfg["tip_delta_threshold"])
        triggered = bool(
            micro_top_idx != slot1_top_idx
            and comb_gain > 1e-6
            and raw_delta >= tip_thresh
        )

        is_en = str(lang or "zh").lower().startswith("en")
        labels = list(action_labels or ())

        def _lbl(ai: int) -> str:
            if 0 <= ai < len(labels) and labels[ai]:
                return str(labels[ai])
            return f"Action#{ai}" if is_en else f"动作#{ai}"

        pw_pct = p_win * 100.0
        if triggered:
            tip_headline = (
                f"◈ High-Win HP-Saving Tip (P(Win) {pw_pct:.0f}%): prefer {_lbl(micro_top_idx)}"
                if is_en
                else f"◈ 稳赢省血微操提示（胜算 {pw_pct:.0f}%）：优先 {_lbl(micro_top_idx)}"
            )
            tip_detail = (
                f"De-confounded CRN micro-head prefers {_lbl(micro_top_idx)} over {_lbl(slot1_top_idx)} "
                f"(Δmicro {raw_delta:+.2f}, net Δz {comb_gain:+.2f}) to trim avoidable HP/potion loss."
                if is_en
                else f"同种子 CRN 去混淆省血头建议先打 {_lbl(micro_top_idx)}（替代原首选 {_lbl(slot1_top_idx)}，"
                f"省血分差 {raw_delta:+.2f}，重排净增益 {comb_gain:+.2f}）以减少稳赢局无谓掉血。"
            )
        else:
            tip_headline = ""
            tip_detail = ""

        return {
            "available": True,
            "character": ch,
            "enabled_for_role": True,
            "tip_triggered": triggered,
            "affects_gameplay": False,
            "p_win": round(p_win, 4),
            "min_pwin": round(min_pwin, 2),
            "alpha": round(alpha, 3),
            "deadband": round(deadband, 3),
            "tip_delta_threshold": round(tip_thresh, 3),
            "slot1_action_idx": int(slot1_top_idx),
            "slot1_label": _lbl(slot1_top_idx),
            "micro_action_idx": int(micro_top_idx),
            "micro_label": _lbl(micro_top_idx),
            "micro_raw_delta": round(raw_delta, 4),
            "combined_logit_gain": round(comb_gain, 4),
            "logit_deltas": {str(ai): round(float(alpha * dz_db_map[ai]), 5) for ai in legal_unbanned} if triggered else {},
            "tip_headline": tip_headline,
            "tip_detail": tip_detail,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }
