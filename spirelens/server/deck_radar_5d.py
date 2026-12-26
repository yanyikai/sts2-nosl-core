#!/usr/bin/env python3
"""[Layer 0 · 零权重五维卡组雷达] Unified 6-Character 5D Absolute Deck Scorer & Monster Threshold Overlay.

Pure Python standard-library module (zero torch / numpy dependency, < 0.3 ms per deck).
Works standalone in SpireLens Pure-Coach Mode (no external policy required) and optionally
attaches Slot-2 RadarNet override hints when radar_out is provided.

Unified 5 orthogonal fixed 0-100 dimensions depending ONLY on (deck, relics):
  1. frontload — 短线爆发 (Frontload): Turn 1-3 immediate single-target damage
  2. aoe       — AOE      (AOE):       Multi-target clearing & splash damage
  3. scaling   — 长线成长 (Scaling):   Turn 5+ compounding offensive/defensive growth
  4. defense   — 防御     (Defense):   Per-turn block, mitigation, & sustain floor
  5. engine    — 运转     (Engine):    Draw velocity + energy/resource sufficiency & cycle smoothness

Plus exact hypergeometric Turn-1 consistency diagnostics (首抽见防 / 首抽卡手 / 废牌占比 / 有效均费).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

CHARACTER_ORDER: tuple[str, ...] = (
    "IRONCLAD",
    "SILENT",
    "DEFECT",
    "NECROBINDER",
    "REGENT",
    "FOOL",
)

DIM_ORDER: tuple[str, ...] = ("frontload", "aoe", "scaling", "defense", "engine")

DIM_LABELS_ZH: dict[str, str] = {
    "frontload": "短线爆发",
    "aoe": "AOE",
    "scaling": "长线成长",
    "defense": "防御",
    "engine": "运转",
}
DIM_SHORT_ZH: dict[str, str] = {
    "frontload": "爆发",
    "aoe": "AOE",
    "scaling": "成长",
    "defense": "防御",
    "engine": "运转",
}
DIM_LABELS_EN: dict[str, str] = {
    "frontload": "Frontload",
    "aoe": "AOE",
    "scaling": "Scaling",
    "defense": "Defense",
    "engine": "Engine",
}
DIM_SHORT_EN: dict[str, str] = {
    "frontload": "Burst",
    "aoe": "AOE",
    "scaling": "Scale",
    "defense": "Def",
    "engine": "Eng",
}

CHAR_KAPPAS: dict[str, dict[str, float]] = {
    "IRONCLAD": {"frontload": 32.0, "aoe": 22.0, "scaling": 28.0, "defense": 32.0, "engine": 24.0},
    "SILENT": {"frontload": 30.0, "aoe": 25.0, "scaling": 29.0, "defense": 30.0, "engine": 24.0},
    "DEFECT": {"frontload": 33.0, "aoe": 24.0, "scaling": 30.0, "defense": 28.0, "engine": 23.0},
    "NECROBINDER": {"frontload": 35.0, "aoe": 25.0, "scaling": 30.0, "defense": 32.0, "engine": 24.0},
    "REGENT": {"frontload": 36.0, "aoe": 24.0, "scaling": 31.0, "defense": 31.0, "engine": 24.0},
    "FOOL": {"frontload": 38.0, "aoe": 27.0, "scaling": 30.0, "defense": 27.0, "engine": 23.0},
}

# ---- Verified STS2 v0.114.0 Relic Effect Tables ----

PERMANENT_ENERGY_RELICS: frozenset[str] = frozenset({
    "PHILOSOPHERS_STONE", "SOZU", "VELVET_CHOKER", "ECTOPLASM",
    "BLESSED_ANTLER", "BLOOD_SOAKED_ROSE", "PRISMATIC_GEM",
    "PUMPKIN_CANDLE", "SEAL_OF_GOLD", "SPIKED_GAUNTLETS", "WHISPERING_EARRING",
})

CONDITIONAL_ENERGY_RELICS: dict[str, float] = {
    "HAPPY_FLOWER": 0.35, "FAKE_HAPPY_FLOWER": 0.25, "LANTERN": 0.30,
    "VERY_HOT_COCOA": 0.35, "CANDELABRA": 0.28, "CHANDELIER": 0.22,
    "NUNCHAKU": 0.30, "BREAD": 0.55, "PAELS_FLESH": 0.45,
    "IVORY_TILE": 0.32, "ART_OF_WAR": 0.25, "GREMLIN_HORN": 0.22,
    "ICE_CREAM": 0.38, "PAELS_TEARS": 0.22, "BOOMING_CONCH": 0.25,
}

T1_DRAW_RELICS: dict[str, int] = {
    "BAG_OF_PREPARATION": 2, "RING_OF_THE_SNAKE": 2, "RING_OF_THE_DRAKE": 2,
    "SNECKO_EYE": 2, "FIDDLE": 1, "PAELS_BLOOD": 1, "BIG_MUSHROOM": -2,
    "BOOMING_CONCH": 1,
}

ONGOING_DRAW_RELICS: dict[str, float] = {
    "SNECKO_EYE": 1.80, "FIDDLE": 1.00, "PAELS_BLOOD": 1.00,
    "RING_OF_THE_DRAKE": 0.85, "POLLINOUS_CORE": 0.55, "PENDULUM": 0.35,
    "IRON_CLUB": 0.48, "POCKETWATCH": 0.60, "CENTENNIAL_PUZZLE": 0.48,
    "UNCEASING_TOP": 0.35, "GREMLIN_HORN": 0.25, "GAMBLING_CHIP": 0.65,
    "POWER_CELL": 0.40, "RINGING_TRIANGLE": 0.30, "JEWELED_MASK": 0.55,
    "RUNIC_PYRAMID": 0.75,
}

SHARED_FRONTLOAD_RELICS: dict[str, float] = {
    "AKABEKO": 5.5, "BAG_OF_MARBLES": 6.5, "VAJRA": 3.8, "PEN_NIB": 4.8,
    "STRIKE_DUMMY": 3.2, "LANTERN": 2.5, "VERY_HOT_COCOA": 2.5,
    "KUSARIGAMA": 3.5, "SLING_OF_COURAGE": 3.0, "BELLOWS": 4.2,
    "MINIATURE_CANNON": 3.5, "SWORD_OF_JADE": 4.0, "VEXING_PUZZLEBOX": 2.8,
    "CHEMICAL_X": 2.2,
}

IRONCLAD_FRONTLOAD_RELICS: dict[str, float] = {
    "AKABEKO": 5.5, "BAG_OF_MARBLES": 6.5, "VAJRA": 3.8, "PAPER_PHROG": 4.5,
    "PEN_NIB": 4.8, "STRIKE_DUMMY": 3.2, "HISTORY_COURSE": 7.0,
    "LANTERN": 2.5, "VERY_HOT_COCOA": 2.5, "RED_SKULL": 4.0,
}

SHARED_SCALING_RELICS: dict[str, float] = {
    "SHURIKEN": 10.5, "KUNAI": 9.5, "GIRYA": 6.5, "VAJRA": 2.8,
    "MUMMIFIED_HAND": 6.2, "SNECKO_EYE": 4.8, "ICE_CREAM": 4.0,
    "RAINBOW_RING": 6.0, "MIGHTY_WINGS": 4.5, "SPARKLING_ROUGE": 4.5,
    "TOASTY_MITTENS": 5.5, "UNSETTLING_LAMP": 4.5, "STONE_CRACKER": 3.0,
    "JEWELED_MASK": 4.0, "CHEMICAL_X": 3.5,
}

IRONCLAD_SCALING_RELICS: dict[str, float] = {
    "SHURIKEN": 11.5, "KUNAI": 9.5, "BRIMSTONE": 14.0, "RUINED_HELMET": 7.5,
    "GIRYA": 6.5, "VAJRA": 3.0, "RED_SKULL": 5.5, "PAPER_PHROG": 5.5,
    "HISTORY_COURSE": 9.5, "MUMMIFIED_HAND": 6.5, "DEMON_TONGUE": 4.5,
    "RUNIC_PYRAMID": 6.5, "SNECKO_EYE": 5.0, "ICE_CREAM": 4.0,
}

SHARED_DEFENSE_RELICS: dict[str, float] = {
    "ANCHOR": 4.5, "FAKE_ANCHOR": 3.5, "HORN_CLEAT": 5.2, "CAPTAINS_WHEEL": 5.8,
    "ORICHALCUM": 4.0, "FAKE_ORICHALCUM": 3.0, "ODDLY_SMOOTH_STONE": 4.8,
    "ORNAMENTAL_FAN": 5.2, "KUNAI": 7.5, "TUNGSTEN_ROD": 8.0,
    "INTIMIDATING_HELMET": 5.0, "SAI": 7.5, "DIAMOND_DIADEM": 6.5,
    "GORGET": 4.8, "BEATING_REMNANT": 8.5, "STURDY_CLAMP": 5.5,
    "CLOAK_CLASP": 4.5, "VAMBRACE": 5.0, "PERMAFROST": 4.0, "TUNING_FORK": 4.5,
    "RED_MASK": 4.2, "RIPPLE_BASIN": 3.8, "THE_ABACUS": 4.0,
    "DAUGHTER_OF_THE_WIND": 5.5, "PAELS_LEGION": 6.5, "LIZARD_TAIL": 4.5,
    "BELT_BUCKLE": 3.2, "MEAT_ON_THE_BONE": 3.5,
}

IRONCLAD_DEFENSE_RELICS: dict[str, float] = {
    "ANCHOR": 4.5, "HORN_CLEAT": 5.2, "CAPTAINS_WHEEL": 5.8, "ORICHALCUM": 4.0,
    "ODDLY_SMOOTH_STONE": 4.5, "ORNAMENTAL_FAN": 4.8, "KUNAI": 7.2,
    "SELF_FORMING_CLAY": 4.8, "TUNGSTEN_ROD": 8.0, "INTIMIDATING_HELMET": 5.0,
    "BURNING_BLOOD": 2.2, "BLACK_BLOOD": 4.5, "DEMON_TONGUE": 5.0,
}

SHARED_AOE_RELICS: dict[str, float] = {
    "MERCURY_HOURGLASS": 5.8, "LETTER_OPENER": 5.8, "BRONZE_SCALES": 4.5,
    "BAG_OF_MARBLES": 4.5, "GREMLIN_HORN": 5.5, "AKABEKO": 3.0,
    "FESTIVE_POPPER": 5.2, "STONE_CALENDAR": 4.8, "SCREAMING_FLAGON": 4.5,
}

IRONCLAD_AOE_RELICS: dict[str, float] = {
    "CHARONS_ASHES": 6.0, "MERCURY_HOURGLASS": 5.5, "LETTER_OPENER": 5.5,
    "BRONZE_SCALES": 4.5, "BAG_OF_MARBLES": 4.5, "GREMLIN_HORN": 5.5, "AKABEKO": 3.0,
}

# ---- Per-Character Card Groups ----

IC_EXHAUST_ENABLERS: frozenset[str] = frozenset({
    "BURNING_PACT", "TRUE_GRIT", "SECOND_WIND", "FIEND_FIRE",
    "CORRUPTION", "HAVOC", "STOKE", "BRAND", "CINDER", "THRASH",
})
IC_VULN_SOURCES: frozenset[str] = frozenset({
    "BASH", "UPPERCUT", "THUNDERCLAP", "TAUNT", "TREMBLE",
    "DOMINATE", "BREAK", "MOLTEN_FIST",
})
IC_SELF_HP_LOSS: frozenset[str] = frozenset({
    "BLOODLETTING", "HEMOKINESIS", "OFFERING", "BLOOD_WALL",
    "BREAKTHROUGH", "BRAND", "CRIMSON_MANTLE", "INFERNO",
})
IC_MULTIHIT_ATTACKS: dict[str, float] = {
    "TWIN_STRIKE": 2.0, "SWORD_BOOMERANG": 3.0, "WHIRLWIND": 3.2,
    "CONFLAGRATION": 4.0, "FIEND_FIRE": 4.5, "THRASH": 2.0,
    "TEAR_ASUNDER": 2.5, "FIGHT_ME": 2.0, "SPITE": 1.8, "DISMANTLE": 1.8,
}

SILENT_DISCARD_ENABLERS: frozenset[str] = frozenset({
    "ACROBATICS", "PREPARED", "SURVIVOR", "DAGGER_THROW",
    "CALCULATED_GAMBLE", "TOOLS_OF_THE_TRADE", "HIDDEN_DAGGERS",
    "STORM_OF_STEEL", "SHADOW_STEP",
})
SILENT_SHIV_GENS: dict[str, float] = {
    "BLADE_DANCE": 3.0, "CLOAK_AND_DAGGER": 1.3, "LEADING_STRIKE": 2.0,
    "INFINITE_BLADES": 2.2, "UP_MY_SLEEVE": 3.0, "HIDDEN_DAGGERS": 2.0,
    "BLADE_OF_INK": 2.4, "FAN_OF_KNIVES": 4.0, "STORM_OF_STEEL": 3.2,
}
SILENT_WEAK_CARDS: frozenset[str] = frozenset({
    "NEUTRALIZE", "SUCKER_PUNCH", "LEG_SWEEP", "MALAISE", "HAZE", "SUPPRESS",
})
DEFECT_STATUS_GENS: frozenset[str] = frozenset({
    "BOOST_AWAY", "FIGHT_THROUGH", "GUNK_UP", "OVERCLOCK", "TURBO",
})
NECRO_SOUL_GENS: dict[str, float] = {
    "GRAVE_WARDEN": 1.0, "REAVE": 1.0, "CAPTURE_SPIRIT": 2.4,
    "SEVERANCE": 2.4, "DIRGE": 2.2, "SEANCE": 1.5, "GLIMPSE_BEYOND": 2.2,
}
REGENT_CREATE_CARDS: frozenset[str] = frozenset({
    "BEGONE", "CHARGE", "GUARDS", "MANIFEST_AUTHORITY", "QUASAR",
    "BUNDLE_OF_JOY", "SPECTRUM_SHIFT", "HEIRLOOM_HAMMER", "COLLISION_COURSE",
})
FOOL_SHOT_CARDS: frozenset[str] = frozenset({
    "FOOLISH_SHOT", "QUICK_SHOT", "RAIN_SHOT", "TWIN_SHOT", "HOBBLING_SHOT",
    "HEAVY_SHOT", "BLOSSOM_SHOT", "TRICK_SHOT", "SKY_SHOT", "MELODIC_SHOT",
    "REPEAT_SHOT", "DIVINE_SHOT", "BLOT_OUT_THE_SKY", "FLORESCENCE",
})
FOOL_SADNESS_GENS: frozenset[str] = frozenset({
    "JEST", "SORROWFUL_STRIKE", "MOURNING_BLOW", "RUMMAGE", "VITRIOL",
    "ENNUI", "BRIGHTEN_UP", "SELF_DEPRECATE",
})
FOOL_SADNESS_PAYOFFS: frozenset[str] = frozenset({
    "ECSTASY", "OPTIMISM", "GROWTH", "PUNCH_OF_JOY", "ALL_IS_WELL", "ANGUISH",
})

_DEFAULT_CARD_INFO: dict[str, Any] = {
    "type": "Skill", "rarity": "Common", "energy_cost": 1, "star_cost": -1,
    "costs_x": False, "star_x": False, "gains_block": False,
    "is_basic_strike_or_defend": False, "keywords": [], "target_type": "Self", "vars": {},
}

_THRESHOLDS_CACHE: dict[str, Any] | None = None


def load_thresholds_table(path: str | Path | None = None) -> dict[str, Any]:
    global _THRESHOLDS_CACHE
    if path is None and _THRESHOLDS_CACHE is not None:
        return _THRESHOLDS_CACHE
    p = Path(path) if path is not None else (Path(__file__).resolve().parent.parent / "models" / "deck_radar_5d_thresholds.json")
    if not p.is_file():
        return {"version": "5d_v2", "characters": {}}
    data = json.loads(p.read_text(encoding="utf-8"))
    if path is None:
        _THRESHOLDS_CACHE = data
    return data


def load_card_levels_from_vocab(vocab_json: str | Path, catalog_json: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Standalone pure-stdlib loader when RadarFeatureBuilder is not already loaded."""
    vocab = json.loads(Path(vocab_json).read_text(encoding="utf-8"))
    cat = json.loads(Path(catalog_json).read_text(encoding="utf-8"))["categories"]["card"]
    entries = vocab["categories"]["card"]["entries"]
    out: dict[str, list[dict[str, Any]]] = {}
    for k, levels in cat.items():
        idx = int(k)
        if 0 <= idx < len(entries) and isinstance(levels, list) and levels:
            out[entries[idx]] = levels
    return out


def _card_info(card_levels: Mapping[str, list[dict[str, Any]]], cid: str, upg: int) -> dict[str, Any]:
    levels = card_levels.get(cid)
    if not levels:
        return _DEFAULT_CARD_INFO
    return levels[min(max(0, int(upg)), len(levels) - 1)]


def prob_at_least_k(pop_size: int, n_success: int, n_draw: int, k: int = 1) -> float:
    """Exact hypergeometric P(X >= k) drawing n_draw without replacement from pop_size."""
    if k <= 0:
        return 1.0
    if pop_size <= 0 or n_draw <= 0 or n_success < k:
        return 0.0
    n_draw = min(n_draw, pop_size)
    if n_draw < k:
        return 0.0
    total = math.comb(pop_size, n_draw)
    if total == 0:
        return 0.0
    fail = 0
    n_fail_pop = pop_size - n_success
    for i in range(k):
        if i <= n_success and 0 <= (n_draw - i) <= n_fail_pop:
            fail += math.comb(n_success, i) * math.comb(n_fail_pop, n_draw - i)
    return max(0.0, min(1.0, 1.0 - (fail / total)))


def _smooth_100(x: float, kappa: float) -> float:
    x = max(0.0, float(x))
    if x <= 0.0:
        return 0.0
    return 100.0 * (x / (x + kappa))


def _var_base(info: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    vars_d = info.get("vars") or {}
    v = vars_d.get(key)
    if isinstance(v, dict):
        val = v.get("base")
        return float(val) if val is not None else default
    if isinstance(v, (int, float)):
        return float(v)
    return default


def _normalize_inputs(
    deck: list[Any],
    relics: list[Any],
    card_levels: Mapping[str, list[dict[str, Any]]],
) -> tuple[list[tuple[str, int, str, int, dict[str, Any]]], dict[str, int], set[str], dict[str, int]]:
    merged: dict[tuple[str, int, str], int] = defaultdict(int)
    for item in deck:
        if isinstance(item, dict):
            cid = str(item.get("id", ""))
            upg = int(item.get("upgrade", 0))
            ench = str(item.get("enchantment", ""))
            cnt = int(item.get("count", 1))
        else:
            cid = str(item[0])
            upg = int(item[1]) if len(item) > 1 else 0
            ench = str(item[2]) if len(item) > 2 else ""
            cnt = int(item[3]) if len(item) > 3 else 1
        if cnt > 0 and cid:
            merged[(cid, upg, ench)] += cnt

    parsed_cards: list[tuple[str, int, str, int, dict[str, Any]]] = []
    counts_by_id: dict[str, int] = defaultdict(int)
    for (cid, upg, ench), cnt in sorted(merged.items()):
        info = _card_info(card_levels, cid, upg)
        parsed_cards.append((cid, upg, ench, cnt, info))
        counts_by_id[cid] += cnt

    relic_names: set[str] = set()
    relic_counters: dict[str, int] = {}
    for r in relics:
        if isinstance(r, str):
            relic_names.add(r)
            relic_counters[r] = -1
        elif isinstance(r, dict):
            rid = str(r.get("id", ""))
            if rid:
                relic_names.add(rid)
                relic_counters[rid] = int(r.get("counter", -1))
        else:
            rid = str(r[0])
            relic_names.add(rid)
            relic_counters[rid] = int(r[1]) if len(r) > 1 else -1

    return parsed_cards, counts_by_id, relic_names, relic_counters


def _base_deck_stats(
    parsed_cards: list[tuple[str, int, str, int, dict[str, Any]]],
    relic_names: set[str],
    extra_aoe_ids: frozenset[str] = frozenset(),
    extra_block_ids: frozenset[str] = frozenset(),
    free_cost_fn: Any = None,
    not_brick_fn: Any = None,
    ironclad_purity: bool = False,
) -> dict[str, Any]:
    deck_size = non_exhaust_size = n_basic = n_basic_unupg = 0
    n_curses_statuses = n_upgraded = n_attacks = n_skills = n_powers = 0
    n_zero_cost = n_cost2plus = n_exhaust_cards = n_ethereal = n_retain = n_strikes = 0

    for cid, upg, _, cnt, info in parsed_cards:
        kws = set(info.get("keywords") or ())
        ctype = str(info.get("type", "Skill"))
        ec = int(info.get("energy_cost", 1))
        is_exh = "Exhaust" in kws

        deck_size += cnt
        if not is_exh and ctype != "Power":
            non_exhaust_size += cnt
        if upg >= 1:
            n_upgraded += cnt
        if ctype == "Attack":
            n_attacks += cnt
        elif ctype == "Skill":
            n_skills += cnt
        elif ctype == "Power":
            n_powers += cnt
        else:
            n_curses_statuses += cnt
        if info.get("is_basic_strike_or_defend", False):
            n_basic += cnt
            if upg == 0:
                n_basic_unupg += cnt
        if "STRIKE" in cid:
            n_strikes += cnt
        if is_exh:
            n_exhaust_cards += cnt
        if "Ethereal" in kws:
            n_ethereal += cnt
        if "Retain" in kws:
            n_retain += cnt
        if ec == 0 and not info.get("costs_x", False) and ctype in ("Attack", "Skill", "Power"):
            n_zero_cost += cnt
        if ec >= 2 and not info.get("costs_x", False):
            n_cost2plus += cnt

    deck_size_safe = max(1, deck_size)
    non_exh_safe = max(1, non_exhaust_size)

    junk_frac = (n_basic_unupg + 1.5 * n_curses_statuses) / deck_size_safe
    upg_frac = n_upgraded / deck_size_safe
    if ironclad_purity:
        purity_mult = max(0.68, min(1.22, 1.06 - 0.34 * junk_frac + 0.14 * upg_frac))
    else:
        purity_mult = max(0.54, min(1.34, 1.04 - 0.50 * junk_frac + 0.26 * upg_frac))

    base_energy_int = 3 + sum(1 for r in PERMANENT_ENERGY_RELICS if r in relic_names)
    cond_energy = sum(w for r, w in CONDITIONAL_ENERGY_RELICS.items() if r in relic_names)
    if "MUMMIFIED_HAND" in relic_names:
        cond_energy += 0.58 if n_powers >= 3 else (0.32 if n_powers >= 1 else 0.0)
    if "SPIKED_GAUNTLETS" in relic_names and n_powers >= 3:
        cond_energy -= 0.20

    has_snecko = "SNECKO_EYE" in relic_names
    t1_draw = max(3, min(10, 5 + sum(v for r, v in T1_DRAW_RELICS.items() if r in relic_names)))
    t2_draw = min(deck_size_safe, t1_draw + 5 + (2 if has_snecko else 0) + (1 if "PAELS_BLOOD" in relic_names else 0))

    inn_total = pool_total = inn_blk = pool_blk = inn_atk = pool_atk = 0
    inn_aoe = pool_aoe = inn_brick = pool_brick = inn_clunk = pool_clunk = 0
    cost_sum_raw = cost_sum_eff = 0.0
    playable_cnt = 0

    for cid, upg, _, cnt, info in parsed_cards:
        kws = set(info.get("keywords") or ())
        ctype = str(info.get("type", "Skill"))
        is_innate = "Innate" in kws
        is_unplayable = "Unplayable" in kws
        costs_x = bool(info.get("costs_x", False))
        raw_c = float(max(0, int(info.get("energy_cost", 1))))
        if costs_x:
            raw_c = float(base_energy_int) * 0.65

        eff_c = free_cost_fn(cid, upg, info, raw_c) if free_cost_fn is not None else raw_c
        if has_snecko and not is_unplayable and not costs_x and ctype in ("Attack", "Skill", "Power"):
            eff_c = 1.5
        if not is_unplayable and ctype in ("Attack", "Skill", "Power"):
            cost_sum_raw += raw_c * cnt
            cost_sum_eff += eff_c * cnt
            playable_cnt += cnt

        is_blk = bool(info.get("gains_block", False)) or _var_base(info, "Block", 0.0) > 0 or cid in extra_block_ids
        is_atk = ctype == "Attack" or cid in extra_aoe_ids
        is_aoe = (
            info.get("target_type") == "AllEnemies"
            and (
                _var_base(info, "Damage", 0.0) > 0
                or _var_base(info, "OstyDamage", 0.0) > 0
                or _var_base(info, "PoisonPower", 0.0) > 0
                or _var_base(info, "DoomPower", 0.0) > 0
            )
        ) or cid in extra_aoe_ids

        is_brick = (
            is_unplayable
            or ctype in ("Curse", "Status")
            or (not costs_x and not has_snecko and eff_c >= max(3.0, float(base_energy_int)))
        )
        if is_brick and not_brick_fn is not None and not_brick_fn(cid, upg, info):
            is_brick = False
        clunk_cut = 2.0 if base_energy_int <= 3 else 3.0
        is_clunk = is_brick or (not costs_x and not has_snecko and eff_c >= clunk_cut)

        if is_innate:
            inn_total += cnt
            if is_blk: inn_blk += cnt
            if is_atk: inn_atk += cnt
            if is_aoe: inn_aoe += cnt
            if is_brick: inn_brick += cnt
            if is_clunk: inn_clunk += cnt
        else:
            pool_total += cnt
            if is_blk: pool_blk += cnt
            if is_atk: pool_atk += cnt
            if is_aoe: pool_aoe += cnt
            if is_brick: pool_brick += cnt
            if is_clunk: pool_clunk += cnt

    def _t_prob(inn_k: int, pool_k: int, draw_n: int, need: int = 1) -> float:
        rem = max(0, draw_n - inn_total)
        if inn_total == 0:
            return prob_at_least_k(pool_total, pool_k, draw_n, need)
        if inn_total <= draw_n:
            return 1.0 if inn_k >= need else prob_at_least_k(pool_total, pool_k, rem, need - inn_k)
        return prob_at_least_k(inn_total, inn_k, draw_n, need)

    return {
        "deck_size": deck_size, "deck_size_safe": deck_size_safe,
        "non_exhaust_size": non_exhaust_size, "non_exh_safe": non_exh_safe,
        "n_basic": n_basic, "n_basic_unupg": n_basic_unupg,
        "n_curses_statuses": n_curses_statuses, "n_upgraded": n_upgraded,
        "n_attacks": n_attacks, "n_skills": n_skills, "n_powers": n_powers,
        "n_zero_cost": n_zero_cost, "n_cost2plus": n_cost2plus,
        "n_exhaust_cards": n_exhaust_cards, "n_ethereal": n_ethereal,
        "n_retain": n_retain, "n_strikes": n_strikes,
        "junk_frac": junk_frac, "upg_frac": upg_frac, "purity_mult": purity_mult,
        "base_energy_int": base_energy_int, "cond_energy": cond_energy,
        "t1_draw": t1_draw, "t2_draw": t2_draw,
        "avg_cost_raw": cost_sum_raw / max(1, playable_cnt),
        "avg_cost_eff": cost_sum_eff / max(1, playable_cnt),
        "p_t1_block": _t_prob(inn_blk, pool_blk, t1_draw, 1),
        "p_t1_attack": _t_prob(inn_atk, pool_atk, t1_draw, 1),
        "p_t1_aoe": _t_prob(inn_aoe, pool_aoe, t1_draw, 1),
        "p_t2_aoe": _t_prob(inn_aoe, pool_aoe, t2_draw, 1),
        "p_t1_brick2": _t_prob(inn_brick, pool_brick, t1_draw, 2),
        "p_t1_clunk2": _t_prob(inn_clunk, pool_clunk, t1_draw, 2),
    }


def _finalize_engine(
    base: dict[str, Any],
    relic_names: set[str],
    net_draw_in_deck: float,
    card_energy_per_turn: float,
    thinning_power: float = 0.0,
    extra_brick_drag: float = 0.0,
    kp_engine: float = 24.0,
    ironclad_mode: bool = False,
) -> tuple[int, float, float, float, float]:
    relic_draw = sum(w for r, w in ONGOING_DRAW_RELICS.items() if r in relic_names)
    if "BAG_OF_PREPARATION" in relic_names:
        relic_draw += 0.60 if ironclad_mode else 0.55
    if "RING_OF_THE_SNAKE" in relic_names:
        relic_draw += 0.20
    if "GAME_PIECE" in relic_names:
        relic_draw += min(1.2, 0.28 * base["n_powers"])
    if "JOSS_PAPER" in relic_names:
        relic_draw += min(1.2, 0.20 * base["n_exhaust_cards"])

    draw_from_cards = (net_draw_in_deck / base["non_exh_safe"]) * 5.0
    avg_turn_draw = 5.0 + relic_draw + min(4.8 if ironclad_mode else 5.2, draw_from_cards)
    eff_cycle_turns = base["non_exh_safe"] / max(3.5, avg_turn_draw)
    eff_energy = base["base_energy_int"] + base["cond_energy"] + min(2.4, card_energy_per_turn)

    expected_plays = min(6.0 if ironclad_mode else 6.2, 3.0 + 0.55 * max(0.0, avg_turn_draw - 5.0))
    energy_demand = max(1.6 if ironclad_mode else 1.4, expected_plays * base["avg_cost_eff"])
    energy_ratio = eff_energy / energy_demand

    if ironclad_mode:
        brick_drag = (
            base["n_curses_statuses"] * 1.4
            + base["p_t1_brick2"] * 6.0
            + base["p_t1_clunk2"] * 3.0
            + max(0.0, base["junk_frac"] - 0.30) * 5.0
        )
        brick_mult = 1.0 / (1.0 + 0.16 * brick_drag)
        draw_c = max(0.5, (avg_turn_draw - 4.7) * 5.8 + max(0.0, 3.3 - eff_cycle_turns) * 2.4)
        energy_c = max(0.0, energy_ratio - 0.40) * 14.0 + max(0.0, eff_energy - 3.0) * 4.5
        raw_eng = max(0.0, (draw_c + energy_c + thinning_power) * (0.85 + 0.20 * base["purity_mult"]) * brick_mult)
    else:
        brick_drag = (
            base["n_curses_statuses"] * 1.4
            + base["p_t1_brick2"] * 6.0
            + base["p_t1_clunk2"] * 3.0
            + max(0.0, base["junk_frac"] - 0.25) * 7.5
            + extra_brick_drag
        )
        brick_mult = 1.0 / (1.0 + 0.17 * max(0.0, brick_drag))
        draw_c = max(0.5, (avg_turn_draw - 4.7) * 6.4 + max(0.0, 3.4 - eff_cycle_turns) * 2.8)
        energy_c = max(0.0, energy_ratio - 0.42) * 14.0 + max(0.0, eff_energy - 3.0) * 5.5
        raw_eng = max(0.0, (draw_c + energy_c + thinning_power) * (0.55 + 0.55 * base["purity_mult"]) * brick_mult)

    score_eng = int(min(100, max(0, round(_smooth_100(raw_eng, kp_engine)))))
    return score_eng, raw_eng, eff_energy, avg_turn_draw, eff_cycle_turns


def _pack_result(
    scores: dict[str, int],
    reasons: dict[str, str],
    base: dict[str, Any],
    eff_energy: float,
    avg_turn_draw: float,
    eff_cycle_turns: float,
) -> dict[str, Any]:
    return {
        "scores": {d: int(min(100, max(0, scores[d]))) for d in DIM_ORDER},
        "reasons": reasons,
        "diagnostics": {
            "deck_size": base["deck_size"],
            "non_exhaust_size": base["non_exhaust_size"],
            "n_basic": base["n_basic"],
            "n_basic_unupg": base["n_basic_unupg"],
            "n_curses_statuses": base["n_curses_statuses"],
            "n_upgraded": base["n_upgraded"],
            "junk_pct": round(base["junk_frac"] * 100.0, 1),
            "upg_pct": round(base["upg_frac"] * 100.0, 1),
            "avg_cost_raw": round(base["avg_cost_raw"], 2),
            "avg_cost_eff": round(base["avg_cost_eff"], 2),
            "eff_energy": round(eff_energy, 2),
            "avg_turn_draw": round(avg_turn_draw, 2),
            "eff_cycle_turns": round(eff_cycle_turns, 2),
            "p_t1_block": round(base["p_t1_block"], 4),
            "p_t1_attack": round(base["p_t1_attack"], 4),
            "p_t1_aoe": round(base["p_t1_aoe"], 4),
            "p_t2_aoe": round(base["p_t2_aoe"], 4),
            "p_t1_brick2": round(base["p_t1_brick2"], 4),
            "p_t1_clunk2": round(base["p_t1_clunk2"], 4),
        },
    }


# ==============================================================================
# 1. IRONCLAD
# ==============================================================================

def _score_ironclad(
    parsed_cards: list[tuple[str, int, str, int, dict[str, Any]]],
    counts: dict[str, int],
    relic_names: set[str],
    relic_counters: dict[str, int],
    is_en: bool,
) -> dict[str, Any]:
    kp = CHAR_KAPPAS["IRONCLAD"]
    has_corruption = counts["CORRUPTION"] > 0
    has_barricade = counts["BARRICADE"] > 0
    has_fnp = counts["FEEL_NO_PAIN"] > 0
    has_dark_embrace = counts["DARK_EMBRACE"] > 0
    has_unmovable = counts["UNMOVABLE"] > 0
    has_cruelty = counts["CRUELTY"] > 0

    n_exhaust_enablers = sum(counts[c] for c in IC_EXHAUST_ENABLERS)
    n_vuln_sources = sum(counts[c] for c in IC_VULN_SOURCES)
    n_self_hp_loss = sum(counts[c] for c in IC_SELF_HP_LOSS)
    n_multihit_weight = sum(w * counts[c] for c, w in IC_MULTIHIT_ATTACKS.items()) + 1.5 * counts["ONE_TWO_PUNCH"]

    def _free_cost(cid: str, upg: int, info: dict[str, Any], c: float) -> float:
        if has_corruption and str(info.get("type", "Skill")) == "Skill":
            return 0.0
        if cid == "BLOOD_FOR_BLOOD":
            return max(0.5, c - 1.5)
        if cid == "STOMP":
            return max(1.0, c - 1.5)
        return c

    extra_aoe = frozenset({"INFERNO"})
    extra_blk = frozenset({"FEEL_NO_PAIN", "STONE_ARMOR", "CRIMSON_MANTLE"})
    base = _base_deck_stats(parsed_cards, relic_names, extra_aoe, extra_blk, _free_cost, ironclad_purity=True)
    deck_safe = base["deck_size_safe"]
    non_exh_safe = base["non_exh_safe"]
    n_exhaust_cards = base["n_exhaust_cards"] + (base["n_skills"] if has_corruption else 0)
    cyc_rate = min(1.0, 5.0 / non_exh_safe)

    card_energy = 0.0
    net_draw = 0.0
    for cid, upg, _, cnt, info in parsed_cards:
        if cid == "PYRE":
            card_energy += 0.90 * cnt
        elif cid == "BLOODLETTING":
            card_energy += _var_base(info, "Energy", 2.0) * cyc_rate * 0.85 * cnt
        elif cid == "OFFERING":
            card_energy += _var_base(info, "Energy", 2.0) * cyc_rate * 0.90 * cnt
        elif cid == "FORGOTTEN_RITUAL" and n_exhaust_cards >= 2:
            card_energy += _var_base(info, "Energy", 3.0) * cyc_rate * 0.70 * cnt
        elif cid == "CORRUPTION":
            card_energy += min(1.6, 0.22 * base["n_skills"]) * cnt
        elif cid == "MANGLE":
            card_energy += 0.15 * cnt

        dc = _var_base(info, "Cards", 0.0)
        if cid == "BATTLE_TRANCE":
            net_draw += (dc - 1.0) * 1.15 * cnt
        elif cid == "OFFERING":
            net_draw += (dc - 0.5) * 0.95 * cnt
        elif cid == "BURNING_PACT":
            net_draw += (dc - 0.8) * 1.10 * cnt
        elif cid == "SHRUG_IT_OFF":
            net_draw += 0.65 * cnt
        elif cid == "POMMEL_STRIKE":
            net_draw += (0.65 if upg == 0 else 1.25) * cnt
        elif cid == "DRUM_OF_BATTLE":
            net_draw += (dc - 1.0) * 1.0 * cnt
        elif cid == "PILLAGE":
            net_draw += 1.35 * cnt
        elif cid == "HEADBUTT":
            net_draw += 0.45 * cnt
        elif cid == "AGGRESSION":
            net_draw += 1.65 * cnt
        elif cid == "CASCADE":
            net_draw += 1.50 * cnt
        elif cid == "HAVOC":
            net_draw += 0.45 * cnt
        elif cid == "VICIOUS":
            net_draw += min(3.2, 0.80 * n_vuln_sources) * cnt
        elif cid == "DARK_EMBRACE":
            net_draw += min(5.8, 0.78 * max(n_exhaust_cards, n_exhaust_enablers * 2)) * cnt
        elif dc > 0 and cid not in ("PACTS_END",):
            net_draw += max(0.0, dc - 0.5) * 0.7 * cnt

    thinning = min(5.0, n_exhaust_enablers * 1.15 + (2.5 if has_corruption else 0.0))
    score_engine, _, eff_energy, avg_turn_draw, eff_cycle = _finalize_engine(
        base, relic_names, net_draw, card_energy, thinning_power=thinning, kp_engine=kp["engine"], ironclad_mode=True
    )

    block_card_total = block_card_weighted = best_single_block = mitigation = 0.0
    for cid, upg, _, cnt, info in parsed_cards:
        blk = _var_base(info, "Block", 0.0)
        ctype = str(info.get("type", "Skill"))
        cost = 0.4 if (has_corruption and ctype == "Skill") else max(0.5, float(info.get("energy_cost", 1)))
        if cid == "SECOND_WIND":
            blk = _var_base(info, "Block", 5.0) * (2.6 if base["n_skills"] >= 6 else 1.8)
        elif cid == "EVIL_EYE":
            blk = _var_base(info, "Block", 8.0) * (1.85 if n_exhaust_enablers >= 1 else 1.15)
        elif cid == "RAGE":
            blk = _var_base(info, "Power", 3.0) * (3.2 * (base["n_attacks"] / deck_safe) + 1.0)
            cost = 0.6
        elif cid == "IMPERVIOUS":
            blk = _var_base(info, "Block", 30.0) * 0.72
        elif cid == "BLOOD_WALL":
            blk = _var_base(info, "Block", 16.0) * 0.92

        if blk > 0:
            best_single_block = max(best_single_block, blk)
            eff_b = blk * (0.75 + 0.045 * (blk / cost))
            if cid == "DEFEND_IRONCLAD" and upg == 0:
                eff_b *= 0.68
            block_card_total += blk * cnt
            block_card_weighted += eff_b * cnt

        if cid == "FEEL_NO_PAIN":
            mitigation += _var_base(info, "Power", 3.0) * min(7.0, 0.85 * n_exhaust_cards + 0.6 * n_exhaust_enablers) * cnt
        elif cid == "STONE_ARMOR":
            mitigation += _var_base(info, "PlatingPower", 4.0) * 1.9 * cnt
        elif cid == "CRIMSON_MANTLE":
            mitigation += _var_base(info, "CrimsonMantlePower", 7.0) * 1.45 * cnt
        elif cid == "UPPERCUT":
            mitigation += (2.8 if upg == 0 else 4.2) * cnt
        elif cid == "MANGLE":
            mitigation += 5.5 * cnt
        elif cid == "COLOSSUS":
            mitigation += 3.5 * cnt
        elif cid == "FLAME_BARRIER":
            mitigation += 1.5 * cnt
        elif cid == "NOT_YET":
            mitigation += 3.5 * cnt

    if has_unmovable:
        mitigation += min(18.0, best_single_block * 0.75 + 4.0) * counts["UNMOVABLE"]
    if has_barricade:
        mitigation += min(16.0, (block_card_total / deck_safe) * 2.8 + (6.0 if has_fnp else 0.0))

    relic_def = sum(w for r, w in IRONCLAD_DEFENSE_RELICS.items() if r in relic_names)
    access_mult = min(1.55, 0.70 + 0.16 * eff_energy + 0.05 * max(0.0, avg_turn_draw - 5.0))
    turn_blk = (block_card_weighted / deck_safe) * min(6.5, avg_turn_draw * 0.72) * access_mult
    t1_blk_f = 0.62 + 0.46 * (1.0 if "ANCHOR" in relic_names else base["p_t1_block"])
    raw_defense = max(0.0, ((turn_blk * t1_blk_f) + mitigation * (0.75 + 0.05 * avg_turn_draw)) * base["purity_mult"] + relic_def)
    score_defense = round(_smooth_100(raw_defense, kp["defense"]))

    t1_str = (1.0 if "VAJRA" in relic_names else 0.0) + (max(0, relic_counters.get("GIRYA", 1)) if "GIRYA" in relic_names else 0.0)
    vuln_mult = 1.0 + min(0.38, 0.10 * n_vuln_sources) * (1.35 if ("PAPER_PHROG" in relic_names or has_cruelty) else 1.0)
    strike_dummy = 3.0 if "STRIKE_DUMMY" in relic_names else 0.0

    atk_sum = 0.0
    peaks: list[float] = []
    for cid, upg, _, cnt, info in parsed_cards:
        if str(info.get("type", "Skill")) != "Attack":
            continue
        dmg = _var_base(info, "Damage", 0.0)
        hits = max(1.0, _var_base(info, "HitCount", 1.0))
        cost = max(0.5, float(info.get("energy_cost", 1)))
        if info.get("costs_x", False):
            cost = max(1.5, eff_energy * 0.65)
            hits = max(2.0, eff_energy * 0.85)
        if "STRIKE" in cid:
            dmg += strike_dummy
        if cid == "PERFECTED_STRIKE":
            dmg = 6.0 + _var_base(info, "ExtraDamage", 2.0) * base["n_strikes"]
        elif cid == "ASHEN_STRIKE":
            dmg = 6.0 + _var_base(info, "ExtraDamage", 3.0) * min(5.0, 0.6 * n_exhaust_cards)
        elif cid == "BULLY":
            dmg = 4.0 + (2.0 if upg == 0 else 3.0) * min(3.0, n_vuln_sources)
        elif cid == "BODY_SLAM":
            dmg = min(38.0, (block_card_total / deck_safe) * 2.2 + (12.0 if has_barricade else 0.0))
            cost = 0.5 if upg >= 1 else 1.0
        elif cid == "FIEND_FIRE":
            hits = min(6.0, max(3.5, avg_turn_draw - 1.0))
        elif cid == "TEAR_ASUNDER":
            hits = 1.0 + min(3.0, 0.6 * n_self_hp_loss)
        elif cid == "DISMANTLE":
            hits = 2.0 if n_vuln_sources >= 1 else 1.0
        elif cid == "SPITE":
            hits = 2.0 if n_self_hp_loss >= 1 else 1.0
        elif cid == "PACTS_END":
            dmg = _var_base(info, "Damage", 18.0) * (0.95 if n_exhaust_cards >= 3 else 0.25)
            cost = 0.6
        elif cid == "STOMP":
            cost = max(1.0, 3.0 - 0.30 * base["n_attacks"])
        elif cid == "ANGER":
            cost = 0.55

        total_dmg = (dmg + t1_str) * hits
        cf = total_dmg * (0.60 + 0.032 * (total_dmg / cost))
        if cid == "STRIKE_IRONCLAD" and upg == 0:
            cf *= 0.58
        if "Innate" in (info.get("keywords") or ()):
            cf *= 1.25
        if cid in ("BASH", "UPPERCUT", "BREAK"):
            cf += 4.0
        atk_sum += cf * cnt
        for _ in range(cnt):
            peaks.append(cf)

    peaks.sort(reverse=True)
    top3 = sum(peaks[:3]) / 3.0 if peaks else 0.0
    avg_front = atk_sum / deck_safe
    reach = min(1.45, (base["t1_draw"] + 5.0) / max(8.0, float(deck_safe)))
    e_burst = min(1.45, 0.72 + 0.14 * eff_energy)
    relic_front = sum(w for r, w in IRONCLAD_FRONTLOAD_RELICS.items() if r in relic_names)
    raw_frontload = max(0.0, (avg_front * min(5.5, avg_turn_draw * 0.68) * e_burst + top3 * 0.42 * reach) * vuln_mult * base["purity_mult"] + relic_front)
    score_frontload = round(_smooth_100(raw_frontload, kp["frontload"]))

    aoe_val = 0.0
    aoe_cnt = 0
    for cid, upg, _, cnt, info in parsed_cards:
        dmg = _var_base(info, "Damage", 0.0)
        if info.get("target_type") == "AllEnemies":
            aoe_cnt += cnt
            if cid == "WHIRLWIND":
                val = (dmg + t1_str) * max(2.2, eff_energy * 0.90) * 1.15
            elif cid == "CONFLAGRATION":
                val = (dmg + t1_str) * _var_base(info, "HitCount", 4.0) * 1.35
            elif cid == "HOWL_FROM_BEYOND":
                val = (dmg + t1_str) * 0.95
            elif cid == "STOMP":
                val = (dmg + t1_str) * (1.10 if base["n_attacks"] >= 6 else 0.75)
            elif cid == "BREAKTHROUGH":
                val = (dmg + t1_str) * 1.15
            elif cid == "THUNDERCLAP":
                val = (dmg + t1_str + 5.0) * 0.95
            elif cid == "PACTS_END":
                val = (dmg + t1_str) * (1.15 if n_exhaust_cards >= 3 else 0.25)
            else:
                val = dmg + t1_str
            aoe_val += val * cnt
        elif cid == "INFERNO":
            aoe_cnt += cnt
            aoe_val += _var_base(info, "InfernoPower", 6.0) * (1.5 + 0.55 * n_self_hp_loss) * cnt
        elif cid in ("SWORD_BOOMERANG", "JUGGERNAUT"):
            aoe_val += 4.5 * cnt
        elif cid == "FLAME_BARRIER":
            aoe_val += 3.5 * cnt

    relic_aoe = sum(w for r, w in IRONCLAD_AOE_RELICS.items() if r in relic_names)
    if "CHARONS_ASHES" in relic_names:
        relic_aoe += min(14.0, 1.5 * n_exhaust_cards)
    if "AKABEKO" in relic_names and aoe_cnt > 0:
        relic_aoe += 4.0
    aoe_reach = 0.45 + 0.85 * base["p_t2_aoe"] if aoe_cnt > 0 else 0.60
    aoe_dens = min(1.35, 0.70 + 10.0 / max(10.0, float(deck_safe)))
    raw_aoe = max(0.0, (aoe_val * aoe_reach * aoe_dens) * (1.0 + 0.15 * min(1.0, n_vuln_sources / 2.0)) + relic_aoe)
    score_aoe = round(_smooth_100(raw_aoe, kp["aoe"]))

    str_eng = blk_eng = exh_eng = misc_sc = 0.0
    for cid, upg, _, cnt, info in parsed_cards:
        if cid == "DEMON_FORM": str_eng += (16.0 if upg == 0 else 21.0) * cnt
        elif cid == "INFLAME": str_eng += (6.0 if upg == 0 else 8.5) * cnt
        elif cid == "RUPTURE": str_eng += (3.5 + 4.5 * min(4.0, float(n_self_hp_loss))) * (1.3 if upg >= 1 else 1.0) * cnt
        elif cid == "FIGHT_ME": str_eng += (4.5 if upg == 0 else 6.0) * cnt
        elif cid == "BRAND": str_eng += (4.5 if upg == 0 else 6.5) * cnt
        elif cid == "DOMINATE": str_eng += (4.0 + 2.5 * min(4.0, float(n_vuln_sources))) * cnt
        elif cid == "CRUELTY": misc_sc += (4.0 + 2.8 * min(4.0, float(n_vuln_sources))) * (1.3 if upg >= 1 else 1.0) * cnt
        elif cid == "MOLTEN_FIST" and n_vuln_sources >= 2: misc_sc += 4.5 * cnt
        elif cid == "BARRICADE": blk_eng += (8.0 + min(14.0, (block_card_total / deck_safe) * 2.2)) * cnt
        elif cid == "BODY_SLAM" and (has_barricade or has_fnp or has_unmovable): blk_eng += 7.0 * cnt
        elif cid == "UNMOVABLE": blk_eng += (8.5 + min(7.0, best_single_block * 0.28)) * cnt
        elif cid == "STONE_ARMOR": blk_eng += (5.0 if upg == 0 else 7.0) * cnt
        elif cid == "CRIMSON_MANTLE": blk_eng += (6.5 if upg == 0 else 9.0) * cnt
        elif cid == "FEEL_NO_PAIN": exh_eng += (4.0 + 1.8 * min(8.0, float(n_exhaust_cards))) * (1.25 if upg >= 1 else 1.0) * cnt
        elif cid == "DARK_EMBRACE": exh_eng += (4.5 + 2.0 * min(8.0, float(n_exhaust_cards))) * cnt
        elif cid == "CORRUPTION": exh_eng += (10.0 + 1.5 * min(10.0, float(base["n_skills"]))) * cnt
        elif cid == "JUGGERNAUT": exh_eng += (4.5 + (6.0 if has_fnp else 0.0) + (4.0 if has_barricade else 0.0)) * cnt
        elif cid == "INFERNO": misc_sc += (4.5 + 2.5 * min(4.0, float(n_self_hp_loss))) * cnt
        elif cid == "PYRE": misc_sc += 7.5 * cnt
        elif cid == "STAMPEDE": misc_sc += 6.0 * cnt
        elif cid == "AGGRESSION": misc_sc += 6.5 * cnt
        elif cid == "JUGGLING": misc_sc += 5.5 * cnt
        elif cid == "RAMPAGE": misc_sc += (4.0 if non_exh_safe <= 18 else 2.0) * cnt
        elif cid == "TEAR_ASUNDER": misc_sc += (3.0 + 2.5 * min(4.0, float(n_self_hp_loss))) * cnt
        elif cid == "ARMAMENTS" and upg >= 1: misc_sc += 4.0 * cnt
        elif cid in ("ONE_TWO_PUNCH", "FEED"): misc_sc += 3.5 * cnt

    if str_eng > 0 and n_multihit_weight > 0:
        str_eng *= 1.0 + min(0.55, 0.08 * n_multihit_weight)
    if str_eng > 0 and "RUINED_HELMET" in relic_names:
        str_eng *= 1.35
    if has_fnp and has_dark_embrace:
        exh_eng += 9.0
    if has_corruption and (has_fnp or has_dark_embrace):
        exh_eng += 10.0

    relic_sc = sum(w for r, w in IRONCLAD_SCALING_RELICS.items() if r in relic_names)
    cyc_sc = min(1.25, max(0.60, 0.72 + 0.07 * avg_turn_draw - max(0.0, eff_cycle - 4.0) * 0.08))
    raw_scaling = max(0.0, (str_eng + blk_eng + exh_eng + misc_sc) * cyc_sc * base["purity_mult"] + relic_sc)
    score_scaling = round(_smooth_100(raw_scaling, kp["scaling"]))

    if is_en:
        reasons = {
            "frontload": f"Avg burst {avg_front:.1f}/card · Vuln {n_vuln_sources}",
            "aoe": f"{aoe_cnt} AOE cards · T2 AOE {base['p_t2_aoe']*100:.0f}%",
            "scaling": f"Str {str_eng:.0f} · Block {blk_eng:.0f} · Exhaust {exh_eng:.0f}",
            "defense": f"Block flow {turn_blk:.1f} · T1 Blk {base['p_t1_block']*100:.0f}%",
            "engine": f"Draw {avg_turn_draw:.1f}/t · Eff E {eff_energy:.1f} / Cost {base['avg_cost_eff']:.2f}",
        }
    else:
        reasons = {
            "frontload": f"直伤均效 {avg_front:.1f}/牌 · 易伤源 {n_vuln_sources}",
            "aoe": f"群攻 {aoe_cnt} 张 · 前两回合见 AOE {base['p_t2_aoe']*100:.0f}%",
            "scaling": f"力量 {str_eng:.0f} · 壁垒 {blk_eng:.0f} · 消耗 {exh_eng:.0f}",
            "defense": f"护甲流 {turn_blk:.1f} · 首抽见防 {base['p_t1_block']*100:.0f}%",
            "engine": f"过牌 {avg_turn_draw:.1f} · 有效能量 {eff_energy:.1f} / 均费 {base['avg_cost_eff']:.2f}",
        }
    return _pack_result(
        {"frontload": score_frontload, "aoe": score_aoe, "scaling": score_scaling, "defense": score_defense, "engine": score_engine},
        reasons, base, eff_energy, avg_turn_draw, eff_cycle,
    )


# ==============================================================================
# 2. SILENT
# ==============================================================================

def _score_silent(
    parsed_cards: list[tuple[str, int, str, int, dict[str, Any]]],
    counts: dict[str, int],
    relic_names: set[str],
    relic_counters: dict[str, int],
    is_en: bool,
) -> dict[str, Any]:
    kp = CHAR_KAPPAS["SILENT"]
    n_discard = sum(counts[c] for c in SILENT_DISCARD_ENABLERS)
    has_tools = counts["TOOLS_OF_THE_TRADE"] > 0
    has_discard_engine = n_discard >= 2 or has_tools
    n_sly = sum(cnt for _, _, _, cnt, info in parsed_cards if "Sly" in (info.get("keywords") or ()))
    n_shiv_power = sum(SILENT_SHIV_GENS[c] * counts[c] for c in SILENT_SHIV_GENS) + (3.0 if "NINJA_SCROLL" in relic_names else 0.0)
    n_weak = sum(counts[c] for c in SILENT_WEAK_CARDS) + (1 if "RED_MASK" in relic_names else 0)
    n_vuln = counts["ASSASSINATE"] + counts["EXPOSE"] + (1 if "BAG_OF_MARBLES" in relic_names else 0)
    n_poison_cards = sum(
        cnt for cid, _, _, cnt, info in parsed_cards
        if _var_base(info, "PoisonPower", 0.0) > 0 or cid in ("NOXIOUS_FUMES", "ENVENOM", "CORROSIVE_WAVE")
    )
    has_accuracy = counts["ACCURACY"] > 0
    has_afterimage = counts["AFTERIMAGE"] > 0
    has_tracking = counts["TRACKING"] > 0
    has_accelerant = counts["ACCELERANT"] > 0
    has_snecko_skull = "SNECKO_SKULL" in relic_names

    def _free_cost(cid: str, upg: int, info: dict[str, Any], c: float) -> float:
        if "Sly" in (info.get("keywords") or ()) and has_discard_engine:
            return min(c, 0.45)
        if cid == "PINPOINT": return max(0.8, c - 1.5)
        if cid == "UP_MY_SLEEVE": return max(0.8, c - 0.7)
        if cid == "BULLET_TIME": return 1.5
        return c

    def _not_brick(cid: str, upg: int, info: dict[str, Any]) -> bool:
        return "Sly" in (info.get("keywords") or ()) and has_discard_engine

    extra_aoe = frozenset({"NOXIOUS_FUMES", "CORROSIVE_WAVE", "SPEEDSTER", "FAN_OF_KNIVES", "OUTBREAK", "HAZE"})
    extra_blk = frozenset({"AFTERIMAGE", "WRAITH_FORM", "PIERCING_WAIL", "MALAISE", "MIRAGE", "FOOTWORK"})
    base = _base_deck_stats(parsed_cards, relic_names, extra_aoe, extra_blk, _free_cost, _not_brick)
    deck_safe = base["deck_size_safe"]
    non_exh_safe = base["non_exh_safe"]
    cyc_rate = min(1.0, 5.0 / non_exh_safe)

    net_draw = card_energy = 0.0
    for cid, upg, _, cnt, info in parsed_cards:
        dc = _var_base(info, "Cards", 0.0)
        if cid == "ACROBATICS": net_draw += (dc - 0.6) * 1.15 * cnt
        elif cid == "BACKFLIP": net_draw += 1.35 * cnt
        elif cid == "ADRENALINE":
            net_draw += 1.65 * cnt
            card_energy += (1.0 if upg == 0 else 1.8) * cyc_rate * 0.9 * cnt
        elif cid == "EXPERTISE": net_draw += (dc - 0.4) * 1.1 * cnt
        elif cid == "PREDATOR": net_draw += 1.35 * cnt
        elif cid == "PREPARED": net_draw += (0.55 if upg == 0 else 1.10) * cnt
        elif cid == "DAGGER_THROW": net_draw += 0.50 * cnt
        elif cid == "ESCAPE_PLAN": net_draw += 0.45 * cnt
        elif cid == "CALCULATED_GAMBLE": net_draw += (1.6 if upg == 0 else 2.2) * cnt
        elif cid == "REFLEX": net_draw += ((dc * 1.05) if has_discard_engine else 0.25) * cnt
        elif cid == "TACTICIAN": card_energy += ((1.0 if upg == 0 else 1.8) * cyc_rate * (1.1 if has_discard_engine else 0.15)) * cnt
        elif cid == "SIDESTEP": card_energy += (1.0 if upg == 0 else 1.7) * cyc_rate * 0.85 * cnt
        elif cid == "POUNCE": card_energy += 0.75 * cyc_rate * cnt
        elif cid == "BULLET_TIME": card_energy += 1.4 * cyc_rate * cnt
        elif cid == "TOOLS_OF_THE_TRADE": net_draw += 2.1 * cnt
        elif cid == "WELL_LAID_PLANS": net_draw += 2.6 * cnt

    thinning = min(4.5, n_discard * 0.55 + min(3, n_sly) * (0.85 if has_discard_engine else 0.0))
    score_engine, _, eff_energy, avg_turn_draw, eff_cycle = _finalize_engine(
        base, relic_names, net_draw, card_energy, thinning_power=thinning, kp_engine=kp["engine"]
    )

    dex_perm = (
        sum(_var_base(info, "DexterityPower", 2.0) * cnt for cid, _, _, cnt, info in parsed_cards if cid in ("FOOTWORK", "ABRASIVE"))
        + (1.0 if "ODDLY_SMOOTH_STONE" in relic_names else 0.0)
        + (min(2.5, 0.35 * n_shiv_power) if "HELICAL_DART" in relic_names else 0.0)
    )
    blk_total = blk_weighted = mitigation = 0.0
    for cid, upg, _, cnt, info in parsed_cards:
        blk = _var_base(info, "Block", 0.0)
        if cid == "DODGE_AND_ROLL": blk *= 1.85
        elif cid == "ESCAPE_PLAN": blk *= 0.85
        cost = max(0.45, _free_cost(cid, upg, info, float(info.get("energy_cost", 1))))
        if blk > 0:
            eff_b = (blk + dex_perm) * (0.75 + 0.045 * ((blk + dex_perm) / cost))
            if cid == "DEFEND_SILENT" and upg == 0: eff_b *= 0.68
            if cid == "BLUR": eff_b *= 1.30
            blk_total += (blk + dex_perm) * cnt
            blk_weighted += eff_b * cnt
        if cid == "AFTERIMAGE":
            mitigation += _var_base(info, "AfterimagePower", 1.0) * min(8.5, 4.2 + 0.50 * n_shiv_power + 0.55 * base["n_zero_cost"]) * 1.85 * cnt
        elif cid == "WRAITH_FORM": mitigation += _var_base(info, "IntangiblePower", 2.0) * 7.8 * cnt
        elif cid == "WELL_LAID_PLANS": mitigation += 7.5 * cnt
        elif cid == "PIERCING_WAIL": mitigation += (5.2 if upg == 0 else 6.5) * cnt
        elif cid == "MALAISE": mitigation += (6.2 + 1.2 * (eff_energy - 3.0)) * cnt
        elif cid in ("LEG_SWEEP", "HAZE"): mitigation += 3.8 * cnt
        elif cid in ("NEUTRALIZE", "SUCKER_PUNCH", "SUPPRESS"): mitigation += 2.2 * cnt
        elif cid == "SHADOWMELD": mitigation += min(11.0, (blk_total / deck_safe) * 2.5 + 3.5) * cnt
        elif cid == "MIRAGE" and n_poison_cards >= 1: mitigation += min(15.0, 3.8 * n_poison_cards + 3.0) * cnt
        elif cid == "ANTICIPATE": mitigation += 2.0 * cnt

    if "PAPER_KRANE" in relic_names and n_weak >= 1:
        mitigation += min(9.5, 4.5 + 1.8 * n_weak)
    if "TOUGH_BANDAGES" in relic_names:
        mitigation += min(14.0, 3.0 * n_discard + (3.5 if has_tools else 0.0))

    relic_def = sum(w for r, w in SHARED_DEFENSE_RELICS.items() if r in relic_names)
    access_mult = min(1.55, 0.72 + 0.16 * eff_energy + 0.05 * max(0.0, avg_turn_draw - 5.0))
    turn_blk = (blk_weighted / deck_safe) * min(6.5, avg_turn_draw * 0.72) * access_mult
    t1_blk_f = 0.62 + 0.46 * (1.0 if "ANCHOR" in relic_names else base["p_t1_block"])
    raw_defense = max(0.0, ((turn_blk * t1_blk_f) + mitigation * (0.75 + 0.05 * avg_turn_draw)) * base["purity_mult"] + relic_def)
    score_defense = round(_smooth_100(raw_defense, kp["defense"]))

    t1_str = (1.0 if "VAJRA" in relic_names else 0.0) + (max(0, relic_counters.get("GIRYA", 1)) if "GIRYA" in relic_names else 0.0)
    shiv_dmg = 4.0 + t1_str + sum(_var_base(info, "AccuracyPower", 4.0) * cnt for cid, _, _, cnt, info in parsed_cards if cid == "ACCURACY") + (2.8 if counts["PHANTOM_BLADES"] > 0 else 0.0)
    vuln_mult = (1.0 + min(0.32, 0.11 * n_vuln)) * (1.25 if (has_tracking and n_weak >= 2) else 1.0)

    atk_sum = 0.0
    peaks: list[float] = []
    for cid, upg, _, cnt, info in parsed_cards:
        ctype = str(info.get("type", "Skill"))
        cost = max(0.45, _free_cost(cid, upg, info, float(info.get("energy_cost", 1))))
        total_dmg = 0.0
        if ctype == "Attack":
            dmg = _var_base(info, "Damage", 0.0) + (3.0 if ("STRIKE" in cid and "STRIKE_DUMMY" in relic_names) else 0.0)
            hits = max(1.0, _var_base(info, "HitCount", 1.0))
            if info.get("costs_x", False):
                cost = max(1.4, eff_energy * 0.65)
                hits = max(2.0, eff_energy * 0.85)
            if cid == "FINISHER": hits = min(6.5, 1.5 + 0.55 * n_shiv_power + 0.45 * base["n_zero_cost"])
            elif cid == "FLECHETTES": hits = min(5.0, 1.2 + 3.5 * (base["n_skills"] / deck_safe))
            elif cid == "LEADING_STRIKE": total_dmg = dmg + t1_str + _var_base(info, "Shivs", 2.0) * shiv_dmg
            elif cid == "MURDER": dmg = 8.0 + avg_turn_draw * 1.4
            elif cid == "PRECISE_CUT": dmg = 9.0
            elif cid == "STRANGLE": dmg += 6.0
            elif cid == "GRAND_FINALE": dmg = 12.0 if non_exh_safe <= 14 else 4.0
            if total_dmg == 0.0: total_dmg = (dmg + t1_str) * hits
            pv = _var_base(info, "PoisonPower", 0.0)
            if pv > 0: total_dmg += (pv + (1.0 if has_snecko_skull else 0.0)) * 2.1
        elif cid in SILENT_SHIV_GENS:
            total_dmg = SILENT_SHIV_GENS[cid] * (1.25 if upg >= 1 else 1.0) * shiv_dmg * (0.88 if cid != "INFINITE_BLADES" else 0.55)
        elif cid == "KNIFE_TRAP" and n_shiv_power >= 3.0:
            total_dmg = min(40.0, n_shiv_power * shiv_dmg * 0.65)
        elif cid in ("DEADLY_POISON", "BOUNCING_FLASK", "BUBBLE_BUBBLE", "SNAKEBITE", "OUTBREAK"):
            pv = _var_base(info, "PoisonPower", 5.0) * max(1.0, _var_base(info, "Repeat", 1.0))
            if cid == "BUBBLE_BUBBLE" and n_poison_cards <= 1: pv *= 0.35
            total_dmg = (pv + (1.0 if has_snecko_skull else 0.0)) * (2.6 if cid == "OUTBREAK" else 1.85)
        else:
            continue
        cf = total_dmg * (0.60 + 0.030 * (total_dmg / cost))
        if cid == "STRIKE_SILENT" and upg == 0: cf *= 0.58
        if "Innate" in (info.get("keywords") or ()): cf *= 1.25
        atk_sum += cf * cnt
        for _ in range(cnt): peaks.append(cf)

    peaks.sort(reverse=True)
    top3 = sum(peaks[:3]) / 3.0 if peaks else 0.0
    avg_front = atk_sum / deck_safe
    reach = min(1.45, (base["t1_draw"] + 5.0) / max(8.0, float(deck_safe)))
    e_burst = min(1.45, 0.72 + 0.14 * eff_energy)
    relic_front = sum(w for r, w in SHARED_FRONTLOAD_RELICS.items() if r in relic_names)
    if "NINJA_SCROLL" in relic_names: relic_front += 3.0 * shiv_dmg * 0.45
    if "TINGSHA" in relic_names: relic_front += min(10.0, 2.2 * n_discard)
    if "TWISTED_FUNNEL" in relic_names: relic_front += 4.5
    raw_frontload = max(0.0, (avg_front * min(5.5, avg_turn_draw * 0.68) * e_burst + top3 * 0.40 * reach) * vuln_mult * base["purity_mult"] + relic_front)
    score_frontload = round(_smooth_100(raw_frontload, kp["frontload"]))

    aoe_val = 0.0
    aoe_cnt = 0
    for cid, upg, _, cnt, info in parsed_cards:
        if cid == "DAGGER_SPRAY": aoe_cnt += cnt; aoe_val += (_var_base(info, "Damage", 4.0) + t1_str) * _var_base(info, "HitCount", 2.0) * 1.15 * cnt
        elif cid == "ECHOING_SLASH": aoe_cnt += cnt; aoe_val += (_var_base(info, "Damage", 10.0) + t1_str) * 1.45 * cnt
        elif cid == "FLICK_FLACK": aoe_cnt += cnt; aoe_val += (_var_base(info, "Damage", 7.0) + t1_str) * (1.35 if has_discard_engine else 0.95) * cnt
        elif cid == "GRAND_FINALE": aoe_cnt += cnt; aoe_val += (22.0 if non_exh_safe <= 14 else 6.0) * cnt
        elif cid == "FAN_OF_KNIVES": aoe_cnt += cnt; aoe_val += (12.0 + min(26.0, n_shiv_power * shiv_dmg * 0.45)) * cnt
        elif cid == "NOXIOUS_FUMES": aoe_cnt += cnt; aoe_val += (_var_base(info, "PoisonPerTurn", 2.0) + (1.0 if has_snecko_skull else 0.0)) * 5.2 * cnt
        elif cid == "HAZE": aoe_cnt += cnt; aoe_val += (_var_base(info, "PoisonPower", 4.0) + (1.0 if has_snecko_skull else 0.0)) * 2.8 * cnt
        elif cid == "OUTBREAK": aoe_cnt += cnt; aoe_val += (_var_base(info, "PoisonPower", 9.0) + (1.0 if has_snecko_skull else 0.0)) * 2.4 * cnt
        elif cid == "CORROSIVE_WAVE": aoe_cnt += cnt; aoe_val += _var_base(info, "CorrosiveWave", 2.0) * min(8.0, avg_turn_draw * 0.9) * 1.15 * cnt
        elif cid == "SPEEDSTER": aoe_cnt += cnt; aoe_val += _var_base(info, "SpeedsterPower", 3.0) * min(7.0, avg_turn_draw * 0.8) * 0.95 * cnt
        elif cid in ("RICOCHET", "SERPENT_FORM", "BOUNCING_FLASK"): aoe_val += 5.0 * cnt
        elif info.get("target_type") == "AllEnemies" and _var_base(info, "Damage", 0.0) > 0:
            aoe_cnt += cnt; aoe_val += (_var_base(info, "Damage", 0.0) + t1_str) * cnt

    relic_aoe = sum(w for r, w in SHARED_AOE_RELICS.items() if r in relic_names)
    if "TWISTED_FUNNEL" in relic_names: relic_aoe += 7.5 + (2.5 if has_snecko_skull else 0.0)
    if "TINGSHA" in relic_names: relic_aoe += min(10.0, 2.0 * n_discard)
    aoe_reach = 0.48 + 0.82 * base["p_t2_aoe"] if aoe_cnt > 0 else 0.62
    aoe_dens = min(1.35, 0.70 + 10.0 / max(10.0, float(deck_safe)))
    score_aoe = round(_smooth_100(max(0.0, aoe_val * aoe_reach * aoe_dens + relic_aoe), kp["aoe"]))

    poison_sc = shiv_sc = def_sc = 0.0
    for cid, upg, _, cnt, info in parsed_cards:
        if cid == "NOXIOUS_FUMES": poison_sc += (10.5 if upg == 0 else 14.5) * cnt
        elif cid == "ACCELERANT": poison_sc += (6.5 + min(16.0, 3.4 * n_poison_cards)) * (1.3 if upg >= 1 else 1.0) * cnt
        elif cid == "ENVENOM": poison_sc += (4.5 + min(12.0, 1.4 * n_shiv_power + 0.7 * base["n_attacks"])) * cnt
        elif cid == "BOUNCING_FLASK": poison_sc += (6.0 if upg == 0 else 8.2) * cnt
        elif cid == "BUBBLE_BUBBLE": poison_sc += (7.5 if n_poison_cards >= 2 else 2.2) * cnt
        elif cid == "OUTBREAK": poison_sc += (8.5 if n_poison_cards >= 2 else 4.2) * cnt
        elif cid in ("DEADLY_POISON", "SNAKEBITE", "HAZE", "POISONED_STAB"): poison_sc += (3.0 if cid == "HAZE" else 2.6) * (1.25 if upg >= 1 else 1.0) * cnt
        elif cid == "CORROSIVE_WAVE": poison_sc += (5.5 + 0.9 * max(0.0, avg_turn_draw - 5.0)) * cnt
        elif cid == "ACCURACY": shiv_sc += (3.2 + min(11.5, 1.5 * n_shiv_power)) * (1.25 if upg >= 1 else 1.0) * cnt
        elif cid == "PHANTOM_BLADES": shiv_sc += (3.2 + min(8.5, 1.1 * n_shiv_power)) * cnt
        elif cid == "INFINITE_BLADES": shiv_sc += (3.5 if has_accuracy or has_afterimage else 2.2) * cnt
        elif cid == "FAN_OF_KNIVES": shiv_sc += (4.5 + min(7.0, 0.8 * n_shiv_power)) * cnt
        elif cid == "KNIFE_TRAP": shiv_sc += min(7.5, 0.9 * n_shiv_power) * cnt
        elif cid == "SERPENT_FORM": shiv_sc += (4.2 + 0.6 * max(0.0, avg_turn_draw - 5.0)) * cnt
        elif cid == "SPEEDSTER": shiv_sc += (5.2 + 1.1 * max(0.0, avg_turn_draw - 5.0)) * cnt
        elif cid == "MURDER": shiv_sc += (3.5 + 0.7 * max(0.0, avg_turn_draw - 5.0)) * cnt
        elif cid == "FOOTWORK": def_sc += (8.5 if upg == 0 else 11.5) * cnt
        elif cid == "AFTERIMAGE": def_sc += (10.0 + min(8.0, 0.8 * n_shiv_power)) * cnt
        elif cid == "WRAITH_FORM": def_sc += 12.5 * cnt
        elif cid == "ABRASIVE": def_sc += (7.5 if has_discard_engine else 3.5) * cnt
        elif cid == "TRACKING": def_sc += (4.0 + min(8.0, 1.8 * n_weak)) * cnt
        elif cid == "NIGHTMARE": def_sc += 6.5 * cnt
        elif cid == "BURST": def_sc += (7.5 if n_poison_cards >= 2 or base["n_skills"] >= 8 else 4.0) * cnt
        elif cid == "WELL_LAID_PLANS": def_sc += 10.5 * cnt
        elif cid == "MIRAGE": def_sc += (6.5 if n_poison_cards >= 2 else 2.5) * cnt
        elif cid == "MASTER_PLANNER": def_sc += (5.0 if has_discard_engine else 2.5) * cnt
        elif cid == "MALAISE": def_sc += 5.5 * cnt

    if poison_sc > 0 and has_snecko_skull: poison_sc *= 1.32
    if poison_sc > 0 and has_accelerant: poison_sc *= 1.25
    if shiv_sc > 0 and ("SHURIKEN" in relic_names or "KUNAI" in relic_names): shiv_sc *= 1.30
    relic_sc = sum(w for r, w in SHARED_SCALING_RELICS.items() if r in relic_names)
    if "SNECKO_SKULL" in relic_names: relic_sc += 3.5
    if "TINGSHA" in relic_names and has_discard_engine: relic_sc += 6.0
    if "TOUGH_BANDAGES" in relic_names and has_discard_engine: relic_sc += 6.0
    if "HELICAL_DART" in relic_names and n_shiv_power >= 3: relic_sc += 6.5
    cyc_sc = min(1.25, max(0.60, 0.72 + 0.07 * avg_turn_draw - max(0.0, eff_cycle - 4.0) * 0.08))
    score_scaling = round(_smooth_100(max(0.0, (poison_sc + shiv_sc + def_sc) * cyc_sc * base["purity_mult"] + relic_sc), kp["scaling"]))

    if is_en:
        reasons = {
            "frontload": f"Burst {avg_front:.1f}/card · Shivs {n_shiv_power:.0f}",
            "aoe": f"{aoe_cnt} AOE/Poison · T2 AOE {base['p_t2_aoe']*100:.0f}%",
            "scaling": f"Poison {poison_sc:.0f} · Shiv {shiv_sc:.0f} · Dex/Retain {def_sc:.0f}",
            "defense": f"Block {turn_blk:.1f} (Dex+{dex_perm:.0f}) · T1 Blk {base['p_t1_block']*100:.0f}%",
            "engine": f"Draw {avg_turn_draw:.1f}/t · Eff E {eff_energy:.1f} (Discard {n_discard})",
        }
    else:
        reasons = {
            "frontload": f"直伤/小刀均效 {avg_front:.1f} · 小刀源 {n_shiv_power:.0f}",
            "aoe": f"群攻/毒雾 {aoe_cnt} 张 · 前两回合见 AOE {base['p_t2_aoe']*100:.0f}%",
            "scaling": f"中毒 {poison_sc:.0f} · 小刀 {shiv_sc:.0f} · 敏捷/保留 {def_sc:.0f}",
            "defense": f"护甲流 {turn_blk:.1f}（敏捷+{dex_perm:.0f}）· 首抽见防 {base['p_t1_block']*100:.0f}%",
            "engine": f"过牌 {avg_turn_draw:.1f} · 有效能量 {eff_energy:.1f}（弃牌源 {n_discard}）",
        }
    return _pack_result(
        {"frontload": score_frontload, "aoe": score_aoe, "scaling": score_scaling, "defense": score_defense, "engine": score_engine},
        reasons, base, eff_energy, avg_turn_draw, eff_cycle,
    )


# ==============================================================================
# 3. DEFECT
# ==============================================================================

def _score_defect(
    parsed_cards: list[tuple[str, int, str, int, dict[str, Any]]],
    counts: dict[str, int],
    relic_names: set[str],
    relic_counters: dict[str, int],
    is_en: bool,
) -> dict[str, Any]:
    kp = CHAR_KAPPAS["DEFECT"]
    orb_slots = max(1.0, min(10.0,
        3.0 + (2.0 if "RUNIC_CAPACITOR" in relic_names else 0.0)
        + sum(_var_base(info, "Repeat", 2.0) * cnt for cid, _, _, cnt, info in parsed_cards if cid == "CAPACITOR")
        + counts["MODDED"] * 1.2 - counts["BULK_UP"] * 1.0
    ))
    perm_focus = (
        (1.0 if "DATA_DISK" in relic_names else 0.0)
        + sum(_var_base(info, "FocusPower", 1.0) * cnt for cid, _, _, cnt, info in parsed_cards if cid == "DEFRAGMENT")
        + sum(_var_base(info, "FocusPower", 5.0) * 0.65 * cnt for cid, _, _, cnt, info in parsed_cards if cid == "BIASED_COGNITION")
    )
    temp_focus = counts["HOTFIX"] * 1.2 + counts["FOCUSED_STRIKE"] * 0.7 + counts["SYNCHRONIZE"] * 1.8
    eff_focus = perm_focus + 0.35 * temp_focus

    n_frost = counts["COLD_SNAP"] + counts["COOLHEADED"] + counts["GLACIER"] * 2.0 + counts["CHILL"] * 1.6 + counts["ICE_LANCE"] * 2.5 + counts["HIBERNATE"] * 1.8 + counts["RAINBOW"] * 0.8 + counts["CHAOS"] * 0.4
    n_lightning = (1.0 if "CRACKED_CORE" in relic_names else 0.0) + counts["ZAP"] + counts["BALL_LIGHTNING"] + counts["LIGHTNING_ROD"] * 1.8 + counts["TEMPEST"] * 2.5 + counts["STORM"] * 2.2 + counts["VOLTAIC"] * 2.0 + counts["RAINBOW"] * 0.8 + counts["CHAOS"] * 0.4
    n_dark = (1.0 if "SYMBIOTIC_VIRUS" in relic_names else 0.0) + counts["DARKNESS"] * 1.5 + counts["CONSUMING_SHADOW"] * 2.2 + counts["NULL"] + counts["SHADOW_SHIELD"] + counts["RAINBOW"] * 0.8
    n_glass = counts["GLASSWORK"] + counts["REFRACT"] * 2.0 + counts["SPINNER"] * 2.2
    n_plasma = counts["FUSION"] + counts["METEOR_STRIKE"] * 2.2
    n_orb_gens = n_frost + n_lightning + n_dark + n_glass + n_plasma
    n_unique_orbs = sum(1 for x in (n_frost, n_lightning, n_dark, n_glass, n_plasma) if x >= 0.8)
    n_evoke = counts["DUALCAST"] + counts["MULTI_CAST"] * 1.8 + counts["QUADCAST"] * 2.2 + counts["SHATTER"] * 2.0 + counts["CONSUMING_SHADOW"] * 1.5
    n_status_gen = sum(counts[c] for c in DEFECT_STATUS_GENS)
    n_claws = counts["CLAW"]
    n_zero_atks = sum(cnt for cid, _, _, cnt, info in parsed_cards if info.get("type") == "Attack" and info.get("energy_cost", 1) == 0 and not info.get("costs_x"))

    def _free_cost(cid: str, upg: int, info: dict[str, Any], c: float) -> float:
        if cid == "MOMENTUM_STRIKE": return 0.45
        if cid == "ROCKET_PUNCH" and n_status_gen >= 2: return max(0.5, c - 1.2)
        if cid == "METEOR_STRIKE" and (n_plasma >= 1 or counts["DOUBLE_ENERGY"] > 0 or counts["SUPERCRITICAL"] > 0 or counts["TURBO"] > 0): return 2.6
        return c

    extra_aoe = frozenset({"HYPERBEAM", "SWEEPING_BEAM", "SHATTER", "HAILSTORM", "SMOKESTACK", "GLASSWORK", "REFRACT", "SPINNER"})
    extra_blk = frozenset({"COLD_SNAP", "COOLHEADED", "GLACIER", "CHILL", "ICE_LANCE", "HIBERNATE", "BUFFER", "COOLANT", "RAINBOW"})
    base = _base_deck_stats(parsed_cards, relic_names, extra_aoe, extra_blk, _free_cost)
    deck_safe = base["deck_size_safe"]
    non_exh_safe = base["non_exh_safe"]
    cyc_rate = min(1.0, 5.0 / non_exh_safe)

    net_draw = card_energy = 0.0
    for cid, upg, _, cnt, info in parsed_cards:
        dc = _var_base(info, "Cards", 0.0)
        if cid == "SKIM": net_draw += (dc - 0.5) * 1.15 * cnt
        elif cid == "COOLHEADED": net_draw += (0.85 if upg == 0 else 1.55) * cnt
        elif cid == "COMPILE_DRIVER": net_draw += max(0.6, n_unique_orbs * 0.85) * cnt
        elif cid == "OVERCLOCK": net_draw += (dc - 0.3) * 0.95 * cnt
        elif cid == "SWEEPING_BEAM": net_draw += 0.55 * cnt
        elif cid == "FTL": net_draw += 0.85 * cnt
        elif cid == "MACHINE_LEARNING": net_draw += (1.8 if upg == 0 else 2.2) * cnt
        elif cid == "REBOOT": net_draw += 1.4 * cnt
        elif cid == "SCRAPE": net_draw += min(2.2, 0.55 * base["n_zero_cost"]) * cnt
        elif cid == "ALL_FOR_ONE": net_draw += min(3.2, 0.85 * base["n_zero_cost"]) * cnt
        elif cid == "HOLOGRAM": net_draw += 0.70 * cnt
        elif cid == "MODDED": net_draw += 0.55 * cnt
        elif cid == "ITERATION": net_draw += min(2.2, 0.85 * n_status_gen) * cnt
        elif cid == "TURBO": card_energy += (1.5 if upg == 0 else 2.2) * cyc_rate * 0.85 * cnt
        elif cid == "CHARGE_BATTERY": card_energy += 0.9 * cyc_rate * cnt
        elif cid == "DOUBLE_ENERGY": card_energy += 2.2 * cyc_rate * 0.75 * cnt
        elif cid == "SUPERCRITICAL": card_energy += 3.0 * cyc_rate * 0.75 * cnt
        elif cid == "SCAVENGE": card_energy += 1.4 * cyc_rate * cnt
        elif cid == "FUSION": card_energy += (1.15 if upg == 0 else 1.40) * cnt
        elif cid == "METEOR_STRIKE": card_energy += 1.35 * cnt
        elif cid == "SUBROUTINE": card_energy += min(1.5, 0.35 * base["n_powers"]) * cnt
        elif cid == "SYNTHESIS": card_energy += 0.5 * cyc_rate * cnt
        elif cid == "COMPACT" and n_status_gen >= 2: card_energy += 0.7 * cyc_rate * cnt

    extra_brick = max(0.0, n_status_gen - 2.0 * (counts["COMPACT"] + counts["FLAK_CANNON"] + counts["ITERATION"])) * 0.55
    thinning = min(4.0, counts["SCAVENGE"] * 0.9 + counts["FLAK_CANNON"] * 0.8 + counts["COMPACT"] * 0.7)
    score_engine, _, eff_energy, avg_turn_draw, eff_cycle = _finalize_engine(
        base, relic_names, net_draw, card_energy, thinning_power=thinning, extra_brick_drag=extra_brick, kp_engine=kp["engine"]
    )

    dex_perm = (1.0 if "ODDLY_SMOOTH_STONE" in relic_names else 0.0) + sum(_var_base(info, "DexterityPower", 2.0) * cnt for cid, _, _, cnt, info in parsed_cards if cid == "BULK_UP")
    blk_weighted = mitigation = 0.0
    for cid, upg, _, cnt, info in parsed_cards:
        blk = (14.0 if upg == 0 else 18.0) if cid == "GENETIC_ALGORITHM" else _var_base(info, "Block", 0.0)
        cost = max(0.45, _free_cost(cid, upg, info, float(info.get("energy_cost", 1))))
        if blk > 0:
            b = blk + dex_perm
            eff_b = b * (0.75 + 0.045 * (b / cost))
            if cid == "DEFEND_DEFECT" and upg == 0: eff_b *= 0.68
            if cid == "BOOT_SEQUENCE": eff_b *= 1.35
            blk_weighted += eff_b * cnt
        if cid == "BUFFER": mitigation += (6.5 if upg == 0 else 9.5) * cnt
        elif cid == "COOLANT": mitigation += _var_base(info, "CoolantPower", 2.0) * max(1.0, n_unique_orbs) * 1.45 * cnt
        elif cid in ("GO_FOR_THE_EYES", "NULL"): mitigation += 2.6 * cnt

    frost_active = min(orb_slots, n_frost * (avg_turn_draw / deck_safe) * 2.4)
    loop_bonus = (1.0 + counts["LOOP"] * 0.9 + (0.65 if "GOLD_PLATED_CABLES" in relic_names else 0.0)) if frost_active > 0 else 1.0
    frost_blk = frost_active * max(1.0, 2.0 + eff_focus) * (1.20 + 0.12 * min(3.0, n_evoke)) * min(1.8, loop_bonus) * (1.20 if ("EMOTION_CHIP" in relic_names and n_frost >= 1) else 1.0)
    relic_def = sum(w for r, w in SHARED_DEFENSE_RELICS.items() if r in relic_names)
    access_mult = min(1.55, 0.72 + 0.16 * eff_energy + 0.05 * max(0.0, avg_turn_draw - 5.0))
    turn_blk = (blk_weighted / deck_safe) * min(6.5, avg_turn_draw * 0.72) * access_mult + frost_blk
    t1_blk_f = 0.62 + 0.46 * (1.0 if "ANCHOR" in relic_names else base["p_t1_block"])
    score_defense = round(_smooth_100(max(0.0, ((turn_blk * t1_blk_f) + mitigation * (0.75 + 0.05 * avg_turn_draw)) * base["purity_mult"] + relic_def), kp["defense"]))

    t1_str = (1.0 if "VAJRA" in relic_names else 0.0) + sum(_var_base(info, "StrengthPower", 2.0) * cnt for cid, _, _, cnt, info in parsed_cards if cid == "BULK_UP")
    n_vuln = counts["BEAM_CELL"] + (1 if "BAG_OF_MARBLES" in relic_names else 0)
    vuln_mult = 1.0 + min(0.32, 0.10 * n_vuln)
    lightning_val = max(2.0, 3.0 + eff_focus) * 2.1

    atk_sum = 0.0
    peaks: list[float] = []
    for cid, upg, _, cnt, info in parsed_cards:
        ctype = str(info.get("type", "Skill"))
        cost = max(0.45, _free_cost(cid, upg, info, float(info.get("energy_cost", 1))))
        total_dmg = 0.0
        if ctype == "Attack":
            dmg = _var_base(info, "Damage", 0.0) + (3.0 if ("STRIKE" in cid and "STRIKE_DUMMY" in relic_names) else 0.0)
            hits = max(1.0, _var_base(info, "HitCount", 1.0))
            if cid == "BALL_LIGHTNING": total_dmg = dmg + t1_str + lightning_val
            elif cid == "BARRAGE": total_dmg = (dmg + t1_str) * min(orb_slots, max(1.5, n_orb_gens * 0.55))
            elif cid == "HELIX_DRILL": total_dmg = (dmg + t1_str) * max(2.0, eff_energy * 0.85)
            elif cid == "FLAK_CANNON": total_dmg = (dmg + t1_str) * max(1.0, min(5.0, n_status_gen * 1.1))
            elif cid == "CLAW": total_dmg = dmg + min(10.0, 2.5 * max(0, n_claws - 1)) + t1_str
            elif cid == "TESLA_COIL": total_dmg = dmg + t1_str + min(3.0, n_lightning) * (3.0 + eff_focus) * (2.0 if upg >= 1 else 1.0)
            elif cid == "REFRACT": total_dmg = (dmg + t1_str) * hits + 10.0
            elif cid == "UPROAR": total_dmg = (dmg + t1_str) * hits + 8.0
            elif cid == "SUNDER": total_dmg = (dmg + t1_str) * 1.15; cost = 1.8
            elif cid == "SHATTER": total_dmg = dmg + t1_str + min(orb_slots, max(1.0, n_orb_gens * 0.5)) * (8.0 + eff_focus * 1.5)
            else: total_dmg = (dmg + t1_str) * hits
        elif cid == "ZAP": total_dmg = lightning_val * 0.9; cost = 0.45 if upg >= 1 else 1.0
        elif cid == "DUALCAST": total_dmg = max(10.0, (8.0 + eff_focus) * 1.8) if (n_lightning + n_dark + n_glass) >= 1 else 4.0; cost = 0.45 if upg >= 1 else 1.0
        elif cid == "QUADCAST": total_dmg = max(18.0, (8.0 + eff_focus) * 3.0) if (n_lightning + n_dark + n_glass) >= 1 else 6.0
        elif cid == "TEMPEST": total_dmg = max(2.0, eff_energy * 0.85) * lightning_val * 0.85; cost = max(1.4, eff_energy * 0.65)
        else: continue
        cf = total_dmg * (0.60 + 0.030 * (total_dmg / cost))
        if cid == "STRIKE_DEFECT" and upg == 0: cf *= 0.58
        atk_sum += cf * cnt
        for _ in range(cnt): peaks.append(cf)

    peaks.sort(reverse=True)
    top3 = sum(peaks[:3]) / 3.0 if peaks else 0.0
    avg_front = atk_sum / deck_safe
    reach = min(1.45, (base["t1_draw"] + 5.0) / max(8.0, float(deck_safe)))
    e_burst = min(1.45, 0.72 + 0.14 * eff_energy)
    relic_front = sum(w for r, w in SHARED_FRONTLOAD_RELICS.items() if r in relic_names)
    if "CRACKED_CORE" in relic_names: relic_front += 4.5 + eff_focus * 1.2
    if "SYMBIOTIC_VIRUS" in relic_names: relic_front += 5.5 + eff_focus * 1.5
    score_frontload = round(_smooth_100(max(0.0, (avg_front * min(5.5, avg_turn_draw * 0.68) * e_burst + top3 * 0.40 * reach) * vuln_mult * base["purity_mult"] + relic_front), kp["frontload"]))

    aoe_val = 0.0
    aoe_cnt = 0
    for cid, upg, _, cnt, info in parsed_cards:
        if cid == "HYPERBEAM": aoe_cnt += cnt; aoe_val += (_var_base(info, "Damage", 24.0) + t1_str) * 1.15 * cnt
        elif cid == "SWEEPING_BEAM": aoe_cnt += cnt; aoe_val += (_var_base(info, "Damage", 6.0) + t1_str) * 1.10 * cnt
        elif cid == "SHATTER": aoe_cnt += cnt; aoe_val += (_var_base(info, "Damage", 7.0) + t1_str + min(orb_slots, n_orb_gens * 0.5) * 6.0) * cnt
        elif cid == "HAILSTORM": aoe_cnt += cnt; aoe_val += _var_base(info, "HailstormPower", 6.0) * (1.8 if n_frost >= 2 else 0.7) * cnt
        elif cid == "SMOKESTACK": aoe_cnt += cnt; aoe_val += _var_base(info, "SmokestackPower", 5.0) * (1.2 + 0.7 * n_status_gen) * cnt
        elif cid == "GLASSWORK": aoe_cnt += cnt; aoe_val += (9.0 + eff_focus * 1.5) * cnt
        elif cid == "REFRACT": aoe_cnt += cnt; aoe_val += (15.0 + eff_focus * 2.2) * cnt
        elif cid == "SPINNER": aoe_cnt += cnt; aoe_val += (14.0 + eff_focus * 2.0) * cnt
        elif cid in ("STORM", "TEMPEST", "THUNDER", "VOLTAIC"): aoe_val += (5.0 + eff_focus * 0.9) * cnt

    relic_aoe = sum(w for r, w in SHARED_AOE_RELICS.items() if r in relic_names) + (9.0 if ("METRONOME" in relic_names and n_orb_gens >= 3) else 0.0)
    aoe_reach = 0.48 + 0.82 * base["p_t2_aoe"] if aoe_cnt > 0 else 0.62
    aoe_dens = min(1.35, 0.70 + 10.0 / max(10.0, float(deck_safe)))
    score_aoe = round(_smooth_100(max(0.0, aoe_val * aoe_reach * aoe_dens + relic_aoe), kp["aoe"]))

    orb_sc = zero_sc = pwr_sc = 0.0
    for cid, upg, _, cnt, info in parsed_cards:
        if cid == "DEFRAGMENT": orb_sc += (9.5 if upg == 0 else 14.0) * (1.0 + min(0.65, 0.09 * n_orb_gens)) * cnt
        elif cid == "BIASED_COGNITION": orb_sc += (11.0 if upg == 0 else 14.0) * cnt
        elif cid == "CAPACITOR": orb_sc += (7.5 + 0.85 * n_orb_gens + 1.4 * max(0.0, perm_focus)) * cnt
        elif cid == "LOOP": orb_sc += (7.5 if upg == 0 else 11.5) * (1.0 + 0.25 * max(0.0, perm_focus)) * cnt
        elif cid == "CONSUMING_SHADOW": orb_sc += (9.5 + 1.5 * max(0.0, perm_focus)) * cnt
        elif cid == "DARKNESS": orb_sc += (4.5 if upg == 0 else 6.8) * (1.2 if n_evoke >= 1 else 0.9) * cnt
        elif cid == "COOLANT": orb_sc += (7.5 + 2.0 * n_unique_orbs) * cnt
        elif cid == "HAILSTORM": orb_sc += (8.0 if n_frost >= 2 else 3.0) * cnt
        elif cid == "STORM": orb_sc += (4.5 + 1.2 * base["n_powers"]) * cnt
        elif cid == "THUNDER": orb_sc += (4.5 + 1.2 * n_lightning) * cnt
        elif cid == "VOLTAIC": orb_sc += (4.0 + 1.1 * n_lightning) * cnt
        elif cid == "SPINNER": orb_sc += (7.5 if upg == 0 else 9.5) * cnt
        elif cid == "MULTI_CAST": orb_sc += (5.5 if n_dark >= 1 or n_plasma >= 1 else 3.0) * cnt
        elif cid == "ECHO_FORM": pwr_sc += (14.5 if upg == 0 else 17.5) * cnt
        elif cid == "CREATIVE_AI": pwr_sc += 12.5 * cnt
        elif cid == "SIGNAL_BOOST": pwr_sc += (4.0 + 1.3 * base["n_powers"]) * cnt
        elif cid == "BULK_UP": pwr_sc += 7.0 * cnt
        elif cid == "TRASH_TO_TREASURE": pwr_sc += (4.5 + 1.8 * n_status_gen) * cnt
        elif cid == "CLAW": zero_sc += (3.8 + 2.2 * max(0, n_claws - 1)) * cnt
        elif cid == "ALL_FOR_ONE": zero_sc += (4.5 + min(11.0, 2.0 * base["n_zero_cost"])) * cnt
        elif cid == "FERAL": zero_sc += (4.0 + min(10.0, 2.0 * n_zero_atks)) * cnt
        elif cid == "ONE_FOR_ALL": zero_sc += (3.5 + min(9.0, 1.8 * n_zero_atks)) * cnt
        elif cid == "ADAPTIVE_STRIKE": zero_sc += 4.5 * cnt
        elif cid == "GENETIC_ALGORITHM": pwr_sc += 4.0 * cnt

    relic_sc = sum(w for r, w in SHARED_SCALING_RELICS.items() if r in relic_names)
    if "DATA_DISK" in relic_names: relic_sc += 5.5 + min(4.0, 0.6 * n_orb_gens)
    if "RUNIC_CAPACITOR" in relic_names: relic_sc += 5.0 + min(4.0, 0.5 * n_orb_gens)
    if "GOLD_PLATED_CABLES" in relic_names and n_orb_gens >= 2: relic_sc += 5.5
    if "EMOTION_CHIP" in relic_names and n_orb_gens >= 3: relic_sc += 5.5
    cyc_sc = min(1.25, max(0.60, 0.72 + 0.07 * avg_turn_draw - max(0.0, eff_cycle - 4.0) * 0.08))
    score_scaling = round(_smooth_100(max(0.0, (orb_sc + zero_sc + pwr_sc) * cyc_sc * base["purity_mult"] + relic_sc), kp["scaling"]))

    if is_en:
        reasons = {
            "frontload": f"Burst {avg_front:.1f}/card · {orb_slots:.0f} slots / Focus {eff_focus:.1f}",
            "aoe": f"{aoe_cnt} AOE/Glass · T2 AOE {base['p_t2_aoe']*100:.0f}%",
            "scaling": f"Orbs {orb_sc:.0f} · Powers {pwr_sc:.0f} · 0-cost {zero_sc:.0f}",
            "defense": f"Block {turn_blk:.1f} (Frost {frost_blk:.1f}) · T1 Blk {base['p_t1_block']*100:.0f}%",
            "engine": f"Draw {avg_turn_draw:.1f}/t · Eff E {eff_energy:.1f} (Plasma {n_plasma:.0f})",
        }
    else:
        reasons = {
            "frontload": f"直伤/充能均效 {avg_front:.1f} · 球槽 {orb_slots:.0f} / 集中 {eff_focus:.1f}",
            "aoe": f"群攻/玻璃球 {aoe_cnt} 张 · 前两回合见 AOE {base['p_t2_aoe']*100:.0f}%",
            "scaling": f"充能球 {orb_sc:.0f} · 能力 {pwr_sc:.0f} · 零费 {zero_sc:.0f}",
            "defense": f"护甲流 {turn_blk:.1f}（冰球 {frost_blk:.1f}）· 首抽见防 {base['p_t1_block']*100:.0f}%",
            "engine": f"过牌 {avg_turn_draw:.1f} · 有效能量 {eff_energy:.1f}（离子 {n_plasma:.0f}）",
        }
    return _pack_result(
        {"frontload": score_frontload, "aoe": score_aoe, "scaling": score_scaling, "defense": score_defense, "engine": score_engine},
        reasons, base, eff_energy, avg_turn_draw, eff_cycle,
    )


# ==============================================================================
# 4. NECROBINDER
# ==============================================================================

def _score_necrobinder(
    parsed_cards: list[tuple[str, int, str, int, dict[str, Any]]],
    counts: dict[str, int],
    relic_names: set[str],
    relic_counters: dict[str, int],
    is_en: bool,
) -> dict[str, Any]:
    kp = CHAR_KAPPAS["NECROBINDER"]
    summon_total = (
        (3.0 if "BOUND_PHYLACTERY" in relic_names else 0.0)
        + (7.0 if "PHYLACTERY_UNBOUND" in relic_names else 0.0)
        + sum(_var_base(info, "Summon", 0.0) * cnt for cid, _, _, cnt, info in parsed_cards if _var_base(info, "Summon", 0.0) > 0)
        + counts["DIRGE"] * 7.0 + counts["DEVOUR_LIFE"] * 4.5 + counts["SIC_EM"] * 4.0
    )
    n_osty_atks = sum(cnt for cid, _, _, cnt, info in parsed_cards if _var_base(info, "OstyDamage", 0.0) > 0 or cid in ("UNLEASH", "PROTECTOR", "SQUEEZE"))
    n_soul_gens = sum(NECRO_SOUL_GENS[c] * counts[c] for c in NECRO_SOUL_GENS) + (2.0 if "FUNERARY_MASK" in relic_names else 0.0)
    n_doom_sources = sum(cnt for cid, _, _, cnt, info in parsed_cards if _var_base(info, "DoomPower", 0.0) > 0 or cid in ("BLIGHT_STRIKE", "COUNTDOWN", "NO_ESCAPE", "REAPER_FORM"))
    calcify_bonus = sum(_var_base(info, "CalcifyPower", 4.0) * cnt for cid, _, _, cnt, info in parsed_cards if cid == "CALCIFY")
    n_eth_extra = (2 if "BIG_HAT" in relic_names else 0) + counts["CALL_OF_THE_VOID"] * 3 + counts["SCULPTING_STRIKE"]

    def _free_cost(cid: str, upg: int, info: dict[str, Any], c: float) -> float:
        if cid == "FLATTEN" and n_osty_atks >= 2: return 0.55
        if cid == "BANSHEES_CRY": return max(1.0, 9.0 - 2.0 * (n_eth_extra + 2))
        if cid == "MELANCHOLY": return max(1.2, c - 1.0)
        return c

    extra_aoe = frozenset({"SOW", "HIGH_FIVE", "BONE_SHARDS", "BANSHEES_CRY", "DEATHBRINGER", "END_OF_DAYS", "NEGATIVE_PULSE", "NECRO_MASTERY", "MISERY"})
    extra_blk = frozenset({"BODYGUARD", "AFTERLIFE", "PULL_AGGRO", "DIRGE", "REANIMATE", "LEGION_OF_BONE", "SPUR", "SACRIFICE", "SHROUD", "SPIRIT_OF_ASH", "DANSE_MACABRE", "ENFEEBLING_TOUCH"})
    base = _base_deck_stats(parsed_cards, relic_names, extra_aoe, extra_blk, _free_cost)
    deck_safe = base["deck_size_safe"]
    non_exh_safe = base["non_exh_safe"]
    cyc_rate = min(1.0, 5.0 / non_exh_safe)
    n_eth_all = base["n_ethereal"] + n_eth_extra

    net_draw = n_soul_gens * 1.15
    card_energy = 0.0
    for cid, upg, _, cnt, info in parsed_cards:
        if cid == "PARSE": net_draw += (2.3 if upg == 0 else 3.0) * cnt
        elif cid == "PAGESTORM": net_draw += min(3.8, 0.9 * n_eth_all) * cnt
        elif cid == "SCOURGE": net_draw += 0.70 * cnt
        elif cid == "FETCH": net_draw += 0.85 * cnt
        elif cid == "DREDGE": net_draw += 1.65 * cnt
        elif cid == "GRAVEBLAST": net_draw += 0.55 * cnt
        elif cid == "DEMESNE": net_draw += 1.6 * cnt; card_energy += 1.0 * cnt
        elif cid == "FRIENDSHIP": card_energy += 1.0 * cnt
        elif cid == "NEUROSURGE": net_draw += 1.6 * cnt; card_energy += 2.2 * cyc_rate * 0.8 * cnt
        elif cid == "BORROWED_TIME": card_energy += 1.6 * cyc_rate * 0.8 * cnt
        elif cid == "WISP": card_energy += (0.95 if upg == 0 else 1.4) * cyc_rate * cnt
        elif cid in ("INVOKE", "DELAY"): card_energy += _var_base(info, "Energy", 1.0) * cyc_rate * 0.85 * cnt
        elif cid == "VEILPIERCER" and n_eth_all >= 2: card_energy += 0.85 * cyc_rate * cnt

    if "IVORY_TILE" in relic_names and base["n_cost2plus"] >= 2: card_energy += min(0.8, 0.18 * base["n_cost2plus"])
    if "BOOKMARK" in relic_names and base["n_retain"] >= 2: card_energy += min(0.7, 0.22 * base["n_retain"])
    thinning = min(4.5, counts["CLEANSE"] * 1.1 + base["n_ethereal"] * 0.35 + counts["SEANCE"] * 0.8)
    score_engine, _, eff_energy, avg_turn_draw, eff_cycle = _finalize_engine(
        base, relic_names, net_draw, card_energy, thinning_power=thinning, kp_engine=kp["engine"]
    )

    dex_perm = 1.0 if "ODDLY_SMOOTH_STONE" in relic_names else 0.0
    blk_weighted = mitigation = 0.0
    osty_shield = (3.8 if "BOUND_PHYLACTERY" in relic_names else 0.0) + (6.5 if "PHYLACTERY_UNBOUND" in relic_names else 0.0)
    for cid, upg, _, cnt, info in parsed_cards:
        blk = _var_base(info, "Block", 0.0)
        if cid == "DEATHS_DOOR" and n_doom_sources >= 2: blk *= 2.4
        elif cid == "UNDEATH": blk *= 1.35
        elif cid == "SACRIFICE": blk = min(36.0, 12.0 + summon_total * 0.65)
        cost = max(0.45, _free_cost(cid, upg, info, float(info.get("energy_cost", 1))))
        if blk > 0:
            b = blk + dex_perm
            eff_b = b * (0.75 + 0.045 * (b / cost))
            if cid == "DEFEND_NECROBINDER" and upg == 0: eff_b *= 0.68
            blk_weighted += eff_b * cnt
        sv = (3.0 * max(2.0, eff_energy * 0.8)) if cid == "DIRGE" else _var_base(info, "Summon", 0.0)
        if sv > 0: osty_shield += (sv * 0.82 / deck_safe) * min(5.5, avg_turn_draw * 0.72) * cnt * 1.45
        if cid == "SHROUD": mitigation += _var_base(info, "Block", 3.0) * min(6.0, 0.9 * n_doom_sources + 0.5) * 1.2 * cnt
        elif cid == "SPIRIT_OF_ASH": mitigation += _var_base(info, "BlockOnExhaust", 4.0) * min(6.0, 0.7 * n_eth_all) * 1.15 * cnt
        elif cid == "DANSE_MACABRE": mitigation += _var_base(info, "DanseMacabrePower", 4.0) * min(5.0, 0.65 * base["n_cost2plus"]) * 1.15 * cnt
        elif cid in ("DEFY", "DEATHBRINGER", "PUTREFY"): mitigation += 2.8 * cnt
        elif cid == "ENFEEBLING_TOUCH": mitigation += 4.5 * cnt
        elif cid == "SHARED_FATE": mitigation += 4.2 * cnt
        elif cid == "DEBILITATE": mitigation += 2.5 * cnt

    if "BONE_FLUTE" in relic_names: mitigation += min(10.0, 2.2 * n_osty_atks)
    if "UNDYING_SIGIL" in relic_names and n_doom_sources >= 2: mitigation += 6.5
    if "BOOK_REPAIR_KNIFE" in relic_names and n_doom_sources >= 2: mitigation += 3.5
    relic_def = sum(w for r, w in SHARED_DEFENSE_RELICS.items() if r in relic_names)
    access_mult = min(1.55, 0.72 + 0.16 * eff_energy + 0.05 * max(0.0, avg_turn_draw - 5.0))
    turn_blk = (blk_weighted / deck_safe) * min(6.5, avg_turn_draw * 0.72) * access_mult + osty_shield
    t1_blk_f = 0.62 + 0.46 * (1.0 if ("ANCHOR" in relic_names or "BOUND_PHYLACTERY" in relic_names) else base["p_t1_block"])
    score_defense = round(_smooth_100(max(0.0, ((turn_blk * t1_blk_f) + mitigation * (0.75 + 0.05 * avg_turn_draw)) * base["purity_mult"] + relic_def), kp["defense"]))

    t1_str = 1.0 if "VAJRA" in relic_names else 0.0
    n_vuln = counts["FEAR"] + counts["HIGH_FIVE"] + counts["PUTREFY"] + (1 if "BAG_OF_MARBLES" in relic_names else 0)
    vuln_mult = 1.0 + min(0.35, 0.11 * n_vuln) * (1.25 if counts["DEBILITATE"] > 0 else 1.0)
    osty_hp = min(28.0, 4.0 + summon_total * 0.55)

    atk_sum = 0.0
    peaks: list[float] = []
    for cid, upg, _, cnt, info in parsed_cards:
        ctype = str(info.get("type", "Skill"))
        cost = max(0.45, _free_cost(cid, upg, info, float(info.get("energy_cost", 1))))
        total_dmg = 0.0
        if ctype == "Attack":
            dmg = _var_base(info, "Damage", 0.0) + (3.0 if ("STRIKE" in cid and "STRIKE_DUMMY" in relic_names) else 0.0)
            odmg = _var_base(info, "OstyDamage", 0.0)
            hits = max(1.0, _var_base(info, "HitCount", 1.0))
            if odmg > 0: dmg = odmg + calcify_bonus
            if cid == "UNLEASH": total_dmg = 6.0 + osty_hp + calcify_bonus
            elif cid == "PROTECTOR": total_dmg = 10.0 + osty_hp * 1.15 + calcify_bonus
            elif cid == "SQUEEZE": total_dmg = 25.0 + 5.0 * max(0, n_osty_atks - 1) + calcify_bonus
            elif cid == "RATTLE": total_dmg = (odmg + calcify_bonus) * min(4.0, 1.0 + 0.55 * n_osty_atks)
            elif cid == "ERADICATE": cost = max(1.5, eff_energy * 0.65); total_dmg = (dmg + t1_str) * max(2.0, eff_energy * 0.85)
            elif cid == "DEATH_MARCH": total_dmg = 8.0 + 4.0 * max(1.0, avg_turn_draw - 4.0) + t1_str
            elif cid == "SOUL_STORM": total_dmg = 9.0 + 4.0 * min(6.0, n_soul_gens * 0.9) + t1_str
            elif cid == "PULL_FROM_BELOW": total_dmg = dmg * min(5.0, max(1.5, n_eth_all * 0.65))
            elif cid == "TIMES_UP": total_dmg = min(42.0, 14.0 * min(3.0, n_doom_sources * 0.7)) if n_doom_sources >= 2 else 6.0
            elif cid == "BLIGHT_STRIKE": total_dmg = (dmg + t1_str) * 1.55
            elif cid == "THE_SCYTHE": total_dmg = dmg + 12.0 + t1_str
            elif cid == "BANSHEES_CRY": total_dmg = dmg if n_eth_all >= 3 else dmg * 0.45
            else: total_dmg = (dmg + (t1_str if odmg == 0 else 0.0)) * hits
        elif cid in ("SCOURGE", "DEATHBRINGER", "END_OF_DAYS", "NO_ESCAPE", "NEGATIVE_PULSE"):
            total_dmg = _var_base(info, "DoomPower", 10.0) * 0.92
        else: continue
        cf = total_dmg * (0.60 + 0.030 * (total_dmg / cost))
        if cid == "STRIKE_NECROBINDER" and upg == 0: cf *= 0.58
        atk_sum += cf * cnt
        for _ in range(cnt): peaks.append(cf)

    peaks.sort(reverse=True)
    top3 = sum(peaks[:3]) / 3.0 if peaks else 0.0
    avg_front = atk_sum / deck_safe
    reach = min(1.45, (base["t1_draw"] + 5.0) / max(8.0, float(deck_safe)))
    e_burst = min(1.45, 0.72 + 0.14 * eff_energy)
    relic_front = sum(w for r, w in SHARED_FRONTLOAD_RELICS.items() if r in relic_names) + (5.5 if counts["LETHALITY"] > 0 else 0.0)
    score_frontload = round(_smooth_100(max(0.0, (avg_front * min(5.5, avg_turn_draw * 0.68) * e_burst + top3 * 0.40 * reach) * vuln_mult * base["purity_mult"] + relic_front), kp["frontload"]))

    aoe_val = 0.0
    aoe_cnt = 0
    for cid, upg, _, cnt, info in parsed_cards:
        if cid == "SOW": aoe_cnt += cnt; aoe_val += (_var_base(info, "Damage", 8.0) + t1_str) * 1.15 * cnt
        elif cid == "HIGH_FIVE": aoe_cnt += cnt; aoe_val += (_var_base(info, "OstyDamage", 11.0) + calcify_bonus + 4.0) * 1.15 * cnt
        elif cid == "BONE_SHARDS": aoe_cnt += cnt; aoe_val += (_var_base(info, "OstyDamage", 9.0) + calcify_bonus) * 1.05 * cnt
        elif cid == "BANSHEES_CRY": aoe_cnt += cnt; aoe_val += (26.0 if n_eth_all >= 3 else 10.0) * cnt
        elif cid == "DEATHBRINGER": aoe_cnt += cnt; aoe_val += _var_base(info, "DoomPower", 21.0) * 0.90 * cnt
        elif cid == "END_OF_DAYS": aoe_cnt += cnt; aoe_val += _var_base(info, "DoomPower", 29.0) * 0.95 * cnt
        elif cid == "NEGATIVE_PULSE": aoe_cnt += cnt; aoe_val += _var_base(info, "DoomPower", 7.0) * 1.10 * cnt
        elif cid == "NECRO_MASTERY": aoe_cnt += cnt; aoe_val += (10.0 + min(14.0, summon_total * 0.45)) * cnt
        elif cid == "MISERY" and (n_doom_sources >= 2 or n_vuln >= 2): aoe_cnt += cnt; aoe_val += 12.0 * cnt
        elif cid in ("HAUNT", "CACOPHONY", "SENTRY_MODE"): aoe_val += 5.0 * cnt

    relic_aoe = sum(w for r, w in SHARED_AOE_RELICS.items() if r in relic_names)
    aoe_reach = 0.48 + 0.82 * base["p_t2_aoe"] if aoe_cnt > 0 else 0.62
    aoe_dens = min(1.35, 0.70 + 10.0 / max(10.0, float(deck_safe)))
    score_aoe = round(_smooth_100(max(0.0, aoe_val * aoe_reach * aoe_dens + relic_aoe), kp["aoe"]))

    doom_sc = osty_sc = soul_sc = 0.0
    for cid, upg, _, cnt, info in parsed_cards:
        if cid == "REAPER_FORM": doom_sc += 14.0 * cnt
        elif cid == "END_OF_DAYS": doom_sc += (9.5 if n_doom_sources >= 2 else 6.0) * cnt
        elif cid == "DEATHBRINGER": doom_sc += 6.2 * cnt
        elif cid == "NO_ESCAPE": doom_sc += (5.0 + min(10.0, 2.2 * n_doom_sources)) * cnt
        elif cid == "COUNTDOWN": doom_sc += (5.5 if upg == 0 else 7.5) * cnt
        elif cid == "OBLIVION": doom_sc += (5.5 + 0.8 * max(0.0, avg_turn_draw - 5.0)) * cnt
        elif cid == "TIMES_UP": doom_sc += (5.0 + min(9.0, 1.8 * n_doom_sources)) * cnt
        elif cid in ("SCOURGE", "BLIGHT_STRIKE", "NEGATIVE_PULSE"): doom_sc += 2.3 * cnt
        elif cid == "SHROUD": doom_sc += (4.5 + min(7.0, 1.4 * n_doom_sources)) * cnt
        elif cid == "SLEIGHT_OF_FLESH": doom_sc += (5.5 + min(8.0, 1.6 * (n_doom_sources + n_vuln))) * cnt
        elif cid == "CALCIFY": osty_sc += (5.5 + min(12.0, 1.8 * n_osty_atks)) * (1.3 if upg >= 1 else 1.0) * cnt
        elif cid == "NECRO_MASTERY": osty_sc += (7.5 + min(10.0, 0.45 * summon_total)) * cnt
        elif cid == "DEVOUR_LIFE": osty_sc += (4.5 + min(10.0, 1.8 * n_soul_gens)) * cnt
        elif cid == "SACRIFICE": osty_sc += (7.5 + min(7.0, summon_total * 0.22)) * cnt
        elif cid in ("REANIMATE", "DIRGE", "PROTECTOR", "SQUEEZE"): osty_sc += (9.5 if cid == "DIRGE" else 6.0) * cnt
        elif cid == "SENTRY_MODE": osty_sc += (6.5 + min(6.0, 0.8 * calcify_bonus)) * cnt
        elif cid == "HAUNT": soul_sc += (5.5 + min(12.0, 2.5 * n_soul_gens)) * cnt
        elif cid == "SOUL_STORM": soul_sc += (4.0 + min(9.0, 1.8 * n_soul_gens)) * cnt
        elif cid == "SPIRIT_OF_ASH": soul_sc += (8.5 + min(11.0, 1.8 * n_eth_all)) * cnt
        elif cid == "PAGESTORM": soul_sc += (8.0 + min(10.0, 1.5 * n_eth_all)) * cnt
        elif cid == "NEUROSURGE": soul_sc += 7.0 * cnt
        elif cid == "CAPTURE_SPIRIT": soul_sc += 5.5 * cnt
        elif cid == "GRAVE_WARDEN": soul_sc += 3.5 * cnt
        elif cid == "PULL_FROM_BELOW": soul_sc += (4.0 + min(8.0, 1.2 * n_eth_all)) * cnt
        elif cid == "EIDOLON": soul_sc += (4.5 + min(9.0, 1.5 * n_eth_all)) * cnt
        elif cid in ("CALL_OF_THE_VOID", "HANG"): soul_sc += 6.5 * cnt
        elif cid in ("THE_SCYTHE", "TRANSFIGURE"): soul_sc += 5.0 * cnt
        elif cid == "CACOPHONY": soul_sc += (4.5 + 1.2 * max(0.0, avg_turn_draw - 5.0)) * cnt
        elif cid == "DEMESNE": soul_sc += 7.5 * cnt
        elif cid == "DANSE_MACABRE": soul_sc += (4.5 + 0.8 * base["n_cost2plus"]) * cnt
        elif cid == "LETHALITY": soul_sc += 4.5 * cnt

    relic_sc = sum(w for r, w in SHARED_SCALING_RELICS.items() if r in relic_names)
    if "PHYLACTERY_UNBOUND" in relic_names: relic_sc += 6.5
    if "BONE_FLUTE" in relic_names and n_osty_atks >= 3: relic_sc += 4.5
    if "UNDYING_SIGIL" in relic_names and n_doom_sources >= 2: relic_sc += 5.0
    cyc_sc = min(1.25, max(0.60, 0.72 + 0.07 * avg_turn_draw - max(0.0, eff_cycle - 4.0) * 0.08))
    score_scaling = round(_smooth_100(max(0.0, (doom_sc + osty_sc + soul_sc) * cyc_sc * base["purity_mult"] + relic_sc), kp["scaling"]))

    if is_en:
        reasons = {
            "frontload": f"Burst {avg_front:.1f}/card · Summon {summon_total:.0f}",
            "aoe": f"{aoe_cnt} AOE/Doom · T2 AOE {base['p_t2_aoe']*100:.0f}%",
            "scaling": f"Doom {doom_sc:.0f} · Osty {osty_sc:.0f} · Soul/Eth {soul_sc:.0f}",
            "defense": f"Block+Osty {turn_blk:.1f} · T1 Blk {base['p_t1_block']*100:.0f}%",
            "engine": f"Draw {avg_turn_draw:.1f}/t (Souls {n_soul_gens:.0f}) · Eff E {eff_energy:.1f}",
        }
    else:
        reasons = {
            "frontload": f"直伤/奥斯提均效 {avg_front:.1f} · 召唤 {summon_total:.0f}",
            "aoe": f"群攻/群厄运 {aoe_cnt} 张 · 前两回合见 AOE {base['p_t2_aoe']*100:.0f}%",
            "scaling": f"厄运 {doom_sc:.0f} · 奥斯提 {osty_sc:.0f} · 灵魂/虚无 {soul_sc:.0f}",
            "defense": f"护甲+奥斯提 {turn_blk:.1f} · 首抽见防 {base['p_t1_block']*100:.0f}%",
            "engine": f"过牌 {avg_turn_draw:.1f}（灵魂 {n_soul_gens:.0f}）· 有效能量 {eff_energy:.1f}",
        }
    return _pack_result(
        {"frontload": score_frontload, "aoe": score_aoe, "scaling": score_scaling, "defense": score_defense, "engine": score_engine},
        reasons, base, eff_energy, avg_turn_draw, eff_cycle,
    )


# ==============================================================================
# 5. REGENT
# ==============================================================================

def _score_regent(
    parsed_cards: list[tuple[str, int, str, int, dict[str, Any]]],
    counts: dict[str, int],
    relic_names: set[str],
    relic_counters: dict[str, int],
    is_en: bool,
) -> dict[str, Any]:
    kp = CHAR_KAPPAS["REGENT"]
    star_gen = (
        (3.0 if "DIVINE_RIGHT" in relic_names else 0.0)
        + (5.0 if "DIVINE_DESTINY" in relic_names else 0.0)
        + (3.5 if "LUNAR_PASTRY" in relic_names else 0.0)
        + counts["GENESIS"] * 6.5 + counts["THE_SEALED_THRONE"] * 7.5
        + counts["ROYAL_GAMBLE"] * 4.5 + counts["KNOCKOUT_BLOW"] * 2.5
        + sum(_var_base(info, "Stars", 0.0) * cnt for cid, _, _, cnt, info in parsed_cards if cid not in ("RADIATE", "ROYAL_GAMBLE", "KNOCKOUT_BLOW"))
        + sum(_var_base(info, "StarNextTurnPower", 0.0) * cnt for cid, _, _, cnt, info in parsed_cards)
    )
    star_spenders = sum(cnt for _, _, _, cnt, info in parsed_cards if (info.get("star_cost", -1) or -1) > 0 or info.get("star_x"))
    star_demand = sum(max(0, int(info.get("star_cost", 0))) * cnt for _, _, _, cnt, info in parsed_cards if (info.get("star_cost", -1) or -1) > 0)
    star_suff = min(1.30, max(0.35, (star_gen + 1.5) / max(3.5, star_demand * 0.75 + 2.5)))

    forge_power = (
        (6.0 if "FENCING_MANUAL" in relic_names else 0.0)
        + sum(_var_base(info, "Forge", 0.0) * cnt for cid, _, _, cnt, info in parsed_cards if _var_base(info, "Forge", 0.0) > 0)
        + counts["FURNACE"] * 15.0 + counts["BEAT_INTO_SHAPE"] * 12.0
    )
    n_create = sum(counts[c] for c in REGENT_CREATE_CARDS) + (2 if "ORANGE_DOUGH" in relic_names else 0)
    has_sword_sage = counts["SWORD_SAGE"] > 0

    def _free_cost(cid: str, upg: int, info: dict[str, Any], c: float) -> float:
        if cid == "KINGLY_KICK": return 1.6
        if (info.get("star_cost", -1) or -1) > 0 and c == 0:
            return 0.35 if star_suff >= 0.85 else 0.95
        return c

    extra_aoe = frozenset({"ASTRAL_PULSE", "CRUSH_UNDER", "DYING_STAR", "METEOR_SHOWER", "CRASH_LANDING", "SEVEN_STARS", "RADIATE", "BLACK_HOLE", "SEEKING_EDGE"})
    extra_blk = frozenset({"CHILD_OF_THE_STARS", "NEUTRON_AEGIS", "PARRY", "PILLAR_OF_CREATION", "MONARCHS_GAZE", "DYING_STAR", "RESONANCE"})
    base = _base_deck_stats(parsed_cards, relic_names, extra_aoe, extra_blk, _free_cost)
    deck_safe = base["deck_size_safe"]
    non_exh_safe = base["non_exh_safe"]
    cyc_rate = min(1.0, 5.0 / non_exh_safe)

    net_draw = card_energy = 0.0
    for cid, upg, _, cnt, info in parsed_cards:
        if cid == "PROPHESIZE": net_draw += (4.2 if upg == 0 else 5.0) * cnt
        elif cid in ("GLOW", "SPOILS_OF_BATTLE"): net_draw += 1.45 * cnt
        elif cid == "GUIDING_STAR": net_draw += 1.35 * cnt
        elif cid == "GLIMMER": net_draw += 1.50 * cnt
        elif cid == "FOREGONE_CONCLUSION": net_draw += 1.55 * cnt
        elif cid == "PLOT": net_draw += 1.30 * cnt
        elif cid == "BIG_BANG": net_draw += 0.9 * cnt; card_energy += 0.9 * cyc_rate * cnt
        elif cid == "DECISIONS_DECISIONS": net_draw += 1.8 * star_suff * cnt
        elif cid == "PALE_BLUE_DOT": net_draw += 1.1 * cnt
        elif cid == "TYRANNY": net_draw += 1.3 * cnt
        elif cid == "PHOTON_CUT": net_draw += 0.35 * cnt
        elif cid == "ALIGNMENT": card_energy += 1.7 * star_suff * cyc_rate * cnt
        elif cid == "HEGEMONY": card_energy += 1.5 * cyc_rate * cnt
        elif cid in ("CONVERGENCE", "REFINE_BLADE"): card_energy += 0.9 * cyc_rate * cnt
        elif cid == "ORBIT": card_energy += 1.0 * cnt
        elif cid == "VOID_FORM": card_energy += 1.8 * cnt

    card_energy += min(1.3, max(0.0, (star_gen - 4.0) * 0.11)) if star_spenders >= 1 else 0.0
    star_drag = max(0.0, (0.72 - star_suff) * 5.5) if star_spenders >= 3 else 0.0
    thinning = min(4.2, counts["TYRANNY"] * 1.4 + counts["BEGONE"] * 0.7 + counts["CHARGE"] * 0.8 + counts["BIG_BANG"] * 1.5)
    score_engine, _, eff_energy, avg_turn_draw, eff_cycle = _finalize_engine(
        base, relic_names, net_draw, card_energy, thinning_power=thinning, extra_brick_drag=star_drag, kp_engine=kp["engine"]
    )

    dex_perm = 1.0 if "ODDLY_SMOOTH_STONE" in relic_names else 0.0
    blk_weighted = mitigation = 0.0
    for cid, upg, _, cnt, info in parsed_cards:
        blk = _var_base(info, "Block", 0.0)
        if cid == "GLITTERSTREAM": blk += _var_base(info, "BlockNextTurn", 5.0) * 0.85
        elif cid == "PARTICLE_WALL": blk *= 1.55 * star_suff
        elif cid == "CLOAK_OF_STARS": blk *= 1.15 * star_suff
        elif cid == "I_AM_INVINCIBLE": blk *= 1.35
        cost = max(0.45, _free_cost(cid, upg, info, float(info.get("energy_cost", 1))))
        if blk > 0:
            b = blk + dex_perm
            eff_b = b * (0.75 + 0.045 * (b / cost))
            if cid == "DEFEND_REGENT" and upg == 0: eff_b *= 0.68
            blk_weighted += eff_b * cnt
        if cid == "CHILD_OF_THE_STARS": mitigation += _var_base(info, "BlockForStars", 2.0) * min(9.0, star_gen * 0.90) * 1.45 * cnt
        elif cid == "NEUTRON_AEGIS": mitigation += _var_base(info, "PlatingPower", 8.0) * 1.95 * star_suff * cnt
        elif cid == "PARRY" and forge_power >= 5.0: mitigation += _var_base(info, "ParryPower", 10.0) * 0.95 * cnt
        elif cid == "PILLAR_OF_CREATION": mitigation += _var_base(info, "Block", 2.0) * min(9.0, 1.8 * n_create + 1.5) * 1.45 * cnt
        elif cid == "MONARCHS_GAZE": mitigation += (5.5 + 0.8 * base["n_attacks"] / max(1.0, deck_safe / 8.0)) * cnt
        elif cid == "DYING_STAR": mitigation += 5.5 * star_suff * cnt
        elif cid in ("CRUSH_UNDER", "RESONANCE"): mitigation += 2.6 * cnt
        elif cid in ("FALLING_STAR", "GAMMA_BLAST", "COMET", "METEOR_SHOWER", "KNOW_THY_PLACE"): mitigation += 2.4 * cnt
        elif cid == "GUARDS": mitigation += 7.5 * cnt
        elif cid == "MANIFEST_AUTHORITY": mitigation += 3.5 * cnt

    if "GALACTIC_DUST" in relic_names: mitigation += min(11.0, 2.5 + 0.85 * star_gen)
    if "REGALITE" in relic_names: mitigation += min(8.5, 2.0 + 1.4 * n_create)
    relic_def = sum(w for r, w in SHARED_DEFENSE_RELICS.items() if r in relic_names)
    access_mult = min(1.55, 0.72 + 0.16 * eff_energy + 0.05 * max(0.0, avg_turn_draw - 5.0))
    turn_blk = (blk_weighted / deck_safe) * min(6.5, avg_turn_draw * 0.72) * access_mult
    t1_blk_f = 0.62 + 0.46 * (1.0 if "ANCHOR" in relic_names else base["p_t1_block"])
    score_defense = round(_smooth_100(max(0.0, ((turn_blk * t1_blk_f) + mitigation * (0.75 + 0.05 * avg_turn_draw)) * base["purity_mult"] + relic_def), kp["defense"]))

    t1_str = 1.0 if "VAJRA" in relic_names else 0.0
    n_vuln = sum(counts[c] for c in ("FALLING_STAR", "GAMMA_BLAST", "COMET", "METEOR_SHOWER", "KNOW_THY_PLACE")) + (1 if "BAG_OF_MARBLES" in relic_names else 0)
    vuln_mult = 1.0 + min(0.35, 0.11 * n_vuln)
    blade_dmg = (10.0 + min(38.0, forge_power * 0.85)) * (1.65 if has_sword_sage else 1.0)

    atk_sum = 0.0
    peaks: list[float] = []
    for cid, upg, _, cnt, info in parsed_cards:
        ctype = str(info.get("type", "Skill"))
        cost = max(0.45, _free_cost(cid, upg, info, float(info.get("energy_cost", 1))))
        total_dmg = 0.0
        if ctype == "Attack":
            dmg = _var_base(info, "Damage", 0.0) + (3.0 if ("STRIKE" in cid and "STRIKE_DUMMY" in relic_names) else 0.0)
            hits = max(1.0, _var_base(info, "HitCount", 1.0))
            if cid == "HEAVENLY_DRILL": cost = max(1.6, eff_energy * 0.7); hits = eff_energy * (1.6 if eff_energy >= 4.0 else 0.9)
            elif cid == "STARDUST": hits = min(6.0, max(1.5, star_gen * 0.45)); cost = 0.65
            elif cid == "CRESCENT_SPEAR": dmg += 2.0 * star_spenders
            elif cid == "LUNAR_BLAST": hits = min(5.0, 1.5 + 3.2 * (base["n_skills"] / deck_safe))
            elif cid == "SUPERMASSIVE": dmg += 3.0 * min(6.0, n_create * 1.2)
            elif cid == "RADIATE": hits = min(5.0, max(1.2, star_gen * 0.4))
            elif cid in ("COMET", "DEVASTATE", "SEVEN_STARS"): dmg *= min(1.15, star_suff)
            total_dmg = (dmg + t1_str) * hits
        elif cid in ("SUMMON_FORTH", "CONQUEROR") and forge_power >= 5.0: total_dmg = blade_dmg * (0.95 if cid == "SUMMON_FORTH" else 0.75)
        elif cid == "THE_SMITH": total_dmg = 22.0 * star_suff
        else: continue
        cf = total_dmg * (0.60 + 0.030 * (total_dmg / cost))
        if cid == "STRIKE_REGENT" and upg == 0: cf *= 0.58
        atk_sum += cf * cnt
        for _ in range(cnt): peaks.append(cf)

    peaks.sort(reverse=True)
    top3 = sum(peaks[:3]) / 3.0 if peaks else 0.0
    avg_front = atk_sum / deck_safe
    reach = min(1.45, (base["t1_draw"] + 5.0) / max(8.0, float(deck_safe)))
    e_burst = min(1.45, 0.72 + 0.14 * eff_energy)
    relic_front = sum(w for r, w in SHARED_FRONTLOAD_RELICS.items() if r in relic_names)
    if "FENCING_MANUAL" in relic_names: relic_front += 5.5
    if "MINI_REGENT" in relic_names and star_spenders >= 1: relic_front += 4.5
    score_frontload = round(_smooth_100(max(0.0, (avg_front * min(5.5, avg_turn_draw * 0.68) * e_burst + top3 * 0.40 * reach) * vuln_mult * base["purity_mult"] + relic_front), kp["frontload"]))

    aoe_val = 0.0
    aoe_cnt = 0
    for cid, upg, _, cnt, info in parsed_cards:
        if cid == "ASTRAL_PULSE": aoe_cnt += cnt; aoe_val += (_var_base(info, "Damage", 6.0) + t1_str) * 2.0 * min(1.15, star_suff) * cnt
        elif cid == "METEOR_SHOWER": aoe_cnt += cnt; aoe_val += (_var_base(info, "Damage", 14.0) + t1_str + 5.0) * 1.25 * cnt
        elif cid == "SEVEN_STARS": aoe_cnt += cnt; aoe_val += (_var_base(info, "Damage", 7.0) + t1_str) * 5.0 * min(1.1, star_suff) * cnt
        elif cid == "CRASH_LANDING": aoe_cnt += cnt; aoe_val += (_var_base(info, "Damage", 21.0) + t1_str) * 0.90 * cnt
        elif cid == "CRUSH_UNDER": aoe_cnt += cnt; aoe_val += (_var_base(info, "Damage", 8.0) + t1_str + 2.0) * cnt
        elif cid == "DYING_STAR": aoe_cnt += cnt; aoe_val += (_var_base(info, "Damage", 9.0) + t1_str + 4.0) * min(1.1, star_suff) * cnt
        elif cid == "RADIATE": aoe_cnt += cnt; aoe_val += 3.0 * min(5.0, max(1.2, star_gen * 0.45)) * cnt
        elif cid == "BLACK_HOLE": aoe_cnt += cnt; aoe_val += _var_base(info, "BlackHolePower", 3.0) * min(7.0, 1.5 + star_gen * 0.55) * cnt
        elif cid == "SEEKING_EDGE": aoe_cnt += cnt; aoe_val += (10.0 + min(22.0, forge_power * 0.65)) * cnt

    relic_aoe = sum(w for r, w in SHARED_AOE_RELICS.items() if r in relic_names)
    aoe_reach = 0.48 + 0.82 * base["p_t2_aoe"] if aoe_cnt > 0 else 0.62
    aoe_dens = min(1.35, 0.70 + 10.0 / max(10.0, float(deck_safe)))
    score_aoe = round(_smooth_100(max(0.0, aoe_val * aoe_reach * aoe_dens + relic_aoe), kp["aoe"]))

    forge_sc = star_sc = create_sc = 0.0
    for cid, upg, _, cnt, info in parsed_cards:
        if cid == "FURNACE": forge_sc += (9.5 if upg == 0 else 12.5) * cnt
        elif cid == "SWORD_SAGE": forge_sc += (7.5 + min(12.0, forge_power * 0.45)) * cnt
        elif cid == "THE_SMITH": forge_sc += 11.0 * min(1.1, star_suff) * cnt
        elif cid == "PARRY": forge_sc += (5.0 + min(8.0, forge_power * 0.30)) * cnt
        elif cid == "SEEKING_EDGE": forge_sc += (5.5 + min(7.0, forge_power * 0.25)) * cnt
        elif cid in ("BULWARK", "SUMMON_FORTH", "CONQUEROR", "BEAT_INTO_SHAPE", "SPOILS_OF_BATTLE", "REFINE_BLADE", "WROUGHT_IN_WAR"): forge_sc += 3.2 * (1.2 if upg >= 1 else 1.0) * cnt
        elif cid == "GENESIS": star_sc += (9.0 if upg == 0 else 11.5) * cnt
        elif cid == "THE_SEALED_THRONE": star_sc += 13.5 * cnt
        elif cid == "BLACK_HOLE": star_sc += (6.5 + min(10.0, 1.2 * star_gen)) * cnt
        elif cid == "CHILD_OF_THE_STARS": star_sc += (8.5 + min(11.0, 1.2 * star_gen)) * cnt
        elif cid == "NEUTRON_AEGIS": star_sc += 11.0 * min(1.15, star_suff) * cnt
        elif cid == "PARTICLE_WALL": star_sc += 5.5 * min(1.1, star_suff) * cnt
        elif cid == "HIDDEN_CACHE": star_sc += 4.5 * cnt
        elif cid == "BIG_BANG": star_sc += 7.5 * cnt
        elif cid == "RESONANCE": star_sc += 5.0 * cnt
        elif cid == "SEVEN_STARS": star_sc += 7.5 * min(1.1, star_suff) * cnt
        elif cid == "ARSENAL": create_sc += (8.5 + min(15.0, 2.8 * n_create)) * cnt
        elif cid == "PILLAR_OF_CREATION": create_sc += (7.5 + min(12.0, 2.2 * n_create)) * cnt
        elif cid == "MANIFEST_AUTHORITY": create_sc += 4.8 * cnt
        elif cid == "GUARDS": create_sc += 6.0 * cnt
        elif cid == "SUPERMASSIVE": create_sc += (3.5 + min(8.0, 1.6 * n_create)) * cnt
        elif cid in ("SPECTRUM_SHIFT", "MONARCHS_GAZE"): create_sc += 6.5 * cnt
        elif cid == "VOID_FORM": create_sc += 13.0 * cnt
        elif cid == "BOMBARDMENT": create_sc += 7.5 * cnt
        elif cid == "KINGLY_PUNCH": create_sc += 5.0 * cnt
        elif cid == "ORBIT": create_sc += 6.0 * cnt
        elif cid == "MONOLOGUE": create_sc += 4.5 * cnt

    relic_sc = sum(w for r, w in SHARED_SCALING_RELICS.items() if r in relic_names)
    if "MINI_REGENT" in relic_names and star_spenders >= 1: relic_sc += 8.0
    if "LUNAR_PASTRY" in relic_names: relic_sc += 5.5
    if "GALACTIC_DUST" in relic_names and star_spenders >= 1: relic_sc += 5.5
    if "VITRUVIAN_MINION" in relic_names and (counts["BEGONE"] + counts["CHARGE"] + counts["GUARDS"]) >= 1: relic_sc += 7.0
    cyc_sc = min(1.25, max(0.60, 0.72 + 0.07 * avg_turn_draw - max(0.0, eff_cycle - 4.0) * 0.08))
    score_scaling = round(_smooth_100(max(0.0, (forge_sc + star_sc + create_sc) * cyc_sc * base["purity_mult"] + relic_sc), kp["scaling"]))

    if is_en:
        reasons = {
            "frontload": f"Burst {avg_front:.1f}/card · Forge {forge_power:.0f} · Stars {star_suff*100:.0f}%",
            "aoe": f"{aoe_cnt} AOE/BlackHole · T2 AOE {base['p_t2_aoe']*100:.0f}%",
            "scaling": f"Forge {forge_sc:.0f} · Stars {star_sc:.0f} · Create {create_sc:.0f}",
            "defense": f"Block {turn_blk:.1f} · T1 Blk {base['p_t1_block']*100:.0f}%",
            "engine": f"Draw {avg_turn_draw:.1f}/t · Eff E {eff_energy:.1f} / Stars {star_gen:.0f}",
        }
    else:
        reasons = {
            "frontload": f"直伤/铸剑均效 {avg_front:.1f} · 铸剑 {forge_power:.0f} · 辉星 {star_suff*100:.0f}%",
            "aoe": f"群攻/黑洞 {aoe_cnt} 张 · 前两回合见 AOE {base['p_t2_aoe']*100:.0f}%",
            "scaling": f"铸剑 {forge_sc:.0f} · 辉星 {star_sc:.0f} · 造牌 {create_sc:.0f}",
            "defense": f"护甲流 {turn_blk:.1f} · 首抽见防 {base['p_t1_block']*100:.0f}%",
            "engine": f"过牌 {avg_turn_draw:.1f} · 有效能量 {eff_energy:.1f} / 产星 {star_gen:.0f}",
        }
    return _pack_result(
        {"frontload": score_frontload, "aoe": score_aoe, "scaling": score_scaling, "defense": score_defense, "engine": score_engine},
        reasons, base, eff_energy, avg_turn_draw, eff_cycle,
    )


# ==============================================================================
# 6. FOOL
# ==============================================================================

def _score_fool(
    parsed_cards: list[tuple[str, int, str, int, dict[str, Any]]],
    counts: dict[str, int],
    relic_names: set[str],
    relic_counters: dict[str, int],
    is_en: bool,
) -> dict[str, Any]:
    kp = CHAR_KAPPAS["FOOL"]
    n_shots = sum(counts[c] for c in FOOL_SHOT_CARDS)
    aim_power = (
        (4.0 if "SONG_BOW" in relic_names else 0.0)
        + (8.0 if "STORYTELLER" in relic_names else 0.0)
        + (4.0 if "WHITTLING_KNIFE" in relic_names else 0.0)
        + counts["ARCHERY"] * 12.0
        + sum(_var_base(info, "AimPower", 0.0) * cnt for cid, _, _, cnt, info in parsed_cards if cid != "ARCHERY")
    )
    stretch_power = (
        (5.0 if "EXERCISE_MAT" in relic_names else 0.0)
        + counts["HIDDEN_ROOTS"] * 9.0 + counts["BOUNCE"] * 12.0
        + counts["DEEP_STRETCH"] * 7.0 + counts["BLOSSOM_SHOT"] * 8.0
        + counts["YOGA"] * 6.0 + counts["CHO_KI"] * 5.0
    )
    n_wah = sum(cnt for cid, _, _, cnt, _ in parsed_cards if cid.startswith("WAH_"))
    n_cho = sum(cnt for cid, _, _, cnt, _ in parsed_cards if cid.startswith("CHO_") or cid in ("WAH_CHO", "WAH_CHO_KI"))
    n_ki = sum(cnt for cid, _, _, cnt, _ in parsed_cards if cid.startswith("KI_") or cid in ("WAH_KI", "CHO_KI", "WAH_CHO_KI"))
    if "OCARINA" in relic_names:
        n_wah += 1; n_cho += 1; n_ki += 1
    melody_types = sum(1 for x in (n_wah, n_cho, n_ki) if x >= 1)
    n_melody_cards = n_wah + n_cho + n_ki
    n_sadness_gen = sum(counts[c] for c in FOOL_SADNESS_GENS) + (1 if "BIZARRE_LAMP" in relic_names else 0)
    n_sadness_pay = sum(counts[c] for c in FOOL_SADNESS_PAYOFFS) + (2 if "FERTILIZER" in relic_names else 0)
    n_joy_gen = counts["BRIGHTEN_UP"] * 2 + counts["ECSTASY"] * 2 + counts["PUNCH_OF_JOY"] + counts["SELF_DEPRECATE"] + (1 if "BIZARRE_LAMP" in relic_names else 0)
    has_honing = counts["HONING"] > 0
    has_serrated = counts["SERRATED_ARROWS"] > 0

    def _free_cost(cid: str, upg: int, info: dict[str, Any], c: float) -> float:
        if cid == "CHO_LIMBS" and (n_wah >= 1 or n_ki >= 1): return 0.45
        if cid == "CODA": return max(0.8, 6.0 - 2.0 * melody_types)
        return c

    extra_aoe = frozenset({"RAIN_SHOT", "WAH_SWEEP", "WAH_BLAST", "WAH_SYMPHONY", "EXPLOSIVE_ARROWS", "VIOLENT_CHORD", "TIMBER"})
    extra_blk = frozenset({"DEEP_STRETCH", "HIDDEN_ROOTS", "BOUNCE", "YOGA", "ALL_IS_WELL", "LULLABY", "SONG_PATH", "COVERING_FIRE"})
    base = _base_deck_stats(parsed_cards, relic_names, extra_aoe, extra_blk, _free_cost)
    deck_safe = base["deck_size_safe"]
    non_exh_safe = base["non_exh_safe"]
    cyc_rate = min(1.0, 5.0 / non_exh_safe)

    net_draw = n_joy_gen * 0.75
    card_energy = n_joy_gen * 0.55 * cyc_rate
    for cid, upg, _, cnt, info in parsed_cards:
        if cid == "TRICK_SHOT": net_draw += 1.55 * cnt
        elif cid == "RUMMAGE": net_draw += 1.85 * cnt
        elif cid == "DEEP_STRETCH": net_draw += 0.65 * cnt
        elif cid == "KI_HOP": net_draw += (1.55 if n_shots >= 2 else 0.65) * cnt
        elif cid == "KI_CHANT": net_draw += 0.85 * cnt
        elif cid == "WREST": net_draw += (1.45 if n_shots >= 2 else 0.45) * cnt
        elif cid == "STEADY_CADENCE": net_draw += max(0.5, melody_types * 0.75) * cnt
        elif cid == "MOTIF": net_draw += min(3.5, 0.85 * melody_types + 0.3 * n_melody_cards) * cnt
        elif cid == "ENNUI": net_draw += 1.85 * cnt
        elif cid == "OPTIMISM" and n_sadness_gen >= 1: net_draw += 1.45 * cnt
        elif cid == "ENCORE": net_draw += 1.20 * cnt; card_energy += 0.75 * cyc_rate * cnt
        elif cid == "LOCKED_IN": net_draw += 0.70 * cnt
        elif cid == "WAH_CHO_KI": net_draw += 0.75 * cnt
        elif cid == "KI_WHIP": card_energy += 1.45 * cyc_rate * cnt
        elif cid == "KI_REST": card_energy += 2.30 * cyc_rate * 0.8 * cnt
        elif cid == "BOW_SMACK": card_energy += (0.85 if n_shots >= 2 else 0.25) * cyc_rate * cnt
        elif cid == "EPIC_RETRIEVAL": card_energy += (1.70 if n_shots >= 2 else 0.30) * cyc_rate * cnt
        elif cid == "YAH" and n_shots >= 2: card_energy += 0.90 * cnt
        elif cid == "COMPOST": card_energy += 0.45 * cnt
        elif cid == "SIMPLETON": card_energy += 0.85 * cnt
        elif cid == "LOST_LUTE": net_draw += min(2.4, 0.85 * melody_types) * cnt; card_energy += 0.70 * cnt

    sad_drag = max(0.0, (n_sadness_gen - 1.5 * n_sadness_pay) * 0.85)
    thinning = min(3.5, counts["OPTIMISM"] * 1.2 + counts["ECSTASY"] * 0.9 + counts["GROWTH"] * 0.8)
    score_engine, _, eff_energy, avg_turn_draw, eff_cycle = _finalize_engine(
        base, relic_names, net_draw, card_energy, thinning_power=thinning, extra_brick_drag=sad_drag, kp_engine=kp["engine"]
    )

    dex_perm = 1.0 if "ODDLY_SMOOTH_STONE" in relic_names else 0.0
    blk_weighted = mitigation = 0.0
    n_blk_cards = 0
    for cid, upg, _, cnt, info in parsed_cards:
        blk = _var_base(info, "Block", 0.0)
        if cid == "CHO_LIMBS": blk *= 2.0
        elif cid == "CHO_FIRM": blk *= (1.85 if n_shots >= 2 else 1.2)
        elif cid == "HARMONIC_SHIELD": blk = 4.0 + 4.0 * melody_types
        elif cid == "WHISTLING_ARROWS": blk *= (2.1 if n_shots >= 3 else 1.3)
        cost = max(0.45, _free_cost(cid, upg, info, float(info.get("energy_cost", 1))))
        if blk > 0:
            n_blk_cards += cnt
            b = blk + dex_perm
            eff_b = b * (0.75 + 0.045 * (b / cost))
            if cid == "DEFEND_FOOL" and upg == 0: eff_b *= 0.68
            blk_weighted += eff_b * cnt
        if cid == "LULLABY": mitigation += (_var_base(info, "LullabyPower", 12.0) * (1.45 if melody_types >= 3 else 0.70)) * cnt
        elif cid == "SONG_PATH": mitigation += _var_base(info, "SongPathPower", 4.0) * min(6.0, max(1.2, n_cho * 1.1)) * 1.35 * cnt
        elif cid == "ALL_IS_WELL": mitigation += _var_base(info, "AllIsWellPower", 4.0) * min(6.0, max(1.0, n_sadness_gen * 1.2)) * 1.30 * cnt
        elif cid == "COVERING_FIRE": mitigation += _var_base(info, "CoveringFirePower", 8.0) * min(4.0, 0.6 * n_shots) * 0.90 * cnt
        elif cid in ("HOBBLING_SHOT", "NAIL", "VITRIOL"): mitigation += 2.6 * cnt

    stretch_blk = min(24.0, stretch_power * (0.65 + 0.45 * min(1.0, n_blk_cards / 5.0)))
    if "TWINE" in relic_names and n_shots >= 2: mitigation += min(10.0, 2.5 + 1.4 * n_shots)
    if "CONDUCTORS_BATON" in relic_names and melody_types >= 2: mitigation += 8.5 if melody_types >= 3 else 4.0
    relic_def = sum(w for r, w in SHARED_DEFENSE_RELICS.items() if r in relic_names)
    access_mult = min(1.55, 0.72 + 0.16 * eff_energy + 0.05 * max(0.0, avg_turn_draw - 5.0))
    turn_blk = (blk_weighted / deck_safe) * min(6.5, avg_turn_draw * 0.72) * access_mult + stretch_blk * 0.85
    t1_blk_f = 0.62 + 0.46 * (1.0 if "ANCHOR" in relic_names else base["p_t1_block"])
    score_defense = round(_smooth_100(max(0.0, ((turn_blk * t1_blk_f) + mitigation * (0.75 + 0.05 * avg_turn_draw)) * base["purity_mult"] + relic_def), kp["defense"]))

    t1_str = 1.0 if "VAJRA" in relic_names else 0.0
    n_vuln = counts["HOBBLING_SHOT"] + counts["NAIL"] + counts["UPROOT"] + counts["WAH_TOUCH"] + (1 if "BAG_OF_MARBLES" in relic_names else 0)
    vuln_mult = (1.0 + min(0.35, 0.11 * n_vuln)) * (1.22 if (has_serrated and n_shots >= 2) else 1.0)
    arrow_mult = 1.80 if has_honing else 1.0
    aim_per_shot = min(18.0, aim_power * 0.45)

    atk_sum = 0.0
    peaks: list[float] = []
    for cid, upg, _, cnt, info in parsed_cards:
        if str(info.get("type", "Skill")) != "Attack": continue
        cost = max(0.45, _free_cost(cid, upg, info, float(info.get("energy_cost", 1))))
        dmg = _var_base(info, "Damage", 0.0) + (3.0 if ("STRIKE" in cid and "STRIKE_DUMMY" in relic_names) else 0.0)
        hits = max(1.0, _var_base(info, "HitCount", 1.0))
        if cid == "HEAVY_SHOT": total_dmg = (dmg + t1_str + aim_per_shot * 2.5) * arrow_mult
        elif cid == "MELODIC_SHOT": total_dmg = (dmg + t1_str + aim_per_shot * 0.7) * (1.0 + melody_types) * arrow_mult
        elif cid == "REPEAT_SHOT": cost = max(1.5, eff_energy * 0.65); total_dmg = (dmg + t1_str + aim_per_shot * 0.5) * max(2.0, eff_energy * 0.85) * arrow_mult
        elif cid == "RHYTHM_STRIKE": total_dmg = (dmg + t1_str) * (1.0 + melody_types)
        elif cid == "WAH_HAMMER": total_dmg = (dmg + t1_str) * (1.85 if n_shots >= 2 else 1.0)
        elif cid == "WAH_SYMPHONY": total_dmg = dmg + 4.0 * (n_cho + n_ki) + t1_str
        elif cid == "WAH_BLAST": total_dmg = (dmg + t1_str) * (1.85 if (n_cho >= 1 or n_ki >= 1) else 1.0)
        elif cid == "ANGUISH": total_dmg = 6.0 + 6.0 * min(5.0, n_sadness_gen * 1.1) + t1_str
        elif cid == "CODA": total_dmg = dmg * (1.0 if melody_types >= 2 else 0.55)
        elif cid in FOOL_SHOT_CARDS: total_dmg = (dmg + t1_str + aim_per_shot * 0.85) * hits * arrow_mult
        else: total_dmg = (dmg + t1_str) * hits
        cf = total_dmg * (0.60 + 0.030 * (total_dmg / cost))
        if cid == "STRIKE_FOOL" and upg == 0: cf *= 0.58
        if "Innate" in (info.get("keywords") or ()): cf *= 1.25
        atk_sum += cf * cnt
        for _ in range(cnt): peaks.append(cf)

    peaks.sort(reverse=True)
    top3 = sum(peaks[:3]) / 3.0 if peaks else 0.0
    avg_front = atk_sum / deck_safe
    reach = min(1.45, (base["t1_draw"] + 5.0) / max(8.0, float(deck_safe)))
    e_burst = min(1.45, 0.72 + 0.14 * eff_energy)
    relic_front = sum(w for r, w in SHARED_FRONTLOAD_RELICS.items() if r in relic_names)
    if "SONG_BOW" in relic_names: relic_front += 3.5
    if "STORYTELLER" in relic_names: relic_front += 6.5
    score_frontload = round(_smooth_100(max(0.0, (avg_front * min(5.5, avg_turn_draw * 0.68) * e_burst + top3 * 0.40 * reach) * vuln_mult * base["purity_mult"] + relic_front), kp["frontload"]))

    aoe_val = 0.0
    aoe_cnt = 0
    for cid, upg, _, cnt, info in parsed_cards:
        if cid == "RAIN_SHOT": aoe_cnt += cnt; aoe_val += (_var_base(info, "Damage", 12.0) + aim_per_shot * 0.8) * arrow_mult * 1.15 * cnt
        elif cid == "WAH_SWEEP": aoe_cnt += cnt; aoe_val += (_var_base(info, "Damage", 8.0) + t1_str) * 1.05 * cnt
        elif cid == "WAH_BLAST": aoe_cnt += cnt; aoe_val += (_var_base(info, "Damage", 14.0) + t1_str) * (1.75 if (n_cho >= 1 or n_ki >= 1) else 1.0) * cnt
        elif cid == "WAH_SYMPHONY": aoe_cnt += cnt; aoe_val += (6.0 + 4.0 * (n_cho + n_ki) + t1_str) * 1.10 * cnt
        elif cid == "EXPLOSIVE_ARROWS": aoe_cnt += cnt; aoe_val += _var_base(info, "ExplosiveArrowsPower", 8.0) * min(4.5, 0.8 * n_shots + 0.8) * cnt
        elif cid == "VIOLENT_CHORD": aoe_cnt += cnt; aoe_val += _var_base(info, "ViolentChordPower", 7.0) * min(4.5, max(1.0, n_wah * 1.0)) * cnt
        elif cid == "TIMBER": aoe_cnt += cnt; aoe_val += 14.0 * cnt

    relic_aoe = sum(w for r, w in SHARED_AOE_RELICS.items() if r in relic_names)
    aoe_reach = 0.48 + 0.82 * base["p_t2_aoe"] if aoe_cnt > 0 else 0.62
    aoe_dens = min(1.35, 0.70 + 10.0 / max(10.0, float(deck_safe)))
    score_aoe = round(_smooth_100(max(0.0, aoe_val * aoe_reach * aoe_dens + relic_aoe), kp["aoe"]))

    arrow_sc = mel_sc = mood_sc = 0.0
    for cid, upg, _, cnt, info in parsed_cards:
        if cid == "HONING": arrow_sc += (9.0 + min(12.0, 2.0 * n_shots)) * cnt
        elif cid == "ARCHERY": arrow_sc += (8.5 if upg == 0 else 11.0) * cnt
        elif cid == "SERRATED_ARROWS": arrow_sc += (6.5 + min(8.0, 1.5 * n_shots)) * cnt
        elif cid == "QUIVER": arrow_sc += (5.0 + min(7.0, 1.3 * n_shots)) * cnt
        elif cid == "EXPLOSIVE_ARROWS": arrow_sc += (5.0 + min(7.0, 1.2 * n_shots)) * cnt
        elif cid == "QUIETUS": arrow_sc += (4.5 + min(5.0, 0.8 * n_shots)) * cnt
        elif cid == "SHOW_OFF": arrow_sc += 5.5 * cnt
        elif cid in ("HEAVY_SHOT", "MELODIC_SHOT", "REPEAT_SHOT", "DIVINE_SHOT"): arrow_sc += 4.0 * cnt
        elif cid == "LOST_LUTE": mel_sc += (9.5 + 3.5 * melody_types) * cnt
        elif cid == "MOTIF": mel_sc += (10.5 + 3.8 * melody_types) * cnt
        elif cid == "LULLABY": mel_sc += (6.5 + (8.0 if melody_types >= 3 else 2.5)) * cnt
        elif cid == "SONG_PATH": mel_sc += (5.5 + min(8.0, 1.7 * n_cho)) * cnt
        elif cid == "VIOLENT_CHORD": mel_sc += (5.5 + min(8.0, 1.7 * n_wah)) * cnt
        elif cid == "TUNE": mel_sc += (6.5 + min(7.0, 1.4 * n_ki)) * cnt
        elif cid == "CHO_CHORUS": mel_sc += (4.5 + min(7.0, 1.2 * (n_wah + n_ki))) * cnt
        elif cid == "KI_VERSE": mel_sc += 5.5 * cnt
        elif cid == "HIDDEN_ROOTS": mood_sc += 10.0 * cnt
        elif cid == "BOUNCE": mood_sc += 10.5 * cnt
        elif cid == "ECSTASY": mood_sc += (11.0 + min(10.0, 2.5 * n_sadness_gen)) * cnt
        elif cid == "BRIGHTEN_UP": mood_sc += 7.0 * cnt
        elif cid == "ALL_IS_WELL": mood_sc += (5.0 + min(8.0, 2.0 * n_sadness_gen)) * cnt
        elif cid == "ANGUISH": mood_sc += (4.5 + min(8.0, 2.0 * n_sadness_gen)) * cnt
        elif cid == "ENNUI": mood_sc += (6.5 if n_sadness_pay >= 1 else 3.5) * cnt
        elif cid == "MYTHIC_FORM": mood_sc += 11.5 * cnt
        elif cid == "SIMPLETON": mood_sc += 7.5 * cnt
        elif cid == "YAH": mood_sc += 6.5 * cnt

    relic_sc = sum(w for r, w in SHARED_SCALING_RELICS.items() if r in relic_names)
    if "STORYTELLER" in relic_names: relic_sc += 7.5
    if "FERTILIZER" in relic_names and n_sadness_gen >= 1: relic_sc += 9.5
    if "WHITTLING_KNIFE" in relic_names: relic_sc += 4.5
    if "CONDUCTORS_BATON" in relic_names and melody_types >= 3: relic_sc += 5.5
    cyc_sc = min(1.25, max(0.60, 0.72 + 0.07 * avg_turn_draw - max(0.0, eff_cycle - 4.0) * 0.08))
    score_scaling = round(_smooth_100(max(0.0, (arrow_sc + mel_sc + mood_sc) * cyc_sc * base["purity_mult"] + relic_sc), kp["scaling"]))

    if is_en:
        reasons = {
            "frontload": f"Burst {avg_front:.1f}/card · {n_shots} Shots / Aim {aim_power:.0f}",
            "aoe": f"{aoe_cnt} AOE · T2 AOE {base['p_t2_aoe']*100:.0f}%",
            "scaling": f"Arrows {arrow_sc:.0f} · Melody {mel_sc:.0f} ({melody_types}) · Mood {mood_sc:.0f}",
            "defense": f"Block+Stretch {turn_blk:.1f} · T1 Blk {base['p_t1_block']*100:.0f}%",
            "engine": f"Draw {avg_turn_draw:.1f}/t · Eff E {eff_energy:.1f} (Sad {n_sadness_gen}/{n_sadness_pay})",
        }
    else:
        reasons = {
            "frontload": f"直伤/射击均效 {avg_front:.1f} · 射击 {n_shots} 张 / 瞄准 {aim_power:.0f}",
            "aoe": f"群攻 {aoe_cnt} 张 · 前两回合见 AOE {base['p_t2_aoe']*100:.0f}%",
            "scaling": f"箭矢 {arrow_sc:.0f} · 旋律 {mel_sc:.0f}（{melody_types}音）· 拉伸/悲喜 {mood_sc:.0f}",
            "defense": f"护甲+拉伸 {turn_blk:.1f} · 首抽见防 {base['p_t1_block']*100:.0f}%",
            "engine": f"过牌 {avg_turn_draw:.1f} · 有效能量 {eff_energy:.1f}（悲伤 {n_sadness_gen}/转 {n_sadness_pay}）",
        }
    return _pack_result(
        {"frontload": score_frontload, "aoe": score_aoe, "scaling": score_scaling, "defense": score_defense, "engine": score_engine},
        reasons, base, eff_energy, avg_turn_draw, eff_cycle,
    )


# ==============================================================================
# Public Entry Points
# ==============================================================================

def score_deck_5d(
    character: str,
    deck: list[Any],
    relics: list[Any],
    card_levels: Mapping[str, list[dict[str, Any]]],
    lang: str = "zh",
) -> dict[str, Any]:
    ch = str(character or "IRONCLAD").upper()
    is_en = str(lang or "zh").lower().startswith("en")
    parsed_cards, counts, relic_names, relic_counters = _normalize_inputs(deck, relics, card_levels)
    if ch == "IRONCLAD":
        return _score_ironclad(parsed_cards, counts, relic_names, relic_counters, is_en)
    if ch == "SILENT":
        return _score_silent(parsed_cards, counts, relic_names, relic_counters, is_en)
    if ch == "DEFECT":
        return _score_defect(parsed_cards, counts, relic_names, relic_counters, is_en)
    if ch == "NECROBINDER":
        return _score_necrobinder(parsed_cards, counts, relic_names, relic_counters, is_en)
    if ch == "REGENT":
        return _score_regent(parsed_cards, counts, relic_names, relic_counters, is_en)
    if ch == "FOOL":
        return _score_fool(parsed_cards, counts, relic_names, relic_counters, is_en)
    return _score_ironclad(parsed_cards, counts, relic_names, relic_counters, is_en)


def build_deck_radar_5d_payload(
    state: Mapping[str, Any],
    radar_out: Mapping[str, Any] | None,
    card_levels: Mapping[str, list[dict[str, Any]]],
    lang: str = "zh",
    thresholds_table: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Builds the compact JSON payload `response["deck_radar_5d"]` for SpireLens HUD."""
    ch = str(state.get("character") or "IRONCLAD").upper()
    is_en = str(lang or "zh").lower().startswith("en")
    labels = DIM_LABELS_EN if is_en else DIM_LABELS_ZH
    short_labels = DIM_SHORT_EN if is_en else DIM_SHORT_ZH

    res = score_deck_5d(ch, list(state.get("deck") or []), list(state.get("relics") or []), card_levels, lang=lang)
    scores = res["scores"]

    tbl = thresholds_table if thresholds_table is not None else load_thresholds_table()
    char_enc_map = (tbl.get("characters") or {}).get(ch, {}).get("encounters") or {}

    targets: dict[str, dict[str, Any]] = {}
    target_order: list[str] = []
    default_target_id: str | None = None
    default_target_vis: bool = False
    default_target_risk: float = -1.0
    top_elite_id: str | None = None
    top_elite_risk = -1.0

    def _add_target(row: Mapping[str, Any], role: str, is_vis_boss: bool = False) -> None:
        nonlocal default_target_id, default_target_vis, default_target_risk, top_elite_id, top_elite_risk
        eid = str(row.get("encounter_id") or row.get("id") or "")
        if not eid or eid not in char_enc_map:
            return
        spec = char_enc_map[eid]
        thr = {d: int(spec["r"][d]) for d in DIM_ORDER}
        imp = {d: float(spec["imp"][d]) for d in DIM_ORDER}
        gaps = {d: max(0, thr[d] - scores[d]) for d in DIM_ORDER}
        max_gap = max(gaps.values()) if gaps else 0

        pd = row.get("p_death")
        if pd is None and row.get("pass_cur") is not None:
            pd = max(0.0, min(1.0, 1.0 - float(row["pass_cur"])))
        ml = row.get("surv_mean_hp")
        if ml is None and row.get("surv_hp_cur") is not None:
            ml = float(row["surv_hp_cur"])
        p90 = row.get("surv_p90_hp")
        risk = row.get("risk_score")
        if risk is None and pd is not None and ml is not None:
            risk = round(100.0 * float(pd) + (1.0 - float(pd)) * float(ml), 1)

        override_note = None
        if pd is not None and ml is not None:
            pd_f, ml_f = float(pd), float(ml)
            risk_f = float(risk) if risk is not None else (100.0 * pd_f + (1.0 - pd_f) * ml_f)
            if max_gap >= 12 and pd_f < 0.03 and ml_f <= 10.0:
                short_dims = (", " if is_en else "、").join(labels[d] for d in DIM_ORDER if gaps[d] >= 12)
                override_note = (
                    f"{short_dims} below norm, but RadarNet sees low loss (~{ml_f:.0f} HP); strengths compensate"
                    if is_en
                    else f"结构上【{short_dims}】低于常规门槛，但 RadarNet 实测低损（预计仅掉 {ml_f:.0f} 血），当前长板足以越级压制"
                )
            elif max_gap <= 5 and (pd_f >= 0.12 or risk_f >= 35.0):
                override_note = (
                    f"5D looks covered, but RadarNet flags high risk ({pd_f*100:.1f}% lethal / -{ml_f:.0f} HP)"
                    if is_en
                    else f"五维面板接近达标，但 RadarNet 警示高风险（致死 {pd_f*100:.1f}% / 掉血 {ml_f:.0f}），请警惕特殊机制"
                )

        if eid not in targets:
            target_order.append(eid)
        targets[eid] = {
            "encounter_id": eid,
            "display_name": str(row.get("display_name") or eid),
            "role": role,
            "is_visible_boss": bool(is_vis_boss),
            "thresholds": thr,
            "importance_pct": imp,
            "gaps": gaps,
            "max_gap": int(max_gap),
            "covered": max_gap <= 4,
            "top_dims": list(spec.get("top") or []),
            "p_death": round(float(pd), 4) if pd is not None else None,
            "surv_mean_hp": round(float(ml), 1) if ml is not None else None,
            "surv_p90_hp": round(float(p90), 1) if p90 is not None else None,
            "risk_score": round(float(risk), 1) if risk is not None else None,
            "override_note": override_note,
        }

        if role == "boss":
            rk = float(risk) if risk is not None else 0.0
            if default_target_id is None or (is_vis_boss and not default_target_vis) or (is_vis_boss == default_target_vis and rk > default_target_risk):
                default_target_id = eid
                default_target_vis = bool(is_vis_boss)
                default_target_risk = rk
        elif role == "elite" and not row.get("is_last_elite"):
            rk = float(risk) if risk is not None else 0.0
            if top_elite_id is None or rk > top_elite_risk:
                top_elite_risk = rk
                top_elite_id = eid

    if isinstance(radar_out, Mapping):
        for b in radar_out.get("bosses") or ():
            if isinstance(b, Mapping):
                _add_target(b, "boss", is_vis_boss=bool(b.get("is_visible_boss")))
        for e in radar_out.get("elites") or ():
            if isinstance(e, Mapping):
                _add_target(e, "elite", is_vis_boss=False)
        eg = radar_out.get("act3_endgame") or {}
        if isinstance(eg, Mapping):
            for b3 in eg.get("bosses") or ():
                if isinstance(b3, Mapping):
                    eid3 = str(b3.get("encounter_id") or b3.get("id") or "")
                    if eid3 and eid3 not in targets:
                        _add_target(b3, "act3_boss", is_vis_boss=bool(b3.get("is_visible_boss")))

    if default_target_id is None:
        if top_elite_id is not None:
            default_target_id = top_elite_id
        elif target_order:
            default_target_id = target_order[0]

    return {
        "version": "5d_v2",
        "character": ch,
        "dims": list(DIM_ORDER),
        "labels": labels,
        "short_labels": short_labels,
        "scores": scores,
        "reasons": res["reasons"],
        "diagnostics": res["diagnostics"],
        "default_target_id": default_target_id,
        "top_elite_id": top_elite_id,
        "target_order": target_order,
        "targets": targets,
    }


def build_deck_radar_5d_preview(
    base_5d: Mapping[str, Any],
    character: str,
    new_deck: list[Any],
    new_relics: list[Any],
    card_levels: Mapping[str, list[dict[str, Any]]],
    lang: str = "zh",
) -> dict[str, Any]:
    """Fast (< 0.1 ms) counterfactual 5D preview attached to each offered choice / hover target."""
    res_new = score_deck_5d(character, new_deck, new_relics, card_levels, lang=lang)
    base_scores = base_5d.get("scores") or {}
    new_scores = res_new["scores"]
    deltas = {d: int(new_scores[d]) - int(base_scores.get(d, 0)) for d in DIM_ORDER}
    return {
        "scores": new_scores,
        "deltas": deltas,
        "diagnostics": res_new["diagnostics"],
    }
