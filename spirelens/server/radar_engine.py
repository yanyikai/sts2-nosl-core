#!/usr/bin/env python3
"""[反事实后果] Independent RadarNet Engine: Encounter Radar, ΔRadar Counterfactuals & Wishlist.

Loads one or more standalone RadarNet checkpoints (4.41M params each, zero SpireNet coupling)
and provides sub-5ms single-state Encounter Radar plus ~55ms batched 80-card Wishlist on CPU.
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import numpy as np
import torch

from exact_mechanics import compute_deck_mechanics
from radar_dataset import (
    arrival_features,
    ACT_ENCOUNTERS,
    ENCOUNTER_TO_IDX,
    ENCOUNTERS_24,
    RadarFeatureBuilder,
    collate_radar_batch,
)
from radar_model import ArrivalHPHead, RadarNet, RadarNetConfig, load_radar_model_from_ckpt

# Clean Chinese encounter names for in-game HUD display
ENCOUNTER_ZH: dict[str, str] = {
    "BYGONE_EFFIGY_ELITE": "古旧雕像 (精英)",
    "BYRDONIS_ELITE": "异鸟巢母 (精英)",
    "PHROG_PARASITE_ELITE": "寄生蛙群 (精英)",
    "CEREMONIAL_BEAST_BOSS": "仪祭巨兽 (Boss)",
    "THE_KIN_BOSS": "血亲双煞 (Boss)",
    "VANTOM_BOSS": "幽影万象 (Boss)",
    "PHANTASMAL_GARDENERS_ELITE": "幻影园丁 (精英)",
    "SKULKING_COLONY_ELITE": "潜伏虫群 (精英)",
    "TERROR_EEL_ELITE": "骇电巨鳗 (精英)",
    "LAGAVULIN_MATRIARCH_BOSS": "拉加维林母皇 (Boss)",
    "SOUL_FYSH_BOSS": "冥魂巨鱼 (Boss)",
    "WATERFALL_GIANT_BOSS": "瀑布巨人 (Boss)",
    "DECIMILLIPEDE_ELITE": "千足巨蜈 (精英)",
    "ENTOMANCER_ELITE": "驭虫巫师 (精英)",
    "INFESTED_PRISMS_ELITE": "寄生棱晶 (精英)",
    "KAISER_CRAB_BOSS": "帝王巨蟹 (Boss)",
    "KNOWLEDGE_DEMON_BOSS": "知性恶魔 (Boss)",
    "THE_INSATIABLE_BOSS": "无厌巨口 (Boss)",
    "KNIGHTS_ELITE": "双骑士 (精英)",
    "MECHA_KNIGHT_ELITE": "机甲骑士 (精英)",
    "SOUL_NEXUS_ELITE": "灵魂枢纽 (精英)",
    "AEONGLASS_BOSS": "永劫沙漏 (Boss)",
    "QUEEN_BOSS": "蚁后女王 (Boss)",
    "TEST_SUBJECT_BOSS": "实验体 (Boss)",
    # 12 High-Risk Hard Normal Encounters (3 per Act, objective 2,500-run Ironclad A10 top-3)
    "SNAPPING_JAXFRUIT_NORMAL": "噬咬巨果 (高危小怪)",
    "VINE_SHAMBLER_NORMAL": "藤蔓蹒跚者 (高危小怪)",
    "RUBY_RAIDERS_NORMAL": "红宝石劫匪 (高危小怪)",
    "SEAPUNK_NORMAL": "海盗朋克 (高危小怪)",
    "FOSSIL_STALKER_NORMAL": "化石潜行者 (高危小怪)",
    "HAUNTED_SHIP_NORMAL": "幽灵船 (高危小怪)",
    "HUNTER_KILLER_NORMAL": "猎人杀手 (高危小怪)",
    "SPINY_TOAD_NORMAL": "尖刺巨蟾 (高危小怪)",
    "THIEVING_HOPPER_WEAK": "窃贼跃虫 (高危小怪)",
    "SCROLLS_OF_BITING_NORMAL": "噬咬卷轴群 (高危小怪)",
    "CONSTRUCT_MENAGERIE_NORMAL": "构装兽园 (高危小怪)",
    "OWL_MAGISTRATE_NORMAL": "猫头鹰裁判官 (高危小怪)",
}

ACT_ZH: dict[str, str] = {
    "OVERGROWTH": "第一幕 · 蔓生荒野",
    "UNDERDOCKS": "第一幕 · 幽暗船坞",
    "HIVE": "第二幕 · 虫巢深处",
    "GLORY": "第三幕 · 荣耀圣殿",
}

ACT_EN: dict[str, str] = {
    "OVERGROWTH": "Act 1 · Overgrowth",
    "UNDERDOCKS": "Act 1 · Underdocks",
    "HIVE": "Act 2 · Hive",
    "GLORY": "Act 3 · Glory",
}

ACT_NUM_ZH: dict[str, str] = {
    "OVERGROWTH": "第一幕",
    "UNDERDOCKS": "第一幕",
    "HIVE": "第二幕",
    "GLORY": "第三幕",
}

ACT_NUM_EN: dict[str, str] = {
    "OVERGROWTH": "Act 1",
    "UNDERDOCKS": "Act 1",
    "HIVE": "Act 2",
    "GLORY": "Act 3",
}


def state_key(state: dict[str, Any], *context: Any) -> str:
    """All public inputs, including counters, belt positions and dynamic card flags."""
    return json.dumps((state, context), sort_keys=True, separators=(",", ":"))


class HpSweep(dict):
    """Calibrated rows with aligned, unmodified model outputs for raw-feature consumers."""
    def __init__(self, calibrated, raw):
        super().__init__(calibrated)
        self.raw = raw

    def select(self, rows):
        return HpSweep({k: v[rows] for k, v in self.items()},
                       {k: v[rows] for k, v in self.raw.items()})


_frame_rows = ContextVar("spirelens_raw_rows", default=None)


@contextmanager
def prediction_frame():
    """Request-local memoization only. Never carry tensors or model rows into another game."""
    token = _frame_rows.set({})
    try:
        yield
    finally:
        _frame_rows.reset(token)


def normalize_lang(lang: str | None) -> str:
    s = (lang or "zh").strip().lower()
    return "en" if s.startswith("en") else "zh"


def _attach_potion_comparison(row: dict[str, Any], ei: int, empty, aggressive) -> None:
    """Keep each arm intact. Positive savings mean lower risk/loss, negative means higher."""
    pd, loss = row["p_death"], row["surv_mean_hp"]
    ep = round(float(empty["p_death"][0, ei]), 4) if empty is not None else pd
    el = round(float(empty["surv_mean_hp"][0, ei]), 1) if empty is not None else loss
    row.update(nopot_p_death=ep, nopot_surv_mean_hp=el,
               potion_save_death=round(ep - pd, 4), potion_save_hp=round(el - loss, 1))
    if aggressive is not None:
        ap = round(float(aggressive["p_death"][0, ei]), 4)
        al = round(float(aggressive["surv_mean_hp"][0, ei]), 1)
        row.update(allin_p_death=ap, allin_surv_mean_hp=al,
                   allin_mean_pots=round(float(aggressive["mean_pots"][0, ei]), 2),
                   allin_save_death=round(pd - ap, 4), allin_save_hp=round(loss - al, 1))


def composite_risk(p_death: float, surv_mean_hp: float) -> float:
    """Unified HP-equivalent expected danger score: p_death * 100 + (1 - p_death) * surv_mean_hp."""
    return float(p_death) * 100.0 + (1.0 - float(p_death)) * float(surv_mean_hp)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _isotonic_nondecreasing(vals: list[float], weights: list[float] | None = None) -> list[float]:
    """Exact L2-optimal monotone non-decreasing projection via Pool Adjacent Violators (PAVA)."""
    n = len(vals)
    if n <= 1:
        return [float(v) for v in vals]
    w = [1.0] * n if weights is None else [max(1e-6, float(x)) for x in weights]
    blocks: list[list[float | int]] = []  # [sum_wv, sum_w, start, end]
    for i in range(n):
        blocks.append([w[i] * float(vals[i]), w[i], i, i])
        while len(blocks) >= 2 and (float(blocks[-2][0]) / float(blocks[-2][1])) > (float(blocks[-1][0]) / float(blocks[-1][1])):
            b2 = blocks.pop()
            b1 = blocks.pop()
            blocks.append([float(b1[0]) + float(b2[0]), float(b1[1]) + float(b2[1]), int(b1[2]), int(b2[3])])
    out = [0.0] * n
    for swv, sw, s, e in blocks:
        m = float(swv) / float(sw)
        for i in range(int(s), int(e) + 1):
            out[i] = m
    return out


def _single_point_hp_calibrate(
    hp: int,
    p_death_raw: float,
    surv_mean_raw: float,
    q10: float | None = None,
    q50: float | None = None,
    q90: float | None = None,
    s_ref_override: float | None = None,
    q10_ref_override: float | None = None,
    q50_ref_override: float | None = None,
    q90_ref_override: float | None = None,
) -> tuple[float, float]:
    """Physics-consistent survival truncation calibration for a single (encounter, hp) prediction.

    In any surviving fight, hp_start - hp_end <= hp_start - 1 < hp_start.
    When a smaller-data character checkpoint fails to learn low-HP truncation (predicting
    surv_p90 >= hp or surv_mean >= 0.90*hp), its quantile head represents unconditional loss L.
    We apply the exact conditional survival upper bound S(H) <= S_ref * P(L < H | survive_ref)
    while leaving well-calibrated models (like Ironclad where surv_p90 < hp) untouched.
    """
    h = max(1.0, float(hp))
    pd_raw = max(0.0, min(1.0, float(p_death_raw)))
    s_raw = 1.0 - pd_raw
    sh_raw = max(0.0, float(surv_mean_raw))
    q90_v = float(q90) if q90 is not None else sh_raw
    violates_trunc = (q90_v >= h) or (sh_raw >= 0.90 * h)
    if violates_trunc:
        s_ref = s_raw if s_ref_override is None else max(0.0, min(1.0, float(s_ref_override)))
        mid_ref = float(q50_ref_override) if q50_ref_override is not None else (float(q50) if q50 is not None else sh_raw)
        q90_ref = float(q90_ref_override) if q90_ref_override is not None else q90_v
        if q10_ref_override is not None:
            sigma = max(5.0, (q90_ref - float(q10_ref_override)) / 2.5631)
        elif q10 is not None:
            sigma = max(5.0, (q90_ref - float(q10)) / 2.5631)
        else:
            sigma = max(5.0, (q90_ref - mid_ref) / 1.2816)
        # Allow ~10% defensive-play cushion at low HP compared to full-HP face-tanking
        s_phys = s_ref * _norm_cdf((h - 0.90 * mid_ref) / sigma)
        s_use = min(s_raw, s_phys)
        pd_cal = max(0.0, min(1.0, 1.0 - s_use))
    else:
        pd_cal = pd_raw
    sh_cal = min(sh_raw, max(0.0, h - 1.0))
    return pd_cal, sh_cal


def calibrate_hp_curve(
    hps: list[int],
    p_deaths_raw: np.ndarray,
    surv_means_raw: np.ndarray,
    q10s: np.ndarray | None = None,
    q50s: np.ndarray | None = None,
    q90s: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Calibrate predictions at strictly ascending HPs for one encounter:
    1. Apply physical survival-truncation calibration using the highest HP as reference.
    2. Project pass_rate = 1 - p_death with exact PAVA so hp_a <= hp_b => pass(hp_a) <= pass(hp_b).
    """
    n = len(hps)
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    s_ref = max(0.0, min(1.0, 1.0 - float(p_deaths_raw[-1])))
    q10_ref = float(q10s[-1]) if q10s is not None else None
    q50_ref = float(q50s[-1]) if q50s is not None else float(surv_means_raw[-1])
    q90_ref = float(q90s[-1]) if q90s is not None else float(surv_means_raw[-1])

    pass_vals: list[float] = []
    sh_vals: list[float] = []
    for i in range(n):
        h_i = int(hps[i])
        use_ref = (h_i < int(hps[-1]))
        pd_i, sh_i = _single_point_hp_calibrate(
            h_i,
            float(p_deaths_raw[i]),
            float(surv_means_raw[i]),
            q10=float(q10s[i]) if q10s is not None else None,
            q50=float(q50s[i]) if q50s is not None else None,
            q90=float(q90s[i]) if q90s is not None else None,
            s_ref_override=s_ref if use_ref else None,
            q10_ref_override=q10_ref if use_ref else None,
            q50_ref_override=q50_ref if use_ref else None,
            q90_ref_override=q90_ref if use_ref else None,
        )
        pass_vals.append(1.0 - pd_i)
        sh_vals.append(sh_i)

    pass_iso = _isotonic_nondecreasing(pass_vals)
    pd_iso = np.asarray([max(0.0, min(1.0, 1.0 - s)) for s in pass_iso], dtype=np.float32)
    sh_arr = np.asarray(sh_vals, dtype=np.float32)
    return pd_iso, sh_arr


def pure_hp_delta_enc_risk_delta(
    hp0: int,
    hp1: int,
    pd0: float,
    sh0: float,
    pd1: float,
    sh1: float,
) -> float:
    """Survival-truncation-free risk delta when ONLY HP changes (same deck/relics/potions).

    For pure healing (hp1 > hp0), surviving fights previously lethal at hp0 naturally have loss
    in [hp0, hp1), which increases conditional surv_mean_hp without making the player worse off.
    Accounting for the avoided death cost (100 - saved_loss) guarantees healing NEVER increases risk.
    """
    if hp1 == hp0:
        return composite_risk(pd1, sh1) - composite_risk(pd0, sh0)
    if hp1 > hp0:
        dp_saved = max(0.0, float(pd0) - float(pd1))
        saved_loss = min(max(0.0, float(hp1) - 1.0), 0.5 * (float(hp0) + float(hp1)))
        dr = -(100.0 - saved_loss) * dp_saved
        if sh1 < sh0:
            dr += (1.0 - float(pd1)) * (float(sh1) - float(sh0))
        return min(0.0, dr)
    # Pure HP loss (hp1 < hp0, e.g., event HP cost)
    dp_added = max(0.0, float(pd1) - float(pd0))
    lost_thresh = min(max(0.0, float(hp0) - 1.0), 0.5 * (float(hp0) + float(hp1)))
    dr = (100.0 - lost_thresh) * dp_added
    if sh1 > sh0:
        dr += (1.0 - float(pd1)) * (float(sh1) - float(sh0))
    return max(0.0, dr)


def severity_label(p_death: float, surv_mean_hp: float, cur_hp: int) -> str:
    if p_death >= 0.40:
        return "lethal"
    if p_death >= 0.15 or surv_mean_hp >= max(25.0, 0.45 * cur_hp):
        return "danger"
    if p_death >= 0.05 or surv_mean_hp >= 15.0:
        return "caution"
    return "safe"


def edit_deck(
    deck: list[list[Any]],
    add_cards: list[tuple[Any, ...]] | None = None,
    remove_cards: list[tuple[Any, ...]] | None = None,
) -> list[list[Any]]:
    """Apply virtual (+card / -card / upgrade) edits on canonical [[name, upg, ench, cnt], ...].

    Accepts 3-tuples (name, upg, cnt) or 4-tuples (name, upg, ench, cnt) to preserve enchantments.
    """
    items: list[tuple[str, int, str]] = []
    for cname, upg, ench, cnt in deck:
        for _ in range(int(cnt)):
            items.append((str(cname), int(upg), str(ench or "")))
    for spec in (remove_cards or []):
        if len(spec) >= 4:
            rc, ru, re_s, rcnt = str(spec[0]), int(spec[1]), str(spec[2] or ""), int(spec[3])
        else:
            rc, ru, re_s, rcnt = str(spec[0]), int(spec[1]), None, int(spec[2])
        for _ in range(rcnt):
            idx = None
            if re_s is not None:
                idx = next((i for i, x in enumerate(items) if x[0] == rc and x[1] == ru and x[2] == re_s), None)
            else:
                idx = next((i for i, x in enumerate(items) if x[0] == rc and x[1] == ru), None)
            if idx is not None:
                items.pop(idx)
    for spec in (add_cards or []):
        if len(spec) >= 4:
            ac, au, ae_s, acnt = str(spec[0]), int(spec[1]), str(spec[2] or ""), int(spec[3])
        else:
            ac, au, ae_s, acnt = str(spec[0]), int(spec[1]), "", int(spec[2])
        for _ in range(acnt):
            items.append((ac, au, ae_s))
    agg: dict[tuple[str, int, str], int] = defaultdict(int)
    for k in items:
        agg[k] += 1
    return [[c, u, e, n] for (c, u, e), n in sorted(agg.items())]


def upgrade_deck_card(
    deck: list[list[Any]],
    cname: str,
    upg: int = 0,
    ench: str | None = None,
) -> list[list[Any]]:
    """Upgrade one copy of cname (preserving its enchantment and supporting multi-upgrade cards)."""
    items: list[tuple[str, int, str]] = []
    for c, u, e, cnt in deck:
        for _ in range(int(cnt)):
            items.append((str(c), int(u), str(e or "")))
    idx: int | None = None
    if ench is not None:
        idx = next((i for i, x in enumerate(items) if x[0] == cname and x[1] == int(upg) and x[2] == str(ench)), None)
    else:
        idx = next((i for i, x in enumerate(items) if x[0] == cname and x[1] == int(upg)), None)
    if idx is not None:
        c0, u0, e0 = items.pop(idx)
        items.append((c0, u0 + 1, e0))
    agg: dict[tuple[str, int, str], int] = defaultdict(int)
    for k in items:
        agg[k] += 1
    return [[c, u, e, n] for (c, u, e), n in sorted(agg.items())]


# Verified STS2 v0.114.0 sustain relics (used identically across baseline 5D and hover preview!)
SUSTAIN_RELIC_WEIGHTS: dict[str, float] = {
    "BURNING_BLOOD": 10.0,
    "BLACK_BLOOD": 14.0,
    "BLOOD_VIAL": 5.0,
    "MEAT_ON_THE_BONE": 12.0,
    "MEAL_TICKET": 10.0,
    "BATH_TOWEL": 6.0,
    "REGAL_PILLOW": 6.0,
    "ETERNAL_FEATHER": 8.0,
    "BOOK_REPAIR_KNIFE": 6.0,
    "BOOK_OF_FIVE_RINGS": 6.0,
}

# Verified STS2 v0.114.0 upon-pickup relics whose state mutations can be simulated directly
# Covers 100% of purchasable Shop + Fake Merchant upon-pickup relics plus deterministic Ancient/Event pickup relics
UPON_PICKUP_SIM_RELICS: frozenset[str] = frozenset({
    "LEES_WAFFLE",
    "FAKE_LEES_WAFFLE",
    "MANGO",
    "FAKE_MANGO",
    "PEAR",
    "STRAWBERRY",
    "LOOMING_FRUIT",
    "NUTRITIOUS_OYSTER",
    "POTION_BELT",
    "DOLLYS_MIRROR",
    "WAR_PAINT",
    "WHETSTONE",
    "OLD_COIN",
    "GOLDEN_PEARL",
    "EMPTY_CAGE",
    "PRECISE_SCISSORS",
    "PRECARIOUS_SHEARS",
    "JEWELRY_BOX",
    "SAND_CASTLE",
    "YUMMY_COOKIE",
})


def compute_5d_scores(
    state: dict[str, Any],
    elites_metrics: list[dict[str, Any]],
    mech: dict[str, Any],
    act3_ref_pass: float,
    *,
    p_death_key: str = "p_death",
    surv_hp_key: str = "surv_mean_hp",
) -> dict[str, int]:
    """Single source of truth for 5D physical deck strength scores (4 dynamic dims; outs_ceiling added separately).

    Used identically by v2_analytics.evaluate_outs_synergy_and_5d (baseline) and
    IndependentRadarEngine.evaluate_counterfactuals (hover preview) so hovering an unchanged state
    produces zero spurious jumps.
    """
    active_elites = [e for e in elites_metrics if not e.get("is_last_elite", False)] or elites_metrics
    mean_el_loss = float(np.mean([float(e[surv_hp_key]) for e in active_elites])) if active_elites else 20.0
    mean_el_pd = float(np.mean([float(e[p_death_key]) for e in active_elites])) if active_elites else 0.15
    burst = int(round(max(0.0, min(100.0, 100.0 - mean_el_pd * 85.0 - mean_el_loss * 1.4 + min(12.0, mech["n_aoe"] * 6.0)))))
    t1 = int(round(max(0.0, min(100.0, 55.0 * mech["p_t1_block"] + 45.0 * (1.0 - mech["p_t1_brick2"]) - max(0, mech["cycle_turns"] - 4) * 5.0))))
    endgame = int(round(max(0.0, min(100.0, float(act3_ref_pass) * 100.0))))

    hp = max(1, int(state.get("hp", 80)))
    max_hp = max(1, int(state.get("max_hp", 80)))
    rel_names = {str(r[0]) for r in state.get("relics", [])}
    sust_bonus = min(30.0, sum(w for rn, w in SUSTAIN_RELIC_WEIGHTS.items() if rn in rel_names))
    pot_bonus = min(25.0, len(state.get("potions", [])) * 7.5)
    sustain = int(round(max(0.0, min(100.0, (hp / float(max_hp)) * 65.0 + pot_bonus + sust_bonus))))
    return {
        "burst_aoe": burst,
        "t1_stability": t1,
        "endgame_scaling": endgame,
        "sustain": sustain,
    }


def apply_upon_pickup_relic_state(
    state: dict[str, Any],
    rid: str,
    engine: "IndependentRadarEngine",
    price: int = 0,
    lang: str = "zh",
) -> tuple[dict[str, Any], str, bool]:
    """Simulate immediate upon-pickup state mutation for shop-eligible STS2 relics.

    Returns (virtual_state, note_str, was_simulated).
    """
    is_en = (normalize_lang(lang) == "en")
    vst = dict(state)
    # ObsEncoder.Items uses -1 for owned relics without a visible counter.
    vst["relics"] = sorted(list(state.get("relics", [])) + [[rid, -1]], key=lambda x: (x[0], x[1]))
    vst["gold"] = max(0, int(state.get("gold", 0)) - max(0, int(price)))
    cur_hp = max(1, int(state.get("hp", 80)))
    max_hp = max(1, int(state.get("max_hp", 80)))

    if rid == "LEES_WAFFLE":
        new_max = max_hp + 7
        vst["max_hp"] = new_max
        vst["hp"] = new_max
        heal_delta = new_max - cur_hp
        note = (
            f"Simulated pickup: +7 Max HP & full heal ({cur_hp}→{new_max}, +{heal_delta} HP)"
            if is_en
            else f"已模拟拾取：+7 最大生命并回满血（{cur_hp}→{new_max}，+{heal_delta} HP）"
        )
        return vst, note, True

    if rid == "FAKE_LEES_WAFFLE":
        heal_amt = max_hp // 10  # Creature.SetCurrentHpInternal truncates the decimal.
        new_hp = min(max_hp, cur_hp + heal_amt)
        vst["hp"] = new_hp
        note = (
            f"Simulated pickup: heal 10% Max HP ({cur_hp}→{new_hp}, +{new_hp - cur_hp} HP)"
            if is_en
            else f"已模拟拾取：回复 10% 最大生命（{cur_hp}→{new_hp}，+{new_hp - cur_hp} HP）"
        )
        return vst, note, True

    if rid in ("MANGO", "FAKE_MANGO", "PEAR", "STRAWBERRY", "LOOMING_FRUIT", "NUTRITIOUS_OYSTER"):
        gain = {
            "MANGO": 14,
            "FAKE_MANGO": 3,
            "PEAR": 10,
            "STRAWBERRY": 7,
            "LOOMING_FRUIT": 31,
            "NUTRITIOUS_OYSTER": 11,
        }[rid]
        vst["max_hp"] = max_hp + gain
        vst["hp"] = min(vst["max_hp"], cur_hp + gain)
        note = (
            f"Simulated pickup: +{gain} Max HP & +{gain} HP ({cur_hp}→{vst['hp']}/{vst['max_hp']})"
            if is_en
            else f"已模拟拾取：+{gain} 最大生命并即回 {gain} 血（{cur_hp}→{vst['hp']}/{vst['max_hp']}）"
        )
        return vst, note, True

    if rid == "POTION_BELT":
        new_slots = int(state.get("potion_slots", 2)) + 2
        vst["potion_slots"] = new_slots
        note = (
            f"Simulated pickup: +2 potion slots ({state.get('potion_slots', 2)}→{new_slots})"
            if is_en
            else f"已模拟拾取：+2 药水槽（{state.get('potion_slots', 2)}→{new_slots}）"
        )
        return vst, note, True

    if rid in ("OLD_COIN", "GOLDEN_PEARL"):
        g_gain = 300 if rid == "OLD_COIN" else 150
        vst["gold"] = max(0, int(state.get("gold", 0)) - max(0, int(price)) + g_gain)
        net_g = g_gain - max(0, int(price))
        note = (
            f"Simulated pickup: +{g_gain}G (net {net_g:+d}G)"
            if is_en
            else f"已模拟拾取：立即 +{g_gain}G（扣成本净 {net_g:+d}G）"
        )
        return vst, note, True

    if rid == "JEWELRY_BOX":
        vst["deck"] = edit_deck(state["deck"], add_cards=[("APOTHEOSIS", 0, 1)])
        ap_lbl = engine.card_label("APOTHEOSIS", 0, lang=lang)
        note = (
            f"Simulated pickup: add [{ap_lbl}] to deck"
            if is_en
            else f"已模拟拾取：向牌库加入 [{ap_lbl}]"
        )
        return vst, note, True

    if rid in ("EMPTY_CAGE", "PRECISE_SCISSORS", "PRECARIOUS_SHEARS"):
        n_rem = 1 if rid == "PRECISE_SCISSORS" else 2
        deck_cur = [list(x) for x in state.get("deck", [])]
        removed_names: list[str] = []
        tmp_st = dict(vst)
        for _ in range(n_rem):
            tmp_st["deck"] = deck_cur
            rc = engine.pick_best_default_removal(tmp_st)
            if rc is None:
                break
            deck_cur = edit_deck(deck_cur, remove_cards=[(*rc, 1)])
            removed_names.append(engine.card_label(rc[0], rc[1], lang=lang))
        vst["deck"] = deck_cur
        if rid == "PRECARIOUS_SHEARS":
            loss = 16 - int(any(r[0] == "TUNGSTEN_ROD" for r in state.get("relics", [])))
            if cur_hp <= loss:
                # A resurrection or another hook would need a separate branch. Never
                # manufacture a surviving 1 HP input for a potentially lethal action.
                return dict(state), ("Potentially lethal" if is_en else "可能致死，未估算后续战力"), False
            vst["hp"] = cur_hp - loss
        joined = ", ".join(removed_names) if removed_names else "-"
        if rid == "PRECARIOUS_SHEARS":
            note = (
                f"Removal example: {len(removed_names)} ({joined}) & -{loss} HP ({cur_hp}→{vst['hp']})"
                if is_en
                else f"删牌示例：移除 {len(removed_names)} 张（{joined}）并失去 {loss} 血（{cur_hp}→{vst['hp']}）"
            )
        else:
            note = (
                f"Removal example: {len(removed_names)} ({joined})"
                if is_en
                else f"删牌示例：移除 {len(removed_names)} 张（{joined}）"
            )
        return vst, note, True

    if rid in ("SAND_CASTLE", "YUMMY_COOKIE", "WAR_PAINT", "WHETSTONE"):
        n_up = {"SAND_CASTLE": 6, "YUMMY_COOKIE": 4}.get(rid, 2)
        wanted = {"WAR_PAINT": "Skill", "WHETSTONE": "Attack"}.get(rid)
        # One public example, never inspect the actual noncombat RNG. A single
        # physical copy may be selected at most once even if it can upgrade again.
        cands_all: list[tuple[int, str, int, str]] = []
        for cname, upg, ench, cnt in state.get("deck", []):
            cn = str(cname)
            if int(upg) >= engine.max_upgrade_level.get(cn, 0):
                continue
            meta = engine.builder.card_meta_by_name.get(cn, {})
            if wanted and meta.get("type") != wanted:
                continue
            is_basic = cn.startswith(("STRIKE_", "DEFEND_"))
            rar = str(meta.get("rarity", "")).upper()
            prio = 20 if is_basic else (0 if rar == "RARE" else (5 if rar == "UNCOMMON" else 10))
            for _ in range(min(n_up, int(cnt))):
                cands_all.append((prio, cn, int(upg), str(ench or "")))
        cands_all.sort(key=lambda x: (x[0], x[1]))
        chosen_u = cands_all[:n_up]
        deck_cur = [list(x) for x in state.get("deck", [])]
        for _, cn, u, en in chosen_u:
            deck_cur = upgrade_deck_card(deck_cur, cn, upg=u, ench=en)
        vst["deck"] = deck_cur
        names = ", ".join(engine.card_label(cn, u + 1, lang=lang) for _, cn, u, _ in chosen_u)
        mode = ("Selected" if is_en else "自选") if rid == "YUMMY_COOKIE" else ("Random" if is_en else "随机")
        note = (
            f"{mode} upgrade example ({len(chosen_u)}): {names or '-'}"
            if is_en
            else f"{mode}升级示例（{len(chosen_u)} 张）：{names or '-'}"
        )
        return vst, note, True

    if rid == "DOLLYS_MIRROR":
        # Pick highest-priority non-basic card in deck to duplicate (Rare/Power/upgraded first)
        best_choice: tuple[int, str, int, str] | None = None
        for cname, upg, ench, _ in state.get("deck", []):
            cn = str(cname)
            meta = engine.builder.card_meta_by_name.get(cn, {})
            rar = str(meta.get("rarity", "")).upper()
            ctp = str(meta.get("type", "")).upper()
            if ctp == "QUEST":
                continue
            prio = (0 if rar == "RARE" else (1 if rar == "UNCOMMON" else 2)) * 10
            if rar == "BASIC" or cn in engine.curse_cards:
                prio += 30 if rar == "BASIC" else 60
            if int(upg) >= 1:
                prio -= 4
            if ctp == "POWER":
                prio -= 2
            cand = (prio, cn, int(upg), str(ench or ""))
            if best_choice is None or cand < best_choice:
                best_choice = cand
        if best_choice is not None:
            _, bc, bu, be = best_choice
            vst["deck"] = edit_deck(state["deck"], add_cards=[(bc, bu, be, 1)])
            clbl = engine.card_label(bc, bu, lang=lang)
            note = (
                f"Copy example: [{clbl}]"
                if is_en
                else f"复制示例：[{clbl}]"
            )
            return vst, note, True
        return vst, ("No eligible card" if is_en else "没有可复制的牌"), True

    return vst, "", False


class IndependentRadarEngine:
    """Self-contained independent RadarNet inference engine (single model or multi-seed ensemble)."""

    def __init__(
        self,
        ckpt_paths: list[str | Path],
        vocab_json: str | Path,
        catalog_json: str | Path,
        loc_json: str | Path | None = None,
        device: str = "cpu",
        num_threads: int = 4,
        use_bf16_batch: bool = True,
    ):
        self.device = torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(num_threads)
        self.use_bf16_batch = use_bf16_batch and (self.device.type == "cuda" and torch.cuda.is_bf16_supported())

        # Peek checkpoint static dimensions so feature builder matches v2.1 (48/24/20) or legacy v2.0 (28/0/0)
        loaded_cks: list[tuple[str | Path, dict[str, Any]]] = []
        c_sdim, r_sdim, p_sdim = 28, 0, 0
        for p in ckpt_paths:
            ck = torch.load(str(p), map_location=self.device, weights_only=False)
            loaded_cks.append((p, ck))
            mcfg = ck.get("model_config") or {}
            c_sdim = max(c_sdim, int(mcfg.get("card_static_dim", 28) or 28))
            r_sdim = max(r_sdim, int(mcfg.get("relic_static_dim", 0) or 0))
            p_sdim = max(p_sdim, int(mcfg.get("potion_static_dim", 0) or 0))

        self.builder = RadarFeatureBuilder(
            vocab_json,
            catalog_json,
            card_static_dim=c_sdim,
            relic_static_dim=r_sdim,
            potion_static_dim=p_sdim,
        )

        # Load official English display titles from fair-localization-eng.json if present
        self.card_titles: dict[str, str] = {}
        self.potion_titles: dict[str, str] = {}
        self.relic_titles: dict[str, str] = {}
        self.encounter_titles: dict[str, str] = {}
        self.monster_titles: dict[str, str] = {}
        self.act_titles: dict[str, str] = {}
        # Live game native localization tables synced via TCP op "sync_loc"
        self.native_game_lang: str = ""
        self.native_loc: dict[str, dict[str, str]] = {
            "cards": {},
            "potions": {},
            "relics": {},
            "encounters": {},
            "monsters": {},
            "acts": {},
        }
        if loc_json and Path(loc_json).is_file():
            raw_loc = json.loads(Path(loc_json).read_text(encoding="utf-8"))
            tables = raw_loc.get("tables", {}) if isinstance(raw_loc, dict) else {}

            def _extract_suffix(tbl_name: str, suffix: str) -> dict[str, str]:
                out_map: dict[str, str] = {}
                tbl = tables.get(tbl_name, {})
                if isinstance(tbl, dict):
                    for k, val in tbl.items():
                        if isinstance(k, str) and k.endswith(suffix) and "." not in k[: -len(suffix)] and isinstance(val, str):
                            out_map[k[: -len(suffix)]] = val
                return out_map

            self.card_titles = _extract_suffix("cards", ".title")
            if not self.card_titles:
                cards_loc = raw_loc.get("cards", raw_loc.get("card", {}))
                if isinstance(cards_loc, dict):
                    for cid, val in cards_loc.items():
                        if isinstance(val, dict) and "title" in val:
                            self.card_titles[str(cid)] = str(val["title"])
                        elif isinstance(val, str):
                            self.card_titles[str(cid)] = val
            self.potion_titles = _extract_suffix("potions", ".title")
            self.relic_titles = _extract_suffix("relics", ".title")
            self.encounter_titles = _extract_suffix("encounters", ".title")
            self.monster_titles = _extract_suffix("monsters", ".name")
            self.act_titles = _extract_suffix("acts", ".title")

        # Build per-character collectible singleplayer pools directly from catalog.json
        raw_cat = json.loads(Path(catalog_json).read_text(encoding="utf-8"))["categories"]
        cat_cards = raw_cat["card"]
        id_to_card = {v: k for k, v in self.builder.card_to_id.items()}
        self.char_pools: dict[str, list[str]] = defaultdict(list)
        self.upgradable_cards: set[str] = set()
        self.max_upgrade_level: dict[str, int] = {}
        self.strictly_dominant_upgrades: set[str] = set()
        self.upgrade_cost_drop: dict[str, int] = {}
        self.unremovable_cards: set[str] = set()
        self.curse_cards: set[str] = set()
        # No unconditional upgrade is proven for every relic, deck and encounter.
        # In particular, removing Exhaust can lose Feel No Pain triggers. Keep the
        # allowlist empty until a specific dominance proof covers those interactions.
        for cid_str, levels in cat_cards.items():
            if not levels:
                continue
            lv0 = levels[0]
            cname = id_to_card.get(int(cid_str))
            if not cname:
                continue
            kws = lv0.get("keywords") or []
            if "Eternal" in kws:
                self.unremovable_cards.add(cname)
            if lv0.get("type") == "Curse":
                self.curse_cards.add(cname)
            max_ulv = int(lv0.get("max_upgrade_level", 0) or 0)
            if max_ulv >= 1:
                self.upgradable_cards.add(cname)
                self.max_upgrade_level[cname] = max_ulv
                if len(levels) >= 2:
                    lv1 = levels[1]
                    c0 = int(lv0.get("energy_cost", 0))
                    c1 = int(lv1.get("energy_cost", 0))
                    if c0 >= 0 and c1 >= 0 and c1 < c0:
                        self.upgrade_cost_drop[cname] = c0 - c1
            pool = str(lv0.get("pool", ""))
            if (
                pool.endswith("_CARD_POOL")
                and lv0.get("multiplayer_constraint", "None") in ("None", "SingleplayerOnly")
                and lv0.get("rarity") in ("Common", "Uncommon", "Rare")
            ):
                char_nm = pool[: -len("_CARD_POOL")]
                self.char_pools[char_nm].append(cname)
        for ch in self.char_pools:
            self.char_pools[ch].sort()

        # Build per-character legal potion pools (shared + class-specific collectible potions)
        cat_pots = raw_cat.get("potion", {})
        id_to_pot = {v: k for k, v in self.builder.potion_to_id.items()}
        shared_pots: list[str] = []
        class_pots: dict[str, list[str]] = defaultdict(list)
        for pid_str, info in cat_pots.items():
            d = info[0] if isinstance(info, list) else info
            pname = id_to_pot.get(int(pid_str))
            if not pname or pname == "DEPRECATED_POTION":
                continue
            pool = str(d.get("pool", ""))
            rar = str(d.get("rarity", ""))
            usage = str(d.get("usage", ""))
            if rar not in ("Common", "Uncommon", "Rare") or usage not in ("CombatOnly", "Automatic", "AnyTime"):
                continue
            if pool == "SHARED_POTION_POOL":
                shared_pots.append(pname)
            elif pool.endswith("_POTION_POOL"):
                class_pots[pool[: -len("_POTION_POOL")]].append(pname)
        self.char_potion_pools: dict[str, list[str]] = {}
        for ch in set(list(self.char_pools.keys()) + list(class_pots.keys()) + ["IRONCLAD"]):
            self.char_potion_pools[ch] = sorted(set(shared_pots + class_pots.get(ch, [])))

        # Load one or more independent RadarNet checkpoints (v1.x, v2.0 36-enc/6-head, OR v2.1 36-enc/7-head)
        self.models: list[Any] = []
        self.ckpt_meta: list[dict[str, Any]] = []
        self.encounters: list[str] = list(ENCOUNTERS_24)
        self.enc_to_idx: dict[str, int] = dict(ENCOUNTER_TO_IDX)
        self.hard_normals_by_act: dict[str, list[str]] = {}
        self.character: str = "IRONCLAD"
        for p, ck in loaded_cks:
            m = load_radar_model_from_ckpt(ck, self.device)
            cfg = m.cfg
            self.models.append(m)
            if ck.get("encounters") and len(ck["encounters"]) == cfg.n_encounters:
                self.encounters = list(ck["encounters"])
                self.enc_to_idx = {e: i for i, e in enumerate(self.encounters)}
            if ck.get("hard_normals_by_act"):
                self.hard_normals_by_act = {str(k): list(v) for k, v in ck["hard_normals_by_act"].items()}
            if ck.get("character"):
                self.character = str(ck["character"]).upper()
            self.ckpt_meta.append({
                "path": str(p),
                "version": ck.get("version", "radarnet_v1"),
                "character": self.character,
                "n_encounters": cfg.n_encounters,
                "n_outputs": cfg.n_outputs,
                "n_params": ck.get("n_params", 0),
                "rollout_policy": ck.get("rollout_policy", "unknown"),
                "death_temp": ck.get("death_temp", 1.0),
            })
        assert len(self.models) >= 1, "At least one RadarNet checkpoint is required"
        self.is_aplus_calibrated = any(
            any(tag in str(m.get("version", "")).lower() for tag in ("v1.2", "v2.0", "v20", "v2.1", "v21", "v2.2", "v22", "v2.3", "v23", "aplus"))
            for m in self.ckpt_meta
        )
        self.has_quantiles = all(m.cfg.n_outputs >= 6 for m in self.models)
        self.has_exp_rem_hp = all(m.cfg.n_outputs >= 7 for m in self.models)
        self.has_potion_policy = all(int(getattr(m.cfg, "n_potion_policies", 0) or 0) >= 3 for m in self.models)

        # Auto-load companion ArrivalHPHead (prefer v2.3/v2.1 -> unversioned -> v2.0; supports unclipped_residual & dual-mode h_final_dim)
        self.arrival_head: ArrivalHPHead | None = None
        self.arrival_version: str | None = None
        if ckpt_paths:
            mdir = Path(ckpt_paths[0]).parent
            for cand_name in (
                f"ArrivalHPHead_v23_{self.character}.pt",
                f"ArrivalHPHead_v21_{self.character}.pt",
                f"ArrivalHPHead_{self.character}.pt",
                f"ArrivalHPHead_v20_{self.character}.pt",
            ):
                ap = mdir / cand_name
                if ap.is_file():
                    try:
                        ack = torch.load(str(ap), map_location=self.device, weights_only=False)
                        ah = ArrivalHPHead(
                            in_dim=int(ack.get("in_dim", 44)),
                            hidden=int(ack.get("hidden", 128)),
                            dropout=0.0,
                            unclipped_residual=bool(ack.get("unclipped_residual", False)),
                            h_final_dim=int(ack.get("h_final_dim", 0) or 0),
                        ).to(self.device).eval()
                        ah.load_state_dict(ack["model_state_dict"])
                        self.arrival_head = ah
                        self.arrival_version = ack.get("version")
                        break
                    except Exception as exc:
                        print(f"[SpireLens] Warning: failed to load {ap.name}: {type(exc).__name__}: {exc}", flush=True)

        # Simple LRU-like caches for Wishlist and Act-3 potion-pool scan on unchanged state
        self._wishlist_cache_key: str = ""
        self._wishlist_cache_val: dict[str, Any] | None = None
        self._pot_scan_cache_key: str = ""
        self._pot_scan_cache_val: list[dict[str, Any]] | None = None

    def update_native_loc(self, game_lang: str, payload: dict[str, Any]) -> dict[str, int]:
        """Store official live game localization tables pushed by SpireLens Mod on handshake."""
        self.native_game_lang = str(game_lang or "").strip().lower()
        counts: dict[str, int] = {}
        for cat in ("cards", "potions", "relics", "encounters", "monsters", "acts"):
            raw = payload.get(cat)
            if isinstance(raw, dict):
                cleaned = {
                    str(k): str(v).strip()
                    for k, v in raw.items()
                    if isinstance(k, str) and isinstance(v, str) and v.strip()
                }
                self.native_loc[cat] = cleaned
                counts[cat] = len(cleaned)
            else:
                counts[cat] = len(self.native_loc[cat])
        self.clear_caches()
        return counts

    def clear_caches(self) -> None:
        """Invalidate derived results at language and game boundaries."""
        self._wishlist_cache_key = ""
        self._wishlist_cache_val = None
        self._pot_scan_cache_key = ""
        self._pot_scan_cache_val = None

    def _native_matches_zh(self) -> bool:
        return self.native_game_lang.startswith("zh")

    def _lookup_title(self, cat: str, key: str, en_map: dict[str, str], lang: str = "zh") -> str:
        l = normalize_lang(lang)
        nat = self.native_loc.get(cat, {})
        if l == "en":
            val = en_map.get(key) or (nat.get(key) if self.native_game_lang.startswith("en") else "")
            if val:
                return val
        else:
            if self._native_matches_zh() and key in nat:
                return nat[key]
            val = nat.get(key) or en_map.get(key)
            if val:
                return val
        return key.replace("_", " ").title()

    def potion_label(self, pid: str, lang: str = "zh") -> str:
        return self._lookup_title("potions", pid, self.potion_titles, lang=lang)

    def relic_label(self, rid: str, lang: str = "zh") -> str:
        return self._lookup_title("relics", rid, self.relic_titles, lang=lang)

    def monster_label(self, mid: str, lang: str = "zh") -> str:
        return self._lookup_title("monsters", mid, self.monster_titles, lang=lang)

    def card_label(self, cid: str, upg: int = 0, lang: str = "zh") -> str:
        t = self._lookup_title("cards", cid, self.card_titles, lang=lang)
        if upg > 1:
            return f"{t}+{upg}"
        return f"{t}+" if upg == 1 else t

    def act_label(self, act_nm: str, lang: str = "zh") -> str:
        l = normalize_lang(lang)
        if l == "en":
            en_title = self.act_titles.get(act_nm)
            if en_title and act_nm in ACT_NUM_EN:
                return f"{ACT_NUM_EN[act_nm]} · {en_title}"
            return ACT_EN.get(act_nm, act_nm.replace("_", " ").title())
        if self._native_matches_zh() and act_nm in self.native_loc["acts"]:
            zh_title = self.native_loc["acts"][act_nm]
            prefix = ACT_NUM_ZH.get(act_nm, "")
            return f"{prefix} · {zh_title}" if prefix else zh_title
        return ACT_ZH.get(act_nm, act_nm)

    def enc_label(self, enc_id: str, lang: str = "zh") -> str:
        l = normalize_lang(lang)
        is_elite = enc_id.endswith("_ELITE")
        is_boss = enc_id.endswith("_BOSS")
        if l == "en":
            base = self.encounter_titles.get(enc_id) or enc_id.replace("_ELITE", "").replace("_BOSS", "").replace("_", " ").title()
            if is_elite:
                return f"{base} (Elite)"
            if is_boss:
                return f"{base} (Boss)"
            return base
        if self._native_matches_zh() and enc_id in self.native_loc["encounters"]:
            base = self.native_loc["encounters"][enc_id]
            if is_elite:
                return f"{base} (精英)"
            if is_boss:
                return f"{base} (Boss)"
            return base
        return ENCOUNTER_ZH.get(enc_id, self.encounter_titles.get(enc_id, enc_id))

    @torch.inference_mode()
    def predict_states(self, state_dicts: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        """Run batched forward pass across loaded RadarNet(s) returning averaged [B, E] arrays."""
        memo = _frame_rows.get()
        # Do not let deduplication change the autocast threshold or feed BF16
        # predictions into an FP32 sweep.
        if memo is None or not state_dicts or (self.use_bf16_batch and len(state_dicts) >= 16):
            return self._forward_states(state_dicts)
        keys = [(id(self), state_key(st)) for st in state_dicts]
        missing = {k: st for k, st in zip(keys, state_dicts) if k not in memo}
        if missing:
            raw = self._forward_states(list(missing.values()))
            for i, key in enumerate(missing):
                memo[key] = {name: values[i] for name, values in raw.items()}
        return {name: np.stack([memo[k][name] for k in keys]) for name in memo[keys[0]]}

    @torch.inference_mode()
    def _forward_states(self, state_dicts: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        enc_list = [self.builder.encode_state(s) for s in state_dicts]
        batch = collate_radar_batch(enc_list)
        if self.device.type != "cpu":
            batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

        use_amp = self.use_bf16_batch and (len(state_dicts) >= 16)
        acc: dict[str, np.ndarray] = {}
        dev_type = "cuda" if self.device.type == "cuda" else "cpu"
        out_keys = (
            ("p_death", "surv_mean_hp", "surv_p10_hp", "surv_p50_hp", "surv_p90_hp", "mean_pots", "exp_rem_hp_frac", "uncond_rem_hp_frac")
            if self.has_exp_rem_hp
            else (
                ("p_death", "surv_mean_hp", "surv_p10_hp", "surv_p50_hp", "surv_p90_hp", "mean_pots")
                if self.has_quantiles
                else ("p_death", "surv_mean_hp", "surv_p90_hp", "mean_pots")
            )
        )
        with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=use_amp):
            for m in self.models:
                out = m(batch)
                for k in out_keys:
                    if k in out:
                        arr = out[k].float().cpu().numpy()
                        acc[k] = arr if k not in acc else (acc[k] + arr)
        n = float(len(self.models))
        return {k: v / n for k, v in acc.items()}

    def _calibrate_per_row_hp_preds(self, preds: dict[str, np.ndarray], row_hps: list[int], row_max_hps: list[int] | None = None) -> dict[str, np.ndarray]:
        """Apply single-point physical survival-truncation calibration using each row's own HP."""
        B, E = preds["p_death"].shape
        pd_out = preds["p_death"].copy()
        sh_out = preds["surv_mean_hp"].copy()
        has_q10 = "surv_p10_hp" in preds
        has_q50 = "surv_p50_hp" in preds
        has_q90 = "surv_p90_hp" in preds
        for r in range(B):
            hp_r = max(1, int(row_hps[r]))
            for ei in range(E):
                pd_c, sh_c = _single_point_hp_calibrate(
                    hp_r,
                    float(preds["p_death"][r, ei]),
                    float(preds["surv_mean_hp"][r, ei]),
                    q10=float(preds["surv_p10_hp"][r, ei]) if has_q10 else None,
                    q50=float(preds["surv_p50_hp"][r, ei]) if has_q50 else None,
                    q90=float(preds["surv_p90_hp"][r, ei]) if has_q90 else None,
                )
                pd_out[r, ei] = pd_c
                sh_out[r, ei] = sh_c
        out = {k: v.copy() for k, v in preds.items()}
        out["p_death"] = pd_out
        out["surv_mean_hp"] = sh_out
        for qk in ("surv_p10_hp", "surv_p50_hp", "surv_p90_hp"):
            if qk in out:
                for r in range(B):
                    h_cap = max(0.0, float(max(1, int(row_hps[r]))) - 1.0)
                    out[qk][r] = np.minimum(out[qk][r], h_cap)
        if "exp_rem_hp_frac" in out:
            if row_max_hps is None:
                raise ValueError("The remaining-HP head requires each row's maximum HP")
            if len(row_max_hps) != B or len(row_hps) != B:
                raise ValueError("HP limits must match prediction rows")
            cap = np.clip(np.asarray(row_hps, dtype=np.float32) /
                          np.maximum(1, np.asarray(row_max_hps, dtype=np.float32)), 0, 1)
            out["exp_rem_hp_frac"] = np.clip(out["exp_rem_hp_frac"], 0.0, cap[:, None])
            if "uncond_rem_hp_frac" in out:
                out["uncond_rem_hp_frac"] = out["exp_rem_hp_frac"].copy()
        return out

    def _calibrate_same_hp_preds(self, preds: dict[str, np.ndarray], hp: int, max_hp: int | None = None) -> dict[str, np.ndarray]:
        """Apply single-point physical survival-truncation calibration identically across all rows at fixed HP."""
        B = preds["p_death"].shape[0]
        return self._calibrate_per_row_hp_preds(preds, [int(hp)] * B, [max_hp] * B if max_hp is not None else None)

    def predict_hp_sweep(
        self,
        base_state: dict[str, Any],
        hps: list[int],
        extra_max_hp: bool = True,
    ) -> dict[str, np.ndarray]:
        """Batch-predict base_state across multiple HP checkpoints with exact physical truncation + PAVA monotonicity.

        Guarantees that for every encounter e and any hp_a <= hp_b:
          p_death(hp_a, e) >= p_death(hp_b, e)  <=>  pass_rate(hp_a, e) <= pass_rate(hp_b, e),
        and equal HPs always produce strictly identical predictions.
        """
        max_hp = max(1, int(base_state.get("max_hp", 80)))
        clipped = [max(1, min(max_hp, int(h))) for h in hps]
        # Never let optional rest/door nodes vote in the four-anchor PAVA.
        # Separate fixed-size anchor inference also avoids batch-size rounding drift.
        anchors = {max(1, min(max_hp, int(base_state.get("hp", max_hp)))),
                   max(1, round(.60 * max_hp)), max(1, round(.80 * max_hp)), max_hp}
        unique_hps = sorted(anchors if extra_max_hp else set(clipped))
        if not unique_hps:
            raise ValueError("Supply at least one HP checkpoint")
        states = []
        for hv in unique_hps:
            st = dict(base_state)
            st["hp"] = hv
            states.append(st)
        raw = self.predict_states(states)
        E = raw["p_death"].shape[1]
        U = len(unique_hps)

        pd_cal = np.empty((U, E), dtype=np.float32)
        sh_cal = np.empty((U, E), dtype=np.float32)
        rem_raw = raw.get("exp_rem_hp_frac")
        rem_cal = np.empty((U, E), dtype=np.float32) if rem_raw is not None else None
        q10_raw = raw.get("surv_p10_hp")
        q50_raw = raw.get("surv_p50_hp")
        q90_raw = raw.get("surv_p90_hp")
        for ei in range(E):
            pd_c, sh_c = calibrate_hp_curve(
                unique_hps,
                raw["p_death"][:, ei],
                raw["surv_mean_hp"][:, ei],
                q10s=q10_raw[:, ei] if q10_raw is not None else None,
                q50s=q50_raw[:, ei] if q50_raw is not None else None,
                q90s=q90_raw[:, ei] if q90_raw is not None else None,
            )
            pd_cal[:, ei] = pd_c
            sh_cal[:, ei] = sh_c
            if rem_cal is not None and rem_raw is not None:
                # 7th head E[hp_end]/max_hp is physically non-decreasing in starting HP and bounded by hp/max_hp
                capped = [
                    max(0.0, min(float(unique_hps[ui]) / float(max_hp), float(rem_raw[ui, ei])))
                    for ui in range(U)
                ]
                rem_cal[:, ei] = np.asarray(_isotonic_nondecreasing(capped), dtype=np.float32)

        calibrated = dict(raw, p_death=pd_cal, surv_mean_hp=sh_cal)
        if rem_cal is not None:
            calibrated["exp_rem_hp_frac"] = rem_cal
            if "uncond_rem_hp_frac" in calibrated:
                calibrated["uncond_rem_hp_frac"] = rem_cal.copy()
        # Project extra checkpoints within each interval. Neither endpoint can move.
        extra = sorted(set(clipped) - set(unique_hps))
        if extra:
            more = self.predict_states([dict(base_state, hp=h) for h in extra])
            extra_cal = {k: v.copy() for k, v in more.items()}
            for ei in range(E):
                for j, h in enumerate(extra):
                    pd, sh = _single_point_hp_calibrate(
                        h, more["p_death"][j, ei], more["surv_mean_hp"][j, ei],
                        q90=more["surv_p90_hp"][j, ei],
                        s_ref_override=1.0 - float(raw["p_death"][-1, ei]),
                        q10_ref_override=q10_raw[-1, ei] if q10_raw is not None else None,
                        q50_ref_override=raw.get("surv_p50_hp", raw["surv_mean_hp"])[-1, ei],
                        q90_ref_override=raw["surv_p90_hp"][-1, ei])
                    extra_cal["p_death"][j, ei] = pd
                    extra_cal["surv_mean_hp"][j, ei] = sh
                left = 0
                for i, upper in enumerate(unique_hps):
                    right = left
                    while right < len(extra) and extra[right] < upper:
                        right += 1
                    if right == left:
                        continue
                    for key in ("p_death", "exp_rem_hp_frac"):
                        if key not in more:
                            continue
                        vals = extra_cal[key][left:right, ei]
                        anchors_y = calibrated[key][:, ei]
                        if key == "p_death":
                            vals[:] = 1 - np.clip(_isotonic_nondecreasing((1 - vals).tolist()),
                                                  1 - anchors_y[i-1] if i else 0, 1 - anchors_y[i])
                        else:
                            cap = np.asarray(extra[left:right]) / max_hp
                            vals[:] = np.clip(_isotonic_nondecreasing(np.clip(vals, 0, cap).tolist()),
                                              anchors_y[i-1] if i else 0, anchors_y[i])
                            if "uncond_rem_hp_frac" in extra_cal:
                                extra_cal["uncond_rem_hp_frac"][left:right, ei] = vals
                    left = right
            calibrated = {k: np.concatenate((v, extra_cal[k])) for k, v in calibrated.items()}
            raw = {k: np.concatenate((v, more[k])) for k, v in raw.items()}
        hp_to_u = {hv: ui for ui, hv in enumerate(unique_hps + extra)}
        rows = [hp_to_u[hv] for hv in clipped]
        out = HpSweep(calibrated, raw).select(rows)
        for k in ("surv_p10_hp", "surv_p50_hp", "surv_p90_hp"):
            if k in out:
                out[k] = np.minimum(out[k], np.asarray(clipped, dtype=np.float32)[:, None] - 1)
        return out

    @torch.inference_mode()
    def predict_arrival_hp_batch(
        self,
        state: dict[str, Any],
        dag_feats_list: list[dict[str, Any]],
        precomputed_preds: dict[str, np.ndarray] | None = None,
        pred_row: int = 0,
        h_final_0: np.ndarray | None = None,
    ) -> list[dict[str, float]] | None:
        """Batch-predict calibrated (door_hp, wipe_prob) across multiple map branches with 0 redundant RadarNet passes.

        When ArrivalHPHead v2.3 is loaded with h_final_dim > 0 and Slot 1 + Slot 3 provide h_final_0, automatically
        runs Whitebox Fusion mode (has_h_final=1.0); seamlessly falls back to Pure-Coach mode (has_h_final=0.0) otherwise.
        """
        if self.arrival_head is None or not dag_feats_list:
            return None
        enc = self.builder.encode_state(state)
        if isinstance(precomputed_preds, HpSweep):
            precomputed_preds = precomputed_preds.raw
        preds = precomputed_preds if precomputed_preds is not None else self.predict_states([state])
        feats = [
            arrival_features(state, enc, dag, self.enc_to_idx, self.hard_normals_by_act,
                             preds["p_death"][pred_row], preds["surv_mean_hp"][pred_row])
            for dag in dag_feats_list
        ]
        x = torch.from_numpy(np.stack(feats, axis=0)).to(self.device)
        hf_dim = int(getattr(self.arrival_head, "h_final_dim", 0) or 0)
        used_h = False
        if hf_dim > 0 and isinstance(h_final_0, np.ndarray) and h_final_0.reshape(-1).shape[0] == hf_dim:
            hf_t = torch.from_numpy(np.ascontiguousarray(h_final_0.reshape(1, hf_dim), dtype=np.float32)).to(self.device)
            if bool(torch.isfinite(hf_t).all().item()):
                out = self.arrival_head(x, h_final=hf_t, has_h_final=1.0)
                used_h = True
            else:
                out = self.arrival_head(x, h_final=None, has_h_final=0.0)
        else:
            out = self.arrival_head(x)
        max_hp = max(1.0, float(state.get("max_hp", 80)))
        unclipped = bool(getattr(self.arrival_head, "unclipped_residual", False))
        dh_arr = out["door_hp_frac"].float().cpu().numpy()
        wp_arr = out["wipe_prob"].float().cpu().numpy()
        return [
            {
                "door_hp": max(1.0, float(dh_arr[i]) * max_hp) if unclipped else max(1.0, min(max_hp, float(dh_arr[i]) * max_hp)),
                "wipe_prob": max(0.0, min(1.0, float(wp_arr[i]))),
                "has_h_final": 1.0 if used_h else 0.0,
            }
            for i in range(len(dag_feats_list))
        ]

    @torch.inference_mode()
    def predict_arrival_hp(
        self,
        state: dict[str, Any],
        dag_feats: dict[str, Any],
        precomputed_preds: dict[str, np.ndarray] | None = None,
        pred_row: int = 0,
        h_final_0: np.ndarray | None = None,
    ) -> dict[str, float] | None:
        """Predict calibrated (door_hp, wipe_prob) using loaded ArrivalHPHead_<CHAR>.pt if available."""
        res = self.predict_arrival_hp_batch(
            state, [dag_feats], precomputed_preds=precomputed_preds, pred_row=pred_row, h_final_0=h_final_0
        )
        return res[0] if res else None

    def _active_weights(self, state: dict[str, Any]) -> tuple[list[str], dict[str, float]]:
        """Build act-aware encounter weights (emphasizing current-act Elites + visible Act Boss).

        Honors STS2 public no-consecutive-elite rule: if `last_elite_encounter` is in the current
        act's elite pool, zero its weight for the upcoming elite and split equally across the other two.
        """
        act_nm = str(state.get("act_name", "OVERGROWTH"))
        if act_nm not in ACT_ENCOUNTERS:
            act_nm = "OVERGROWTH"
        elites = ACT_ENCOUNTERS[act_nm]["elites"]
        bosses = ACT_ENCOUNTERS[act_nm]["bosses"]
        vis_boss = str(state.get("boss_encounter", ""))
        vis_boss2 = str(state.get("second_boss_encounter", ""))
        last_elite = str(state.get("last_elite_encounter", ""))
        act_floor = int(state.get("act_floor", 1))

        # Early/mid act: Elites matter heavily (60% elites, 40% boss); Late act: Boss dominates (35% elites, 65% boss)
        w_el_tot = 0.35 if act_floor >= 12 else 0.60
        w_bo_tot = 1.0 - w_el_tot

        weights: dict[str, float] = {}
        elig_elites = [e for e in elites if e != last_elite] if (last_elite in elites and len(elites) > 1) else list(elites)
        for e in elites:
            weights[e] = (w_el_tot / len(elig_elites)) if e in elig_elites else 0.0

        known_bosses = [b for b in bosses if b in (vis_boss, vis_boss2)]
        if known_bosses:
            for b in bosses:
                weights[b] = (w_bo_tot / len(known_bosses)) if b in known_bosses else 0.0
        else:
            for b in bosses:
                weights[b] = w_bo_tot / len(bosses)

        return elites + bosses, weights

    def weighted_risk_for_row(self, preds: dict[str, np.ndarray], row_i: int, weights: dict[str, float]) -> float:
        tot = 0.0
        for en, w in weights.items():
            if w <= 0.0:
                continue
            ei = ENCOUNTER_TO_IDX[en]
            tot += w * composite_risk(float(preds["p_death"][row_i, ei]), float(preds["surv_mean_hp"][row_i, ei]))
        return float(tot)

    def evaluate_radar(
        self,
        state: dict[str, Any],
        include_endgame_pot_scan: bool = True,
        lang: str = "zh",
        return_sweep: bool = False,
    ) -> dict[str, Any]:
        """Compute current-act Encounter Radar + 4D weaknesses + always-on Act-3 Boss A+ multi-HP & potion retention."""
        t0 = time.perf_counter()
        l = normalize_lang(lang)
        is_en = (l == "en")
        cur_hp = max(1, int(state.get("hp", 80)))
        max_hp = max(1, int(state.get("max_hp", 80)))
        hp60 = max(1, round(0.60 * max_hp))
        hp80 = max(1, round(0.80 * max_hp))
        preds = self.predict_hp_sweep(state, [cur_hp, hp60, hp80, max_hp], extra_max_hp=True)
        has_rem = "exp_rem_hp_frac" in preds
        act_nm = str(state.get("act_name", "OVERGROWTH"))
        if act_nm not in ACT_ENCOUNTERS:
            act_nm = "OVERGROWTH"
        vis_boss = str(state.get("boss_encounter", ""))
        vis_boss2 = str(state.get("second_boss_encounter", ""))
        last_elite = str(state.get("last_elite_encounter", ""))

        elites_out = []
        for en in ACT_ENCOUNTERS[act_nm]["elites"]:
            ei = ENCOUNTER_TO_IDX[en]
            pd = float(preds["p_death"][0, ei])
            sh = float(preds["surv_mean_hp"][0, ei])
            p90 = float(preds["surv_p90_hp"][0, ei])
            pots = float(preds["mean_pots"][0, ei])
            disp = self.enc_label(en, lang=l)
            row_e: dict[str, Any] = {
                "encounter_id": en,
                "name_zh": disp,
                "display_name": disp,
                "kind": "Elite",
                "is_last_elite": (en == last_elite),
                "p_death": round(pd, 4),
                "surv_mean_hp": round(sh, 1),
                "surv_p90_hp": round(p90, 1),
                "mean_pots": round(pots, 2),
                "risk_score": round(composite_risk(pd, sh), 1),
                "severity": severity_label(pd, sh, cur_hp),
            }
            if "surv_p10_hp" in preds:
                row_e["surv_p10_hp"] = round(float(preds["surv_p10_hp"][0, ei]), 1)
            if "surv_p50_hp" in preds:
                row_e["surv_p50_hp"] = round(float(preds["surv_p50_hp"][0, ei]), 1)
            if has_rem:
                row_e["exp_rem_hp"] = round(float(preds["exp_rem_hp_frac"][0, ei]) * float(max_hp), 1)
            elites_out.append(row_e)

        bosses_out = []
        for en in ACT_ENCOUNTERS[act_nm]["bosses"]:
            ei = ENCOUNTER_TO_IDX[en]
            pd = float(preds["p_death"][0, ei])
            sh = float(preds["surv_mean_hp"][0, ei])
            p90 = float(preds["surv_p90_hp"][0, ei])
            pots = float(preds["mean_pots"][0, ei])
            disp = self.enc_label(en, lang=l)
            row_b: dict[str, Any] = {
                "encounter_id": en,
                "name_zh": disp,
                "display_name": disp,
                "kind": "Boss",
                "is_visible_boss": en in (vis_boss, vis_boss2),
                "p_death": round(pd, 4),
                "surv_mean_hp": round(sh, 1),
                "surv_p90_hp": round(p90, 1),
                "mean_pots": round(pots, 2),
                "risk_score": round(composite_risk(pd, sh), 1),
                "severity": severity_label(pd, sh, cur_hp),
            }
            if "surv_p10_hp" in preds:
                row_b["surv_p10_hp"] = round(float(preds["surv_p10_hp"][0, ei]), 1)
            if "surv_p50_hp" in preds:
                row_b["surv_p50_hp"] = round(float(preds["surv_p50_hp"][0, ei]), 1)
            if has_rem:
                row_b["exp_rem_hp"] = round(float(preds["exp_rem_hp_frac"][0, ei]) * float(max_hp), 1)
            bosses_out.append(row_b)

        # Keep the direct-combat scenarios on the same calibrated grid as this frame.
        for encounter in elites_out + bosses_out:
            ei = ENCOUNTER_TO_IDX[encounter["encounter_id"]]
            encounter["direct_pass"] = {
                key: round(1.0 - float(preds["p_death"][row, ei]), 4)
                for key, row in (("current", 0), ("hp80", 2), ("full", 3))
            }
        elig_elites_out = [e for e in elites_out if not e["is_last_elite"]] or elites_out
        top_elite = max(elig_elites_out, key=lambda x: x["risk_score"])
        vis_boss_entries = [b for b in bosses_out if b["is_visible_boss"]]
        primary_boss = max(vis_boss_entries, key=lambda x: x["risk_score"]) if vis_boss_entries else max(bosses_out, key=lambda x: x["risk_score"])

        # 4D Deck Weakness Diagnosis combining exact mechanics + RadarNet predictions
        mech = compute_deck_mechanics(state["deck"], state.get("relics", []), self.builder, max_energy=int(state.get("max_energy", 3)))
        weaknesses: list[dict[str, str]] = []
        if mech["p_t1_block"] < 0.72:
            weaknesses.append({
                "dim": "Turn-1 Block Gap" if is_en else "首手断防",
                "tag": "[Exact Mech]" if is_en else "[精确机制]",
                "level": "high" if mech["p_t1_block"] < 0.60 else "med",
                "detail": (
                    f"Only {mech['p_t1_block']*100:.0f}% to draw block on Turn 1 ({mech['n_block']}/{mech['deck_size']} block cards)"
                    if is_en
                    else f"首手抽到格挡牌仅 {mech['p_t1_block']*100:.0f}%（卡组共 {mech['n_block']}/{mech['deck_size']} 张格挡）"
                ),
            })
        if mech["p_t1_brick2"] >= 0.18 or mech["avg_cost"] >= 1.45:
            weaknesses.append({
                "dim": "Clunky / Heavy Hand" if is_en else "费用卡手",
                "tag": "[Exact Mech]" if is_en else "[精确机制]",
                "level": "high" if mech["p_t1_brick2"] >= 0.28 else "med",
                "detail": (
                    f"{mech['p_t1_brick2']*100:.0f}% chance of ≥2 bricks/high-cost cards on Turn 1 (avg cost {mech['avg_cost']:.2f})"
                    if is_en
                    else f"首手 ≥2 张高费/废牌概率 {mech['p_t1_brick2']*100:.0f}%，牌库均费 {mech['avg_cost']:.2f}"
                ),
            })
        if mech["n_aoe"] == 0 and act_nm in ("OVERGROWTH", "UNDERDOCKS", "HIVE"):
            weaknesses.append({
                "dim": "AoE Deficit" if is_en else "群攻缺口",
                "tag": "[Exact Mech]" if is_en else "[精确机制]",
                "level": "high" if act_nm == "HIVE" else "med",
                "detail": (
                    "0 AoE cards in deck; vulnerable to multi-enemy / summoner elites"
                    if is_en
                    else "当前牌库 0 张群攻牌，面对多怪/召唤精英（寄生蛙、寄生棱晶等）易掉血"
                ),
            })
        if vis_boss_entries and (primary_boss["p_death"] >= 0.20 or primary_boss["surv_mean_hp"] >= 30.0):
            weaknesses.append({
                "dim": "Boss / Scaling Risk" if is_en else "长战/Boss 风险",
                "tag": "[Counterfactual]" if is_en else "[反事实后果]",
                "level": "high" if primary_boss["p_death"] >= 0.40 else "med",
                "detail": (
                    f"Act Boss {primary_boss['display_name']}: {primary_boss['p_death']*100:.0f}% lethal, avg -{primary_boss['surv_mean_hp']:.0f} HP"
                    if is_en
                    else f"对本幕 Boss {primary_boss['display_name']} 预测致死率 {primary_boss['p_death']*100:.0f}%、均掉血 {primary_boss['surv_mean_hp']:.0f} HP"
                ),
            })

        hard_normals_out = []
        for en in self.hard_normals_by_act.get(act_nm, []):
            ei = self.enc_to_idx.get(en)
            if ei is None:
                continue
            pd = float(preds["p_death"][0, ei])
            sh = float(preds["surv_mean_hp"][0, ei])
            p90 = float(preds["surv_p90_hp"][0, ei])
            pots = float(preds["mean_pots"][0, ei])
            disp = self.enc_label(en, lang=l)
            row_h: dict[str, Any] = {
                "encounter_id": en,
                "name_zh": disp,
                "display_name": disp,
                "kind": "HardNormal",
                "p_death": round(pd, 4),
                "surv_mean_hp": round(sh, 1),
                "surv_p90_hp": round(p90, 1),
                "mean_pots": round(pots, 2),
                "risk_score": round(composite_risk(pd, sh), 1),
                "severity": severity_label(pd, sh, cur_hp),
            }
            if "surv_p10_hp" in preds:
                row_h["surv_p10_hp"] = round(float(preds["surv_p10_hp"][0, ei]), 1)
            if "surv_p50_hp" in preds:
                row_h["surv_p50_hp"] = round(float(preds["surv_p50_hp"][0, ei]), 1)
            if has_rem:
                row_h["exp_rem_hp"] = round(float(preds["exp_rem_hp_frac"][0, ei]) * float(max_hp), 1)
            hard_normals_out.append(row_h)

        act3_endgame = self.evaluate_act3_endgame(
            state,
            include_potion_scan=include_endgame_pot_scan,
            lang=l,
            precomputed_hp_sweep=preds if self.is_aplus_calibrated else None,
            return_nopot_cur=True,
        )
        nopot_cur_preds = act3_endgame.pop("_nopot_cur_preds", None)
        if nopot_cur_preds is None:
            if not state.get("potions"):
                nopot_cur_preds = preds.select(slice(0, 1))
            else:
                st_np = dict(state)
                st_np["potions"] = []
                nopot_cur_preds = self._calibrate_same_hp_preds(
                    self.predict_states([st_np]), cur_hp, int(state.get("max_hp", 80))
                )

        # Attach zero-potion (nopot) and optional all-in potion commitment (v2.2) comparisons
        # directly onto every Elite / Boss / HardNormal row.
        has_pots_now = bool(state.get("potions"))
        allin_cur_preds = None
        if self.has_potion_policy and has_pots_now:
            st_ai = dict(state, potion_policy=2)
            # Same HP anchors for all arms. Do not order one policy against another.
            allin_cur_preds = self.predict_hp_sweep(st_ai, [cur_hp], extra_max_hp=True)

        for row_item in elites_out + bosses_out + hard_normals_out:
            ei = self.enc_to_idx.get(row_item["encounter_id"])
            if ei is not None:
                _attach_potion_comparison(row_item, ei, nopot_cur_preds if has_pots_now else None, allin_cur_preds)

        def _compact_enc_summary(r: dict[str, Any]) -> dict[str, Any]:
            item = {
                "encounter_id": r["encounter_id"],
                "display_name": r["display_name"],
                "p_death": r["p_death"],
                "surv_mean_hp": r["surv_mean_hp"],
                "surv_p50_hp": r.get("surv_p50_hp"),
                "surv_p90_hp": r.get("surv_p90_hp"),
                "mean_pots": r.get("mean_pots", 0.0),
                "nopot_p_death": r.get("nopot_p_death", r["p_death"]),
                "nopot_surv_mean_hp": r.get("nopot_surv_mean_hp", r["surv_mean_hp"]),
                "potion_save_death": r.get("potion_save_death", 0.0),
                "potion_save_hp": r.get("potion_save_hp", 0.0),
            }
            if "allin_p_death" in r:
                item["allin_p_death"] = r["allin_p_death"]
                item["allin_surv_mean_hp"] = r["allin_surv_mean_hp"]
                item["allin_mean_pots"] = r["allin_mean_pots"]
                item["allin_save_death"] = r["allin_save_death"]
                item["allin_save_hp"] = r["allin_save_hp"]
            return item

        a3_hp_sum = (act3_endgame or {}).get("hp_summary") or {}
        if self.has_potion_policy:
            ref_scope = (
                "SpireNet v2.2 estimates. All-in vs natural death differences are unreliable. Loss is conditional on survival."
                if is_en
                else "SpireNet v2.2 估计。激进与自然用药的致死率差不可靠，掉血按生还计。"
            )
        else:
            ref_scope = (
                "Estimated under SpireNet v2.2 rollout play (natural potion policy, not forced drink)."
                if is_en
                else "基于 SpireNet v2.2 代理打法估计（携药为自然交药策略，非强制喝药）。"
            )
        player_summary = {
            "reference_scope": ref_scope,
            "has_potions": has_pots_now,
            "has_allin_policy": bool(self.has_potion_policy),
            "potion_count": len(state.get("potions") or []),
            "top_elite": _compact_enc_summary(top_elite),
            "primary_boss": _compact_enc_summary(primary_boss),
            "hard_normals": [_compact_enc_summary(h) for h in hard_normals_out],
            "act3_preview": {
                "mean_pass_current": (a3_hp_sum.get("current") or {}).get("mean_pass"),
                "mean_pass_hp80": (a3_hp_sum.get("hp80") or {}).get("mean_pass"),
                "mean_loss_hp80": (a3_hp_sum.get("hp80") or {}).get("mean_surv_hp_loss"),
                "cross_act_mae_note": (
                    "Cross-act projection MAE ~7-9 HP." if is_en else "跨幕投射误差约 ±7–9 HP。"
                ),
            },
        }

        act_disp = self.act_label(act_nm, lang=l)
        is_post_boss = bool(state.get("post_boss_next_act", False))
        if is_post_boss:
            act_disp = f"{act_disp} (Next Act)" if is_en else f"{act_disp}（战后预演）"

        res_radar: dict[str, Any] = {
            "act_name": act_nm,
            "act_zh": act_disp,
            "act_display": act_disp,
            "act_floor": int(state.get("act_floor", 1)),
            "hp": cur_hp,
            "max_hp": int(state.get("max_hp", 80)),
            "gold": int(state.get("gold", 0)),
            "post_boss_next_act": is_post_boss,
            "elites": elites_out,
            "hard_normals": hard_normals_out,
            "bosses": bosses_out,
            "top_threat_elite": top_elite,
            "primary_boss": primary_boss,
            "deck_mechanics": mech,
            "weaknesses_4d": weaknesses,
            "act3_endgame": act3_endgame,
            "player_summary": player_summary,
            "radar_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        if is_post_boss and "raw_hp" in state:
            res_radar["raw_hp"] = int(state["raw_hp"])
            res_radar["source_act_name"] = str(state.get("source_act_name", ""))
        if return_sweep:
            res_radar["_hp_sweep"] = preds
            if nopot_cur_preds is not None:
                res_radar["_nopot_preds"] = nopot_cur_preds
        return res_radar

    def evaluate_act3_endgame(
        self,
        state: dict[str, Any],
        include_potion_scan: bool = True,
        lang: str = "zh",
        precomputed_hp_sweep: dict[str, np.ndarray] | None = None,
        return_nopot_cur: bool = False,
    ) -> dict[str, Any]:
        """Always-on Act-3 Boss (GLORY) pass-rate evaluation across multiple HP levels + potion retention impact.

        With RadarNet v1.2 (Mouthpiece A+), evaluates directly under the state's true act_id (calibrated
        on cross-act FORK_DECK truth); with legacy v1.1, falls back to the GLORY F16 probe state.
        """
        t0 = time.perf_counter()
        l = normalize_lang(lang)
        is_en = (l == "en")
        act3_bosses = ACT_ENCOUNTERS["GLORY"]["bosses"]
        b_idxs = [ENCOUNTER_TO_IDX[b] for b in act3_bosses]

        cur_hp = max(1, int(state.get("hp", 80)))
        max_hp = max(1, int(state.get("max_hp", 80)))
        cur_pots = list(state.get("potions", []))
        pot_slots = max(1, int(state.get("potion_slots", 2)))
        vis_boss = str(state.get("boss_encounter", ""))
        vis_boss2 = str(state.get("second_boss_encounter", ""))
        in_act3 = (str(state.get("act_name", "")) == "GLORY")

        def _prep_state(hp_val: int, pots_val: list[str]) -> dict[str, Any]:
            st = dict(state)
            st["hp"] = max(1, min(max_hp, int(hp_val)))
            st["potions"] = list(pots_val)
            if not self.is_aplus_calibrated:
                st["act_name"] = "GLORY"
                st["act_index"] = 2
                st["act_floor"] = 16
                st["total_floor"] = 48
            return st

        # 1. Multi-HP checkpoints: Current HP, 60% MaxHP, 80% MaxHP, 100% MaxHP (Full)
        hp60 = max(1, round(0.60 * max_hp))
        hp80 = max(1, round(0.80 * max_hp))
        hp_specs = [
            ("cur", f"Cur {cur_hp}" if is_en else f"当前 {cur_hp}", cur_hp),
            ("hp60", f"60% ({hp60})", hp60),
            ("hp80", f"80% ({hp80})", hp80),
            ("hp100", f"Full ({max_hp})" if is_en else f"满血 ({max_hp})", max_hp),
        ]

        # Reference HP for potion retention valuation: at least 80% HP so mid-act low HP doesn't mask potion value
        ref_hp = max(cur_hp, hp80)

        # Calibrated, strictly HP-monotone multi-HP sweep across [cur_hp, hp60, hp80, max_hp]
        base_probe = _prep_state(cur_hp, cur_pots)
        if precomputed_hp_sweep is not None and precomputed_hp_sweep["p_death"].shape[0] == 4:
            hp_sweep_preds = precomputed_hp_sweep
        else:
            hp_sweep_preds = self.predict_hp_sweep(base_probe, [hv for _, _, hv in hp_specs], extra_max_hp=True)

        def _sweep_pass_vec(preds_d: dict[str, np.ndarray], row_i: int) -> list[float]:
            return [max(0.0, min(1.0, 1.0 - float(preds_d["p_death"][row_i, bi]))) for bi in b_idxs]

        hp_cols_pass = [_sweep_pass_vec(hp_sweep_preds, i) for i in range(len(hp_specs))]

        bosses_matrix = []
        for j, b_id in enumerate(act3_bosses):
            b_disp = self.enc_label(b_id, lang=l)
            bosses_matrix.append({
                "encounter_id": b_id,
                "name_zh": b_disp,
                "display_name": b_disp,
                "is_visible_boss": in_act3 and (b_id in (vis_boss, vis_boss2)),
                "pass_cur": round(hp_cols_pass[0][j], 4),
                "pass_60": round(hp_cols_pass[1][j], 4),
                "pass_80": round(hp_cols_pass[2][j], 4),
                "pass_100": round(hp_cols_pass[3][j], 4),
                "surv_hp_cur": round(float(hp_sweep_preds["surv_mean_hp"][0, b_idxs[j]]), 1),
                "surv_hp_100": round(float(hp_sweep_preds["surv_mean_hp"][3, b_idxs[j]]), 1),
            })

        hp_summary = {
            "cur": {"hp": cur_hp, "label": hp_specs[0][1], "mean_pass": round(float(np.mean(hp_cols_pass[0])), 4)},
            "hp60": {"hp": hp60, "label": hp_specs[1][1], "mean_pass": round(float(np.mean(hp_cols_pass[1])), 4)},
            "hp80": {"hp": hp80, "label": hp_specs[2][1], "mean_pass": round(float(np.mean(hp_cols_pass[2])), 4)},
            "hp100": {"hp": max_hp, "label": hp_specs[3][1], "mean_pass": round(float(np.mean(hp_cols_pass[3])), 4)},
        }

        # 2. Held-Potion Retention Valuation (using consistent HP calibration!)
        cur_vec = hp_cols_pass[0]
        ref_vec = hp_cols_pass[0] if ref_hp == cur_hp else hp_cols_pass[2]
        eval_hp_note = (
            (f"at cur HP {cur_hp}" if ref_hp == cur_hp else f"at 80% HP ({ref_hp})")
            if is_en
            else (f"当前血 {cur_hp}" if ref_hp == cur_hp else f"按 80% 血({ref_hp})估值")
        )
        held_info: dict[str, Any]
        empty_cur_slice: dict[str, np.ndarray] | None = None
        if cur_pots:
            empty_probe = _prep_state(cur_hp, [])
            empty_sweep = self.predict_hp_sweep(empty_probe, [cur_hp, ref_hp], extra_max_hp=True)
            if return_nopot_cur and self.is_aplus_calibrated:
                empty_cur_slice = empty_sweep.select(slice(0, 1))
            empty_cur_vec = _sweep_pass_vec(empty_sweep, 0)
            empty_ref_vec = _sweep_pass_vec(empty_sweep, 1)
            all_delta_ref = [ref_vec[j] - empty_ref_vec[j] for j in range(3)]
            all_delta_cur = [cur_vec[j] - empty_cur_vec[j] for j in range(3)]

            unique_held: list[str] = []
            seen_p: set[str] = set()
            drop_states: list[dict[str, Any]] = []
            for pnm in cur_pots:
                if pnm in seen_p:
                    continue
                seen_p.add(pnm)
                unique_held.append(pnm)
                rem_list = list(cur_pots)
                rem_list.remove(pnm)
                drop_states.append(_prep_state(ref_hp, rem_list))
            if len(cur_pots) == 1 and len(unique_held) == 1:
                # Removing the sole held potion yields empty_probe at ref_hp, already computed in empty_sweep[1]!
                drop_preds = {k: v[1:2] for k, v in empty_sweep.items()}
            else:
                drop_preds = self._calibrate_same_hp_preds(self.predict_states(drop_states), ref_hp, max_hp) if drop_states else None

            per_pot_rows = []
            for ri, pnm in enumerate(unique_held):
                no_p_vec = _sweep_pass_vec(drop_preds, ri) if drop_preds is not None else ref_vec
                deltas = [ref_vec[j] - no_p_vec[j] for j in range(3)]
                mean_dp = float(np.mean(deltas))
                if mean_dp >= 0.08:
                    advice = "Strong keep for Act-3 Boss" if is_en else "强留给三层 Boss"
                elif mean_dp >= 0.03:
                    advice = "High value, try to save" if is_en else "留存价值高，尽量省着"
                else:
                    advice = "Low Act-3 margin, spend if needed" if is_en else "三层边际有限，路上压力大可先喝"
                per_pot_rows.append({
                    "potion_id": pnm,
                    "display_name": self.potion_label(pnm, lang=l),
                    "count": cur_pots.count(pnm),
                    "mean_delta_pass": round(mean_dp, 4),
                    "per_boss_delta": {self.enc_label(act3_bosses[j], lang=l): round(deltas[j], 4) for j in range(3)},
                    "advice": advice,
                })
            per_pot_rows.sort(key=lambda x: x["mean_delta_pass"], reverse=True)
            held_info = {
                "n_held": len(cur_pots),
                "eval_hp": ref_hp,
                "eval_hp_note": eval_hp_note,
                "keep_all_mean_delta_ref": round(float(np.mean(all_delta_ref)), 4),
                "keep_all_mean_delta_cur": round(float(np.mean(all_delta_cur)), 4),
                "keep_all_per_boss_ref": {self.enc_label(act3_bosses[j], lang=l): round(all_delta_ref[j], 4) for j in range(3)},
                "per_potion": per_pot_rows,
            }
        else:
            held_info = {
                "n_held": 0,
                "eval_hp": ref_hp,
                "eval_hp_note": eval_hp_note,
                "keep_all_mean_delta_ref": 0.0,
                "keep_all_mean_delta_cur": 0.0,
                "keep_all_per_boss_ref": {},
                "per_potion": [],
            }

        # 3. Cached Legal Potion Pool Scan: Top-3 Best Potions to Keep for Act-3 Bosses (macro screens)
        top_keep_pots: list[dict[str, Any]] = []
        if include_potion_scan:
            char_nm = str(state.get("character", "IRONCLAD"))
            cache_k = state_key(state, l, self.native_game_lang, ref_hp)
            if cache_k == self._pot_scan_cache_key and self._pot_scan_cache_val is not None:
                top_keep_pots = self._pot_scan_cache_val
            else:
                pot_pool = self.char_potion_pools.get(char_nm, self.char_potion_pools.get("IRONCLAD", []))
                base_pots_for_scan = list(cur_pots) if len(cur_pots) < pot_slots else []
                scan_states = [_prep_state(ref_hp, base_pots_for_scan)]
                for pnm in pot_pool:
                    scan_states.append(_prep_state(ref_hp, base_pots_for_scan + [pnm]))
                spreds = self.predict_states(scan_states)
                base_scan_mean = float(np.mean([1.0 - float(spreds["p_death"][0, bi]) for bi in b_idxs]))
                rows = []
                for idx_p, pnm in enumerate(pot_pool, start=1):
                    p_boss = [1.0 - float(spreds["p_death"][idx_p, bi]) for bi in b_idxs]
                    dp = float(np.mean(p_boss)) - base_scan_mean
                    rows.append({
                        "potion_id": pnm,
                        "display_name": self.potion_label(pnm, lang=l),
                        "mean_delta_pass": round(dp, 4),
                        "pass_after": round(float(np.mean(p_boss)), 4),
                    })
                rows.sort(key=lambda x: x["mean_delta_pass"], reverse=True)
                top_keep_pots = rows[:3]
                self._pot_scan_cache_key = cache_k
                self._pot_scan_cache_val = top_keep_pots

        if is_en:
            mode_note = (
                "Mode A+ (cross-act calibrated · current deck vs Act-3 Bosses now)"
                if self.is_aplus_calibrated
                else "Mode A (GLORY probe · upgrade to v1.2 weights for cross-act calibration)"
            )
        else:
            mode_note = (
                "口径 A+（跨幕实局校准 · 当前卡组即时直面三层 Boss）"
                if self.is_aplus_calibrated
                else "口径 A（GLORY 探针 · 待升级 v1.2 权重完成跨幕校准）"
            )

        eg_out: dict[str, Any] = {
            "calibrated_aplus": self.is_aplus_calibrated,
            "mode_note": mode_note,
            "hp_summary": hp_summary,
            "bosses": bosses_matrix,
            "potion_retention": held_info,
            "top_potions_to_keep": top_keep_pots,
            "has_open_potion_slot": len(cur_pots) < pot_slots,
            "endgame_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        if return_nopot_cur and empty_cur_slice is not None:
            eg_out["_nopot_cur_preds"] = empty_cur_slice
        return eg_out

    def evaluate_counterfactuals(
        self,
        base_state: dict[str, Any],
        candidates: list[dict[str, Any]],
        lang: str = "zh",
        precomputed_base_sweep: dict[str, np.ndarray] | None = None,
        precomputed_hp_sweep_map: tuple[dict[str, np.ndarray], dict[int, int]] | None = None,
    ) -> list[dict[str, Any]]:
        """Batch-evaluate candidate virtual states vs base_state -> [反事实后果] ΔRadar & pre-pick threat previews."""
        if not candidates:
            return []
        l = normalize_lang(lang)
        is_en = (l == "en")

        act_nm = str(base_state.get("act_name", "OVERGROWTH"))
        if act_nm not in ACT_ENCOUNTERS:
            act_nm = "OVERGROWTH"
        act_elites = list(ACT_ENCOUNTERS[act_nm]["elites"])
        act_bosses = list(ACT_ENCOUNTERS[act_nm]["bosses"])
        act3_bosses = list(ACT_ENCOUNTERS["GLORY"]["bosses"])
        act3_idxs = [ENCOUNTER_TO_IDX[b] for b in act3_bosses]
        vis_boss = str(base_state.get("boss_encounter", ""))
        vis_boss2 = str(base_state.get("second_boss_encounter", ""))
        cur_hp = max(1, int(base_state.get("hp", 80)))
        max_hp = max(1, int(base_state.get("max_hp", 80)))
        hp80 = max(1, round(0.80 * max_hp))

        states_cur = [base_state] + [c["state"] for c in candidates]
        n_cur = len(states_cur)
        include_hp80 = self.is_aplus_calibrated

        # Collect all HP-only candidates (e.g. rest_heal, map_route) into ONE joint HP-monotone sweep
        # using the exact same {cur_hp, hp60, hp80, max_hp} grid as evaluate_act3_endgame()!
        # When no extra HP-only candidates exist (or all requested HPs are already in precomputed_hp_sweep_map),
        # reuse precomputed sweeps with 0 extra forward passes!
        hp60 = max(1, round(0.60 * max_hp))
        hp_delta_cands: dict[int, int] = {}
        sweep_hps: list[int] = [cur_hp, hp60, hp80]
        idx_sweep_hp80 = 2
        for idx_c, cand in enumerate(candidates, start=1):
            if str(cand.get("edit_kind", "")) in ("hp_delta", "map_route"):
                c_hp_v = max(1, min(max_hp, int(cand["state"].get("hp", cur_hp))))
                hp_delta_cands[idx_c] = len(sweep_hps)
                sweep_hps.append(c_hp_v)
        if not hp_delta_cands and precomputed_base_sweep is not None and precomputed_base_sweep["p_death"].shape[0] >= 4:
            base_sweep = precomputed_base_sweep
        elif precomputed_hp_sweep_map is not None and all(h in precomputed_hp_sweep_map[1] for h in sweep_hps):
            sw_arrs, hp_row_map = precomputed_hp_sweep_map
            sel_rows = [hp_row_map[h] for h in sweep_hps]
            base_sweep = {k: v[sel_rows] for k, v in sw_arrs.items()}
        else:
            base_sweep = self.predict_hp_sweep(base_state, sweep_hps, extra_max_hp=True)

        # Batch forward pass for deck/relic/potion edits (plus hp80 slice if enabled)
        # Skip forward pass for rows already covered by base_sweep (hp_delta_cands) when ALL candidates are hp_delta
        row_hps_cur = [max(1, int(st.get("hp", cur_hp))) for st in states_cur]
        row_max_hps = [max(1, int(st.get("max_hp", max_hp))) for st in states_cur]
        all_hp_only = (len(hp_delta_cands) == len(candidates))
        if all_hp_only:
            cal_cur = None
            cal_80 = None
        elif include_hp80:
            states_80 = []
            row_hps_80 = []
            for st in states_cur:
                st80 = dict(st)
                st_max = max(1, int(st.get("max_hp", max_hp)))
                st_hp80 = max(1, round(0.80 * st_max))
                st80["hp"] = st_hp80
                states_80.append(st80)
                row_hps_80.append(st_hp80)
            raw_all = self.predict_states(states_cur + states_80)
            raw_cur = {k: v[:n_cur] for k, v in raw_all.items()}
            raw_80 = {k: v[n_cur:] for k, v in raw_all.items()}
            cal_cur = self._calibrate_per_row_hp_preds(raw_cur, row_hps_cur, row_max_hps)
            cal_80 = self._calibrate_per_row_hp_preds(raw_80, row_hps_80, row_max_hps)
        else:
            raw_cur = self.predict_states(states_cur)
            cal_cur = self._calibrate_per_row_hp_preds(raw_cur, row_hps_cur, row_max_hps)
            cal_80 = None

        E_tot = base_sweep["p_death"].shape[1]
        base_pd_vec = base_sweep["p_death"][0]
        base_sh_vec = base_sweep["surv_mean_hp"][0]
        base_p90_vec = base_sweep["surv_p90_hp"][0]
        base_pots_vec = base_sweep["mean_pots"][0]
        has_rem = ("exp_rem_hp_frac" in base_sweep) and (cal_cur is None or "exp_rem_hp_frac" in cal_cur)
        base_rem_vec = base_sweep["exp_rem_hp_frac"][0] if has_rem else None

        # Build calibrated effective (p_death, surv_mean_hp, surv_p90_hp, mean_pots, exp_rem_hp_frac) per candidate row
        eff_pd = np.empty((n_cur, E_tot), dtype=np.float32)
        eff_sh = np.empty((n_cur, E_tot), dtype=np.float32)
        eff_p90 = np.empty((n_cur, E_tot), dtype=np.float32)
        eff_pots = np.empty((n_cur, E_tot), dtype=np.float32)
        eff_rem = np.empty((n_cur, E_tot), dtype=np.float32) if has_rem else None
        eff_pd[0] = base_pd_vec
        eff_sh[0] = base_sh_vec
        eff_p90[0] = base_p90_vec
        eff_pots[0] = base_pots_vec
        if eff_rem is not None and base_rem_vec is not None:
            eff_rem[0] = base_rem_vec

        eff_pd_80: np.ndarray | None = None
        if include_hp80:
            eff_pd_80 = np.empty((n_cur, E_tot), dtype=np.float32)
            eff_pd_80[0] = base_sweep["p_death"][idx_sweep_hp80]

        for idx_c, cand in enumerate(candidates, start=1):
            ek = str(cand.get("edit_kind", ""))
            c_max_v = max(1, int(cand["state"].get("max_hp", max_hp)))
            c_hp_v = max(1, min(c_max_v, int(cand["state"].get("hp", cur_hp))))
            if idx_c in hp_delta_cands:
                sw_i = hp_delta_cands[idx_c]
                eff_pd[idx_c] = base_sweep["p_death"][sw_i]
                eff_sh[idx_c] = base_sweep["surv_mean_hp"][sw_i]
                eff_p90[idx_c] = base_sweep["surv_p90_hp"][sw_i]
                eff_pots[idx_c] = base_sweep["mean_pots"][sw_i]
                if eff_rem is not None:
                    eff_rem[idx_c] = base_sweep["exp_rem_hp_frac"][sw_i]
                if eff_pd_80 is not None:
                    eff_pd_80[idx_c] = base_sweep["p_death"][idx_sweep_hp80]
            elif c_hp_v != cur_hp or c_max_v != max_hp:
                assert cal_cur is not None
                # Candidate mutates HP (e.g. Lee's Waffle / Mango / Pear / map_route door HP):
                # calibrate directly at c_hp_v rather than adding delta onto base cur_hp truncation!
                eff_pd[idx_c] = np.clip(cal_cur["p_death"][idx_c], 0.0, 1.0)
                eff_sh[idx_c] = np.clip(cal_cur["surv_mean_hp"][idx_c], 0.0, max(0.0, float(c_hp_v) - 1.0))
                eff_p90[idx_c] = np.clip(cal_cur["surv_p90_hp"][idx_c], 0.0, max(0.0, float(c_hp_v) - 1.0))
                eff_pots[idx_c] = cal_cur["mean_pots"][idx_c]
                if eff_rem is not None:
                    eff_rem[idx_c] = np.clip(cal_cur["exp_rem_hp_frac"][idx_c], 0.0, float(c_hp_v) / float(c_max_v))
                if eff_pd_80 is not None and cal_80 is not None:
                    pd80_c = np.clip(cal_80["p_death"][idx_c], 0.0, 1.0)
                    c_hp80 = max(1, round(0.80 * c_max_v))
                    if c_hp_v <= c_hp80:
                        pd80_c = np.minimum(pd80_c, eff_pd[idx_c])
                    else:
                        eff_pd[idx_c] = np.minimum(eff_pd[idx_c], pd80_c)
                    eff_pd_80[idx_c] = pd80_c
            else:
                assert cal_cur is not None
                cid_c = str(cand.get("card_id", ""))
                is_dom_upg = (ek == "upgrade_card") and (cid_c in self.strictly_dominant_upgrades)
                dp_vec = cal_cur["p_death"][idx_c] - cal_cur["p_death"][0]
                dh_vec = cal_cur["surv_mean_hp"][idx_c] - cal_cur["surv_mean_hp"][0]
                if is_dom_upg:
                    # Clamp positive lethal regressions while preserving valid survival-truncation dh > 0 when dp < 0 lowers composite risk!
                    dp_vec = np.minimum(0.0, dp_vec)
                    pd_cand = np.clip(base_pd_vec + dp_vec, 0.0, 1.0)
                    sh_cand = np.clip(base_sh_vec + dh_vec, 0.0, max(0.0, float(c_hp_v) - 1.0))
                    r0_v = base_pd_vec * 100.0 + (1.0 - base_pd_vec) * base_sh_vec
                    r1_v = pd_cand * 100.0 + (1.0 - pd_cand) * sh_cand
                    dh_vec = np.where(r1_v > r0_v, np.minimum(0.0, dh_vec), dh_vec)
                eff_pd[idx_c] = np.clip(base_pd_vec + dp_vec, 0.0, 1.0)
                eff_sh[idx_c] = np.clip(base_sh_vec + dh_vec, 0.0, max(0.0, float(c_hp_v) - 1.0))
                eff_p90[idx_c] = np.clip(cal_cur["surv_p90_hp"][idx_c], 0.0, max(0.0, float(c_hp_v) - 1.0))
                eff_pots[idx_c] = cal_cur["mean_pots"][idx_c]
                if eff_rem is not None and base_rem_vec is not None:
                    drem_vec = cal_cur["exp_rem_hp_frac"][idx_c] - cal_cur["exp_rem_hp_frac"][0]
                    if is_dom_upg:
                        drem_vec = np.maximum(0.0, drem_vec)
                    eff_rem[idx_c] = np.clip(base_rem_vec + drem_vec, 0.0, float(c_hp_v) / float(c_max_v))
                if eff_pd_80 is not None and cal_80 is not None:
                    dp80_vec = cal_80["p_death"][idx_c] - cal_80["p_death"][0]
                    if is_dom_upg:
                        dp80_vec = np.minimum(0.0, dp80_vec)
                    pd80_c = np.clip(eff_pd_80[0] + dp80_vec, 0.0, 1.0)
                    if c_hp_v <= hp80:
                        pd80_c = np.minimum(pd80_c, eff_pd[idx_c])
                    else:
                        eff_pd[idx_c] = np.minimum(eff_pd[idx_c], pd80_c)
                    eff_pd_80[idx_c] = pd80_c

        preds: dict[str, np.ndarray] = {
            "p_death": eff_pd,
            "surv_mean_hp": eff_sh,
            "surv_p90_hp": eff_p90,
            "mean_pots": eff_pots,
        }
        if eff_rem is not None:
            preds["exp_rem_hp_frac"] = eff_rem

        # A route changes the projected boss-door HP, not the current elite or
        # hard-normal encounter. Anchor all heads before ranking and aggregation.
        local_encs = set(act_elites) | set(self.hard_normals_by_act.get(act_nm, []))
        local_idx = [self.enc_to_idx[e] for e in local_encs if e in self.enc_to_idx]
        for i, candidate in enumerate(candidates, 1):
            if candidate.get("edit_kind") == "map_route":
                for values in preds.values():
                    values[i, local_idx] = values[0, local_idx]

        active_encs, weights = self._active_weights(base_state)
        base_wrisk = self.weighted_risk_for_row(preds, 0, weights)
        elite_set = set(act_elites)
        boss_set = set(act_bosses)
        w_el_pct = int(round(sum(weights.get(e, 0.0) for e in act_elites) * 100.0))
        w_bo_pct = int(round(sum(weights.get(b, 0.0) for b in act_bosses) * 100.0))

        def _row_enc_snapshot(row_i: int, en: str, row_hp: int) -> dict[str, Any]:
            ei = ENCOUNTER_TO_IDX[en]
            pd = float(preds["p_death"][row_i, ei])
            sh = float(preds["surv_mean_hp"][row_i, ei])
            p90 = float(preds["surv_p90_hp"][row_i, ei])
            pots = float(preds["mean_pots"][row_i, ei])
            disp = self.enc_label(en, lang=l)
            return {
                "encounter_id": en,
                "name_zh": disp,
                "display_name": disp,
                "p_death": round(pd, 4),
                "surv_mean_hp": round(sh, 1),
                "surv_p90_hp": round(p90, 1),
                "mean_pots": round(pots, 2),
                "risk_score": round(composite_risk(pd, sh), 1),
                "severity": severity_label(pd, sh, row_hp),
            }

        def _enc_delta_pair(row_i: int, en: str, row_hp: int) -> dict[str, Any]:
            ei = self.enc_to_idx[en]
            pd0 = float(preds["p_death"][0, ei])
            pd1 = float(preds["p_death"][row_i, ei])
            sh0 = float(preds["surv_mean_hp"][0, ei])
            sh1 = float(preds["surv_mean_hp"][row_i, ei])
            p90_1 = float(preds["surv_p90_hp"][row_i, ei])
            pots_1 = float(preds["mean_pots"][row_i, ei])
            candidate = candidates[row_i - 1]
            if candidate.get("edit_kind") == "map_route" and en in local_encs:
                row_hp = cur_hp
            hp_fields = {}
            if eff_rem is not None:
                hp_fields = {
                    "exp_rem_hp_before": round(float(eff_rem[0, ei]) * max_hp, 1),
                    "exp_rem_hp_after": round(float(eff_rem[row_i, ei]) *
                                              int(candidate["state"].get("max_hp", max_hp)), 1),
                }
            disp = self.enc_label(en, lang=l)
            return {
                "encounter_id": en,
                "name_zh": disp,
                "display_name": disp,
                "p_death_before": round(pd0, 4),
                "p_death_after": round(pd1, 4),
                "delta_p_death": round(pd1 - pd0, 4),
                "surv_mean_hp_before": round(sh0, 1),
                "surv_mean_hp_after": round(sh1, 1),
                "delta_surv_hp": round(sh1 - sh0, 1),
                "surv_p90_hp_after": round(p90_1, 1),
                "mean_pots_after": round(pots_1, 2),
                **hp_fields,
                "risk_after": round(composite_risk(pd1, sh1), 1),
                "severity_after": severity_label(pd1, sh1, row_hp),
            }

        # Identify baseline top_threat_elite & primary_boss identically to evaluate_radar()
        last_elite_cf = str(base_state.get("last_elite_encounter", ""))
        base_elites = [_row_enc_snapshot(0, en, cur_hp) for en in act_elites]
        base_bosses = [_row_enc_snapshot(0, en, cur_hp) for en in act_bosses]
        elig_base_elites = [e for e in base_elites if e["encounter_id"] != last_elite_cf] or base_elites
        base_top_elite_id = max(elig_base_elites, key=lambda x: x["risk_score"])["encounter_id"]
        vis_boss_snaps = [b for b in base_bosses if b["encounter_id"] in (vis_boss, vis_boss2)]
        base_primary_boss_id = (
            max(vis_boss_snaps, key=lambda x: x["risk_score"])["encounter_id"]
            if vis_boss_snaps
            else max(base_bosses, key=lambda x: x["risk_score"])["encounter_id"]
        )

        def _act3_mean_pass_arr(pd_arr: np.ndarray, row_i: int) -> float:
            return float(np.mean([max(0.0, min(1.0, 1.0 - float(pd_arr[row_i, bi]))) for bi in act3_idxs]))

        base_a3_cur = _act3_mean_pass_arr(eff_pd, 0) if self.is_aplus_calibrated else None
        base_a3_80 = _act3_mean_pass_arr(eff_pd_80, 0) if (include_hp80 and eff_pd_80 is not None) else None

        out = []
        for idx, cand in enumerate(candidates, start=1):
            c_hp = max(1, int(cand["state"].get("hp", cur_hp)))
            is_route = cand.get("edit_kind") == "map_route"
            is_hp_delta = cand.get("edit_kind") == "hp_delta"

            per_enc_deltas = []
            d_wrisk = 0.0
            d_elite_risk = 0.0
            d_boss_risk = 0.0
            d_lethal_part = 0.0
            d_hp_part = 0.0
            w_delta_p_death = 0.0
            w_delta_surv_hp = 0.0
            w_delta_exp_rem_hp = 0.0
            c_max_hp = max(1, int(cand["state"].get("max_hp", max_hp)))
            for en in active_encs:
                ei = ENCOUNTER_TO_IDX[en]
                w = weights.get(en, 0.0)
                if w <= 0.0:
                    continue
                pd0 = float(preds["p_death"][0, ei])
                pd1 = float(preds["p_death"][idx, ei])
                sh0 = float(preds["surv_mean_hp"][0, ei])
                sh1 = float(preds["surv_mean_hp"][idx, ei])
                dp = pd1 - pd0
                dh = sh1 - sh0
                if eff_rem is not None:
                    rem0 = float(eff_rem[0, ei]) * float(max_hp)
                    rem1 = float(eff_rem[idx, ei]) * float(c_max_hp)
                    w_delta_exp_rem_hp += w * (rem1 - rem0)
                if is_hp_delta:
                    dr = pure_hp_delta_enc_risk_delta(cur_hp, c_hp, pd0, sh0, pd1, sh1)
                    if c_hp > cur_hp:
                        dp_saved = max(0.0, pd0 - pd1)
                        saved_loss = min(max(0.0, float(c_hp) - 1.0), 0.5 * (float(cur_hp) + float(c_hp)))
                        dr_l = -(100.0 - saved_loss) * dp_saved
                        dr_h = dr - dr_l
                    elif c_hp < cur_hp:
                        dp_added = max(0.0, pd1 - pd0)
                        lost_thresh = min(max(0.0, float(cur_hp) - 1.0), 0.5 * (float(cur_hp) + float(c_hp)))
                        dr_l = (100.0 - lost_thresh) * dp_added
                        dr_h = dr - dr_l
                    else:
                        dr_l = dp * (100.0 - sh0)
                        dr_h = (1.0 - pd1) * dh
                else:
                    dr = composite_risk(pd1, sh1) - composite_risk(pd0, sh0)
                    dr_l = dp * (100.0 - sh0)
                    dr_h = (1.0 - pd1) * dh
                d_wrisk += w * dr
                if en in elite_set:
                    d_elite_risk += w * dr
                elif en in boss_set:
                    d_boss_risk += w * dr
                d_lethal_part += w * dr_l
                d_hp_part += w * dr_h
                w_delta_p_death += w * dp
                w_delta_surv_hp += w * dh
                disp = self.enc_label(en, lang=l)
                per_enc_deltas.append({
                    "encounter_id": en,
                    "name_zh": disp,
                    "display_name": disp,
                    "delta_p_death": round(dp, 4),
                    "delta_surv_hp": round(dh, 1),
                    "delta_risk": round(dr, 1),
                })

            per_enc_deltas.sort(key=lambda x: x["delta_risk"])
            best_helped = per_enc_deltas[0] if per_enc_deltas else None
            worst_hurt = per_enc_deltas[-1] if per_enc_deltas else None

            # Full pre-pick threat preview for all active-act Elites, Hard Normals (v2.0) & Bosses
            per_enc_after: dict[str, dict[str, Any]] = {}
            cand_elites_after = []
            for en in act_elites:
                pair = _enc_delta_pair(idx, en, c_hp)
                per_enc_after[en] = pair
                cand_elites_after.append(pair)
            for en in self.hard_normals_by_act.get(act_nm, []):
                if en in self.enc_to_idx:
                    per_enc_after[en] = _enc_delta_pair(idx, en, c_hp)
            for en in act_bosses:
                per_enc_after[en] = _enc_delta_pair(idx, en, c_hp)

            top_elite_after = per_enc_after[base_top_elite_id]
            new_top_elite = max((e for e in cand_elites_after if e["encounter_id"] != last_elite_cf),
                                key=lambda x: x["risk_after"], default=top_elite_after)
            primary_boss_after = per_enc_after[base_primary_boss_id]

            act3_after: dict[str, Any] | None = None
            if base_a3_cur is not None:
                c_a3_cur = _act3_mean_pass_arr(eff_pd, idx)
                per_b_a3: dict[str, dict[str, float]] = {}
                for b_id, bi in zip(act3_bosses, act3_idxs):
                    b_entry: dict[str, float] = {
                        "pass_cur_before": round(max(0.0, min(1.0, 1.0 - float(eff_pd[0, bi]))), 4),
                        "pass_cur_after": round(max(0.0, min(1.0, 1.0 - float(eff_pd[idx, bi]))), 4),
                    }
                    if include_hp80 and eff_pd_80 is not None and base_a3_80 is not None:
                        b_entry["pass_80_before"] = round(max(0.0, min(1.0, 1.0 - float(eff_pd_80[0, bi]))), 4)
                        b_entry["pass_80_after"] = round(max(0.0, min(1.0, 1.0 - float(eff_pd_80[idx, bi]))), 4)
                    per_b_a3[b_id] = b_entry
                act3_after = {
                    "mean_pass_cur_before": round(base_a3_cur, 4),
                    "mean_pass_cur_after": round(c_a3_cur, 4),
                    "delta_mean_pass_cur": round(c_a3_cur - base_a3_cur, 4),
                    "per_boss": per_b_a3,
                }
                if include_hp80 and eff_pd_80 is not None and base_a3_80 is not None:
                    c_a3_80 = _act3_mean_pass_arr(eff_pd_80, idx)
                    act3_after["mean_pass_80_before"] = round(base_a3_80, 4)
                    act3_after["mean_pass_80_after"] = round(c_a3_80, 4)
                    act3_after["delta_mean_pass_80"] = round(c_a3_80 - base_a3_80, 4)

            # Full-dynamic post-edit mechanics, 4D weaknesses & 5D physical scores (so ALL tabs update on hover!)
            cst = cand["state"]
            mech_after = compute_deck_mechanics(
                cst["deck"], cst.get("relics", []), self.builder, max_energy=int(cst.get("max_energy", 3))
            )
            wks_after: list[dict[str, str]] = []
            if mech_after["p_t1_block"] < 0.72:
                wks_after.append({
                    "dim": "Turn-1 Block Gap" if is_en else "首手断防",
                    "tag": "[Exact Mech]" if is_en else "[精确机制]",
                    "level": "high" if mech_after["p_t1_block"] < 0.60 else "med",
                    "detail": (
                        f"Only {mech_after['p_t1_block']*100:.0f}% to draw block on Turn 1 ({mech_after['n_block']}/{mech_after['deck_size']})"
                        if is_en else f"首手抽到格挡牌 {mech_after['p_t1_block']*100:.0f}%（{mech_after['n_block']}/{mech_after['deck_size']} 张格挡）"
                    ),
                })
            if mech_after["p_t1_brick2"] >= 0.18 or mech_after["avg_cost"] >= 1.45:
                wks_after.append({
                    "dim": "Clunky / Heavy Hand" if is_en else "费用卡手",
                    "tag": "[Exact Mech]" if is_en else "[精确机制]",
                    "level": "high" if mech_after["p_t1_brick2"] >= 0.28 else "med",
                    "detail": (
                        f"{mech_after['p_t1_brick2']*100:.0f}% chance of ≥2 bricks on Turn 1 (avg {mech_after['avg_cost']:.2f})"
                        if is_en else f"首手 ≥2 张卡手概率 {mech_after['p_t1_brick2']*100:.0f}%，均费 {mech_after['avg_cost']:.2f}"
                    ),
                })
            if mech_after["n_aoe"] == 0 and act_nm in ("OVERGROWTH", "UNDERDOCKS", "HIVE"):
                wks_after.append({
                    "dim": "AoE Deficit" if is_en else "群攻缺口",
                    "tag": "[Exact Mech]" if is_en else "[精确机制]",
                    "level": "high" if act_nm == "HIVE" else "med",
                    "detail": "0 AoE cards in deck" if is_en else "牌库 0 张群攻牌",
                })
            if vis_boss_snaps and (primary_boss_after["p_death_after"] >= 0.20 or primary_boss_after["surv_mean_hp_after"] >= 30.0):
                wks_after.append({
                    "dim": "Boss / Scaling Risk" if is_en else "长战/Boss 风险",
                    "tag": "[Counterfactual]" if is_en else "[反事实后果]",
                    "level": "high" if primary_boss_after["p_death_after"] >= 0.40 else "med",
                    "detail": (
                        f"Act Boss {primary_boss_after['display_name']}: {primary_boss_after['p_death_after']*100:.0f}% lethal, avg -{primary_boss_after['surv_mean_hp_after']:.0f} HP"
                        if is_en else f"本幕 Boss {primary_boss_after['display_name']} 致死 {primary_boss_after['p_death_after']*100:.0f}%、均掉 {primary_boss_after['surv_mean_hp_after']:.0f} HP"
                    ),
                })

            a3_ref_pass = 0.5
            if act3_after:
                a3_ref_pass = act3_after["mean_pass_cur_after"]
                if c_hp < max(1, round(0.80 * int(cst["max_hp"]))):
                    a3_ref_pass = act3_after.get("mean_pass_80_after", a3_ref_pass)
            cand_elites_for_5d = [
                {**p, "is_last_elite": (p["encounter_id"] == last_elite_cf)} for p in cand_elites_after
            ]
            s5d_after = compute_5d_scores(
                base_state if is_route else cst,
                cand_elites_for_5d,
                mech_after,
                a3_ref_pass,
                p_death_key="p_death_after",
                surv_hp_key="surv_mean_hp_after",
            )
            burst_a = s5d_after["burst_aoe"]
            t1_a = s5d_after["t1_stability"]
            endgame_a = s5d_after["endgame_scaling"]
            sustain_a = s5d_after["sustain"]

            a3_note = ""
            if act3_after is not None:
                da3_pp = float(act3_after.get("delta_mean_pass_cur", 0.0)) * 100.0
                if abs(da3_pp) >= 1.5:
                    a3_note = (
                        f"; Act-3 pass {da3_pp:+.0f}%"
                        if is_en
                        else f"；三层通过率 {da3_pp:+.0f}%"
                    )

            plain_explain = (
                f"Act risk score {d_wrisk:+.1f} = Elites({w_el_pct}%) {d_elite_risk:+.1f} + Boss({w_bo_pct}%) {d_boss_risk:+.1f} "
                f"[lethal part {d_lethal_part:+.1f}, HP part {d_hp_part:+.1f}; lower = safer]"
                if is_en
                else f"本幕综合风险分 {d_wrisk:+.1f} = 精英({w_el_pct}%) {d_elite_risk:+.1f} + Boss({w_bo_pct}%) {d_boss_risk:+.1f}"
                f"（死亡项 {d_lethal_part:+.1f} + 生还损血项 {d_hp_part:+.1f}；负值越低越稳）"
            )
            risk_breakdown: dict[str, Any] = {
                "elite_weight_pct": w_el_pct,
                "boss_weight_pct": w_bo_pct,
                "delta_elite_risk": round(d_elite_risk, 2),
                "delta_boss_risk": round(d_boss_risk, 2),
                "delta_lethal_part": round(d_lethal_part, 2),
                "delta_hp_part": round(d_hp_part, 2),
                "weighted_delta_lethal_pp": round(w_delta_p_death * 100.0, 2),
                "weighted_delta_surv_hp": round(w_delta_surv_hp, 2),
                "weighted_delta_exp_rem_hp": round(w_delta_exp_rem_hp, 2) if eff_rem is not None else None,
                "plain_explain": plain_explain,
            }

            if d_wrisk <= -1.0 and best_helped:
                summary = (
                    f"[Counterfactual] {cand['label']}: Act risk score {d_wrisk:+.1f} "
                    f"(Elites {d_elite_risk:+.1f} + Boss {d_boss_risk:+.1f}; best vs {best_helped['display_name']}: "
                    f"lethal {best_helped['delta_p_death']*100:+.1f}% / HP {best_helped['delta_surv_hp']:+.1f}{a3_note})"
                    if is_en
                    else f"[反事实后果] {cand['label']}：本幕综合风险分 {d_wrisk:+.1f}"
                    f"（精英 {d_elite_risk:+.1f} + Boss {d_boss_risk:+.1f}；最受益 {best_helped['display_name']} "
                    f"致死 {best_helped['delta_p_death']*100:+.1f}% / 掉血 {best_helped['delta_surv_hp']:+.1f} HP{a3_note}）"
                )
            elif d_wrisk >= 1.0 and worst_hurt:
                summary = (
                    f"[Counterfactual] {cand['label']}: Act risk score {d_wrisk:+.1f} "
                    f"(Elites {d_elite_risk:+.1f} + Boss {d_boss_risk:+.1f}; worst vs {worst_hurt['display_name']}: "
                    f"{worst_hurt['delta_risk']:+.1f}{a3_note})"
                    if is_en
                    else f"[反事实后果] {cand['label']}：本幕综合风险分上升 {d_wrisk:+.1f}"
                    f"（精英 {d_elite_risk:+.1f} + Boss {d_boss_risk:+.1f}；最受损 {worst_hurt['display_name']} "
                    f"{worst_hurt['delta_risk']:+.1f}{a3_note}）"
                )
            else:
                summary = (
                    f"[Counterfactual] {cand['label']}: roughly neutral this act (Δ={d_wrisk:+.1f} = Elites {d_elite_risk:+.1f} + Boss {d_boss_risk:+.1f}{a3_note})"
                    if is_en
                    else f"[反事实后果] {cand['label']}：本幕即战力接近持平（Δ={d_wrisk:+.1f} = 精英 {d_elite_risk:+.1f} + Boss {d_boss_risk:+.1f}{a3_note}）"
                )

            item_out: dict[str, Any] = {
                "key": cand.get("key", cand["label"]),
                "action_idx": int(cand.get("action_idx", -1)),
                "edit_kind": str(cand.get("edit_kind", "")),
                "label": cand["label"],
                "delta_weighted_risk": round(d_wrisk, 2),
                "delta_exp_rem_hp": round(w_delta_exp_rem_hp, 2) if eff_rem is not None else None,
                "risk_breakdown": risk_breakdown,
                "hp_after": c_hp,
                "gold_after": int(cst.get("gold", base_state.get("gold", 0))),
                "most_helped": best_helped,
                "most_hurt": worst_hurt if (worst_hurt and worst_hurt["delta_risk"] > 0.5) else None,
                "top_elite_after": top_elite_after,
                "new_top_elite": new_top_elite if new_top_elite["encounter_id"] != base_top_elite_id else None,
                "primary_boss_after": primary_boss_after,
                "act3_endgame_after": act3_after,
                "per_encounter_after": per_enc_after,
                "deck_mechanics_after": mech_after,
                "weaknesses_4d_after": wks_after,
                "scores_5d_after": {
                    "burst_aoe": burst_a,
                    "t1_stability": t1_a,
                    "endgame_scaling": endgame_a,
                    "sustain": sustain_a,
                },
                "summary": summary,
            }
            if "card_id" in cand:
                item_out["card_id"] = cand["card_id"]
                item_out["upgrade"] = int(cand.get("upgrade", 0))
                item_out["enchantment"] = str(cand.get("enchantment", ""))
                target = item_out["upgrade"] + int(cand.get("edit_kind") == "upgrade_card")
                item_out["model_level_capped"] = bool(cand.get("model_level_capped") or target > 3)
            if "potion_id" in cand:
                item_out["potion_id"] = cand["potion_id"]
            if "relic_id" in cand:
                item_out["relic_id"] = cand["relic_id"]
            if "price" in cand:
                item_out["price"] = int(cand["price"])
            out.append(item_out)
        return out

    def is_card_removable(
        self,
        cname: str,
        upg: int = 0,
        ench: str = "",
        state: dict[str, Any] | None = None,
    ) -> bool:
        """Exact STS2 v0.114.0 CardModel.IsRemovable: !Keywords.Contains(CardKeyword.Eternal)."""
        cn = str(cname)
        if cn in self.unremovable_cards:
            return False
        if state:
            for uc in state.get("unremovable_cards") or ():
                if len(uc) >= 3 and str(uc[0]) == cn and int(uc[1]) == int(upg) and str(uc[2] or "") == str(ench or ""):
                    return False
                if len(uc) == 1 and str(uc[0]) == cn:
                    return False
        return True

    def pick_best_default_removal(self, state: dict[str, Any]) -> tuple[str, int, str] | None:
        """Pick a realistic removable card for Shop Card Removal preview (never Eternal cards!)."""
        deck = state.get("deck", [])
        # 1. Removable non-Eternal Curses first
        for cn, upg, ench, _ in deck:
            if str(cn) in self.curse_cards and self.is_card_removable(str(cn), int(upg), str(ench or ""), state):
                return (str(cn), int(upg), str(ench or ""))
        # 2. Basic Strike / Defend of any character
        for prefix in ("STRIKE_", "DEFEND_"):
            for cn, upg, ench, _ in deck:
                if str(cn).startswith(prefix) and self.is_card_removable(str(cn), int(upg), str(ench or ""), state):
                    return (str(cn), int(upg), str(ench or ""))
        # 3. Any removable card
        for cn, upg, ench, _ in deck:
            if self.is_card_removable(str(cn), int(upg), str(ench or ""), state):
                return (str(cn), int(upg), str(ench or ""))
        return None

    def compute_wishlist(self, state: dict[str, Any], top_k: int = 5, lang: str = "zh") -> dict[str, Any]:
        """Batch-scan entire legal class card pool (+c) plus deck removals (-c) and upgrades."""
        l = normalize_lang(lang)
        is_en = (l == "en")
        char_nm = str(state.get("character", "IRONCLAD"))
        act_nm = str(state.get("act_name", "OVERGROWTH"))
        cache_key = state_key(state, l, self.native_game_lang, top_k)
        if cache_key == self._wishlist_cache_key and self._wishlist_cache_val is not None:
            cached = dict(self._wishlist_cache_val)
            cached["cached"] = True
            return cached

        t0 = time.perf_counter()
        pool = self.char_pools.get(char_nm, self.char_pools.get("IRONCLAD", []))
        active_encs, weights = self._active_weights(state)

        batch_states: list[dict[str, Any]] = [state]
        add_meta: list[str] = []
        for cid in pool:
            st = dict(state)
            st["deck"] = edit_deck(state["deck"], add_cards=[(cid, 0, 1)])
            batch_states.append(st)
            add_meta.append(cid)

        # Unique removable cards currently in deck (strictly excluding Eternal/unremovable cards!)
        deck_size = sum(int(x[3]) for x in state["deck"])
        rem_meta: list[tuple[str, int, str]] = []
        if deck_size > 5:
            seen_rem: set[tuple[str, int, str]] = set()
            for cname, upg, ench, _ in state["deck"]:
                cn = str(cname)
                u = int(upg)
                if not self.is_card_removable(cn, u, str(ench or ""), state):
                    continue
                key = (cn, u, str(ench or ""))
                if key in seen_rem:
                    continue
                seen_rem.add(key)
                st = dict(state)
                st["deck"] = edit_deck(state["deck"], remove_cards=[(*key, 1)])
                batch_states.append(st)
                rem_meta.append(key)

        # Unique upgradable cards currently in deck (preserving enchantments & supporting multi-upgrade cards!)
        upg_meta: list[tuple[str, int, str]] = []
        seen_upg: set[tuple[str, int, str]] = set()
        for cname, upg, ench, _ in state["deck"]:
            cn = str(cname)
            u_cur = int(upg)
            max_u = int(self.max_upgrade_level.get(cn, 1 if cn in self.upgradable_cards else 0))
            ukey = (cn, u_cur, str(ench or ""))
            if u_cur < max_u and ukey not in seen_upg:
                seen_upg.add(ukey)
                st = dict(state)
                st["deck"] = upgrade_deck_card(state["deck"], cn, upg=u_cur, ench=str(ench or ""))
                batch_states.append(st)
                upg_meta.append(ukey)

        cur_hp_w = max(1, int(state.get("hp", 80)))
        max_hp_w = max(1, int(state.get("max_hp", 80)))
        preds = self._calibrate_same_hp_preds(self.predict_states(batch_states), cur_hp_w, max_hp_w)
        base_wrisk = self.weighted_risk_for_row(preds, 0, weights)
        has_rem_w = "exp_rem_hp_frac" in preds

        def _row_entry(row_i: int, cid: str, upg: int = 0, clamp_dom_upgrade: bool = False) -> dict[str, Any]:
            d_wr = 0.0
            d_rem_hp = 0.0
            best_enc = None
            best_dr = 1e9
            best_dp = 0.0
            best_dh = 0.0
            for en in active_encs:
                w = weights.get(en, 0.0)
                if w <= 0.0:
                    continue
                ei = ENCOUNTER_TO_IDX[en]
                pd0 = float(preds["p_death"][0, ei])
                sh0 = float(preds["surv_mean_hp"][0, ei])
                dp = float(preds["p_death"][row_i, ei]) - pd0
                dh = float(preds["surv_mean_hp"][row_i, ei]) - sh0
                if clamp_dom_upgrade:
                    dp = min(0.0, dp)
                    r0_e = composite_risk(pd0, sh0)
                    r1_e = composite_risk(max(0.0, min(1.0, pd0 + dp)), max(0.0, sh0 + dh))
                    if r1_e > r0_e:
                        dh = min(0.0, dh)
                pd1 = max(0.0, min(1.0, pd0 + dp))
                sh1 = max(0.0, sh0 + dh)
                dr = composite_risk(pd1, sh1) - composite_risk(pd0, sh0)
                d_wr += w * dr
                if has_rem_w:
                    drem_e = (float(preds["exp_rem_hp_frac"][row_i, ei]) - float(preds["exp_rem_hp_frac"][0, ei])) * float(max_hp_w)
                    if clamp_dom_upgrade:
                        drem_e = max(0.0, drem_e)
                    d_rem_hp += w * drem_e
                if dr < best_dr:
                    best_dr = dr
                    best_enc = en
                    best_dp = dp
                    best_dh = dh
            enc_disp = self.enc_label(best_enc, lang=l) if best_enc else ""
            row_out: dict[str, Any] = {
                "card_id": cid,
                "upgrade": upg,
                "display_name": self.card_label(cid, upg, lang=l),
                "delta_risk": round(d_wr, 2),
                "top_saved_encounter": best_enc or "",
                "top_saved_zh": enc_disp,
                "top_saved_delta_risk": round(best_dr, 1) if best_enc else 0.0,
                "top_saved_detail": (
                    (f"{enc_disp}: lethal {best_dp*100:+.1f}% / HP {best_dh:+.1f}" if is_en else f"{enc_disp}: 致死 {best_dp*100:+.1f}% / 掉血 {best_dh:+.1f} HP")
                    if best_enc else ""
                ),
            }
            if has_rem_w:
                row_out["delta_exp_rem_hp"] = round(d_rem_hp, 2)
            return row_out

        add_rows = [_row_entry(1 + i, cid, 0) for i, cid in enumerate(add_meta)]
        add_rows_sorted = sorted(add_rows, key=lambda x: x["delta_risk"])

        # Removal ranking: permanent full-run decision!
        # Strictly separate removable Curses -> Basic starter cards (Strike/Defend) -> clunky non-basics,
        # combining immediate Act Δrisk, Act-3 Boss Δpass, and exact hypergeometric core-draw lift so
        # Strike & Defend are never hidden just because removing 1 of 5 copies barely moves Act-1 single-fight risk.
        act3_idxs = [ENCOUNTER_TO_IDX[b] for b in ACT_ENCOUNTERS["GLORY"]["bosses"]]
        base_a3_pass = float(np.mean([max(0.0, min(1.0, 1.0 - float(preds["p_death"][0, bi]))) for bi in act3_idxs]))
        add_delta_a3: dict[str, float] = {}
        for i, cid in enumerate(add_meta):
            a3_i = float(np.mean([max(0.0, min(1.0, 1.0 - float(preds["p_death"][1 + i, bi]))) for bi in act3_idxs]))
            add_delta_a3[cid] = round(a3_i - base_a3_pass, 4)
        # Unique non-Strike/Defend starter signature cards across all 6 STS2 characters (verified from catalog.json)
        signature_basics = frozenset({
            "BASH", "NEUTRALIZE", "SURVIVOR", "ZAP", "DUALCAST",
            "FALLING_STAR", "VENERATE", "BODYGUARD", "UNLEASH", "FOOLISH_SHOT",
        })
        n_basic_or_curse = sum(
            int(cnt) for cn, _, _, cnt in state["deck"]
            if str(cn) in self.curse_cards
            or str(cn).startswith(("STRIKE_", "DEFEND_"))
            or (str(self.builder.card_meta_by_name.get(str(cn), {}).get("rarity", "")).upper() == "BASIC" and str(cn) not in signature_basics)
        )
        n_core = max(0, deck_size - n_basic_or_curse)
        rem_offset = 1 + len(add_meta)
        rem_rows = []
        for i, (cid, upg, ench) in enumerate(rem_meta):
            ri = rem_offset + i
            entry = _row_entry(ri, cid, upg)
            entry["enchantment"] = ench
            if ench:
                entry["display_name"] += f" [{ench}]"
            a3_pass = float(np.mean([max(0.0, min(1.0, 1.0 - float(preds["p_death"][ri, bi]))) for bi in act3_idxs]))
            d_a3 = a3_pass - base_a3_pass
            rar = str(self.builder.card_meta_by_name.get(cid, {}).get("rarity", "")).upper()
            is_curse = cid in self.curse_cards
            is_basic = cid.startswith(("STRIKE_", "DEFEND_")) or (rar == "BASIC" and cid not in signature_basics)
            # Exact Turn-1 expected core-card draw lift when thinning 1 card from deck_size -> deck_size-1
            core_lift = (5.0 * n_core / max(1, deck_size - 1) - 5.0 * n_core / max(1, deck_size)) if (n_core > 0 and deck_size > 5) else 0.0
            entry["delta_act3_pass"] = round(d_a3, 4)
            entry["is_basic"] = is_basic
            entry["is_curse"] = is_curse
            if is_curse:
                entry["remove_reason"] = "Removable curse" if is_en else "可删诅咒"
                tier = 0
            elif is_basic:
                entry["remove_reason"] = (
                    f"Starter thin (+{core_lift:.2f} core/T1)" if (is_en and core_lift >= 0.05)
                    else ("Starter thin" if is_en else (f"精简基础牌(首手核心+{core_lift:.2f}张)" if core_lift >= 0.05 else "精简基础牌"))
                )
                tier = 1
            else:
                entry["remove_reason"] = "Reduces Act clunk" if is_en else "本幕去卡手"
                tier = 2
            entry["_tier"] = tier
            entry["_sort_val"] = entry["delta_risk"] - 25.0 * d_a3
            rem_rows.append(entry)

        curse_rems = sorted([x for x in rem_rows if x["_tier"] == 0], key=lambda x: x["_sort_val"])
        basic_rems = sorted([x for x in rem_rows if x["_tier"] == 1], key=lambda x: x["_sort_val"])
        other_rems = sorted(
            [x for x in rem_rows if x["_tier"] == 2 and x["delta_risk"] <= -1.5 and x["delta_act3_pass"] >= -0.02],
            key=lambda x: x["_sort_val"],
        )
        top_rem_raw = (curse_rems + basic_rems[:2] + other_rems[:1])[:3]
        if not top_rem_raw:
            top_rem_raw = sorted(rem_rows, key=lambda x: x["_sort_val"])[:2]
        top_remove = [{k: v for k, v in x.items() if not k.startswith("_")} for x in top_rem_raw]

        upg_offset = rem_offset + len(rem_meta)
        upg_rows = []
        for i, (cid, from_u, ench) in enumerate(upg_meta):
            row = _row_entry(upg_offset + i, cid, from_u + 1,
                             clamp_dom_upgrade=cid in self.strictly_dominant_upgrades)
            row.update(from_upgrade=from_u, enchantment=ench, model_level_capped=from_u >= 3)
            if ench:
                row["display_name"] += f" [{ench}]"
            upg_rows.append(row)

        def _upg_sort_key(x: dict[str, Any]) -> tuple[float, float, int, int, str]:
            cid_u = str(x["card_id"])
            is_basic_sd = 1 if cid_u.startswith(("STRIKE_", "DEFEND_")) else 0
            cost_drop = int(self.upgrade_cost_drop.get(cid_u, 0))
            # Use 7th head unconditional expected remaining HP gain as primary tie-breaker when delta_risk is close!
            d_rem = float(x.get("delta_exp_rem_hp", 0.0) or 0.0)
            return (float(x["delta_risk"]), -d_rem, is_basic_sd, -cost_drop, cid_u)

        upg_rows.sort(key=_upg_sort_key)

        res = {
            "character": char_nm,
            "act_name": act_nm,
            "pool_size": len(add_meta),
            "base_weighted_risk": round(base_wrisk, 2),
            "top_add": add_rows_sorted[:top_k],
            "anti_wishlist": list(reversed(add_rows_sorted[-3:])),
            "top_remove": top_remove,
            "top_upgrade": upg_rows[:2],
            "all_pool_delta_risk": {x["card_id"]: x["delta_risk"] for x in add_rows},
            "all_pool_delta_act3": add_delta_a3,
            "wishlist_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "cached": False,
        }
        self._wishlist_cache_key = cache_key
        self._wishlist_cache_val = res
        return res
