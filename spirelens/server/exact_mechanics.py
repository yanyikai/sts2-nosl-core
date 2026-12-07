#!/usr/bin/env python3
"""[精确机制] Zero-weight exact combinatorial draw math & provable combat dominance alerts.

100% deterministic, zero neural weights, zero dependence on any main policy version.
Follows docs/dominance.md strictly:
  - Spectator-only alerts (never alters policy logits or blocks player actions).
  - Hard counterexample guards: any trigger that creates a genuine resource trade-off
    (e.g. Toy Ornithopter healing when HP < MaxHP, Fruit Juice, Pen Nib=9, Orichalcum,
    Thorns/Sharp Hide, Artifact, Beat of Death, Time Warp, Pain/Normality, Velvet Choker,
    Pocketwatch, Revive/Spore Cloud) immediately suppresses the alert (0% false positives).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from radar_dataset import RadarFeatureBuilder

# --------------------------------------------------------------------------- Exact Draw Math

DRAW_BONUS_RELICS: dict[str, int] = {
    "BAG_OF_PREPARATION": 2,
    "RING_OF_THE_SNAKE": 2,
    "RING_OF_THE_DRAKE": 2,
    "SNECKO_EYE": 2,
    "BIG_MUSHROOM": -2,
}


def prob_at_least_k(pop_size: int, n_success: int, n_draw: int, k: int = 1) -> float:
    """Exact hypergeometric P(X >= k) when drawing n_draw without replacement from pop_size."""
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
    # P(X < k) = sum_{i=0..k-1} C(K, i) * C(N-K, n-i) / C(N, n)
    fail = 0
    n_fail_pop = pop_size - n_success
    for i in range(k):
        if i <= n_success and (n_draw - i) <= n_fail_pop and (n_draw - i) >= 0:
            fail += math.comb(n_success, i) * math.comb(n_fail_pop, n_draw - i)
    return max(0.0, min(1.0, 1.0 - (fail / total)))


# v0.114.0 RelicModel.ShowCounter/DisplayAmount immediately after acquisition,
# outside combat. Combat-only counters are not visible until combat starts.
_INITIAL_COUNTERS = dict.fromkeys((
    "BOOK_OF_FIVE_RINGS", "BYRDPIP", "FAKE_HAPPY_FLOWER", "FISHING_ROD",
    "GALACTIC_DUST", "GIRYA", "HAPPY_FLOWER", "IRON_CLUB", "JOSS_PAPER",
    "LASTING_CANDY", "NUNCHAKU", "PAELS_WING", "PENDULUM", "PEN_NIB",
    "POLLINOUS_CORE", "PUMPKIN_CANDLE", "SWORD_OF_STONE", "TOY_BOX", "TUNING_FORK",
), 0)
_INITIAL_COUNTERS.update(EMBER_TEA=5, SILVER_CRUCIBLE=3, WINGED_BOOTS=3, WONGOS_MYSTERY_TICKET=5, WUPPY=60)


def initial_relic_counter(rid: str) -> int:
    return _INITIAL_COUNTERS.get(rid, -1)


def rest_heal_amount(max_hp: int, relic_names: set[str]) -> int:
    """HealRestSiteOption and RegalPillow add decimals before HP is truncated."""
    return max_hp * 3 // 10 + (15 if "REGAL_PILLOW" in relic_names else 0)


def _card_props(cname: str, upg: int, builder: RadarFeatureBuilder) -> dict[str, Any]:
    meta = builder.card_meta_by_name.get(cname)
    if meta is None:
        return {
            "type": "Skill",
            "cost": 1,
            "star_cost": 0,
            "costs_x": False,
            "gains_block": False,
            "is_aoe": False,
            "is_innate": False,
            "is_exhaust": False,
            "is_unplayable": False,
            "is_basic": False,
            "is_curse_status": False,
            "damage": 0.0,
            "block": 0.0,
        }
    # Use upgraded level metadata & static table when upg >= 1 (fixes 37 cards whose Innate/Exhaust/star_cost change on upgrade!)
    cid = builder.card_to_id.get(cname, 1)
    lv_slot = 1 if upg >= 1 else 0
    st = builder.card_static[cid, lv_slot]
    levels = getattr(builder, "card_levels_by_name", {}).get(cname)
    lv_meta = levels[min(lv_slot, len(levels) - 1)] if levels else meta
    kws = set(lv_meta.get("keywords", ()))
    ctype = str(lv_meta.get("type", meta.get("type", "Skill")))
    cost_raw = float(st[0]) * 3.0 if float(st[0]) >= 0 else -1.0
    star_raw = int(lv_meta.get("star_cost", 0) or 0)
    star_cost = max(0, star_raw)
    # Prefer upgraded static bits (19=Exhaust, 20=Innate, 23=Unplayable) when card_static is populated
    is_exhaust = bool(st[19] > 0.5) if float(st[19]) in (0.0, 1.0) and levels is None else ("Exhaust" in kws)
    is_innate = bool(st[20] > 0.5) if float(st[20]) in (0.0, 1.0) and levels is None else ("Innate" in kws)
    is_unplayable = ("Unplayable" in kws) or bool(st[23] > 0.5) or (ctype in ("Curse", "Status") and cost_raw < 0)
    return {
        "type": ctype,
        "cost": cost_raw,
        "star_cost": star_cost,
        "costs_x": bool(st[1] > 0.5),
        "gains_block": bool(st[2] > 0.5),
        "is_aoe": bool(st[3] > 0.5),
        "is_basic": bool(st[4] > 0.5),
        "is_innate": is_innate,
        "is_exhaust": is_exhaust,
        "is_unplayable": is_unplayable,
        "is_curse_status": ctype in ("Curse", "Status"),
        # The catalog stores only levels 0 and 1. Dingy Dagger increments
        # CurrentUpgradeLevel before applying its 3 + level bonus.
        "damage": (7 + 3 * upg + upg * (upg + 1) // 2 if cname == "DINGY_DAGGER"
                   else float(math.expm1(float(st[26]) * 3.5))),
        "block": float(math.expm1(float(st[27]) * 3.5)),
    }


def compute_deck_mechanics(
    deck: list[list[Any]],
    relics: list[list[Any]],
    builder: RadarFeatureBuilder,
    max_energy: int = 3,
) -> dict[str, Any]:
    """Compute exact two-stage shuffle-aware Turn-1 draw probabilities and cost/cycle metrics."""
    relic_names = {str(r[0]) for r in relics}
    base_draw = 5 + sum(bonus for rname, bonus in DRAW_BONUS_RELICS.items() if rname in relic_names)
    base_draw = max(1, min(10, base_draw))

    total_cards = 0
    non_exhaust = 0
    innate_total = 0
    innate_block = 0
    innate_atk = 0
    innate_aoe = 0
    innate_power = 0
    innate_brick = 0

    pool_total = 0
    pool_block = 0
    pool_atk = 0
    pool_aoe = 0
    pool_power = 0
    pool_brick = 0

    n_block = n_atk = n_aoe = n_power = n_brick = n_upgraded = 0
    cost_sum = 0.0
    playable_cnt = 0
    cost_hist = {"0": 0, "1": 0, "2": 0, "3+": 0, "X": 0, "unplayable": 0}

    for item in deck:
        cname, upg, _, cnt = str(item[0]), int(item[1]), str(item[2] or ""), int(item[3])
        if cnt <= 0:
            continue
        p = _card_props(cname, upg, builder)
        total_cards += cnt
        # Powers leave the cycle permanently once played (same steady-state cycle effect as Exhaust)
        if not p["is_exhaust"] and p["type"] != "Power":
            non_exhaust += cnt
        if upg >= 1:
            n_upgraded += cnt

        is_brick = (
            p["is_unplayable"]
            or p["is_curse_status"]
            or (p["cost"] >= max(3, max_energy))
            or (p["star_cost"] >= 3)
        )
        is_blk = p["gains_block"]
        is_atk = (p["type"] == "Attack")
        is_aoe = p["is_aoe"]
        is_pwr = (p["type"] == "Power")

        if is_blk:
            n_block += cnt
        if is_atk:
            n_atk += cnt
        if is_aoe:
            n_aoe += cnt
        if is_pwr:
            n_power += cnt
        if is_brick:
            n_brick += cnt

        if p["is_innate"]:
            innate_total += cnt
            if is_blk:
                innate_block += cnt
            if is_atk:
                innate_atk += cnt
            if is_aoe:
                innate_aoe += cnt
            if is_pwr:
                innate_power += cnt
            if is_brick:
                innate_brick += cnt
        else:
            pool_total += cnt
            if is_blk:
                pool_block += cnt
            if is_atk:
                pool_atk += cnt
            if is_aoe:
                pool_aoe += cnt
            if is_pwr:
                pool_power += cnt
            if is_brick:
                pool_brick += cnt

        if p["is_unplayable"]:
            cost_hist["unplayable"] += cnt
        elif p["costs_x"]:
            cost_hist["X"] += cnt
        else:
            c = round(p["cost"])
            cost_sum += max(0.0, p["cost"]) * cnt
            playable_cnt += cnt
            if c <= 0:
                cost_hist["0"] += cnt
            elif c == 1:
                cost_hist["1"] += cnt
            elif c == 2:
                cost_hist["2"] += cnt
            else:
                cost_hist["3+"] += cnt

    # Two-stage Turn-1 draw: first draw up to base_draw innate cards, then remaining slots from non-innate pool
    rem_draw = max(0, base_draw - innate_total)

    def _t1_prob_at_least(inn_k: int, pool_k: int, need: int = 1) -> float:
        if innate_total == 0:
            return prob_at_least_k(pool_total, pool_k, base_draw, need)
        if innate_total <= base_draw:
            if inn_k >= need:
                return 1.0
            return prob_at_least_k(pool_total, pool_k, rem_draw, need - inn_k)
        # More innate cards than hand size: random subset of innate cards fills T1 hand
        return prob_at_least_k(innate_total, inn_k, base_draw, need)

    p_t1_block = _t1_prob_at_least(innate_block, pool_block, 1)
    p_t1_attack = _t1_prob_at_least(innate_atk, pool_atk, 1)
    p_t1_aoe = _t1_prob_at_least(innate_aoe, pool_aoe, 1)
    p_t1_power = _t1_prob_at_least(innate_power, pool_power, 1)
    p_t1_brick2 = _t1_prob_at_least(innate_brick, pool_brick, 2)
    p_t1_key_card = prob_at_least_k(pool_total, 1, rem_draw, 1) if rem_draw > 0 else 0.0

    avg_cost = (cost_sum / playable_cnt) if playable_cnt > 0 else 0.0
    cycle_turns = math.ceil(max(1, non_exhaust) / 5.0)

    return {
        "deck_size": total_cards,
        "non_exhaust_size": non_exhaust,
        "cycle_turns": cycle_turns,
        "t1_draw_size": base_draw,
        "avg_cost": round(avg_cost, 3),
        "n_block": n_block,
        "n_attack": n_atk,
        "n_aoe": n_aoe,
        "n_power": n_power,
        "n_brick": n_brick,
        "n_upgraded": n_upgraded,
        "cost_hist": cost_hist,
        "p_t1_block": round(p_t1_block, 4),
        "p_t1_attack": round(p_t1_attack, 4),
        "p_t1_aoe": round(p_t1_aoe, 4),
        "p_t1_power": round(p_t1_power, 4),
        "p_t1_brick2": round(p_t1_brick2, 4),
        "p_t1_any_single_key": round(p_t1_key_card, 4),
    }


def compare_deck_mechanics(
    base_deck: list[list[Any]],
    cand_deck: list[list[Any]],
    relics: list[list[Any]],
    builder: RadarFeatureBuilder,
    label: str = "候选",
    max_energy: int = 3,
    lang: str = "zh",
) -> dict[str, Any]:
    """Return exact delta metrics & concise [精确机制]/[Exact Mech] bullets between base and candidate deck."""
    is_en = (lang or "zh").strip().lower().startswith("en")
    m0 = compute_deck_mechanics(base_deck, relics, builder, max_energy=max_energy)
    m1 = compute_deck_mechanics(cand_deck, relics, builder, max_energy=max_energy)

    d_blk = (m1["p_t1_block"] - m0["p_t1_block"]) * 100.0
    d_aoe = (m1["p_t1_aoe"] - m0["p_t1_aoe"]) * 100.0
    d_brk = (m1["p_t1_brick2"] - m0["p_t1_brick2"]) * 100.0
    d_key = (m1["p_t1_any_single_key"] - m0["p_t1_any_single_key"]) * 100.0
    d_cost = m1["avg_cost"] - m0["avg_cost"]

    bullets: list[str] = []
    if abs(d_blk) >= 1.5:
        bullets.append(
            f"[Exact Mech] {label}: Turn-1 block draw {m0['p_t1_block']*100:.1f}% → {m1['p_t1_block']*100:.1f}% ({d_blk:+.1f} pp)"
            if is_en
            else f"[精确机制] {label}使首手抽到格挡牌概率 {m0['p_t1_block']*100:.1f}% → {m1['p_t1_block']*100:.1f}%（{d_blk:+.1f} pp）"
        )
    if abs(d_aoe) >= 2.0:
        bullets.append(
            f"[Exact Mech] {label}: Turn-1 AoE draw {m0['p_t1_aoe']*100:.1f}% → {m1['p_t1_aoe']*100:.1f}% ({d_aoe:+.1f} pp)"
            if is_en
            else f"[精确机制] {label}使首手抽到群攻牌概率 {m0['p_t1_aoe']*100:.1f}% → {m1['p_t1_aoe']*100:.1f}%（{d_aoe:+.1f} pp）"
        )
    if abs(d_brk) >= 1.5:
        bullets.append(
            f"[Exact Mech] {label}: Turn-1 ≥2 brick/heavy odds {m0['p_t1_brick2']*100:.1f}% → {m1['p_t1_brick2']*100:.1f}% ({d_brk:+.1f} pp)"
            if is_en
            else f"[精确机制] {label}使首手卡手（≥2 张高费/废牌）概率 {m0['p_t1_brick2']*100:.1f}% → {m1['p_t1_brick2']*100:.1f}%（{d_brk:+.1f} pp）"
        )
    if m1["deck_size"] != m0["deck_size"]:
        bullets.append(
            (
                f"[Exact Mech] Deck {m0['deck_size']} → {m1['deck_size']} (cycle {m0['cycle_turns']} → {m1['cycle_turns']}t), "
                f"single key card T1 {m0['p_t1_any_single_key']*100:.1f}% → {m1['p_t1_any_single_key']*100:.1f}% ({d_key:+.1f} pp), "
                f"avg cost {m0['avg_cost']:.2f} → {m1['avg_cost']:.2f}"
            )
            if is_en
            else (
                f"[精确机制] 牌库厚度 {m0['deck_size']} → {m1['deck_size']}（轮转 {m0['cycle_turns']} → {m1['cycle_turns']} 回合），"
                f"单张核心牌首手命中率 {m0['p_t1_any_single_key']*100:.1f}% → {m1['p_t1_any_single_key']*100:.1f}%（{d_key:+.1f} pp），均费 {m0['avg_cost']:.2f} → {m1['avg_cost']:.2f}"
            )
        )
    elif abs(d_cost) >= 0.03:
        bullets.append(
            f"[Exact Mech] Avg cost {m0['avg_cost']:.2f} → {m1['avg_cost']:.2f} ({d_cost:+.2f})"
            if is_en
            else f"[精确机制] 牌库均费 {m0['avg_cost']:.2f} → {m1['avg_cost']:.2f}（{d_cost:+.2f}）"
        )

    if not bullets:
        bullets.append(
            f"[Exact Mech] {label} leaves Turn-1 draw probabilities unchanged ({m1['deck_size']} cards, avg cost {m1['avg_cost']:.2f})"
            if is_en
            else f"[精确机制] {label}不改变首手抽牌概率结构（牌库 {m1['deck_size']} 张，均费 {m1['avg_cost']:.2f}）"
        )

    return {
        "base": m0,
        "cand": m1,
        "deltas": {
            "p_t1_block_pp": round(d_blk, 2),
            "p_t1_aoe_pp": round(d_aoe, 2),
            "p_t1_brick2_pp": round(d_brk, 2),
            "p_t1_key_pp": round(d_key, 2),
            "avg_cost": round(d_cost, 3),
            "deck_size": m1["deck_size"] - m0["deck_size"],
        },
        "bullets": bullets,
    }


# --------------------------------------------------------------------------- Option-A Combat Dominance Alerts

# Potions strictly combat-only (no carry-over HP/MaxHP/card/relic/gold benefit after combat ends)
STRICT_COMBAT_ONLY_DEFENSIVE_POTIONS: frozenset[str] = frozenset({
    "BLOCK_POTION",
    "DEXTERITY_POTION",
    "SPEED_POTION",
    "LIQUID_BRONZE",
    "BLESSING_OF_THE_FORGE",
    "FOCUS_POTION",
    "DISTILLED_CHAOS",
    "SWIFT_POTION",
    "WEAK_POTION",
    "BEETLE_JUICE",
    "FORTIFIER",
    "HEART_OF_IRON",
    "LUCKY_TONIC",
    "SHACKLING_POTION",
    "SHIP_IN_A_BOTTLE",
    "STABLE_SERUM",
    "GHOST_IN_A_JAR",
    "POTION_OF_BINDING",
})

# Potions that ALWAYS have permanent / cross-combat / healing / merchant-gold value -> NEVER flag as lethal waste
PERMANENT_OR_HEAL_POTIONS: frozenset[str] = frozenset({
    "FRUIT_JUICE",
    "BLOOD_POTION",
    "AMBERGRIS",
    "REGEN_POTION",
    "ENTROPIC_BREW",
    "FAIRY_IN_A_BOTTLE",
    "FOUL_POTION",
})

# Pure block skills with ZERO draw / exhaust-other / wound-adding / self-damage side effects (verified STS2 v0.114.0)
STRICT_PURE_BLOCK_CARDS: frozenset[str] = frozenset({
    "DEFEND_IRONCLAD",
    "DEFEND_SILENT",
    "DEFEND_DEFECT",
    "DEFEND_REGENT",
    "DEFEND_NECROBINDER",
    "DEFEND_FOOL",
    "IMPERVIOUS",
    "FLAME_BARRIER",
    "ENTRENCH",
    "BARRICADE",
    "DEFLECT",
    "UNTOUCHABLE",
    "BLUR",
    "LEAP",
    "BOOT_SEQUENCE",
    "CLOAK_OF_STARS",
})

# Reliable unconditional Vulnerable-applying cards across all 6 characters + Event pool (verified STS2 v0.114.0)
VULNERABLE_APPLIERS: dict[str, int] = {
    "ASSASSINATE": 2,
    "BASH": 2,
    "BEAM_CELL": 1,
    "BREAK": 2,
    "COMET": 3,
    "DOMINATE": 2,
    "EXPOSE": 2,
    "FALLING_STAR": 1,
    "FEAR": 1,
    "GAMMA_BLAST": 2,
    "HIGH_FIVE": 2,
    "KNOW_THY_PLACE": 1,
    "METEOR_SHOWER": 2,
    "PUTREFY": 2,
    "SHOCKWAVE": 3,
    "SQUASH": 2,
    "TAUNT": 1,
    "THUNDERCLAP": 1,
    "TREMBLE": 2,
    "UPPERCUT": 1,
    "WAH_TOUCH": 1,
}

# Audited zero-side-effect follow-up Attacks across all 6 characters (NO draw, NO cost-reduction like UNRELENTING,
# NO hand-exhaust like FIEND_FIRE/CINDER/THRASH, NO Strength buff like SETUP_STRIKE/FIGHT_ME,
# NO Fatal trigger like FEED/THE_HUNT/KNOCKOUT_BLOW, NO self-HP-loss like HEMOKINESIS/BREAKTHROUGH).
STRICT_PURE_FOLLOWUP_ATTACKS: frozenset[str] = frozenset({
    # Ironclad
    "STRIKE_IRONCLAD",
    "IRON_WAVE",
    "BLUDGEON",
    "BODY_SLAM",
    "TWIN_STRIKE",
    "PERFECTED_STRIKE",
    "RAMPAGE",
    "ANGER",
    "OUTRAGE",
    "BULLY",
    "DISMANTLE",
    "MOLTEN_FIST",
    "ASHEN_STRIKE",
    "CONFLAGRATION",
    "PACTS_END",
    "STOMP",
    "MIDNIGHT",
    "MANGLE",
    "SWORD_BOOMERANG",
    # Silent
    "STRIKE_SILENT",
    "SLICE",
    "BACKSTAB",
    "DASH",
    "MEMENTO_MORI",
    # Defect
    "STRIKE_DEFECT",
    "BARRAGE",
    "BALL_LIGHTNING",
    "COLD_SNAP",
    "ICE_LANCE",
    # Regent
    "STRIKE_REGENT",
    "DEVASTATE",
    "CELESTIAL_MIGHT",
    "ASTRAL_PULSE",
    "SEVEN_STARS",
    # Necrobinder
    "STRIKE_NECROBINDER",
    "DEFILE",
    "REAP",
    "SOW",
    "BURY",
    "POKE",
    # Fool
    "STRIKE_FOOL",
    "WAH_SWEEP",
    "WAH_CHO",
})

# Permanent / cross-combat meta-scaling cards verified from STS2 v0.114.0 catalog.json.
# When present in combat piles, stalling or drinking draw/defensive potions to trigger them is a valid trade-off!
META_SCALING_CARDS: frozenset[str] = frozenset({
    "ALCHEMIZE",
    "FEED",
    "FORBIDDEN_GRIMOIRE",  # extra removal reward after combat
    "GENETIC_ALGORITHM",
    "HAND_OF_GREED",
    "NOT_YET",             # persistent healing if injured
    "ROYALTIES",           # extra gold reward after combat
    "SHOW_OFF",
    "THE_HUNT",
    "THE_SCYTHE",
})

# Enemy powers that can invalidate naive lethal, end-turn block, or Vulnerable-order dominance
# Strictly separated into verified STS2 v0.114.0 powers + docs/dominance.md legacy compatibility guards
STS2_DANGEROUS_ENEMY_POWERS: frozenset[str] = frozenset({
    "THORNS_POWER",
    "ADAPTABLE_POWER",
    "ILLUSION_POWER",
    "REATTACH_POWER",
    "HARDENED_SHELL_POWER",
    "TENDER_POWER",
    "SLOW_POWER",
    "OBLIVION_POWER",
    "DIE_FOR_YOU_POWER",
    "FADE_POWER",
    "INTANGIBLE_POWER",
    "BUFFER_POWER",
    "EXPLOSIVE_POWER",
    "SLIPPERY_POWER",
    "HARD_TO_KILL_POWER",
    "CURIOUS_POWER",
    "ENRAGE_POWER",
    "CURL_UP_POWER",
    "BARRICADE_POWER",
    "PAINFUL_STABS_POWER",
})
_LEGACY_DOC_ENEMY_POWERS: frozenset[str] = frozenset({
    "SHARP_HIDE_POWER",
    "BEAT_OF_DEATH_POWER",
    "TIME_WARP_POWER",
    "INVINCIBLE_POWER",
    "REVIVE_POWER",
    "REGROWTH_POWER",
    "SPORE_CLOUD_POWER",
    "SPLIT_POWER",
    "UNAWAKENED_POWER",
    "ANGER_POWER",
    "MALLEABLE_POWER",
    "SHIFTING_POWER",
})
DANGEROUS_ENEMY_POWERS_ALL: frozenset[str] = STS2_DANGEROUS_ENEMY_POWERS | _LEGACY_DOC_ENEMY_POWERS

VULN_BLOCKING_ENEMY_POWERS: frozenset[str] = frozenset({
    "ARTIFACT_POWER",
    "INTANGIBLE_POWER",
    "BUFFER_POWER",
    "THORNS_POWER",
    "HARDENED_SHELL_POWER",
    "TENDER_POWER",
    "SLOW_POWER",
    "ADAPTABLE_POWER",
    "ILLUSION_POWER",
    "REATTACH_POWER",
    "DIE_FOR_YOU_POWER",
    "SLIPPERY_POWER",
    "CURL_UP_POWER",
    "EXPLOSIVE_POWER",
    "INVINCIBLE_POWER",
    "SHARP_HIDE_POWER",
    "MALLEABLE_POWER",
    "BEAT_OF_DEATH_POWER",
    "TIME_WARP_POWER",
})

# Player relics whose counters/triggers create legitimate play/order trade-offs (verified STS2 v0.114.0)
ORDER_SENSITIVE_RELICS: frozenset[str] = frozenset({
    "PEN_NIB",
    "NUNCHAKU",
    "VELVET_CHOKER",
    "POCKETWATCH",
    "ORNAMENTAL_FAN",
    "KUNAI",
    "SHURIKEN",
    "LETTER_OPENER",
    "UNCEASING_TOP",
    "ART_OF_WAR",
    # Real STS2 v0.114.0 counter/trigger relics
    "KUSARIGAMA",
    "TUNING_FORK",
    "RAZOR_TOOTH",
    "MUMMIFIED_HAND",
    "IVORY_TILE",
    "INTIMIDATING_HELMET",
    "DAUGHTER_OF_THE_WIND",
    "GAME_PIECE",
    "LOST_WISP",
    "REPTILE_TRINKET",
})

END_TURN_SENSITIVE_RELICS: frozenset[str] = frozenset({
    "POCKETWATCH",
    "VELVET_CHOKER",
    "ART_OF_WAR",
    "LETTER_OPENER",
    "UNCEASING_TOP",
    "TUNING_FORK",
    "RAZOR_TOOTH",
    "MUMMIFIED_HAND",
    "IVORY_TILE",
    "INTIMIDATING_HELMET",
})

BODY_SLAM_ORDER_GUARDS_POWERS: frozenset[str] = frozenset({
    "AFTERIMAGE_POWER",
    "RAGE_POWER",
})
BODY_SLAM_ORDER_GUARDS_RELICS: frozenset[str] = frozenset({
    "DAUGHTER_OF_THE_WIND",
    "INTIMIDATING_HELMET",
    "ORNAMENTAL_FAN",
    "TUNING_FORK",
})

CURSE_IN_HAND_GUARDS: frozenset[str] = frozenset({
    "PAIN",
    "NORMALITY",
    "REGRET",
    "SHAME",
    "DOUBT",
    "DECAY",
    "BURN",
})


@dataclass(frozen=True)
class CombatAlert:
    rule_id: str
    severity: str  # "warning" | "critical"
    tag: str       # always "[精确机制]"
    title: str
    detail: str
    counterexample_checked: str
    highlight_kind: str = "end_turn"  # "card" | "potion" | "end_turn"
    highlight_card_id: str = ""
    highlight_potion_id: str = ""
    highlight_enemy_idx: int | None = None
    highlight_action_idx: int = -1

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "tag": self.tag,
            "title": self.title,
            "detail": self.detail,
            "counterexample_checked": self.counterexample_checked,
            "highlight_kind": self.highlight_kind,
            "highlight_action_idx": self.highlight_action_idx,
        }
        if self.highlight_card_id:
            d["highlight_card_id"] = self.highlight_card_id
        if self.highlight_potion_id:
            d["highlight_potion_id"] = self.highlight_potion_id
        if self.highlight_enemy_idx is not None:
            d["highlight_enemy_idx"] = int(self.highlight_enemy_idx)
        return d


def check_combat_dominance(
    combat_state: dict[str, Any],
    lang: str = "zh",
    card_name_fn: Any = None,
    potion_name_fn: Any = None,
) -> list[dict[str, Any]]:
    """Run Option-A zero-weight provable dominance checks on a public combat snapshot.

    Expected keys in `combat_state`:
      - hp, max_hp, block, energy, cards_played_turn
      - player_powers: dict[str, int]
      - relics: dict[str, int]  (relic_name -> counter)
      - hand: list[dict] each {card_id, cost, playable, type, damage, block, is_aoe, costs_x, keywords, self_damage}
      - enemies: list[dict] each {idx, name, hp, block, alive, incoming_damage, powers: dict[str, int]}
      - top_action: dict {verb: str, card_id?: str, potion_id?: str, target_idx?: int, damage?: int}
    """
    is_en = (lang or "zh").strip().lower().startswith("en")
    tag_mech = "[Exact Mech]" if is_en else "[精确机制]"
    def _cname(cid: str) -> str:
        return card_name_fn(cid) if callable(card_name_fn) else cid
    def _pname(pid: str) -> str:
        return potion_name_fn(pid) if callable(potion_name_fn) else pid

    alerts: list[CombatAlert] = []
    hp = int(combat_state.get("hp", 1))
    max_hp = int(combat_state.get("max_hp", 1))
    p_block = int(combat_state.get("block", 0))
    energy = int(combat_state.get("energy", 0))
    cards_played = int(combat_state.get("cards_played_turn", 0))
    p_powers: dict[str, int] = dict(combat_state.get("player_powers", {}))
    relics: dict[str, int] = dict(combat_state.get("relics", {}))
    hand: list[dict[str, Any]] = list(combat_state.get("hand", []))
    enemies: list[dict[str, Any]] = [e for e in combat_state.get("enemies", []) if e.get("alive", True)]
    top_act: dict[str, Any] = dict(combat_state.get("top_action", {}))
    owned_potions: list[str] = [str(p) for p in combat_state.get("owned_potions", [])]

    if not enemies:
        return []

    hand_ids = {str(c.get("card_id", "")) for c in hand}
    has_pain_or_normality = bool(hand_ids & {"PAIN", "NORMALITY"})
    has_confused = ("CONFUSED_POWER" in p_powers) or ("SNECKO_EYE" in relics)
    has_no_block = ("NO_BLOCK_POWER" in p_powers)
    def _action_for(card: dict[str, Any], target: int) -> int:
        actions = card.get("actions_by_target", {})
        return int(actions.get(target, actions.get(-1, -1)))

    all_enemy_powers: set[str] = set()
    total_incoming = 0
    for e in enemies:
        # Presence is meaningful even for non-counter powers (encoded amount 0).
        all_enemy_powers.update(e.get("powers", {}))
        total_incoming += max(0, int(e.get("incoming_damage", 0)))

    def _find_clean_lethal_seq(e_eff_hp: int) -> list[dict[str, Any]]:
        """Find 1-card or 2-card zero-side-effect deterministic lethal sequence in hand."""
        if e_eff_hp <= 0:
            return []
        # 1-card clean lethal
        for c in hand:
            if (
                c.get("playable", False)
                and str(c.get("type", "")) == "Attack"
                and not c.get("costs_x", False)
                and not c.get("self_damage", False)
                and int(c.get("star_cost", 0) or 0) <= 0
                and 0 <= int(c.get("cost", 99)) <= energy
                and int(c.get("damage", 0)) >= e_eff_hp
            ):
                return [c]
        # 2-card clean lethal (strictly pure zero-side-effect attacks so playing c1 cannot mutate c2)
        if ("VELVET_CHOKER" in relics and cards_played >= 5):
            return []
        pure_atks = [
            c for c in hand
            if c.get("playable", False)
            and str(c.get("type", "")) == "Attack"
            and str(c.get("card_id", "")) in STRICT_PURE_FOLLOWUP_ATTACKS
            and str(c.get("card_id", "")) != "BODY_SLAM"
            and not c.get("costs_x", False)
            and not c.get("self_damage", False)
            and int(c.get("star_cost", 0) or 0) <= 0
            and 0 <= int(c.get("cost", 99)) <= energy
            and int(c.get("damage", 0)) > 0
        ]
        for i in range(len(pure_atks)):
            for j in range(i + 1, len(pure_atks)):
                c1, c2 = pure_atks[i], pure_atks[j]
                if (int(c1["cost"]) + int(c2["cost"]) <= energy) and (int(c1["damage"]) + int(c2["damage"]) >= e_eff_hp):
                    return [c1, c2]
        return []

    # ------------------------------------------------------------------ Rule 1: LETHAL_POTION_WASTE (Reactive + Pure-Coach Proactive)
    # Strictly prove 1-or-2-card zero-side-effect lethal BEFORE drinking a combat-only defensive/temp potion.
    ornithopter_tradeoff = ("TOY_ORNITHOPTER" in relics) and (hp < max_hp)
    combat_pile_ids = set(str(x) for x in combat_state.get("combat_pile_card_ids", ())) | hand_ids
    meta_cards = combat_pile_ids & META_SCALING_CARDS
    if hp >= max_hp:
        meta_cards.discard("NOT_YET")
    has_meta_scaling = bool(meta_cards) or bool(combat_state.get("may_upgrade_after_combat")) or (
        "combat_pile_card_ids" not in combat_state and bool(combat_state.get("has_meta_scaling_available", False))
    )
    enemy_unsafe_r1 = bool(all_enemy_powers & DANGEROUS_ENEMY_POWERS_ALL)
    relic_unsafe_r1 = has_pain_or_normality or bool(set(relics.keys()) & ORDER_SENSITIVE_RELICS) or has_meta_scaling

    if top_act.get("verb") == "USE_POTION":
        pot_id = str(top_act.get("potion_id", ""))
        is_combat_only_pot = (pot_id in STRICT_COMBAT_ONLY_DEFENSIVE_POTIONS) and (pot_id not in PERMANENT_OR_HEAL_POTIONS)
        if is_combat_only_pot and not ornithopter_tradeoff and not enemy_unsafe_r1 and not relic_unsafe_r1 and len(enemies) == 1:
            e0 = enemies[0]
            e_eff_hp = int(e0.get("hp", 0)) + int(e0.get("block", 0))
            seq = _find_clean_lethal_seq(e_eff_hp)
            if seq:
                tot_cost = sum(int(c["cost"]) for c in seq)
                tot_dmg = sum(int(c["damage"]) for c in seq)
                seq_names = " + ".join(f"[{_cname(str(c['card_id']))}]" for c in seq)
                p_nm = _pname(pot_id)
                alerts.append(CombatAlert(
                    rule_id="LETHAL_POTION_WASTE",
                    severity="critical",
                    tag=tag_mech,
                    title="Guaranteed Lethal — Save Potion" if is_en else "确定斩杀下可省药水",
                    detail=(
                        f"{seq_names} ({tot_cost}E, {tot_dmg} dmg ≥ {e_eff_hp} eff. HP) kills cleanly; "
                        f"no need to spend combat-only potion [{p_nm}]."
                        if is_en
                        else f"手牌 {seq_names}（共 {tot_cost} 费，公开伤害 {tot_dmg} ≥ 敌方有效生命 {e_eff_hp}）可直接终结战斗，"
                        f"无需消耗纯战内药水 [{p_nm}]。"
                    ),
                    counterexample_checked=(
                        "Verified no revive/thorns/intangible/buffer/hardened-shell/meta-scaling/relic counter trade-off"
                        if is_en
                        else "已核验无复活/反伤/无实体/缓冲/硬壳/永久成长牌/遗物计数等反例差异"
                    ),
                    highlight_kind="potion",
                    highlight_action_idx=int(top_act.get("action_idx", -1)),
                    highlight_card_id=str(seq[0]["card_id"]),
                    highlight_potion_id=pot_id,
                    highlight_enemy_idx=int(e0.get("idx", 0)),
                ))
    elif not top_act and owned_potions and not ornithopter_tradeoff and not enemy_unsafe_r1 and not relic_unsafe_r1 and len(enemies) == 1:
        # Pure-Coach Proactive Alert: hand already has deterministic lethal while holding a combat-only potion
        savable_pots = [p for p in owned_potions if p in STRICT_COMBAT_ONLY_DEFENSIVE_POTIONS and p not in PERMANENT_OR_HEAL_POTIONS]
        if savable_pots:
            e0 = enemies[0]
            e_eff_hp = int(e0.get("hp", 0)) + int(e0.get("block", 0))
            seq = _find_clean_lethal_seq(e_eff_hp)
            if seq:
                tot_cost = sum(int(c["cost"]) for c in seq)
                tot_dmg = sum(int(c["damage"]) for c in seq)
                seq_names = " + ".join(f"[{_cname(str(c['card_id']))}]" for c in seq)
                p_nm = _pname(savable_pots[0])
                alerts.append(CombatAlert(
                    rule_id="PROACTIVE_LETHAL_SAVE_POTION",
                    severity="warning",
                    tag=tag_mech,
                    title="Hand Has Lethal — Save Potion" if is_en else "手牌已具确定斩杀·可省药水",
                    detail=(
                        f"{seq_names} ({tot_cost}E, {tot_dmg} dmg ≥ {e_eff_hp} eff. HP) finishes this fight cleanly; "
                        f"keep [{p_nm}] for tougher fights."
                        if is_en
                        else f"手牌 {seq_names}（共 {tot_cost} 费，伤害 {tot_dmg} ≥ 敌方有效生命 {e_eff_hp}）已足够直接斩杀，"
                        f"无需交纯战内药水 [{p_nm}]。"
                    ),
                    counterexample_checked=(
                        "Verified no revive/thorns/intangible/buffer/hardened-shell/meta-scaling/relic counter trade-off"
                        if is_en
                        else "已核验无复活/反伤/无实体/缓冲/硬壳/永久成长牌/遗物计数等反例"
                    ),
                    highlight_kind="card",
                    highlight_action_idx=_action_for(seq[0], int(e0.get("idx", 0))),
                    highlight_card_id=str(seq[0]["card_id"]),
                    highlight_potion_id=savable_pots[0],
                    highlight_enemy_idx=int(e0.get("idx", 0)),
                ))

    # ------------------------------------------------------------------ Rule 2: AVOIDABLE_END_TURN_DAMAGE
    # Top-1 ends turn while taking unblocked damage AND holding a strictly safe, affordable pure-block card.
    if top_act.get("verb") == "END_TURN" and total_incoming > p_block and not has_no_block:
        enemy_unsafe = bool(all_enemy_powers & DANGEROUS_ENEMY_POWERS_ALL)
        relic_unsafe = (
            has_pain_or_normality
            or has_confused
            or bool(set(relics.keys()) & END_TURN_SENSITIVE_RELICS)
            or ("TIME_WARP_POWER" in all_enemy_powers)
            or ("BEAT_OF_DEATH_POWER" in all_enemy_powers)
            or ("ENRAGE_POWER" in all_enemy_powers)
            or ("CURIOUS_POWER" in all_enemy_powers)
            or ("ENTANGLED_POWER" in p_powers)
        )
        # Orichalcum grants +6 block if player ends turn with 0 block: playing a card giving <= 6 block is NOT dominant!
        has_orichalcum = ("ORICHALCUM" in relics) and (p_block == 0)
        if not enemy_unsafe and not relic_unsafe:
            safe_blockers = []
            for c in hand:
                cid = str(c.get("card_id", ""))
                if (
                    cid in STRICT_PURE_BLOCK_CARDS
                    and c.get("playable", False)
                    and not c.get("costs_x", False)
                    and not c.get("self_damage", False)
                    and 0 <= int(c.get("cost", 99)) <= energy
                ):
                    blk_val = int(c.get("block", 0))
                    if blk_val <= 0:
                        continue
                    if has_orichalcum and blk_val <= 6:
                        continue
                    safe_blockers.append(c)
            if safe_blockers:
                best_b = max(safe_blockers, key=lambda x: int(x.get("block", 0)))
                before = max(0, total_incoming - p_block - (6 if has_orichalcum else 0))
                saved_hp = before - max(0, total_incoming - p_block - int(best_b.get("block", 0)))
                if saved_hp > 0:
                    b_nm = _cname(str(best_b["card_id"]))
                    alerts.append(CombatAlert(
                        rule_id="AVOIDABLE_END_TURN_DAMAGE",
                        severity="warning",
                        tag=tag_mech,
                        title="Free Block Left Unplayed" if is_en else "无代价漏防提醒",
                        detail=(
                            f"Taking {before} unblocked dmg with {energy}E left; pure block card "
                            f"[{b_nm}] ({best_b['cost']}E, +{best_b['block']} block) strictly saves {saved_hp} HP."
                            if is_en
                            else f"即将承受 {before} 点未格挡伤害，且当前能量（{energy}）足够打出无副作用纯格挡牌 "
                            f"[{b_nm}]（{best_b['cost']} 费，+{best_b['block']} 格挡，可严格少掉 {saved_hp} 血）。"
                        ),
                        counterexample_checked=(
                            "Verified no Orichalcum/Pocketwatch/Velvet Choker/Pain/Thorns/Enrage/Time Warp trade-off"
                            if is_en
                            else "已核验无山铜/怀表/项圈/痛楚/反伤/激怒/时间扭曲等反例触发"
                        ),
                        highlight_kind="end_turn",
                        highlight_action_idx=int(top_act.get("action_idx", -1)),
                        highlight_card_id=str(best_b["card_id"]),
                    ))

    # ------------------------------------------------------------------ Rule 3: VULNERABLE_ORDER_BLUNDER (Reactive + Pure-Coach Proactive)
    # Playing a pure Attack BEFORE a playable Vulnerable applier on the same non-Vulnerable target when both fit in energy.
    pen_nib_armed = ("PEN_NIB" in relics and int(relics.get("PEN_NIB", 0)) >= 8)
    nunchaku_near = ("NUNCHAKU" in relics and int(relics.get("NUNCHAKU", 0)) >= 8)
    ink_near = ("INK_BOTTLE" in relics and int(relics.get("INK_BOTTLE", 0)) >= 8)
    choker_tight = ("VELVET_CHOKER" in relics and cards_played >= 4)
    global_order_unsafe = (
        has_confused
        or has_pain_or_normality
        or pen_nib_armed
        or nunchaku_near
        or ink_near
        or choker_tight
        or ("NECRONOMICON" in relics)
        or ("UNCEASING_TOP" in relics)
        or ("RAZOR_TOOTH" in relics)
        or ("KUSARIGAMA" in relics)
        or ("MUMMIFIED_HAND" in relics)
        or ("IVORY_TILE" in relics)
        or ("DOUBLE_TAP_POWER" in p_powers)
    )

    def _body_slam_order_blocked(cid_chk: str) -> bool:
        if cid_chk != "BODY_SLAM":
            return False
        return bool(set(p_powers.keys()) & BODY_SLAM_ORDER_GUARDS_POWERS) or bool(set(relics.keys()) & BODY_SLAM_ORDER_GUARDS_RELICS)

    if top_act.get("verb") == "PLAY_CARD" and not global_order_unsafe:
        chosen_cid = str(top_act.get("card_id", ""))
        chosen_tgt = top_act.get("target_idx", None)
        if chosen_cid not in VULNERABLE_APPLIERS and chosen_cid in STRICT_PURE_FOLLOWUP_ATTACKS and not _body_slam_order_blocked(chosen_cid):
            chosen_card = next(
                (c for c in hand if str(c.get("card_id", "")) == chosen_cid and c.get("playable", False)
                 and ("card_row" not in top_act or c.get("card_row") == top_act["card_row"])),
                None,
            )
            if (
                chosen_card is not None
                and str(chosen_card.get("type", "")) == "Attack"
                and not chosen_card.get("costs_x", False)
                and int(chosen_card.get("star_cost", 0) or 0) <= 0
                and int(chosen_card.get("cost", 99)) >= 0
                and int(chosen_card.get("damage", 0)) >= 6
            ):
                tgt_enemy = None
                if chosen_tgt is not None:
                    tgt_enemy = next((e for e in enemies if int(e.get("idx", -1)) == int(chosen_tgt)), None)
                elif len(enemies) == 1:
                    tgt_enemy = enemies[0]

                if tgt_enemy is not None:
                    epw = tgt_enemy.get("powers", {})
                    already_vuln = epw.get("VULNERABLE_POWER", 0) > 0
                    tgt_unsafe = bool(set(epw.keys()) & VULN_BLOCKING_ENEMY_POWERS)
                    e_eff_hp = int(tgt_enemy.get("hp", 0)) + int(tgt_enemy.get("block", 0))
                    kills_first = int(chosen_card.get("damage", 0)) >= e_eff_hp
                    if not already_vuln and not tgt_unsafe and not kills_first:
                        chosen_cost = int(chosen_card.get("cost", 0))
                        chosen_dmg = int(chosen_card.get("damage", 0))
                        for vc in hand:
                            vcid = str(vc.get("card_id", ""))
                            if vcid not in VULNERABLE_APPLIERS or not vc.get("playable", False):
                                continue
                            if vc.get("costs_x", False):
                                continue
                            if "actions_by_target" in vc and _action_for(vc, int(tgt_enemy.get("idx", 0))) < 0:
                                continue
                            vcost = int(vc.get("cost", 99))
                            if vcost < 0 or (chosen_cost + vcost) > energy:
                                continue
                            if int(vc.get("damage", 0)) >= e_eff_hp:
                                continue
                            vuln_mult = 0.75 if ("PAPER_PHROG" in relics) else 0.50
                            lost_dmg = int(math.floor(chosen_dmg * vuln_mult))
                            if lost_dmg >= 3:
                                v_nm = _cname(vcid)
                                c_nm = _cname(chosen_cid)
                                alerts.append(CombatAlert(
                                    rule_id="VULNERABLE_ORDER_BLUNDER",
                                    severity="warning",
                                    tag=tag_mech,
                                    title="Apply Vulnerable Before Attacking" if is_en else "先易伤后输出可多打伤害",
                                    detail=(
                                        f"Enough energy ({energy}E) for both [{v_nm}] ({vcost}E) and [{c_nm}] ({chosen_cost}E); "
                                        f"playing [{c_nm}] first strictly loses {lost_dmg} dmg."
                                        if is_en
                                        else f"当前能量（{energy}）足够同时打出 [{v_nm}]（{vcost} 费）与 [{c_nm}]（{chosen_cost} 费）；"
                                        f"目标尚未易伤且无人工制品，先打 [{c_nm}] 将严格损失 {lost_dmg} 点伤害。"
                                    ),
                                    counterexample_checked=(
                                        "Verified no Artifact/Intangible/Buffer/Thorns/HardenedShell or Pen Nib/Double Tap/Confused/Choker trade-off"
                                        if is_en
                                        else "已核验目标无人工制品/无实体/缓冲/反伤/硬壳，且无钢笔尖/双发/混乱/项圈等反例"
                                    ),
                                    highlight_kind="card",
                                    highlight_action_idx=_action_for(vc, int(tgt_enemy.get("idx", 0))),
                                    highlight_card_id=vcid,
                                    highlight_enemy_idx=int(tgt_enemy.get("idx", 0)),
                                ))
                                break
    elif not top_act and not global_order_unsafe:
        # Pure-Coach Proactive Alert: hand contains both a playable Vulnerable applier and a pure Attack fitting in energy
        clean_targets = [
            e for e in enemies
            if not (set(e.get("powers", {})) & (VULN_BLOCKING_ENEMY_POWERS | {"VULNERABLE_POWER"}))
        ]
        if clean_targets:
            best_pair: tuple[int, dict[str, Any], dict[str, Any]] | None = None
            vuln_mult = 0.75 if ("PAPER_PHROG" in relics) else 0.50
            target = max(clean_targets, key=lambda e: int(e.get("hp", 0)) + int(e.get("block", 0)))
            target_idx = int(target.get("idx", 0))
            max_eff_hp = int(target.get("hp", 0)) + int(target.get("block", 0))
            for vc in hand:
                vcid = str(vc.get("card_id", ""))
                if vcid not in VULNERABLE_APPLIERS or not vc.get("playable", False) or vc.get("costs_x", False):
                    continue
                if "actions_by_target" in vc and _action_for(vc, target_idx) < 0:
                    continue
                vcost = int(vc.get("cost", 99))
                if vcost < 0 or vcost > energy or int(vc.get("damage", 0)) >= max_eff_hp:
                    continue
                for fc in hand:
                    fcid = str(fc.get("card_id", ""))
                    if fcid in VULNERABLE_APPLIERS or fcid not in STRICT_PURE_FOLLOWUP_ATTACKS or _body_slam_order_blocked(fcid):
                        continue
                    if not fc.get("playable", False) or fc.get("costs_x", False) or int(fc.get("star_cost", 0) or 0) > 0:
                        continue
                    if "actions_by_target" in fc and _action_for(fc, target_idx) < 0:
                        continue
                    fcost = int(fc.get("cost", 99))
                    fdmg = int(fc.get("damage", 0))
                    if fcost < 0 or (vcost + fcost) > energy or fdmg < 6 or fdmg >= max_eff_hp:
                        continue
                    extra = int(math.floor(fdmg * vuln_mult))
                    if extra >= 3 and (best_pair is None or extra > best_pair[0]):
                        best_pair = (extra, vc, fc)
            if best_pair is not None:
                extra_dmg, vc, fc = best_pair
                v_nm = _cname(str(vc["card_id"]))
                f_nm = _cname(str(fc["card_id"]))
                alerts.append(CombatAlert(
                    rule_id="PROACTIVE_VULNERABLE_ORDER",
                    severity="warning",
                    tag=tag_mech,
                    title="Sequence Tip: Vulnerable First" if is_en else "出牌顺序提醒·先易伤后输出",
                    detail=(
                        f"Enough energy ({energy}E) to play [{v_nm}] ({vc['cost']}E) before [{f_nm}] ({fc['cost']}E) for +{extra_dmg} guaranteed dmg."
                        if is_en
                        else f"本回合能量（{energy}）足够先打 [{v_nm}]（{vc['cost']} 费）上易伤，再打 [{f_nm}]（{fc['cost']} 费）可稳定多打 +{extra_dmg} 点伤害。"
                    ),
                    counterexample_checked=(
                        "Verified target lacks Artifact/Vulnerable/Thorns/HardenedShell and no relic-counter trade-off"
                        if is_en
                        else "已核验目标无人工制品/反伤/硬壳且无钢笔尖/混乱/项圈等反例"
                    ),
                    highlight_kind="card",
                    highlight_card_id=str(vc["card_id"]),
                    highlight_action_idx=_action_for(vc, target_idx),
                    highlight_enemy_idx=target_idx,
                ))

    return [a.to_dict() for a in alerts]
