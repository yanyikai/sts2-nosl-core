#!/usr/bin/env python3
"""Unit tests for [精确机制]: exact hypergeometric draw math & 0% FP dominance counterexamples.

Encodes every documented counterexample from docs/dominance.md to guarantee 0% false
positives while verifying 100% positive detection on provably dominated plays.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))

from exact_mechanics import (
    _card_props,
    check_combat_dominance,
    compare_deck_mechanics,
    compute_deck_mechanics,
    prob_at_least_k,
)
from radar_dataset import RadarFeatureBuilder


def test_exact_hypergeometric_math():
    # Exact docs/dominance.md example: 8 unknown cards, 2 answers, draw 3 -> 1 - C(6,3)/C(8,3) = 1 - 20/56 = 9/14
    p = prob_at_least_k(8, 2, 3, 1)
    assert abs(p - 9.0 / 14.0) < 1e-12, f"Expected 9/14, got {p}"

    # Starter Ironclad deck (10 cards: 5 Strike, 4 Defend, 1 Bash) drawing 5:
    # P(>=1 Defend) = 1 - C(6,5)/C(10,5) = 1 - 6/252 = 246/252
    builder = RadarFeatureBuilder(ROOT / "vocab/vocab.json", ROOT / "vocab/catalog.json")
    starter = [["STRIKE_IRONCLAD", 0, "", 5], ["DEFEND_IRONCLAD", 0, "", 4], ["BASH", 0, "", 1]]
    m = compute_deck_mechanics(starter, [], builder)
    assert m["deck_size"] == 10
    assert abs(m["p_t1_block"] - (1.0 - math.comb(6, 5) / math.comb(10, 5))) < 1e-4

    # Bag of Preparation (+2 T1 draw -> draw 7 from 10 -> guaranteed >=1 Defend!)
    m_bag = compute_deck_mechanics(starter, [["BAG_OF_PREPARATION", -1]], builder)
    assert m_bag["t1_draw_size"] == 7
    assert abs(m_bag["p_t1_block"] - 1.0) < 1e-9

    # Adding 1 AoE (Whirlwind) boosts T1 AoE from 0% -> 5/11 = 45.45%
    plus_ww = starter + [["WHIRLWIND", 0, "", 1]]
    comp = compare_deck_mechanics(starter, plus_ww, [], builder, label="拿 [Whirlwind]")
    assert abs(comp["deltas"]["p_t1_aoe_pp"] - (5.0 / 11.0 * 100.0)) < 0.05

    # Power cards leave the draw cycle once played -> must NOT inflate non_exhaust_size / cycle_turns
    plus_pwrs = starter + [["DEMON_FORM", 0, "", 1], ["BARRICADE", 0, "", 1]]
    m_pwr = compute_deck_mechanics(plus_pwrs, [], builder)
    assert m_pwr["deck_size"] == 12
    assert m_pwr["non_exhaust_size"] == 10, f"Powers leaked into non_exhaust_size: {m_pwr}"
    assert m_pwr["cycle_turns"] == 2

    # STS2 draw relics: BIG_MUSHROOM (-2 T1 draw) and RING_OF_THE_DRAKE (+2 T1 draw)
    m_mush = compute_deck_mechanics(starter, [["BIG_MUSHROOM", -1]], builder)
    assert m_mush["t1_draw_size"] == 3, m_mush
    m_drake = compute_deck_mechanics(starter, [["RING_OF_THE_DRAKE", -1]], builder)
    assert m_drake["t1_draw_size"] == 7, m_drake
    print("  [PASS] Exact hypergeometric two-stage draw math + Power cycle + STS2 draw relics verified.")


def _base_combat(hand, enemies, top_action, **kw):
    st = {
        "hp": 60,
        "max_hp": 80,
        "block": 0,
        "energy": 3,
        "cards_played_turn": 0,
        "player_powers": {},
        "relics": {},
        "hand": hand,
        "enemies": enemies,
        "top_action": top_action,
    }
    st.update(kw)
    return st


def test_dominance_positives_and_all_counterexamples():
    # ------------------ 1. LETHAL_POTION_WASTE ------------------
    lethal_hand = [{"card_id": "STRIKE_IRONCLAD", "cost": 1, "playable": True, "type": "Attack", "damage": 6, "block": 0, "is_aoe": False, "costs_x": False, "self_damage": False}]
    enemy_6 = [{"idx": 1, "name": "LOUSE", "hp": 6, "block": 0, "alive": True, "incoming_damage": 5, "powers": {}}]

    # Positive: drinking Block Potion when Strike kills 6 HP enemy cleanly -> MUST alert
    pos1 = check_combat_dominance(_base_combat(lethal_hand, enemy_6, {"verb": "USE_POTION", "potion_id": "BLOCK_POTION"}))
    assert any(a["rule_id"] == "LETHAL_POTION_WASTE" for a in pos1), "Failed to detect obvious lethal Block Potion waste"

    # Positive (docs/dominance.md line 9): Toy Ornithopter at FULL HP (80/80) -> heal overflows -> STILL dominated!
    pos1_full = check_combat_dominance(_base_combat(
        lethal_hand, enemy_6, {"verb": "USE_POTION", "potion_id": "BLOCK_POTION"},
        hp=80, max_hp=80, relics={"TOY_ORNITHOPTER": -1},
    ))
    assert any(a["rule_id"] == "LETHAL_POTION_WASTE" for a in pos1_full), "Full-HP Toy Ornithopter should still be dominated"

    # Positive: 2-card zero-side-effect lethal (Strike 6 + Strike 6 = 12 >= 12)
    two_card_hand = [
        {"card_id": "STRIKE_IRONCLAD", "cost": 1, "playable": True, "type": "Attack", "damage": 6, "block": 0, "is_aoe": False, "costs_x": False, "self_damage": False},
        {"card_id": "STRIKE_IRONCLAD", "cost": 1, "playable": True, "type": "Attack", "damage": 6, "block": 0, "is_aoe": False, "costs_x": False, "self_damage": False},
    ]
    enemy_12 = [{"idx": 1, "name": "LOUSE", "hp": 12, "block": 0, "alive": True, "incoming_damage": 5, "powers": {}}]
    pos_2card = check_combat_dominance(_base_combat(two_card_hand, enemy_12, {"verb": "USE_POTION", "potion_id": "BLOCK_POTION"}))
    assert any(a["rule_id"] == "LETHAL_POTION_WASTE" for a in pos_2card), "Failed to detect 2-card lethal potion waste"

    # Positive: Pure-Coach proactive lethal save-potion alert (top_action empty + holding BLOCK_POTION)
    pos_pro_lethal = check_combat_dominance(_base_combat(two_card_hand, enemy_12, {}, owned_potions=["BLOCK_POTION"]))
    assert any(a["rule_id"] == "PROACTIVE_LETHAL_SAVE_POTION" for a in pos_pro_lethal), "Failed Pure-Coach proactive lethal save-potion"

    # Counterexamples (MUST return 0 alerts!):
    counterexamples = [
        # CE1 (docs/dominance.md): Toy Ornithopter when HP < MaxHP (60/80) -> heals +5 HP trade-off!
        ("Toy Ornithopter injured", _base_combat(lethal_hand, enemy_6, {"verb": "USE_POTION", "potion_id": "BLOCK_POTION"}, hp=60, max_hp=80, relics={"TOY_ORNITHOPTER": -1})),
        # CE2: Permanent MaxHP / Heal potions (Fruit Juice, Blood Potion, STS2 Ambergris)
        ("Fruit Juice permanent", _base_combat(lethal_hand, enemy_6, {"verb": "USE_POTION", "potion_id": "FRUIT_JUICE"})),
        ("Blood Potion heal", _base_combat(lethal_hand, enemy_6, {"verb": "USE_POTION", "potion_id": "BLOOD_POTION"})),
        ("Ambergris heal+extra turn", _base_combat(lethal_hand, enemy_6, {"verb": "USE_POTION", "potion_id": "AMBERGRIS"})),
        # CE4: Enemy can revive / STS2 real powers (REGROWTH, ADAPTABLE, ILLUSION, REATTACH, HARDENED_SHELL, DIE_FOR_YOU)
        ("Enemy Revive", _base_combat(lethal_hand, [{"idx": 1, "name": "DARKLING", "hp": 6, "block": 0, "alive": True, "incoming_damage": 8, "powers": {"REGROWTH_POWER": 1}}], {"verb": "USE_POTION", "potion_id": "BLOCK_POTION"})),
        ("STS2 Adaptable", _base_combat(lethal_hand, [{"idx": 1, "name": "TEST_SUBJECT", "hp": 6, "block": 0, "alive": True, "incoming_damage": 8, "powers": {"ADAPTABLE_POWER": 1}}], {"verb": "USE_POTION", "potion_id": "BLOCK_POTION"})),
        ("STS2 Hardened Shell", _base_combat(lethal_hand, [{"idx": 1, "name": "DECIMILLIPEDE", "hp": 6, "block": 0, "alive": True, "incoming_damage": 8, "powers": {"HARDENED_SHELL_POWER": 1}}], {"verb": "USE_POTION", "potion_id": "BLOCK_POTION"})),
        ("STS2 Reattach", _base_combat(lethal_hand, [{"idx": 1, "name": "SEG", "hp": 6, "block": 0, "alive": True, "incoming_damage": 8, "powers": {"REATTACH_POWER": 1}}], {"verb": "USE_POTION", "potion_id": "BLOCK_POTION"})),
        ("STS2 Illusion", _base_combat(lethal_hand, [{"idx": 1, "name": "ILL", "hp": 6, "block": 0, "alive": True, "incoming_damage": 8, "powers": {"ILLUSION_POWER": 1}}], {}, owned_potions=["BLOCK_POTION"])),
        # CE5: Enemy has Thorns / Buffer / Intangible
        ("Enemy Thorns", _base_combat(lethal_hand, [{"idx": 1, "name": "SP", "hp": 6, "block": 0, "alive": True, "incoming_damage": 8, "powers": {"THORNS_POWER": 3}}], {"verb": "USE_POTION", "potion_id": "BLOCK_POTION"})),
        ("Enemy Buffer", _base_combat(lethal_hand, [{"idx": 1, "name": "BF", "hp": 6, "block": 0, "alive": True, "incoming_damage": 8, "powers": {"BUFFER_POWER": 1}}], {"verb": "USE_POTION", "potion_id": "BLOCK_POTION"})),
        ("Enemy Intangible", _base_combat(lethal_hand, [{"idx": 1, "name": "NM", "hp": 6, "block": 0, "alive": True, "incoming_damage": 8, "powers": {"INTANGIBLE_POWER": 1}}], {"verb": "USE_POTION", "potion_id": "BLOCK_POTION"})),
        # CE6: Relic counter sensitivity (Pen Nib / STS2 Kusarigama / Razor Tooth)
        ("Pen Nib counter", _base_combat(lethal_hand, enemy_6, {"verb": "USE_POTION", "potion_id": "BLOCK_POTION"}, relics={"PEN_NIB": 9})),
        ("STS2 Kusarigama", _base_combat(lethal_hand, enemy_6, {"verb": "USE_POTION", "potion_id": "BLOCK_POTION"}, relics={"KUSARIGAMA": 2})),
        ("STS2 Razor Tooth", _base_combat(lethal_hand, enemy_6, {"verb": "USE_POTION", "potion_id": "BLOCK_POTION"}, relics={"RAZOR_TOOTH": -1})),
    ]

    # ------------------ 2. AVOIDABLE_END_TURN_DAMAGE ------------------
    def_hand = [{"card_id": "DEFEND_IRONCLAD", "cost": 1, "playable": True, "type": "Skill", "damage": 0, "block": 5, "is_aoe": False, "costs_x": False, "self_damage": False}]
    enemy_inc = [{"idx": 1, "name": "JAW_WORM", "hp": 40, "block": 0, "alive": True, "incoming_damage": 12, "powers": {}}]

    pos2 = check_combat_dominance(_base_combat(def_hand, enemy_inc, {"verb": "END_TURN"}, energy=1, block=0))
    assert any(a["rule_id"] == "AVOIDABLE_END_TURN_DAMAGE" for a in pos2), "Failed to detect avoidable END_TURN damage"

    counterexamples += [
        # CE7: Orichalcum (+6 block at 0 block) vs Defend (+5 block) -> playing Defend LOSES 1 block!
        ("Orichalcum > Defend", _base_combat(def_hand, enemy_inc, {"verb": "END_TURN"}, energy=1, block=0, relics={"ORICHALCUM": -1})),
        # CE8: Pocketwatch (<=3 cards draws +3 next turn!)
        ("Pocketwatch trade-off", _base_combat(def_hand, enemy_inc, {"verb": "END_TURN"}, energy=1, block=0, relics={"POCKETWATCH": -1})),
        # CE9: Velvet Choker / Time Warp / Beat of Death / Gremlin Nob Enrage
        ("Time Warp", _base_combat(def_hand, [{"idx": 1, "name": "TE", "hp": 100, "block": 0, "alive": True, "incoming_damage": 12, "powers": {"TIME_WARP_POWER": 11}}], {"verb": "END_TURN"}, energy=1)),
        ("Beat of Death", _base_combat(def_hand, [{"idx": 1, "name": "HT", "hp": 100, "block": 0, "alive": True, "incoming_damage": 12, "powers": {"BEAT_OF_DEATH_POWER": 2}}], {"verb": "END_TURN"}, energy=1)),
        ("Nob Enrage", _base_combat(def_hand, [{"idx": 1, "name": "NOB", "hp": 80, "block": 0, "alive": True, "incoming_damage": 12, "powers": {"ENRAGE_POWER": 2}}], {"verb": "END_TURN"}, energy=1)),
        # CE10: Pain curse in hand (playing a card deals 1 HP)
        ("Pain in hand", _base_combat(def_hand + [{"card_id": "PAIN", "cost": -1, "playable": False, "type": "Curse", "damage": 0, "block": 0, "is_aoe": False, "costs_x": False, "self_damage": False}], enemy_inc, {"verb": "END_TURN"}, energy=1)),
    ]

    # ------------------ 3. VULNERABLE_ORDER_BLUNDER (Reactive + Pure-Coach Proactive) ------------------
    vuln_hand = [
        {"card_id": "BASH", "cost": 2, "playable": True, "type": "Attack", "damage": 8, "block": 0, "is_aoe": False, "costs_x": False, "self_damage": False},
        {"card_id": "BLUDGEON", "cost": 3, "playable": True, "type": "Attack", "damage": 32, "block": 0, "is_aoe": False, "costs_x": False, "self_damage": False},
    ]
    enemy_50 = [{"idx": 1, "name": "CULTIST", "hp": 50, "block": 0, "alive": True, "incoming_damage": 6, "powers": {}}]

    # Positive: 5 energy, plays Bludgeon (32) BEFORE Bash -> loses 16 guaranteed damage!
    pos3 = check_combat_dominance(_base_combat(vuln_hand, enemy_50, {"verb": "PLAY_CARD", "card_id": "BLUDGEON", "target_idx": 1}, energy=5))
    assert any(a["rule_id"] == "VULNERABLE_ORDER_BLUNDER" for a in pos3), "Failed to detect Bash/Bludgeon vulnerable blunder"

    # Positive: Pure-Coach proactive Vulnerable order tip (top_action empty, 5E with Bash + Bludgeon)
    pos3_pro = check_combat_dominance(_base_combat(vuln_hand, enemy_50, {}, energy=5))
    assert any(a["rule_id"] == "PROACTIVE_VULNERABLE_ORDER" for a in pos3_pro), "Failed Pure-Coach proactive Vulnerable order tip"

    counterexamples += [
        # CE11: Not enough energy for both (energy=4 < 2+3)
        ("Insufficient energy for both", _base_combat(vuln_hand, enemy_50, {"verb": "PLAY_CARD", "card_id": "BLUDGEON", "target_idx": 1}, energy=4)),
        # CE12: Target has Artifact
        ("Enemy Artifact", _base_combat(vuln_hand, [{"idx": 1, "name": "SPH", "hp": 50, "block": 0, "alive": True, "incoming_damage": 6, "powers": {"ARTIFACT_POWER": 1}}], {"verb": "PLAY_CARD", "card_id": "BLUDGEON", "target_idx": 1}, energy=5)),
        # CE13: Target already Vulnerable
        ("Already Vulnerable", _base_combat(vuln_hand, [{"idx": 1, "name": "CU", "hp": 50, "block": 0, "alive": True, "incoming_damage": 6, "powers": {"VULNERABLE_POWER": 2}}], {"verb": "PLAY_CARD", "card_id": "BLUDGEON", "target_idx": 1}, energy=5)),
        # CE14: Pen Nib at 9 (deliberately doubling Bludgeon!)
        ("Pen Nib at 9", _base_combat(vuln_hand, enemy_50, {"verb": "PLAY_CARD", "card_id": "BLUDGEON", "target_idx": 1}, energy=5, relics={"PEN_NIB": 9})),
        # CE15: Bludgeon already kills target outright (hp=30 <= 32)
        ("First hit already lethal", _base_combat(vuln_hand, [{"idx": 1, "name": "CU", "hp": 30, "block": 0, "alive": True, "incoming_damage": 6, "powers": {}}], {"verb": "PLAY_CARD", "card_id": "BLUDGEON", "target_idx": 1}, energy=5)),
        # CE16: Double Tap active
        ("Double Tap active", _base_combat(vuln_hand, enemy_50, {"verb": "PLAY_CARD", "card_id": "BLUDGEON", "target_idx": 1}, energy=5, player_powers={"DOUBLE_TAP_POWER": 1})),
        # CE17: Snecko / Confused
        ("Confused/Snecko", _base_combat(vuln_hand, enemy_50, {"verb": "PLAY_CARD", "card_id": "BLUDGEON", "target_idx": 1}, energy=5, player_powers={"CONFUSED_POWER": 1})),
        # CE17b: BODY_SLAM with DAUGHTER_OF_THE_WIND (attack order changes Block -> Body Slam damage!)
        ("Body Slam + Daughter of the Wind", _base_combat([vuln_hand[0], {"card_id": "BODY_SLAM", "cost": 1, "playable": True, "type": "Attack", "damage": 15, "block": 0, "is_aoe": False, "costs_x": False, "self_damage": False}], enemy_50, {"verb": "PLAY_CARD", "card_id": "BODY_SLAM", "target_idx": 1}, energy=4, relics={"DAUGHTER_OF_THE_WIND": -1})),
        # CE18-23: Real v0.114.0 order-sensitive Attacks (discovered in natural-play audit!)
        ("UNRELENTING makes Bash 0-cost", _base_combat([vuln_hand[0], {"card_id": "UNRELENTING", "cost": 2, "playable": True, "type": "Attack", "damage": 12, "block": 0, "is_aoe": False, "costs_x": False, "self_damage": False}], enemy_50, {"verb": "PLAY_CARD", "card_id": "UNRELENTING", "target_idx": 1}, energy=4)),
        ("PILLAGE draws before commit", _base_combat([vuln_hand[0], {"card_id": "PILLAGE", "cost": 1, "playable": True, "type": "Attack", "damage": 6, "block": 0, "is_aoe": False, "costs_x": False, "self_damage": False}], enemy_50, {"verb": "PLAY_CARD", "card_id": "PILLAGE", "target_idx": 1}, energy=3)),
        ("SETUP_STRIKE buffs Bash too", _base_combat([vuln_hand[0], {"card_id": "SETUP_STRIKE", "cost": 1, "playable": True, "type": "Attack", "damage": 7, "block": 0, "is_aoe": False, "costs_x": False, "self_damage": False}], enemy_50, {"verb": "PLAY_CARD", "card_id": "SETUP_STRIKE", "target_idx": 1}, energy=3)),
        ("FIGHT_ME buffs Strength first", _base_combat([vuln_hand[0], {"card_id": "FIGHT_ME", "cost": 2, "playable": True, "type": "Attack", "damage": 10, "block": 0, "is_aoe": False, "costs_x": False, "self_damage": False}], enemy_50, {"verb": "PLAY_CARD", "card_id": "FIGHT_ME", "target_idx": 1}, energy=4)),
        ("FEED Fatal protection", _base_combat([vuln_hand[0], {"card_id": "FEED", "cost": 1, "playable": True, "type": "Attack", "damage": 10, "block": 0, "is_aoe": False, "costs_x": False, "self_damage": False}], enemy_50, {"verb": "PLAY_CARD", "card_id": "FEED", "target_idx": 1}, energy=3)),
        ("FIEND_FIRE hand size sensitivity", _base_combat([vuln_hand[0], {"card_id": "FIEND_FIRE", "cost": 2, "playable": True, "type": "Attack", "damage": 21, "block": 0, "is_aoe": False, "costs_x": False, "self_damage": False}], enemy_50, {"verb": "PLAY_CARD", "card_id": "FIEND_FIRE", "target_idx": 1}, energy=4)),
    ]

    # Verify structured highlight fields on positive alerts
    assert pos1[0]["highlight_kind"] == "potion" and pos1[0]["highlight_potion_id"] == "BLOCK_POTION", pos1[0]
    assert pos2[0]["highlight_kind"] == "end_turn", pos2[0]
    assert pos3[0]["highlight_kind"] == "card" and pos3[0]["highlight_card_id"] == "BASH", pos3[0]
    assert pos3_pro[0]["highlight_kind"] == "card" and pos3_pro[0]["highlight_card_id"] == "BASH", pos3_pro[0]

    # CE24-25: Permanent meta-scaling cards in combat piles (Feed / Alchemize) suppress Rule 1 lethal potion waste!
    counterexamples += [
        ("Feed in draw pile suppresses lethal potion waste", _base_combat(lethal_hand, enemy_6, {"verb": "USE_POTION", "potion_id": "BLOCK_POTION"}, combat_pile_card_ids=["FEED", "STRIKE_IRONCLAD"])),
        ("Alchemize in combat piles suppresses proactive lethal alert", _base_combat(two_card_hand, enemy_12, {}, owned_potions=["BLOCK_POTION"], combat_pile_card_ids=["ALCHEMIZE"])),
    ]

    fp = 0
    for name, st in counterexamples:
        got = check_combat_dominance(st)
        if got:
            fp += 1
            print(f"  [FAIL FP] Counterexample '{name}' falsely triggered: {got}")
    assert fp == 0, f"False positive count = {fp}/{len(counterexamples)}"
    print(f"  [PASS] Dominance alerts: 7/7 positives (with structured highlights) detected, 0/{len(counterexamples)} false positives (0.0% FP gate PASSED!).")


def test_upgraded_card_props_and_no_torch_import():
    # 1. Verify exact_mechanics imports cleanly without torch
    code = (
        "import sys; sys.modules['torch'] = None; "
        f"sys.path.insert(0, {str(ROOT / 'server')!r}); "
        "import exact_mechanics; assert len(exact_mechanics.META_SCALING_CARDS) >= 7"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"exact_mechanics failed without torch: {proc.stderr}"

    # 2. Verify _card_props(cname, upg=1) matches catalog.json lv1 keywords & star_cost for ALL cards
    builder = RadarFeatureBuilder(ROOT / "vocab/vocab.json", ROOT / "vocab/catalog.json")
    raw_cat = json.loads((ROOT / "vocab/catalog.json").read_text(encoding="utf-8"))["categories"]["card"]
    id_to_card = {v: k for k, v in builder.card_to_id.items()}
    mismatches = []
    for cid_s, levels in raw_cat.items():
        if not isinstance(levels, list) or len(levels) < 2:
            continue
        cname = id_to_card.get(int(cid_s))
        if not cname:
            continue
        lv1 = levels[1]
        kws1 = set(lv1.get("keywords") or ())
        props = _card_props(cname, 1, builder)
        if props["is_innate"] != ("Innate" in kws1) or props["is_exhaust"] != ("Exhaust" in kws1) or props["star_cost"] != max(0, int(lv1.get("star_cost", 0))):
            mismatches.append((cname, props, lv1))
    assert not mismatches, f"Upgraded _card_props mismatches ({len(mismatches)}): {mismatches[:3]}"
    print("  [PASS] Torch-free exact_mechanics import + 100% upgraded card metadata parity verified.")


if __name__ == "__main__":
    test_exact_hypergeometric_math()
    test_dominance_positives_and_all_counterexamples()
    test_upgraded_card_props_and_no_torch_import()
    print("ALL EXACT MECHANICS & DOMINANCE TESTS PASSED!")
