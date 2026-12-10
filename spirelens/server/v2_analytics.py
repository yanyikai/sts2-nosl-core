#!/usr/bin/env python3
"""SpireLens v2.0 Modular Macro & Combat-Plan Analytics Engine (Zero Slot-1 Coupling).

Provides 6 strictly labeled, physically anchored analytics modules:
  1. evaluate_potion_plans        — [反事实后果] Starting belt subsets and full-belt swaps
  2. evaluate_map_routes          — [精确机制]+[反事实后果] Act DAG reachability, 1-Rest value, Boss-door expected HP (no-pot vs with-pot)
  3. evaluate_shop_and_relics     — [反事实后果]+[宏观折现] Per-100G value, Budget Top-3 Knapsack baskets, Combat vs Macro relic dual ledger
  4. evaluate_outs_synergy_and_5d — [精确机制]+[反事实后果] Live Outs + hit probability, 2nd-order speculative synergy, 5D physical deck scores
  5. evaluate_delayed_events      — [精确机制]+[反事实后果] Public costs and conditional delayed payoffs
  6. evaluate_rest_reconciliation — [反事实后果] Side-by-side Rest (+30% HP) vs Smith (Top-2 Upgrades) accounting
"""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import Any

import numpy as np

from exact_mechanics import compare_deck_mechanics, initial_relic_counter, rest_heal_amount
from frame_extractor import card_cf_key, legal_event_options
from radar_engine import (
    ACT_ENCOUNTERS,
    ENCOUNTER_TO_IDX,
    IndependentRadarEngine,
    HpSweep,
    UPON_PICKUP_SIM_RELICS,
    apply_upon_pickup_relic_state,
    composite_risk,
    compute_5d_scores,
    edit_deck,
    normalize_lang,
    pure_hp_delta_enc_risk_delta,
    severity_label,
    upgrade_deck_card,
)
from spire.proto import Frame
from spire.schema import (
    ActionCol,
    CardCol,
    G,
    Kind,
    MapEdgeCol,
    MapNodeCol,
    MapNodeFlag,
    OptionCol,
    OptionFlag,
    OptionKind,
    PotionCol,
    RelicCol,
    Table,
    VarCol,
    Verb,
)

# High-variance / random-generation potions where P10/P50/P90 spread matters critically (STS2 v0.114.0)
CHAOS_POTIONS: frozenset[str] = frozenset({
    "DISTILLED_CHAOS",
    "SNECKO_OIL",
    "ENTROPIC_BREW",
    "ATTACK_POTION",
    "SKILL_POTION",
    "POWER_POTION",
    "COLORLESS_POTION",
    "COSMIC_CONCOCTION",
    "GAMBLERS_BREW",
    "BOTTLED_POTENTIAL",
    "TOUCH_OF_INSANITY",
    "DROPLET_OF_PRECOGNITION",
    "OROBIC_ACID",
    "BOTTLED_SONG",
    "CRYSTALLINE_EUPHORIA",
})

# Empirical per-Act GROSS normal-combat HP loss (BEFORE post-combat relics like Burning Blood +6 HP).
# Subtracting Burning Blood (+6 HP) reproduces the 2,500-run Ironclad A10 net averages (4.5/4.8/3.1/2.2),
# while non-Ironclad characters without post-combat sustain no longer under-count normal-fight drain!
DEFAULT_GROSS_NORMAL_HP_LOSS: dict[str, float] = {
    "OVERGROWTH": 10.5,
    "UNDERDOCKS": 10.8,
    "HIVE": 9.1,
    "GLORY": 8.2,
}

# Verified STS2 v0.114.0 macro economy / sustain / growth / non-sim upon-pickup relics -> explicit [宏观折现]
# (STS1 ghosts removed; shop-eligible simulatable upon-pickup relics like LEES_WAFFLE/MANGO/PEAR/STRAWBERRY/
#  DOLLYS_MIRROR/WAR_PAINT/WHETSTONE/POTION_BELT/OLD_COIN run through Track 2 Upon-Pickup Simulation!)
MACRO_RELIC_SPECS: dict[str, dict[str, Any]] = {
    "MEMBERSHIP_CARD": {"kind": "shop_discount", "discount": 0.50, "zh": "商店全场半价", "en": "50% off all shop items"},
    "THE_COURIER": {"kind": "shop_discount", "discount": 0.20, "zh": "商店8折+无限补货", "en": "20% off + infinite restock"},
    "MEAL_TICKET": {"kind": "shop_heal", "heal": 15, "zh": "每进商店回15血", "en": "Heal 15 HP per shop"},
    "REGAL_PILLOW": {"kind": "rest_heal_bonus", "heal": 15, "zh": "每次火堆休息额外+15血", "en": "+15 HP per rest heal"},
    "ETERNAL_FEATHER": {"kind": "rest_deck_heal", "per5": 3, "zh": "进火堆每5张牌回3血", "en": "Heal 3 HP per 5 cards at rest"},
    "PRAYER_WHEEL": {"kind": "extra_reward", "mult": 1.0, "zh": "普通怪额外掉1份牌奖", "en": "Extra card reward after normal fights"},
    "MAW_BANK": {"kind": "floor_gold", "gold_per_floor": 12, "zh": "未消费前每层+12G", "en": "+12G per floor until spending"},
    "WHITE_BEAST_STATUE": {"kind": "always_potion", "zh": "每战必掉药水", "en": "Guaranteed potion every combat"},
    "BLACK_STAR": {"kind": "extra_elite_relic", "zh": "精英额外掉1件遗物", "en": "Elites drop 2 relics"},
    "DREAM_CATCHER": {"kind": "rest_card", "zh": "休息额外给1次选牌", "en": "Card reward on rest"},
    "SHOVEL": {"kind": "rest_dig", "zh": "火堆可挖遗物", "en": "Dig for relics at rest sites"},
    "GIRYA": {"kind": "rest_lift", "zh": "火堆可举铁永久+1力量(上限3)", "en": "Lift for +1 Str (max 3) at rest"},
    "AMETHYST_AUBERGINE": {"kind": "combat_gold", "gold": 10, "zh": "每战额外掉金币", "en": "Bonus gold after every combat"},
    "BOWLER_HAT": {"kind": "gold_pct", "pct": 0.20, "zh": "金币获取+20%", "en": "+20% all gold gains"},
    "FROZEN_EGG": {"kind": "egg_upgrade", "card_type": "Power", "zh": "新抓能力牌自动升级", "en": "Auto-upgrade added Powers"},
    "MOLTEN_EGG": {"kind": "egg_upgrade", "card_type": "Attack", "zh": "新抓攻击牌自动升级", "en": "Auto-upgrade added Attacks"},
    "TOXIC_EGG": {"kind": "egg_upgrade", "card_type": "Skill", "zh": "新抓技能牌自动升级", "en": "Auto-upgrade added Skills"},
    "LAVA_LAMP": {"kind": "flawless_upgrade", "zh": "无伤战后牌奖全部升级", "en": "Upgrade card rewards on no-damage combats"},
    "LASTING_CANDY": {"kind": "extra_power_offer", "zh": "每两战牌奖多+1张能力牌", "en": "Extra Power in every other card reward"},
    "JUZU_BRACELET": {"kind": "unk_no_combat", "zh": "问号房不再遇普通怪", "en": "No regular combats in ? rooms"},
    "BOOK_OF_FIVE_RINGS": {"kind": "card_add_heal", "zh": "每加入5张牌回复生命", "en": "Heal every 5 cards added to deck"},
    # Non-deterministic upon-pickup shop relics (macro-discounted with explicit transparency)
    "ORRERY": {"kind": "instant_rewards", "n": 5, "zh": "立即获得5份选牌奖励", "en": "Immediate 5 card rewards"},
    "CAULDRON": {"kind": "instant_potions", "n": 5, "zh": "立即酿造5瓶随机药水", "en": "Immediately brews 5 random potions"},
    "GNARLED_HAMMER": {"kind": "instant_enchant", "n": 3, "zh": "立即给至多3张攻击附魔锋锐", "en": "Enchant up to 3 Attacks with Sharp"},
    "KIFUDA": {"kind": "instant_enchant", "n": 3, "zh": "立即给至多3张牌附魔灵巧", "en": "Enchant up to 3 cards with Adroit"},
    "PUNCH_DAGGER": {"kind": "instant_enchant", "n": 1, "zh": "立即给1张攻击附魔动量+5", "en": "Enchant an Attack with Momentum +5"},
    "ROYAL_STAMP": {"kind": "instant_enchant", "n": 1, "zh": "立即给1张攻/技牌附魔", "en": "Enchant an Attack or Skill"},
}

# Verified STS2 v0.114.0 2-card synergy graphs across ALL 6 characters (compact so B<=36 -> <15ms CPU!)
SYNERGY_GRAPH_BY_CHAR: dict[str, dict[str, list[str]]] = {
    "IRONCLAD": {
        "BARRICADE": ["IMPERVIOUS", "BODY_SLAM", "UNMOVABLE", "FLAME_BARRIER", "SHRUG_IT_OFF", "STONE_ARMOR", "SECOND_WIND", "FEEL_NO_PAIN"],
        "BODY_SLAM": ["BARRICADE", "IMPERVIOUS", "UNMOVABLE", "FLAME_BARRIER", "SHRUG_IT_OFF", "SECOND_WIND", "FEEL_NO_PAIN", "TAUNT"],
        "DARK_EMBRACE": ["FEEL_NO_PAIN", "SECOND_WIND", "FIEND_FIRE", "BURNING_PACT", "TRUE_GRIT", "OFFERING", "FORGOTTEN_RITUAL", "DRUM_OF_BATTLE"],
        "FEEL_NO_PAIN": ["DARK_EMBRACE", "SECOND_WIND", "FIEND_FIRE", "BURNING_PACT", "TRUE_GRIT", "JUGGERNAUT", "BARRICADE", "THRASH"],
        "SECOND_WIND": ["FEEL_NO_PAIN", "DARK_EMBRACE", "BARRICADE", "BODY_SLAM", "JUGGERNAUT", "PACTS_END"],
        "FIEND_FIRE": ["DARK_EMBRACE", "FEEL_NO_PAIN", "OFFERING", "BATTLE_TRANCE", "PACTS_END", "JUGGERNAUT"],
        "JUGGERNAUT": ["FEEL_NO_PAIN", "SECOND_WIND", "RAGE", "BARRICADE", "IRON_WAVE", "SHRUG_IT_OFF", "FLAME_BARRIER"],
        "DEMON_FORM": ["WHIRLWIND", "SWORD_BOOMERANG", "TWIN_STRIKE", "IMPERVIOUS", "OFFERING", "FEED", "BLUDGEON"],
        "INFLAME": ["WHIRLWIND", "SWORD_BOOMERANG", "TWIN_STRIKE", "POMMEL_STRIKE", "OFFERING", "ONE_TWO_PUNCH"],
        "RUPTURE": ["BLOODLETTING", "HEMOKINESIS", "OFFERING", "CRIMSON_MANTLE", "BRAND", "INFERNO", "WHIRLWIND", "SWORD_BOOMERANG"],
        "BLOODLETTING": ["RUPTURE", "WHIRLWIND", "OFFERING", "BATTLE_TRANCE", "BLUDGEON", "DEMON_FORM"],
        "HEMOKINESIS": ["RUPTURE", "INFERNO", "CRUELTY", "UPPERCUT", "ONE_TWO_PUNCH"],
        "OFFERING": ["WHIRLWIND", "FIEND_FIRE", "DARK_EMBRACE", "DEMON_FORM", "BLUDGEON", "RUPTURE"],
        "WHIRLWIND": ["OFFERING", "BLOODLETTING", "DEMON_FORM", "INFLAME", "PYRE", "CRUELTY", "UPPERCUT"],
        "CRUELTY": ["UPPERCUT", "THUNDERCLAP", "MOLTEN_FIST", "BLUDGEON", "WHIRLWIND", "ONE_TWO_PUNCH", "DOMINATE"],
        "UPPERCUT": ["CRUELTY", "VICIOUS", "BLUDGEON", "WHIRLWIND", "DOMINATE", "ONE_TWO_PUNCH"],
        "VICIOUS": ["UPPERCUT", "THUNDERCLAP", "MOLTEN_FIST", "DOMINATE", "CRUELTY"],
        "ONE_TWO_PUNCH": ["BLUDGEON", "FIEND_FIRE", "UPPERCUT", "HEMOKINESIS", "FEED", "WHIRLWIND"],
        "BLUDGEON": ["ONE_TWO_PUNCH", "CRUELTY", "UPPERCUT", "OFFERING", "DOMINATE", "BLOODLETTING"],
        "BURNING_PACT": ["DARK_EMBRACE", "FEEL_NO_PAIN", "FORGOTTEN_RITUAL", "PACTS_END", "BLOODLETTING"],
        "TRUE_GRIT": ["DARK_EMBRACE", "FEEL_NO_PAIN", "FORGOTTEN_RITUAL", "SECOND_WIND"],
        "STONE_ARMOR": ["BARRICADE", "BODY_SLAM", "JUGGERNAUT", "UNMOVABLE"],
        "CRIMSON_MANTLE": ["RUPTURE", "BLOODLETTING", "HEMOKINESIS", "INFERNO"],
        "INFERNO": ["HEMOKINESIS", "BLOODLETTING", "OFFERING", "RUPTURE", "CRIMSON_MANTLE"],
        "UNMOVABLE": ["BARRICADE", "BODY_SLAM", "IMPERVIOUS", "FLAME_BARRIER", "SHRUG_IT_OFF"],
        "PACTS_END": ["FIEND_FIRE", "SECOND_WIND", "DARK_EMBRACE", "FEEL_NO_PAIN", "BURNING_PACT"],
        "FORGOTTEN_RITUAL": ["DARK_EMBRACE", "FEEL_NO_PAIN", "BURNING_PACT", "TRUE_GRIT", "FIEND_FIRE"],
    },
    "SILENT": {
        "ACCURACY": ["BLADE_DANCE", "CLOAK_AND_DAGGER", "FAN_OF_KNIVES", "INFINITE_BLADES", "PHANTOM_BLADES", "KNIFE_TRAP", "UP_MY_SLEEVE"],
        "BLADE_DANCE": ["ACCURACY", "AFTERIMAGE", "FAN_OF_KNIVES", "ENVENOM", "FINISHER", "PHANTOM_BLADES"],
        "FAN_OF_KNIVES": ["ACCURACY", "BLADE_DANCE", "CLOAK_AND_DAGGER", "INFINITE_BLADES", "AFTERIMAGE", "ENVENOM"],
        "PHANTOM_BLADES": ["BLADE_DANCE", "CLOAK_AND_DAGGER", "ACCURACY", "FAN_OF_KNIVES", "INFINITE_BLADES", "STORM_OF_STEEL"],
        "AFTERIMAGE": ["BLADE_DANCE", "ADRENALINE", "ACROBATICS", "CALCULATED_GAMBLE", "BURST", "FOOTWORK"],
        "NOXIOUS_FUMES": ["ACCELERANT", "OUTBREAK", "BOUNCING_FLASK", "BUBBLE_BUBBLE", "MIRAGE", "BURST"],
        "ACCELERANT": ["NOXIOUS_FUMES", "BOUNCING_FLASK", "DEADLY_POISON", "OUTBREAK", "BUBBLE_BUBBLE", "CORROSIVE_WAVE"],
        "OUTBREAK": ["NOXIOUS_FUMES", "ACCELERANT", "BOUNCING_FLASK", "BURST", "MIRAGE", "HAZE"],
        "BOUNCING_FLASK": ["ACCELERANT", "OUTBREAK", "BURST", "BUBBLE_BUBBLE", "NOXIOUS_FUMES", "MIRAGE"],
        "MIRAGE": ["NOXIOUS_FUMES", "BOUNCING_FLASK", "OUTBREAK", "DEADLY_POISON", "FOOTWORK", "BLUR"],
        "ACROBATICS": ["TACTICIAN", "REFLEX", "CALCULATED_GAMBLE", "SPEEDSTER", "AFTERIMAGE", "PREPARED"],
        "CALCULATED_GAMBLE": ["TACTICIAN", "REFLEX", "ACROBATICS", "SPEEDSTER", "AFTERIMAGE", "CORROSIVE_WAVE"],
        "TACTICIAN": ["ACROBATICS", "CALCULATED_GAMBLE", "PREPARED", "DAGGER_THROW", "TOOLS_OF_THE_TRADE", "ADRENALINE"],
        "REFLEX": ["ACROBATICS", "CALCULATED_GAMBLE", "PREPARED", "DAGGER_THROW", "TOOLS_OF_THE_TRADE", "SPEEDSTER"],
        "WELL_LAID_PLANS": ["BURST", "NIGHTMARE", "MALAISE", "BLUR", "PIERCING_WAIL", "OUTBREAK"],
        "BURST": ["ADRENALINE", "BOUNCING_FLASK", "BLUR", "MALAISE", "OUTBREAK", "BLADE_DANCE"],
        "FOOTWORK": ["BACKFLIP", "BLUR", "DODGE_AND_ROLL", "LEG_SWEEP", "DEFLECT", "AFTERIMAGE"],
        "TRACKING": ["LEG_SWEEP", "SUCKER_PUNCH", "HAZE", "MALAISE", "BLADE_DANCE", "DASH"],
        "ENVENOM": ["BLADE_DANCE", "DAGGER_SPRAY", "RICOCHET", "FAN_OF_KNIVES", "ACCELERANT", "BOUNCING_FLASK"],
        "NIGHTMARE": ["ADRENALINE", "FOOTWORK", "AFTERIMAGE", "WELL_LAID_PLANS", "BURST", "ACCELERANT"],
    },
    "DEFECT": {
        "DEFRAGMENT": ["GLACIER", "COOLHEADED", "CAPACITOR", "LOOP", "BALL_LIGHTNING", "ECHO_FORM", "CHILL"],
        "CAPACITOR": ["DEFRAGMENT", "GLACIER", "COOLHEADED", "LOOP", "BALL_LIGHTNING", "SHATTER", "COOLANT"],
        "ECHO_FORM": ["DEFRAGMENT", "GLACIER", "BUFFER", "CREATIVE_AI", "METEOR_STRIKE", "LOOP", "CHARGE_BATTERY"],
        "GLACIER": ["DEFRAGMENT", "CAPACITOR", "LOOP", "HAILSTORM", "COOLANT", "ECHO_FORM"],
        "COOLHEADED": ["DEFRAGMENT", "CAPACITOR", "COMPILE_DRIVER", "GLACIER", "LOOP", "SKIM"],
        "LOOP": ["DEFRAGMENT", "GLACIER", "DARKNESS", "CONSUMING_SHADOW", "CAPACITOR", "MULTI_CAST"],
        "CLAW": ["ALL_FOR_ONE", "SCRAPE", "HOLOGRAM", "FERAL", "BEAM_CELL", "FTL"],
        "ALL_FOR_ONE": ["CLAW", "FTL", "BEAM_CELL", "GO_FOR_THE_EYES", "SCRAPE", "HOLOGRAM", "FERAL"],
        "DARKNESS": ["LOOP", "MULTI_CAST", "CONSUMING_SHADOW", "DEFRAGMENT", "GLACIER", "SHADOW_SHIELD"],
        "CONSUMING_SHADOW": ["LOOP", "DARKNESS", "DEFRAGMENT", "CAPACITOR", "GLACIER", "MULTI_CAST"],
        "MULTI_CAST": ["DARKNESS", "CONSUMING_SHADOW", "LOOP", "DOUBLE_ENERGY", "TURBO", "METEOR_STRIKE"],
        "STORM": ["CREATIVE_AI", "WHITE_NOISE", "SUBROUTINE", "DEFRAGMENT", "THUNDER", "ECHO_FORM"],
        "CREATIVE_AI": ["STORM", "SUBROUTINE", "ECHO_FORM", "SIGNAL_BOOST", "DEFRAGMENT", "BUFFER"],
        "METEOR_STRIKE": ["TURBO", "DOUBLE_ENERGY", "SUPERCRITICAL", "SKIM", "COOLHEADED", "HOLOGRAM"],
        "SMOKESTACK": ["TURBO", "BOOST_AWAY", "OVERCLOCK", "FIGHT_THROUGH", "TRASH_TO_TREASURE", "FLAK_CANNON"],
        "TRASH_TO_TREASURE": ["TURBO", "BOOST_AWAY", "OVERCLOCK", "FIGHT_THROUGH", "SMOKESTACK", "ITERATION"],
        "HAILSTORM": ["GLACIER", "COOLHEADED", "CHILL", "COLD_SNAP", "DEFRAGMENT", "ICE_LANCE"],
    },
    "REGENT": {
        "GENESIS": ["BLACK_HOLE", "CHILD_OF_THE_STARS", "COMET", "GAMMA_BLAST", "SEVEN_STARS", "RADIATE", "BIG_BANG"],
        "BLACK_HOLE": ["GENESIS", "GLOW", "SOLAR_STRIKE", "GATHER_LIGHT", "HIDDEN_CACHE", "ROYAL_GAMBLE", "CHILD_OF_THE_STARS"],
        "CHILD_OF_THE_STARS": ["GENESIS", "BLACK_HOLE", "COMET", "GAMMA_BLAST", "SEVEN_STARS", "HIDDEN_CACHE"],
        "FURNACE": ["SEEKING_EDGE", "SWORD_SAGE", "CONQUEROR", "SUMMON_FORTH", "PARRY", "THE_SMITH", "BULWARK"],
        "SEEKING_EDGE": ["FURNACE", "SWORD_SAGE", "CONQUEROR", "SUMMON_FORTH", "THE_SMITH", "BULWARK", "WROUGHT_IN_WAR"],
        "SWORD_SAGE": ["FURNACE", "SEEKING_EDGE", "CONQUEROR", "SUMMON_FORTH", "THE_SMITH", "PARRY"],
        "CONQUEROR": ["FURNACE", "SEEKING_EDGE", "SWORD_SAGE", "SUMMON_FORTH", "THE_SMITH", "BULWARK"],
        "SUMMON_FORTH": ["FURNACE", "SEEKING_EDGE", "SWORD_SAGE", "CONQUEROR", "PARRY", "THE_SMITH"],
        "ARSENAL": ["SPECTRUM_SHIFT", "BUNDLE_OF_JOY", "MANIFEST_AUTHORITY", "QUASAR", "PILLAR_OF_CREATION", "GUARDS"],
        "PILLAR_OF_CREATION": ["ARSENAL", "SPECTRUM_SHIFT", "BUNDLE_OF_JOY", "MANIFEST_AUTHORITY", "QUASAR", "GUARDS"],
        "SPECTRUM_SHIFT": ["ARSENAL", "PILLAR_OF_CREATION", "HEIRLOOM_HAMMER", "QUASAR", "MANIFEST_AUTHORITY"],
        "VOID_FORM": ["BIG_BANG", "COMET", "SEVEN_STARS", "THE_SMITH", "HEAVENLY_DRILL", "CONVERGENCE"],
        "ORBIT": ["BIG_BANG", "ALIGNMENT", "CONVERGENCE", "HEGEMONY", "PALE_BLUE_DOT", "PROPHESIZE"],
        "RADIATE": ["GENESIS", "ROYAL_GAMBLE", "GLOW", "BIG_BANG", "HIDDEN_CACHE", "BLACK_HOLE"],
        "MONARCHS_GAZE": ["SEVEN_STARS", "ASTRAL_PULSE", "CELESTIAL_MIGHT", "DYING_STAR", "CRUSH_UNDER"],
    },
    "NECROBINDER": {
        "REAPER_FORM": ["SHROUD", "END_OF_DAYS", "TIMES_UP", "NO_ESCAPE", "BANSHEES_CRY", "SOW", "BLIGHT_STRIKE"],
        "SHROUD": ["REAPER_FORM", "COUNTDOWN", "NEGATIVE_PULSE", "SCOURGE", "DEATHBRINGER", "OBLIVION", "END_OF_DAYS"],
        "END_OF_DAYS": ["REAPER_FORM", "SHROUD", "DEATHBRINGER", "NO_ESCAPE", "COUNTDOWN", "TIMES_UP"],
        "TIMES_UP": ["REAPER_FORM", "DEATHBRINGER", "NO_ESCAPE", "BLIGHT_STRIKE", "SCOURGE", "OBLIVION"],
        "NECRO_MASTERY": ["REANIMATE", "AFTERLIFE", "DIRGE", "PULL_AGGRO", "DEVOUR_LIFE", "CALCIFY", "SPUR"],
        "CALCIFY": ["HIGH_FIVE", "RATTLE", "SQUEEZE", "SIC_EM", "BONE_SHARDS", "REANIMATE", "NECRO_MASTERY"],
        "DEVOUR_LIFE": ["REAVE", "GRAVE_WARDEN", "SEVERANCE", "CAPTURE_SPIRIT", "SEANCE", "HAUNT", "NECRO_MASTERY"],
        "HAUNT": ["REAVE", "GRAVE_WARDEN", "SEVERANCE", "CAPTURE_SPIRIT", "DEVOUR_LIFE", "SOUL_STORM"],
        "SOUL_STORM": ["REAVE", "GRAVE_WARDEN", "SEVERANCE", "CAPTURE_SPIRIT", "SEANCE", "DIRGE", "HAUNT"],
        "SPIRIT_OF_ASH": ["PAGESTORM", "EIDOLON", "PULL_FROM_BELOW", "VEILPIERCER", "CALL_OF_THE_VOID", "SCULPTING_STRIKE"],
        "PAGESTORM": ["SPIRIT_OF_ASH", "EIDOLON", "PULL_FROM_BELOW", "VEILPIERCER", "CALL_OF_THE_VOID", "SCULPTING_STRIKE"],
        "SLEIGHT_OF_FLESH": ["PUTREFY", "DEATHBRINGER", "NEGATIVE_PULSE", "DEFY", "FEAR", "HIGH_FIVE", "DEBILITATE"],
        "DEMESNE": ["NEUROSURGE", "DANSE_MACABRE", "ERADICATE", "REAPER_FORM", "DIRGE", "SOW"],
    },
    "FOOL": {
        "HONING": ["QUIVER", "ARCHERY", "QUICK_SHOT", "TWIN_SHOT", "RAIN_SHOT", "HEAVY_SHOT", "MELODIC_SHOT", "QUIETUS"],
        "QUIVER": ["HONING", "ARCHERY", "SERRATED_ARROWS", "EXPLOSIVE_ARROWS", "TWIN_SHOT", "RAIN_SHOT", "BLOSSOM_SHOT"],
        "ARCHERY": ["HONING", "QUIVER", "HEAVY_SHOT", "TWIN_SHOT", "RAIN_SHOT", "BLOSSOM_SHOT", "WHISTLING_ARROWS"],
        "EXPLOSIVE_ARROWS": ["QUIVER", "SERRATED_ARROWS", "YAH", "WAH_HAMMER", "UPROOT", "WREST", "EPIC_RETRIEVAL"],
        "SERRATED_ARROWS": ["QUIVER", "EXPLOSIVE_ARROWS", "WAH_HAMMER", "NAIL", "BOW_SMACK", "KI_HOP", "YAH"],
        "YAH": ["UPROOT", "WREST", "RECALL", "EPIC_RETRIEVAL", "EXPLOSIVE_ARROWS", "QUIVER", "SERRATED_ARROWS"],
        "ALL_IS_WELL": ["OPTIMISM", "ECSTASY", "ENNUI", "BRIGHTEN_UP", "JEST", "PUNCH_OF_JOY", "GROWTH"],
        "OPTIMISM": ["ALL_IS_WELL", "ENNUI", "BRIGHTEN_UP", "JEST", "RUMMAGE", "SORROWFUL_STRIKE"],
        "ECSTASY": ["ALL_IS_WELL", "ENNUI", "BRIGHTEN_UP", "JEST", "RUMMAGE", "GROWTH"],
        "MOTIF": ["VIOLENT_CHORD", "SONG_PATH", "TUNE", "LULLABY", "CHO_CHORUS", "WAH_CHO_KI", "CODA"],
        "VIOLENT_CHORD": ["MOTIF", "SONG_PATH", "CHO_CHORUS", "WAH_BLAST", "WAH_CHO_KI", "RHYTHM_STRIKE", "CODA"],
        "SONG_PATH": ["MOTIF", "VIOLENT_CHORD", "LULLABY", "CHO_CHORUS", "HARMONIC_SHIELD", "WAH_CHO_KI", "CHO_LIMBS"],
        "HIDDEN_ROOTS": ["DEEP_STRETCH", "BLOSSOM_SHOT", "CHO_KI", "BOUNCE", "QUIVER", "HEAVY_SHOT"],
    },
}

DEFAULT_SYNERGY_HUBS_BY_CHAR: dict[str, list[str]] = {
    "IRONCLAD": [
        "DARK_EMBRACE", "FEEL_NO_PAIN", "BARRICADE", "DEMON_FORM", "OFFERING",
        "WHIRLWIND", "IMPERVIOUS", "INFLAME", "SECOND_WIND", "UPPERCUT",
    ],
    "SILENT": [
        "FOOTWORK", "AFTERIMAGE", "BLADE_DANCE", "ACCURACY", "NOXIOUS_FUMES",
        "ADRENALINE", "ACROBATICS", "WELL_LAID_PLANS", "BURST", "ACCELERANT",
    ],
    "DEFECT": [
        "DEFRAGMENT", "GLACIER", "ECHO_FORM", "COOLHEADED", "CAPACITOR",
        "LOOP", "BUFFER", "ALL_FOR_ONE", "BALL_LIGHTNING", "DARKNESS",
    ],
    "REGENT": [
        "GENESIS", "FURNACE", "SEEKING_EDGE", "BLACK_HOLE", "CHILD_OF_THE_STARS",
        "BIG_BANG", "SWORD_SAGE", "CONQUEROR", "ARSENAL", "COMET",
    ],
    "NECROBINDER": [
        "REAPER_FORM", "SHROUD", "NECRO_MASTERY", "DEMESNE", "DEATHBRINGER",
        "DEVOUR_LIFE", "CALCIFY", "END_OF_DAYS", "SPIRIT_OF_ASH", "PUTREFY",
    ],
    "FOOL": [
        "HONING", "QUIVER", "ARCHERY", "MOTIF", "EXPLOSIVE_ARROWS",
        "SERRATED_ARROWS", "ALL_IS_WELL", "VIOLENT_CHORD", "SONG_PATH", "OPTIMISM",
    ],
}
# Backward-compatible aliases
SYNERGY_GRAPH = SYNERGY_GRAPH_BY_CHAR["IRONCLAD"]
DEFAULT_SYNERGY_HUBS = DEFAULT_SYNERGY_HUBS_BY_CHAR["IRONCLAD"]

# Delayed-return event registry (verified STS2 v0.114.0 events + Ancients; SWORD_OF_STONE removed as it is a Relic)
DELAYED_EVENTS: dict[str, dict[str, Any]] = {
    "THE_LANTERN_KEY": {
        "zh": "灯笼钥匙", "en": "The Lantern Key",
        "delayed_option_idx": 1,
        "stage1_zh": "保留钥匙需要战斗并放弃即时金币，任务牌会稀释首手抽牌。下方仅估算加入任务牌的影响。",
        "stage1_en": "Keeping the key requires a fight and forgoes gold. The estimate covers quest-card dilution only.",
        "payoff_relic": "HISTORY_COURSE",
        "curse_card": "LANTERN_KEY",
        "payoff_zh": "后续救战争史学家得【历史课】(每回合初免费重打上张攻击) 或开箱 2 遗物 2 药",
        "payoff_en": "Unlocks War Historian Repy -> History Course (replay last Attack each turn) or 2 relics + 2 potions",
    },
    "WAR_HISTORIAN_REPY": {
        "zh": "战争史学家 Repy", "en": "War Historian Repy",
        "delayed_option_idx": 0,
        "stage1_zh": "对比【救史学家拿历史课】vs【开箱拿 2 遗物 + 2 药水】",
        "stage1_en": "Compare [Rescue -> History Course] vs [Open Cage -> 2 Relics + 2 Potions]",
        "payoff_relic": "HISTORY_COURSE",
        "payoff_zh": "装上【历史课】对高费/核心攻击卡组的三层 Boss 终局爆发",
        "payoff_en": "Equipping History Course for Act-3 Boss scaling",
    },
    "BYRDONIS_NEST": {
        "zh": "异鸟之巢", "en": "Byrdonis Nest",
        "delayed_option_idx": 1,
        "stage1_zh": "带走鸟蛋会稀释首手并放弃 7 点最大生命。需先在火堆孵化，再打出多次 Byrd Swoop 并经第二个火堆进化。下方只估算鸟蛋入牌库的影响。",
        "stage1_en": "Taking the egg forgoes 7 Max HP, requires hatching, repeated Byrd Swoops and another rest site. Only deck dilution is estimated.",
        "payoff_relic": "BYRDINE",
        "curse_card": "BYRDONIS_EGG",
        "payoff_zh": "完成孵化和进化后获得【异鸟神雏 BYRDINE】。请权衡两次火堆行动和抽牌稀释的代价。",
        "payoff_en": "Hatching and evolving the egg grants BYRDINE. Weigh two rest site actions and draw dilution.",
    },
    "COLOSSAL_FLOWER": {
        "zh": "巨花取芯", "en": "Colossal Flower",
        "delayed_option_idx": 1,
        "payoff_relic": "POLLINOUS_CORE",
        "payoff_zh": "连续深入到底获得【花粉核心】（每 4 回合额外抽 2 张牌）。",
        "payoff_en": "Digging all the way grants Pollinous Core (+2 draw every 4 turns).",
    },
    "ABYSSAL_BATHS": {
        "zh": "深渊浴池", "en": "Abyssal Baths",
        "delayed_option_idx": 0,
        "stage1_zh": "连续停留递增扣血换取最大生命，需核对当前血线相对本幕精英的安全垫",
        "stage1_en": "Lingering trades escalating HP loss for Max HP; verify current elite cushion",
        "payoff_zh": "抬高最大生命上限（提升后续火堆 30% 回血量与三层血池）",
        "payoff_en": "Raises Max HP (scales future 30% rest heals and Act-3 cushion)",
    },
    "TABLET_OF_TRUTH": {
        "zh": "真理石板", "en": "Tablet of Truth",
        "delayed_option_idx": 0,
        "payoff_zh": "前四次各随机升级一张可升级牌，第五次升级所有可升级牌。",
        "payoff_en": "Each of the first four readings upgrades one random eligible card, the fifth upgrades all eligible cards.",
    },
    "STONE_OF_ALL_TIME": {
        "zh": "永恒巨石", "en": "Stone of All Time",
        "delayed_option_idx": 0,
        "stage1_zh": "交出指定药水换取长期生命/战力收益，需对比该药水对三层 Boss 的留药价值",
        "stage1_en": "Trades a held potion for permanent gain; weigh against its Act-3 retention value",
        "payoff_zh": "交出界面指定的药水，增加 10 点最大生命。",
        "payoff_en": "Discard the shown potion to gain 10 Max HP.",
    },
    "NEOW": {"zh": "涅奥开局祝福", "en": "Neow's Blessing", "is_ancient": True},
    "DARV": {"zh": "先古 · 达夫", "en": "Ancient · Darv", "is_ancient": True},
    "TEZCATARA": {"zh": "先古 · 特兹卡塔拉", "en": "Ancient · Tezcatara", "is_ancient": True},
    "OROBAS": {"zh": "先古 · 奥罗巴斯", "en": "Ancient · Orobas", "is_ancient": True},
    "NONUPEIPE": {"zh": "先古 · 诺努佩佩", "en": "Ancient · Nonupeipe", "is_ancient": True},
    "PAEL": {"zh": "先古 · 帕尔", "en": "Ancient · Pael", "is_ancient": True},
    "TANX": {"zh": "先古 · 坦克斯", "en": "Ancient · Tanx", "is_ancient": True},
    "VAKUU": {"zh": "先古 · 瓦库", "en": "Ancient · Vakuu", "is_ancient": True},
}

def _remaining_macro_counts(state: dict[str, Any], map_summary: dict[str, Any] | None = None) -> dict[str, float]:
    """Estimate expected remaining shops, rests, card rewards, elites, and combats to Act-3 Boss."""
    act_idx = int(state.get("act_index", 0))
    act_floor = int(state.get("act_floor", 1))
    rem_rows_this_act = max(0, 15 - act_floor)
    rem_future_acts = max(0, 2 - act_idx)  # Acts after current act (0..2)

    if map_summary and map_summary.get("best_branch_counts"):
        bc = map_summary["best_branch_counts"]
        cur_shops = float(bc.get("shop_avg", rem_rows_this_act * 0.10))
        cur_rests = float(bc.get("rest_avg", rem_rows_this_act * 0.16))
        cur_elites = float(bc.get("elite_avg", rem_rows_this_act * 0.16))
        cur_combats = float(bc.get("combat_avg", rem_rows_this_act * 0.50))
    else:
        cur_shops = rem_rows_this_act * 0.10
        cur_rests = rem_rows_this_act * 0.16
        cur_elites = rem_rows_this_act * 0.16
        cur_combats = rem_rows_this_act * 0.48

    # Per future act average (empirical STS2 A10 standard act): ~1.5 shops, ~2.5 rests, ~2.3 elites, ~7.5 combats
    return {
        "shops": round(cur_shops + rem_future_acts * 1.5, 2),
        "rests": round(cur_rests + rem_future_acts * 2.5, 2),
        "elites": round(cur_elites + rem_future_acts * 2.3, 2),
        "combats": round(cur_combats + rem_future_acts * 7.5, 2),
        "card_rewards": round((cur_combats + cur_elites) + rem_future_acts * 9.8, 1),
        "floors": max(1, rem_rows_this_act + rem_future_acts * 16),
    }


# --------------------------------------------------------------------------- 1. Potion-Plan Conditional Loss Matrix


def evaluate_potion_plans(
    state: dict[str, Any],
    radar_out: dict[str, Any],
    engine: IndependentRadarEngine,
    lang: str = "zh",
    offered_potions: list[str] | None = None,
    precomputed_base_sweep: dict[str, np.ndarray] | None = None,
    precomputed_nopot_preds: dict[str, np.ndarray] | None = None,
    return_nopot_preds: bool = False,
) -> dict[str, Any]:
    """Break down expected lethal % & HP loss by discrete potion budget:
      [] (empty starting belt), [P1], [P2], ..., and full/combined belt.
    Flags chaos/random potions and reports P10/P50/P90 quantiles (P10/P50 when RadarNet v2.0 is active).
    """
    l = normalize_lang(lang)
    is_en = (l == "en")
    # Slot labels must survive empty slots and the model's sorted multiset.
    belt = state.get("potion_belt")
    if belt is None or sorted(p for _, p in belt) != sorted(state.get("potions", [])):
        belt = list(enumerate(state.get("potions", [])))
    cur_pots = [p for _, p in belt]
    slots = [int(pos) + 1 for pos, _ in belt]
    pot_slots = max(1, int(state.get("potion_slots", 2)))
    cur_hp = max(1, int(state.get("hp", 80)))
    top_el = radar_out["top_threat_elite"]
    pri_bo = radar_out["primary_boss"]
    el_id = top_el["encounter_id"]
    bo_id = pri_bo["encounter_id"]
    el_idx = ENCOUNTER_TO_IDX[el_id]
    bo_idx = ENCOUNTER_TO_IDX[bo_id]
    a3_idxs = [ENCOUNTER_TO_IDX[b] for b in ACT_ENCOUNTERS["GLORY"]["bosses"]]

    # Only the initial inventory varies. Subsequent use is policy-dependent.
    subsets: list[tuple[str, str, list[str], bool]] = []  # (key, label, potions, starts_empty)
    subsets.append(("none", "Empty starting belt" if is_en else "空药带开局", [], True))

    if cur_pots:
        # Preserve slot order for intuitive "第1瓶 / 第2瓶" display while avoiding duplicate identical belts
        seen_sigs: set[tuple[str, ...]] = {()}
        for i, pid in enumerate(cur_pots):
            sig = (pid,)
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            pnm = engine.potion_label(pid, lang=l)
            lbl = f"Start with #{slots[i]} [{pnm}]" if is_en else f"只带第{slots[i]}瓶 [{pnm}]"
            subsets.append((f"p{slots[i]}_{pid}", lbl, [pid], False))

        if len(cur_pots) == 2:
            sig_all = tuple(sorted(cur_pots))
            if sig_all not in seen_sigs:
                seen_sigs.add(sig_all)
                n1 = engine.potion_label(cur_pots[0], lang=l)
                n2 = engine.potion_label(cur_pots[1], lang=l)
                lbl = f"Start with both [{n1}+{n2}]" if is_en else f"全带 [{n1}+{n2}]"
                subsets.append(("all", lbl, list(cur_pots), False))
        elif len(cur_pots) >= 3:
            # Add chaos+stable or top pairs (up to 3 pairs) plus full belt
            for i, j in itertools.combinations(range(len(cur_pots)), 2):
                if len(subsets) >= 7:
                    break
                pair = [cur_pots[i], cur_pots[j]]
                sig = tuple(sorted(pair))
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
                n1 = engine.potion_label(pair[0], lang=l)
                n2 = engine.potion_label(pair[1], lang=l)
                lbl = f"#{slots[i]}+#{slots[j]} [{n1}+{n2}]" if is_en else f"携带 [{n1}+{n2}]"
                subsets.append((f"pair_{slots[i]}_{slots[j]}", lbl, pair, False))
            sig_all = tuple(sorted(cur_pots))
            if sig_all not in seen_sigs:
                lbl = f"Start with all {len(cur_pots)} potions" if is_en else f"全带 ({len(cur_pots)}瓶)"
                subsets.append(("all", lbl, list(cur_pots), False))

    batch_states: list[dict[str, Any]] = []
    for _, _, plist, _ in subsets:
        st = dict(state)
        st["potions"] = sorted(plist)
        batch_states.append(st)

    # Optionally append full-belt swap comparisons in the SAME single batch!
    swap_meta: list[tuple[str, int, str]] = []  # (offered_pid, drop_idx, drop_pid)
    if offered_potions and len(cur_pots) >= pot_slots:
        for off_p in offered_potions[:3]:
            if off_p in cur_pots and cur_pots.count(off_p) >= len(cur_pots):
                continue
            seen_drop: set[str] = set()
            for di, dp in enumerate(cur_pots):
                if dp == off_p or dp in seen_drop:
                    continue
                seen_drop.add(dp)
                new_belt = list(cur_pots)
                new_belt[di] = off_p
                st = dict(state)
                st["potions"] = sorted(new_belt)
                batch_states.append(st)
                swap_meta.append((off_p, di, dp))

    # Every subset and swap uses the same single-point calibration.
    # Only raw rows can be reused here. The sweep has already applied a
    # different calibration. Batch the missing subsets, including swaps.
    known = {}
    if isinstance(precomputed_base_sweep, HpSweep):
        known[tuple(sorted(cur_pots))] = precomputed_base_sweep.raw
    if isinstance(precomputed_nopot_preds, HpSweep):
        known[()] = precomputed_nopot_preds.raw
    keys = [tuple(st["potions"]) for st in batch_states]
    missing = {key: st for key, st in zip(keys, batch_states) if key not in known}
    if missing:
        raw = engine.predict_states(list(missing.values()))
        for i, key in enumerate(missing):
            known[key] = {name: v[i:i+1] for name, v in raw.items()}
    raw_plans = {name: np.concatenate([known[key][name][:1] for key in keys])
                 for name in known[keys[0]]}
    preds = engine._calibrate_same_hp_preds(raw_plans, cur_hp, int(state["max_hp"]))
    has_p10 = "surv_p10_hp" in preds
    has_p50 = "surv_p50_hp" in preds

    def _row_metrics(row_i: int, enc_i: int, base_row: int = 0) -> dict[str, Any]:
        pd = float(preds["p_death"][row_i, enc_i])
        sh = float(preds["surv_mean_hp"][row_i, enc_i])
        p90 = float(preds["surv_p90_hp"][row_i, enc_i])
        mp = float(preds["mean_pots"][row_i, enc_i])
        pd0 = float(preds["p_death"][base_row, enc_i])
        sh0 = float(preds["surv_mean_hp"][base_row, enc_i])
        d: dict[str, Any] = {
            "p_death": round(pd, 4),
            "surv_mean_hp": round(sh, 1),
            "surv_p90_hp": round(p90, 1),
            "mean_pots": round(mp, 2),
            "delta_p_death_vs_none": round(pd - pd0, 4),
            "saved_hp_vs_none": round(sh0 - sh, 1),
            "severity": severity_label(pd, sh, cur_hp),
        }
        if has_p10:
            d["surv_p10_hp"] = round(float(preds["surv_p10_hp"][row_i, enc_i]), 1)
        if has_p50:
            d["surv_p50_hp"] = round(float(preds["surv_p50_hp"][row_i, enc_i]), 1)
        return d

    plans_out = []
    for ri, (key, lbl, plist, is_none) in enumerate(subsets):
        has_chaos = any(p in CHAOS_POTIONS for p in plist)
        a3_pass = float(np.mean([max(0.0, min(1.0, 1.0 - float(preds["p_death"][ri, bi]))) for bi in a3_idxs]))
        a3_base = float(np.mean([max(0.0, min(1.0, 1.0 - float(preds["p_death"][0, bi]))) for bi in a3_idxs]))
        plans_out.append({
            "key": key,
            "label": lbl,
            "potions": plist,
            "starts_empty": is_none,
            "is_strict_no_potion": False,  # Compatibility key. No intervention forbids use.
            "is_high_variance": has_chaos,
            "semantics": (
                ("Empty at the start" if is_en else "开局不带药")
                if is_none
                else ("Starting inventory, use depends on policy" if is_en else "开局携带该组合，按战局消耗")
            ),
            "top_elite": _row_metrics(ri, el_idx, 0),
            "primary_boss": _row_metrics(ri, bo_idx, 0),
            "act3_mean_pass": round(a3_pass, 4),
            "act3_delta_vs_none": round(a3_pass - a3_base, 4),
        })

    # Full-belt potion swap recommendations
    swap_recs = []
    if swap_meta:
        full_row = len(subsets) - 1  # current full belt
        _, weights = engine._active_weights(state)
        base_wr = engine.weighted_risk_for_row(preds, full_row, weights)
        base_a3 = float(np.mean([1.0 - float(preds["p_death"][full_row, bi]) for bi in a3_idxs]))
        for si, (off_p, di, dp) in enumerate(swap_meta):
            ri = len(subsets) + si
            new_wr = engine.weighted_risk_for_row(preds, ri, weights)
            new_a3 = float(np.mean([1.0 - float(preds["p_death"][ri, bi]) for bi in a3_idxs]))
            swap_recs.append({
                "take_potion": off_p,
                "take_name": engine.potion_label(off_p, lang=l),
                "drop_potion": dp,
                "drop_name": engine.potion_label(dp, lang=l),
                "delta_act3_pass": round(new_a3 - base_a3, 4),
                "delta_act_risk": round(new_wr - base_wr, 2),
                "recommend_swap": (new_a3 - base_a3 >= 0.02) or (new_wr - base_wr <= -1.5),
            })
        swap_recs.sort(key=lambda x: (-x["delta_act3_pass"], x["delta_act_risk"]))

    has_any_chaos = any(p in CHAOS_POTIONS for p in cur_pots)
    note = (
        "Rows vary the starting belt. Starting empty does not guarantee zero use. P90 is the 90th percentile of HP loss among survivors."
        if is_en
        else "各行只改变开局药带，空药带开局也可能在战中用药。P90 是生还时掉血量的第 90 百分位。"
    )
    res_pp: dict[str, Any] = {
        "n_held": len(cur_pots),
        "has_quantiles_p10_p50": has_p10 and has_p50,
        "has_chaos_potion": has_any_chaos,
        "top_elite_id": el_id,
        "top_elite_name": top_el["display_name"],
        "primary_boss_id": bo_id,
        "primary_boss_name": pri_bo["display_name"],
        "primary_boss_visible": bool(pri_bo.get("is_visible_boss")),
        "plans": plans_out,
        "potion_swap": swap_recs[:3],
        "note": note,
    }
    if return_nopot_preds:
        res_pp["_nopot_preds"] = HpSweep(preds, raw_plans).select(slice(0, 1))
    return res_pp


# --------------------------------------------------------------------------- 2. Map Route DAG DP & Boss-Door HP


def evaluate_map_routes(
    frame: Frame,
    state: dict[str, Any],
    radar_out: dict[str, Any],
    potion_plans: dict[str, Any] | None,
    wishlist_out: dict[str, Any] | None,
    vocab: Any,
    engine: IndependentRadarEngine,
    lang: str = "zh",
    precomputed_base_sweep: dict[str, np.ndarray] | None = None,
    precomputed_nopot_preds: dict[str, np.ndarray] | None = None,
    return_hp_sweep: bool = False,
    h_final_0: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Whole-Act DAG reachability (Safe-Floor + Growth-Ceiling + Timing Diagnostics), verifiable 4-term HP ledger,
    unified ArrivalHPHead (belt vs no-potion), and Top-1 vs Runner-up comparative teaching rationale.
    """
    if state.get("post_boss_next_act"):
        return None
    l = normalize_lang(lang)
    is_en = (l == "en")
    mnodes = frame.table(Table.MAP_NODES)
    medges = frame.table(Table.MAP_EDGES)
    if len(mnodes) == 0:
        return None

    # Parse map graph
    n_nodes = len(mnodes)
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for row in medges:
        u = int(row[MapEdgeCol.FROM_NODE_ROW])
        v = int(row[MapEdgeCol.TO_NODE_ROW])
        if 0 <= u < n_nodes and 0 <= v < n_nodes:
            adj[u].append(v)

    node_type: list[str] = []
    node_row: list[int] = []
    node_col: list[int] = []
    node_flags: list[int] = []
    for i in range(n_nodes):
        pt_id = int(mnodes[i, MapNodeCol.POINT_TYPE])
        pt_nm = vocab.name("enum:MapPointType", pt_id).upper() if "enum:MapPointType" in vocab else str(pt_id)
        node_type.append(pt_nm)
        node_row.append(int(mnodes[i, MapNodeCol.ROW]))
        node_col.append(int(mnodes[i, MapNodeCol.COL]))
        node_flags.append(int(mnodes[i, MapNodeCol.FLAGS]))

    # Extract ? room probabilities from PUB_RUN (Table 21) if present, else standard STS2 Act defaults
    unk_monster, unk_shop, unk_treasure, unk_event = 0.25, 0.08, 0.06, 0.61
    try:
        pr = frame.pub_run
        if pr is not None and len(pr) > 0 and pr.shape[1] >= 12:
            unk_monster = max(0.0, min(1.0, int(pr[0, 7]) / 10000.0))
            unk_shop = max(0.0, min(1.0, int(pr[0, 10]) / 10000.0))
            unk_treasure = max(0.0, min(1.0, int(pr[0, 9]) / 10000.0))
            unk_event = max(0.0, min(1.0, int(pr[0, 11]) / 10000.0))
    except Exception:
        pass
    rel_names = {str(r[0]) for r in state.get("relics", [])}
    if "JUZU_BRACELET" in rel_names:
        unk_monster = 0.0

    # Find legal TRAVEL actions (on MAP screen) OR current node outgoing edges (on non-MAP screens)
    acts = frame.table(Table.ACTIONS)
    travel_options: list[tuple[int, int]] = []  # (action_idx, map_node_row)
    for ai in range(len(acts)):
        if int(acts[ai, ActionCol.VERB]) == int(Verb.TRAVEL) and int(acts[ai, ActionCol.SRC_TABLE]) == int(Table.MAP_NODES):
            mrow = int(acts[ai, ActionCol.SRC_ROW])
            if 0 <= mrow < n_nodes:
                travel_options.append((ai, mrow))

    # Build DP over DAG in reverse topological order (higher row -> lower row)
    order = sorted(range(n_nodes), key=lambda i: (node_row[i], node_col[i]), reverse=True)
    cat_keys = ("ELITE", "REST", "SHOP", "MONSTER", "UNKNOWN", "TREASURE")
    min_cnt: list[dict[str, int]] = [{k: 0 for k in cat_keys} for _ in range(n_nodes)]
    max_cnt: list[dict[str, int]] = [{k: 0 for k in cat_keys} for _ in range(n_nodes)]
    avg_cnt: list[dict[str, float]] = [{k: 0.0 for k in cat_keys} for _ in range(n_nodes)]
    dist_rest = [99] * n_nodes
    dist_shop = [99] * n_nodes
    dist_elite = [99] * n_nodes

    # 3-profile envelope DP:
    #   safe_line[u]   = (elites, -rests, combats, shops) minimizing elites then maximizing rests
    #   growth_line[u] = (score, elites, rests, shops, combats) maximizing elite+rest+shop growth ceiling
    #   pre_elite[u]   = (has_elite, min_combats_before, min_rests_before, min_shops_before) before first elite
    #   streak_dp[u][s]= min worst consecutive-elite streak (without rest) starting at u with incoming streak s in 0..4
    safe_line: list[tuple[int, int, int, int]] = [(0, 0, 0, 0)] * n_nodes
    growth_line: list[tuple[float, int, int, int, int]] = [(0.0, 0, 0, 0, 0)] * n_nodes
    pre_elite: list[tuple[bool, int, int, int]] = [(False, 0, 0, 0)] * n_nodes
    to_next_rest: list[tuple[bool, int, int, int, int]] = [(False, 0, 0, 0, 0)] * n_nodes
    MAX_S = 5
    streak_dp: list[list[int]] = [[0] * MAX_S for _ in range(n_nodes)]

    def _norm_cat(pt: str) -> str:
        if "ELITE" in pt:
            return "ELITE"
        if "REST" in pt:
            return "REST"
        if "SHOP" in pt or "MERCHANT" in pt:
            return "SHOP"
        if "TREASURE" in pt:
            return "TREASURE"
        if "UNKNOWN" in pt or "EVENT" in pt:
            return "UNKNOWN"
        if "MONSTER" in pt:
            return "MONSTER"
        return ""

    for u in order:
        is_boss = bool(node_flags[u] & (int(MapNodeFlag.BOSS) | int(MapNodeFlag.SECOND_BOSS))) or ("BOSS" in node_type[u])
        kids = [v for v in adj[u] if not (node_flags[v] & int(MapNodeFlag.SECOND_BOSS))]
        c_self = "" if is_boss else _norm_cat(node_type[u])
        add_el = 1 if c_self == "ELITE" else 0
        add_rs = 1 if c_self == "REST" else 0
        add_sh = 1 if c_self == "SHOP" else 0
        add_mo = 1 if c_self == "MONSTER" else 0
        add_un = 1 if c_self == "UNKNOWN" else 0

        if is_boss or not kids:
            for k in cat_keys:
                v0 = 1 if c_self == k else 0
                min_cnt[u][k] = v0
                max_cnt[u][k] = v0
                avg_cnt[u][k] = float(v0)
            dist_rest[u] = 0 if c_self == "REST" else 99
            dist_shop[u] = 0 if c_self == "SHOP" else 99
            dist_elite[u] = 0 if c_self == "ELITE" else 99
            safe_line[u] = (add_el, -add_rs, add_mo, add_sh)
            g_sc = add_el * 2.2 + add_rs * 0.9 + add_sh * 0.7
            growth_line[u] = (g_sc, add_el, add_rs, add_sh, add_mo)
            pre_elite[u] = (c_self == "ELITE", 0, 0, 0)
            to_next_rest[u] = (c_self == "REST", 0, 0, 0, 0)
            for s in range(MAX_S):
                ns = 0 if c_self == "REST" else (min(MAX_S - 1, s + 1) if c_self == "ELITE" else s)
                streak_dp[u][s] = max(s, ns)
        else:
            for k in cat_keys:
                add_self = 1 if c_self == k else 0
                min_cnt[u][k] = add_self + min(min_cnt[v][k] for v in kids)
                max_cnt[u][k] = add_self + max(max_cnt[v][k] for v in kids)
                avg_cnt[u][k] = add_self + float(np.mean([avg_cnt[v][k] for v in kids]))
            dist_rest[u] = 0 if c_self == "REST" else min(99, 1 + min(dist_rest[v] for v in kids))
            dist_shop[u] = 0 if c_self == "SHOP" else min(99, 1 + min(dist_shop[v] for v in kids))
            dist_elite[u] = 0 if c_self == "ELITE" else min(99, 1 + min(dist_elite[v] for v in kids))

            # Safe-floor line: minimize elites, then maximize rests, then minimize monsters
            best_sf = min(safe_line[v] for v in kids)
            safe_line[u] = (add_el + best_sf[0], -add_rs + best_sf[1], add_mo + best_sf[2], add_sh + best_sf[3])

            # Growth-ceiling line: maximize weighted elites + rests + shops
            best_gr = max(growth_line[v] for v in kids)
            g_add = add_el * 2.2 + add_rs * 0.9 + add_sh * 0.7
            growth_line[u] = (g_add + best_gr[0], add_el + best_gr[1], add_rs + best_gr[2], add_sh + best_gr[3], add_mo + best_gr[4])

            # Pre-elite buffer (best buffer before hitting the first elite along any path that hits an elite)
            if c_self == "ELITE":
                pre_elite[u] = (True, 0, 0, 0)
            else:
                el_kids = [pre_elite[v] for v in kids if pre_elite[v][0]]
                if el_kids:
                    # Pick child with most preparation nodes (rest + shop + monster) before its first elite
                    best_pe = max(el_kids, key=lambda x: (x[2] * 2 + x[3] * 2 + x[1]))
                    pre_elite[u] = (True, add_mo + best_pe[1], add_rs + best_pe[2], add_sh + best_pe[3])
                else:
                    pre_elite[u] = (False, 0, 0, 0)

            # Safest path to the first Rest Site ahead (expected HP before next fire)
            if c_self == "REST":
                to_next_rest[u] = (True, 0, 0, 0, 0)
            else:
                rs_kids = [to_next_rest[v] for v in kids if to_next_rest[v][0]]
                if rs_kids:
                    best_nr = min(rs_kids, key=lambda x: (x[1], x[2] + x[3] * unk_monster, x[3]))
                    to_next_rest[u] = (True, add_el + best_nr[1], add_mo + best_nr[2], add_un + best_nr[3], add_sh + best_nr[4])
                else:
                    to_next_rest[u] = (False, 0, 0, 0, 0)

            # Worst consecutive-elite streak without an intervening Rest
            for s in range(MAX_S):
                ns = 0 if c_self == "REST" else (min(MAX_S - 1, s + 1) if c_self == "ELITE" else s)
                streak_dp[u][s] = max(ns, min(streak_dp[v][ns] for v in kids))

    # Compute exact 1-Rest value & sustain relics (WITHOUT double-subtracting post-combat heal from RadarNet outputs!)
    cur_hp = max(1, int(state.get("hp", 80)))
    max_hp = max(1, int(state.get("max_hp", 80)))
    cur_gold = int(state.get("gold", 0))
    heal_amt = rest_heal_amount(max_hp, rel_names)
    healed_hp = min(max_hp, cur_hp + heal_amt)

    post_combat_heal = (
        (12.0 if "BLACK_BLOOD" in rel_names else (6.0 if "BURNING_BLOOD" in rel_names else 0.0))
        + (2.0 if "BLOOD_VIAL" in rel_names else 0.0)
        + (2.0 if "BATH_TOWEL" in rel_names else 0.0)
    )
    deck_size_now = sum(int(x[3]) for x in state.get("deck", []))
    eternal_feather_heal = (3.0 * (deck_size_now // 5)) if "ETERNAL_FEATHER" in rel_names else 0.0
    meal_ticket_heal = 15.0 if "MEAL_TICKET" in rel_names else 0.0

    # Weak-pool remaining fights from PUB_RUN
    act_norm_vis = int(state.get("act_normal_visited", 0))
    act_weak_len = int(state.get("act_weak_pool_len", 3 if int(state.get("act_index", 0)) == 0 else 2))
    weak_pool_rem = max(0, act_weak_len - act_norm_vis)

    # Per-fight net HP loss (post-combat):
    # - Empirical fallback starts from GROSS loss and subtracts post_combat_heal (fixes non-Ironclad & Ironclad parity!)
    # - RadarNet hard_normals & elites are ALREADY post-combat net loss -> do NOT subtract post_combat_heal again!
    # - Early-act growth discount: on Floor 1-5 starter decks, current-deck loss vs mid/late-act elites/hard-normals
    #   overstates actual loss when reached (after 3-6 card rewards & potions), so blend smoothly with act baseline.
    act_nm = str(state.get("act_name", "OVERGROWTH"))
    act_fl = int(state.get("act_floor", 1))
    early_blend = max(0.0, min(1.0, (6.0 - float(act_fl)) / 5.0))  # 1.0 at F1 -> 0.0 at F6+
    gross_norm = float(DEFAULT_GROSS_NORMAL_HP_LOSS.get(act_nm, 9.5))
    emp_net_norm = max(0.5, gross_norm - post_combat_heal)
    if radar_out.get("hard_normals"):
        hn_losses = [float(x["surv_mean_hp"]) for x in radar_out["hard_normals"]]
        # Hard normals represent ~20% of non-weak normal fights; blend early floors toward act empirical mean
        hn_eff = (1.0 - 0.65 * early_blend) * float(np.mean(hn_losses)) + (0.65 * early_blend) * emp_net_norm
        net_norm_loss = 0.80 * emp_net_norm + 0.20 * hn_eff
    else:
        net_norm_loss = emp_net_norm

    # Exclude last_elite_encounter from upcoming elite average (honors STS2 no-consecutive-elite rule)
    elites_list = radar_out.get("elites", [])
    active_elites = [e for e in elites_list if not e.get("is_last_elite", False)] or elites_list
    raw_el_loss_belt = float(np.mean([float(e["surv_mean_hp"]) for e in active_elites])) if active_elites else 18.0
    emp_el_loss = max(6.0, {"OVERGROWTH": 18.0, "UNDERDOCKS": 19.0, "HIVE": 21.0, "GLORY": 22.0}.get(act_nm, 19.0) - post_combat_heal * 0.5)
    el_mean_loss_belt = (1.0 - 0.65 * early_blend) * raw_el_loss_belt + (0.65 * early_blend) * emp_el_loss
    el_mean_death_belt = float(np.mean([float(e["p_death"]) for e in active_elites])) if active_elites else 0.10
    top_el_pd = float(radar_out["top_threat_elite"]["p_death"])

    if potion_plans and potion_plans.get("plans"):
        none_el = potion_plans["plans"][0]["top_elite"]
        full_el = potion_plans["plans"][-1]["top_elite"]
        delta_el_hp = float(none_el["surv_mean_hp"]) - float(full_el["surv_mean_hp"])
        delta_el_pd = float(none_el["p_death"]) - float(full_el["p_death"])
        el_mean_loss_nopot = max(0.0, el_mean_loss_belt + delta_el_hp)
        el_mean_death_nopot = max(0.0, min(1.0, el_mean_death_belt + delta_el_pd))
    else:
        el_mean_loss_nopot = el_mean_loss_belt
        el_mean_death_nopot = el_mean_death_belt

    # Deterministic HP ledger helper (works for avg_cnt, policy-conditioned safe/growth lines, and pre-next-fire)
    def _simulate_counts_ledger(e_el: float, e_mon: float, e_rest: float, e_shop: float, allow_potions: bool, *, use_rest_heal: bool = True) -> dict[str, Any]:
        el_loss_per = el_mean_loss_belt if allow_potions else el_mean_loss_nopot
        el_pd = el_mean_death_belt if allow_potions else el_mean_death_nopot

        weak_f = min(e_mon, float(weak_pool_rem))
        hard_f = max(0.0, e_mon - weak_f)
        norm_drain = weak_f * (0.55 * net_norm_loss) + hard_f * net_norm_loss
        elite_drain = e_el * el_loss_per
        passive_heal = e_shop * meal_ticket_heal + (e_rest * eternal_feather_heal if use_rest_heal else 0.0)

        hp_est = float(cur_hp) - norm_drain - elite_drain + passive_heal
        rest_heal_used = 0.0
        if use_rest_heal:
            rests_left = e_rest
            while rests_left >= 0.5 and hp_est < 0.72 * max_hp:
                before = hp_est
                hp_est = min(float(max_hp), hp_est + float(heal_amt))
                rest_heal_used += max(0.0, hp_est - before)
                rests_left -= 1.0
        raw_ledger_hp = float(cur_hp) - norm_drain - elite_drain + passive_heal + rest_heal_used
        ledger_hp = max(1.0, min(float(max_hp), raw_ledger_hp))

        surv_el = (1.0 - min(0.95, el_pd)) ** max(0.0, e_el)
        low_hp_pen = 0.0 if ledger_hp >= 25.0 else min(0.55, (25.0 - ledger_hp) / 40.0)
        wipe_p = max(0.0, min(0.99, 1.0 - surv_el * (1.0 - low_hp_pen)))
        return {
            "start_hp": cur_hp,
            "normal_loss": round(norm_drain, 1),
            "elite_loss": round(elite_drain, 1),
            "heal_gain": round(passive_heal + rest_heal_used, 1),
            "raw_ledger_hp": round(raw_ledger_hp, 1),
            "ledger_hp": round(ledger_hp, 1),
            "wipe_prob": round(wipe_p, 4),
        }

    def _simulate_branch_ledger(u: int, allow_potions: bool) -> dict[str, Any]:
        return _simulate_counts_ledger(
            avg_cnt[u]["ELITE"],
            avg_cnt[u]["MONSTER"] + avg_cnt[u]["UNKNOWN"] * unk_monster,
            avg_cnt[u]["REST"],
            avg_cnt[u]["SHOP"] + avg_cnt[u]["UNKNOWN"] * unk_shop,
            allow_potions=allow_potions,
            use_rest_heal=True,
        )

    def _simulate_next_fire(u: int) -> dict[str, Any]:
        has_r, nr_el, nr_mo, nr_un, nr_sh = to_next_rest[u]
        if not has_r:
            return {"has_rest": False, "steps": -1, "hp": None, "hp_nopot": None, "wipe_prob": None}
        if dist_rest[u] == 0:
            return {
                "has_rest": True,
                "steps": 0,
                "elites_before": 0,
                "combats_before": 0.0,
                "hp": float(cur_hp),
                "hp_nopot": float(cur_hp),
                "wipe_prob": 0.0,
            }
        e_mon = float(nr_mo) + float(nr_un) * unk_monster
        e_sh = float(nr_sh) + float(nr_un) * unk_shop
        nf_belt = _simulate_counts_ledger(float(nr_el), e_mon, 0.0, e_sh, allow_potions=True, use_rest_heal=False)
        nf_np = _simulate_counts_ledger(float(nr_el), e_mon, 0.0, e_sh, allow_potions=False, use_rest_heal=False)
        return {
            "has_rest": True,
            "steps": int(dist_rest[u]),
            "elites_before": int(nr_el),
            "combats_before": round(e_mon, 1),
            "hp": round(float(nf_belt["ledger_hp"]), 1),
            "hp_nopot": round(float(nf_np["ledger_hp"]), 1),
            "wipe_prob": round(float(nf_belt["wipe_prob"]), 4),
        }

    # Resolve branches to evaluate
    cur_r = int(frame.gvals[G.CUR_ROW])
    cur_c = int(frame.gvals[G.CUR_COL])
    if not travel_options:
        cur_node = next((i for i in range(n_nodes) if node_row[i] == cur_r and node_col[i] == cur_c), -1)
        if cur_node >= 0 and adj[cur_node]:
            travel_options = [(-1, v) for v in adj[cur_node]]
        else:
            row0 = [i for i in range(n_nodes) if node_row[i] == 0]
            travel_options = [(-1, v) for v in row0[:4]]

    # Build full 8-dim DAG features for every branch (now passing dist_shop & unk_monster!)
    dag_feats_list: list[dict[str, Any]] = []
    for _, u in travel_options:
        dag_feats_list.append({
            "e_elites": avg_cnt[u]["ELITE"],
            "e_rests": avg_cnt[u]["REST"],
            "e_shops": avg_cnt[u]["SHOP"] + avg_cnt[u]["UNKNOWN"] * unk_shop,
            "e_combats": avg_cnt[u]["MONSTER"] + avg_cnt[u]["UNKNOWN"] * unk_monster,
            "forced_elites": min_cnt[u]["ELITE"],
            "dist_rest": min(15, dist_rest[u]),
            "dist_shop": min(15, dist_shop[u]),
            "unk_monster": unk_monster,
        })

    # Reuse precomputed base & no-potion RadarNet predictions when provided (0 redundant RadarNet forward passes!)
    arr_belt_list: list[dict[str, float]] | None = None
    arr_nopot_list: list[dict[str, float]] | None = None
    has_pots = bool(state.get("potions"))
    if getattr(engine, "arrival_head", None) is not None and dag_feats_list:
        try:
            if has_pots:
                st_nopot = dict(state)
                st_nopot["potions"] = []
                if isinstance(precomputed_base_sweep, HpSweep) and isinstance(precomputed_nopot_preds, HpSweep):
                    arr_belt_list = engine.predict_arrival_hp_batch(
                        state, dag_feats_list, precomputed_preds=precomputed_base_sweep.raw, pred_row=0, h_final_0=h_final_0
                    )
                    arr_nopot_list = engine.predict_arrival_hp_batch(
                        st_nopot, dag_feats_list, precomputed_preds=precomputed_nopot_preds.raw, pred_row=0, h_final_0=None
                    )
                else:
                    arr_rad_preds = engine.predict_states([state, st_nopot])
                    arr_belt_list = engine.predict_arrival_hp_batch(
                        state, dag_feats_list, precomputed_preds=arr_rad_preds, pred_row=0, h_final_0=h_final_0
                    )
                    arr_nopot_list = engine.predict_arrival_hp_batch(
                        st_nopot, dag_feats_list, precomputed_preds=arr_rad_preds, pred_row=1, h_final_0=None
                    )
            else:
                base_pred = precomputed_base_sweep.raw if isinstance(precomputed_base_sweep, HpSweep) else engine.predict_states([state])
                arr_belt_list = engine.predict_arrival_hp_batch(
                    state, dag_feats_list, precomputed_preds=base_pred, pred_row=0, h_final_0=h_final_0
                )
                arr_nopot_list = arr_belt_list
        except Exception:
            arr_belt_list = None
            arr_nopot_list = None

    # Evaluate 1-Rest heal ΔBoss pass + branch door-HP Boss pass in ONE batched RadarNet HP sweep!
    # Include hp60 & hp80 so MAP-screen counterfactuals can reuse this exact sweep with 0 extra passes.
    public_boss = radar_out["primary_boss"].get("is_visible_boss") is True
    pri_boss_id = radar_out["primary_boss"]["encounter_id"]
    pri_boss_idx = ENCOUNTER_TO_IDX[pri_boss_id]
    a3_idxs = [ENCOUNTER_TO_IDX[b] for b in ACT_ENCOUNTERS["GLORY"]["bosses"]]
    hp60_m = max(1, round(0.60 * max_hp))
    hp80_m = max(1, round(0.80 * max_hp))
    eval_hps: list[int] = [cur_hp, healed_hp, hp60_m, hp80_m]

    branch_raw = []
    for bi, (ai, u) in enumerate(travel_options):
        led_belt = _simulate_branch_ledger(u, allow_potions=True)
        led_nopot = _simulate_branch_ledger(u, allow_potions=False)
        hp_belt = float(led_belt["ledger_hp"])
        wipe_belt = float(led_belt["wipe_prob"])
        hp_nopot = float(led_nopot["ledger_hp"])
        wipe_nopot = float(led_nopot["wipe_prob"])
        cal_arr = False
        if arr_belt_list is not None and bi < len(arr_belt_list):
            hp_belt = round(float(arr_belt_list[bi]["door_hp"]), 1)
            wipe_belt = round(float(arr_belt_list[bi]["wipe_prob"]), 4)
            cal_arr = True
        if arr_nopot_list is not None and bi < len(arr_nopot_list):
            hp_nopot = round(float(arr_nopot_list[bi]["door_hp"]), 1)
            wipe_nopot = round(float(arr_nopot_list[bi]["wipe_prob"]), 4)
        # Preserve both estimates independently. A policy can fare worse with potions.
        hp_nopot = round(hp_nopot, 1)
        wipe_nopot = round(wipe_nopot, 4)
        # Exact arithmetic identity: start_hp - normal_loss - elite_loss + heal_gain + cal_delta == door_hp
        cal_delta = round(hp_belt - float(led_belt["raw_ledger_hp"]), 1)
        led_belt["cal_delta"] = cal_delta
        led_belt["door_hp"] = hp_belt
        if is_en:
            led_belt["formula_str"] = (
                f"{cur_hp} - {led_belt['normal_loss']:.0f}(norm) - {led_belt['elite_loss']:.0f}(elite)"
                f" + {led_belt['heal_gain']:.0f}(heal)"
                + (f" {cal_delta:+.0f}(cal)" if abs(cal_delta) >= 1.0 else "")
                + f" = {hp_belt:.0f} HP"
            )
        else:
            led_belt["formula_str"] = (
                f"{cur_hp} - {led_belt['normal_loss']:.0f}(小怪) - {led_belt['elite_loss']:.0f}(精英)"
                f" + {led_belt['heal_gain']:.0f}(回复)"
                + (f" {cal_delta:+.0f}(成长校准)" if abs(cal_delta) >= 1.0 else "")
                + f" = {hp_belt:.0f} HP"
            )

        door_row = len(eval_hps)
        eval_hps.append(max(1, min(max_hp, int(round(hp_belt)))))
        branch_raw.append((ai, u, hp_belt, wipe_belt, hp_nopot, wipe_nopot, door_row, cal_arr, led_belt))

    base_grid_hps = {cur_hp: 0, hp60_m: 1, hp80_m: 2, max_hp: 3}
    if precomputed_base_sweep is not None and precomputed_base_sweep["p_death"].shape[0] >= 4 and all(h in base_grid_hps for h in eval_hps):
        sel_m = [base_grid_hps[h] for h in eval_hps]
        preds = {k: v[sel_m] for k, v in precomputed_base_sweep.items()}
    else:
        preds = engine.predict_hp_sweep(state, eval_hps, extra_max_hp=True)
    eval_hp_to_row = {hv: ri for ri, hv in enumerate(eval_hps)}
    base_boss_pass = 1.0 - float(preds["p_death"][0, pri_boss_idx])
    heal_boss_pass = 1.0 - float(preds["p_death"][1, pri_boss_idx])
    heal_a3_delta = float(np.mean([1.0 - float(preds["p_death"][1, bi]) for bi in a3_idxs])) - float(
        np.mean([1.0 - float(preds["p_death"][0, bi]) for bi in a3_idxs])
    )
    a3_hp80_pass = float((radar_out.get("act3_endgame") or {}).get("hp_summary", {}).get("hp80", {}).get("mean_pass", 0.5))
    best_upg = (wishlist_out.get("top_upgrade") or [None])[0] if wishlist_out else None

    # Act 3 A10 Double Boss chaining: fight Boss 1 (visible_boss) first, then chain surviving HP into Boss 2.
    is_act3_double = (act_nm == "GLORY" and int(state.get("ascension", 10)) >= 10)
    glory_bosses = ACT_ENCOUNTERS["GLORY"]["bosses"]
    vis_b1 = str(state.get("visible_boss", ""))
    b1_id = vis_b1 if vis_b1 in glory_bosses else pri_boss_id
    b1_idx = ENCOUNTER_TO_IDX.get(b1_id, pri_boss_idx)
    second_boss_id = str(state.get("second_boss_encounter", ""))
    b2_candidates = (
        [second_boss_id]
        if (second_boss_id and second_boss_id in glory_bosses and second_boss_id != b1_id)
        else [b for b in glory_bosses if b != b1_id]
    )
    b2_idxs = [ENCOUNTER_TO_IDX[b] for b in b2_candidates if b in ENCOUNTER_TO_IDX]
    double_boss_after_hps: dict[int, int] = {}
    if is_act3_double and public_boss and b2_idxs:
        for _, u, hp_belt, _, _, _, door_row, _, _ in branch_raw:
            b1_loss = float(preds["surv_mean_hp"][door_row, b1_idx])
            after_hp = max(1, min(max_hp, int(round(hp_belt - b1_loss + post_combat_heal))))
            double_boss_after_hps[u] = after_hp
        extra_hps = sorted({h for h in double_boss_after_hps.values() if h not in eval_hp_to_row})
        if extra_hps:
            extra_preds = engine.predict_hp_sweep(state, extra_hps, extra_max_hp=False)
            for hv in extra_hps:
                eval_hp_to_row[hv] = len(eval_hps)
                eval_hps.append(hv)
            preds = {
                k: np.concatenate([preds[k], extra_preds[k]], axis=0)
                for k in preds
                if k in extra_preds
            }

    branches_out = []
    for ai, u, hp_belt, wipe_belt, hp_nopot, wipe_nopot, door_row, cal_arr, led_belt in branch_raw:
        door_boss_pass = 1.0 - float(preds["p_death"][door_row, pri_boss_idx])
        double_boss_pass: float | None = None
        double_boss_detail: dict[str, Any] | None = None
        if is_act3_double and public_boss and b2_idxs and u in double_boss_after_hps:
            p_b1 = 1.0 - float(preds["p_death"][door_row, b1_idx])
            after_hp = double_boss_after_hps[u]
            after_row = eval_hp_to_row[after_hp]
            p_b2 = float(np.mean([1.0 - float(preds["p_death"][after_row, bi]) for bi in b2_idxs]))
            double_boss_pass = round(max(0.0, min(1.0, p_b1 * p_b2)), 4)
            double_boss_detail = {
                "boss1_id": b1_id,
                "boss1_pass": round(p_b1, 4),
                "after_boss1_hp": after_hp,
                "boss2_candidates": b2_candidates,
                "boss2_pass": round(p_b2, 4),
                "joint_pass": double_boss_pass,
            }
        next_fire = _simulate_next_fire(u)
        sf_el, sf_neg_rs, sf_mo, sf_sh = safe_line[u]
        _, gr_el, gr_rs, gr_sh, gr_mo = growth_line[u]
        sf_led = _simulate_counts_ledger(float(sf_el), float(sf_mo), float(-sf_neg_rs), float(sf_sh), allow_potions=True, use_rest_heal=True)
        gr_led = _simulate_counts_ledger(float(gr_el), float(gr_mo), float(gr_rs), float(gr_sh), allow_potions=True, use_rest_heal=True)
        norest_led = _simulate_counts_ledger(
            avg_cnt[u]["ELITE"],
            avg_cnt[u]["MONSTER"] + avg_cnt[u]["UNKNOWN"] * unk_monster,
            0.0,
            avg_cnt[u]["SHOP"] + avg_cnt[u]["UNKNOWN"] * unk_shop,
            allow_potions=True,
            use_rest_heal=False,
        )
        door_hp_no_rest = round(float(norest_led["ledger_hp"]), 1)
        door_hp_one_rest = round(min(float(max_hp), door_hp_no_rest + float(heal_amt)), 1) if avg_cnt[u]["REST"] >= 0.5 else door_hp_no_rest
        pt = node_type[u]
        pt_zh = {"MONSTER": "普通怪", "ELITE": "精英", "REST": "火堆", "RESTSITE": "火堆", "ANCIENT": "先古", "SHOP": "商店", "UNKNOWN": "问号", "TREASURE": "宝箱", "BOSS": "Boss"}.get(pt, pt)
        lbl = f"{pt} (r{node_row[u]}c{node_col[u]})" if is_en else f"{pt_zh} (行{node_row[u]}列{node_col[u]})"
        bkey = f"map_r{node_row[u]}_c{node_col[u]}"

        sf_el, sf_neg_rs, sf_mo, sf_sh = safe_line[u]
        _, gr_el, gr_rs, gr_sh, gr_mo = growth_line[u]
        has_el_ahead, pe_mo, pe_rs, pe_sh = pre_elite[u]
        min_streak = int(streak_dp[u][0])
        d_shop = dist_shop[u] if dist_shop[u] < 99 else -1
        d_rest = dist_rest[u] if dist_rest[u] < 99 else -1
        d_elite = dist_elite[u] if dist_elite[u] < 99 else -1

        # Shop-gold timing fit
        if cur_gold >= 220 and 0 <= d_shop <= 3:
            shop_fit = "high_gold_early_shop"
            shop_fit_txt = f"High gold ({cur_gold}G) converts fast at shop in {d_shop} steps" if is_en else f"手持 {cur_gold}G 高现金，{d_shop} 步内早店快速变现"
        elif cur_gold < 110 and d_shop == 0:
            shop_fit = "low_gold_shop_now"
            shop_fit_txt = f"Low gold ({cur_gold}G) entering shop immediately wastes tempo" if is_en else f"仅 {cur_gold}G 立刻进店买不起核心，偏亏节奏"
        else:
            shop_fit = "neutral"
            shop_fit_txt = ""

        # Potion-route linkage alert
        pot_dep_hp = hp_belt - hp_nopot
        pot_dep_wipe = wipe_nopot - wipe_belt
        potion_route_note = ""
        if has_pots and (abs(pot_dep_wipe) >= 0.08 or abs(pot_dep_hp) >= 10.0):
            potion_route_note = (
                f"Current → empty starting belt. Estimated door HP {hp_belt:.0f}→{hp_nopot:.0f}, wipe risk {wipe_belt*100:.0f}%→{wipe_nopot*100:.0f}%."
                if is_en
                else f"从当前药带改为空药带开局，预计门前血量 {hp_belt:.0f}→{hp_nopot:.0f} HP，途中死亡率 {wipe_belt*100:.0f}%→{wipe_nopot*100:.0f}%。"
            )

        # Unified branch score (single source of truth for backend, Tab 0 HUD, and CanvasLayer 88 highlighter!)
        surv_score = door_boss_pass * (1.0 - wipe_belt)
        need_growth = 1.35 if a3_hp80_pass < 0.40 else (1.0 if a3_hp80_pass < 0.65 else 0.70)
        growth_bonus = need_growth * (
            0.025 * min(3.0, float(gr_el))
            + 0.012 * min(3.0, float(gr_rs))
            + (0.015 if (min_cnt[u]["ELITE"] <= 1 and max_cnt[u]["ELITE"] >= 2) else 0.0)
            + (0.020 if shop_fit == "high_gold_early_shop" else (-0.012 if shop_fit == "low_gold_shop_now" else 0.0))
        )
        streak_pen = 0.045 if (min_streak >= 2 and top_el_pd >= 0.15) else (0.020 if min_streak >= 2 else 0.0)
        wipe_veto = max(0.0, wipe_belt - 0.30) * 0.35
        branch_score = round(surv_score + growth_bonus - streak_pen - wipe_veto, 4)

        # Archetype classification (human-readable strategic label)
        if wipe_belt >= 0.30 or (min_cnt[u]["ELITE"] >= 2 and top_el_pd >= 0.20) or (min_streak >= 2 and cur_hp < 0.55 * max_hp):
            arch_zh, arch_en = "高压无退路", "High-Risk"
        elif shop_fit == "high_gold_early_shop":
            arch_zh, arch_en = "早商店变现", "Early-Shop"
        elif min_cnt[u]["ELITE"] <= 1 and max_cnt[u]["ELITE"] >= 2 and max_cnt[u]["REST"] >= 2:
            arch_zh, arch_en = "弹性均衡", "Flexible"
        elif gr_el >= 3 or avg_cnt[u]["ELITE"] >= 2.0:
            arch_zh, arch_en = "高发育精英", "Growth-Elite"
        else:
            arch_zh, arch_en = "稳血保底", "Safe-Floor"

        branches_out.append({
            "action_idx": ai,
            "key": bkey,
            "node_row": node_row[u],
            "node_col": node_col[u],
            "point_type": pt,
            "label": lbl,
            "archetype": arch_en if is_en else arch_zh,
            "branch_score": branch_score,
            "elites_range": [min_cnt[u]["ELITE"], max_cnt[u]["ELITE"]],
            "rests_range": [min_cnt[u]["REST"], max_cnt[u]["REST"]],
            "shops_range": [min_cnt[u]["SHOP"], max_cnt[u]["SHOP"]],
            "safe_line": {"elites": sf_el, "rests": -sf_neg_rs, "combats": sf_mo, "shops": sf_sh},
            "growth_line": {"elites": gr_el, "rests": gr_rs, "shops": gr_sh, "combats": gr_mo},
            "pre_elite_buffer": {
                "has_elite": has_el_ahead,
                "dist_first_elite": d_elite,
                "combats_before": pe_mo,
                "rests_before": pe_rs,
                "shops_before": pe_sh,
            },
            "max_no_rest_elite_streak": min_streak,
            "weak_pool_remaining": weak_pool_rem,
            "shop_gold_fit": shop_fit,
            "shop_gold_note": shop_fit_txt,
            "potion_route_note": potion_route_note,
            "hp_ledger": led_belt,
            "avg_counts": {
                "elite_avg": round(avg_cnt[u]["ELITE"], 2),
                "rest_avg": round(avg_cnt[u]["REST"], 2),
                "shop_avg": round(avg_cnt[u]["SHOP"] + avg_cnt[u]["UNKNOWN"] * unk_shop, 2),
                "combat_avg": round(avg_cnt[u]["MONSTER"] + avg_cnt[u]["UNKNOWN"] * unk_monster, 2),
            },
            "dist_next_rest": d_rest,
            "dist_next_shop": d_shop,
            "forced_elites": min_cnt[u]["ELITE"],
            "expected_boss_door_hp": hp_belt,
            "expected_boss_door_hp_nopot": hp_nopot,
            "door_hp_no_rest": door_hp_no_rest,
            "door_hp_one_rest": door_hp_one_rest,
            "policy_conditioned_door_hp": {
                "safe_line_hp": round(float(sf_led["ledger_hp"]), 1),
                "growth_line_hp": round(float(gr_led["ledger_hp"]), 1),
            },
            "next_fire": next_fire,
            "route_wipe_prob": wipe_belt,
            "route_wipe_prob_nopot": wipe_nopot,
            "boss_pass_at_door_hp": round(door_boss_pass, 4) if public_boss else None,
            "double_boss_pass_at_door_hp": double_boss_pass,
            "double_boss_detail": double_boss_detail,
            "calibrated_arrival_head": cal_arr,
        })

    # Rank branches by unified branch_score and assign compact badge_text
    ranked_branches = sorted(branches_out, key=lambda b: b["branch_score"], reverse=True)
    rec_branch = ranked_branches[0] if ranked_branches else None
    runner_up = ranked_branches[1] if len(ranked_branches) >= 2 else None
    rec_key = rec_branch["key"] if rec_branch else ""
    for b in branches_out:
        b["is_recommended"] = (b["key"] == rec_key)
        if b["is_recommended"]:
            b["badge_text"] = f"REC·{b['archetype']}" if is_en else f"推荐·{b['archetype']}"
        elif b["route_wipe_prob"] >= 0.30:
            b["badge_text"] = "HIGH RISK" if is_en else "高危"
        else:
            b["badge_text"] = b["archetype"]

    # Compute rest-count difference insight & structured Top-1 vs Runner-up comparative rationale
    rest_value = {
        "heal_amount": heal_amt,
        "heal_boss_pass_delta": round(heal_boss_pass - base_boss_pass, 4) if public_boss else None,
        "heal_act3_pass_delta": round(heal_a3_delta, 4),
        "best_upgrade_name": best_upg["display_name"] if best_upg else "",
        "best_upgrade_delta_risk": round(float(best_upg["delta_risk"]), 2) if best_upg else 0.0,
    }
    comparison_bullets: list[str] = []
    if rec_branch is not None and runner_up is not None:
        # 1. Exact Mechanism structural diff: Top-1 vs Runner-up
        struct_parts: list[str] = []
        r1_el, r2_el = rec_branch["elites_range"], runner_up["elites_range"]
        if r1_el != r2_el:
            struct_parts.append(
                f"Elites forced/max {r1_el[0]}/{r1_el[1]} vs {r2_el[0]}/{r2_el[1]}"
                if is_en else f"精英(必打/上限) {r1_el[0]}/{r1_el[1]} vs {r2_el[0]}/{r2_el[1]}"
            )
        r1_rs, r2_rs = rec_branch["rests_range"], runner_up["rests_range"]
        if r1_rs != r2_rs:
            struct_parts.append(
                f"Rests {r1_rs[0]}–{r1_rs[1]} vs {r2_rs[0]}–{r2_rs[1]}"
                if is_en else f"火堆 {r1_rs[0]}–{r1_rs[1]} vs {r2_rs[0]}–{r2_rs[1]}"
            )
        if runner_up["max_no_rest_elite_streak"] >= 2 and rec_branch["max_no_rest_elite_streak"] < runner_up["max_no_rest_elite_streak"]:
            struct_parts.append(
                f"avoids forced {runner_up['max_no_rest_elite_streak']} consecutive elites with no Rest"
                if is_en else f"避开次选必遇的 {runner_up['max_no_rest_elite_streak']} 连精英无火堆"
            )
        pe1 = rec_branch["pre_elite_buffer"]
        if pe1["has_elite"] and (pe1["rests_before"] > 0 or pe1["shops_before"] > 0 or pe1["combats_before"] > 0):
            struct_parts.append(
                f"pre-elite buffer: {pe1['combats_before']}M/{pe1['shops_before']}S/{pe1['rests_before']}R"
                if is_en else f"首精英前缓冲 {pe1['combats_before']}小怪/{pe1['shops_before']}商店/{pe1['rests_before']}火堆"
            )
        if rec_branch["shop_gold_note"]:
            struct_parts.append(rec_branch["shop_gold_note"])
        if weak_pool_rem > 0:
            struct_parts.append(
                f"{weak_pool_rem} weak-pool fights left"
                if is_en else f"尚余 {weak_pool_rem} 场弱怪池可低损找牌"
            )
        struct_txt = "；".join(struct_parts) if not is_en else "; ".join(struct_parts)
        if struct_txt:
            comparison_bullets.append(
                f"[Exact Mech] Top [{rec_branch['label']}] ({rec_branch['archetype']}) vs [{runner_up['label']}]: {struct_txt}."
                if is_en
                else f"[精确机制] 首选 [{rec_branch['label']}]（{rec_branch['archetype']}）对比次选 [{runner_up['label']}]：{struct_txt}。"
            )

        # 2. Counterfactual survival vs growth trade-off + HP ledger
        d_hp = rec_branch["expected_boss_door_hp"] - runner_up["expected_boss_door_hp"]
        d_wipe = (rec_branch["route_wipe_prob"] - runner_up["route_wipe_prob"]) * 100.0
        boss_note = ""
        if public_boss:
            win = rec_branch["boss_pass_at_door_hp"]
            d_boss = (win - runner_up["boss_pass_at_door_hp"]) * 100.0
            name = radar_out["primary_boss"]["display_name"]
            boss_note = (f" Single fight vs {name} at door HP {win:.0%} ({d_boss:+.0f}pp)."
                         if is_en else f" 用门前血量单打{name}，预计通过 {win:.0%}（{d_boss:+.0f} 个百分点）。")
        comparison_bullets.append((
            f"[Route estimate] Door HP {rec_branch['expected_boss_door_hp']:.0f} vs {runner_up['expected_boss_door_hp']:.0f} ({d_hp:+.0f}), "
            f"wipe {rec_branch['route_wipe_prob']:.0%} vs {runner_up['route_wipe_prob']:.0%} ({d_wipe:+.0f}pp)."
            if is_en else
            f"[路线估计] 门前血量 {rec_branch['expected_boss_door_hp']:.0f} vs {runner_up['expected_boss_door_hp']:.0f}（{d_hp:+.0f}），"
            f"途中死亡 {rec_branch['route_wipe_prob']:.0%} vs {runner_up['route_wipe_prob']:.0%}（{d_wipe:+.0f} 个百分点）。"
        ) + boss_note)
        comparison_bullets.append(
            f"[Counterfactual] Top-1 HP ledger: {rec_branch['hp_ledger']['formula_str']}."
            if is_en
            else f"[反事实后果] 首选血量账本：{rec_branch['hp_ledger']['formula_str']}。"
        )
        if rec_branch["potion_route_note"]:
            comparison_bullets.append(f"[Counterfactual] {rec_branch['potion_route_note']}" if is_en else f"[反事实后果] {rec_branch['potion_route_note']}")
    elif rec_branch is not None:
        comparison_bullets.append(
            f"[Counterfactual] Route HP ledger: {rec_branch['hp_ledger']['formula_str']}."
            if is_en
            else f"[反事实后果] 路线血量账本：{rec_branch['hp_ledger']['formula_str']}。"
        )

    if len(branches_out) >= 2:
        max_r = max(b["rests_range"][1] for b in branches_out)
        min_r = min(b["rests_range"][1] for b in branches_out)
        if max_r > min_r:
            diff_r = max_r - min_r
            comparison_bullets.append(
                f"[Map] The maximum number of rest sites varies by {diff_r}. They can offer healing or upgrades."
                if is_en else f"[地图] 各路线可到达的火堆上限相差 {diff_r} 个，可考虑回血或升级。"
            )

    mr_out: dict[str, Any] = {
        "is_map_decision": int(frame.kind) == int(Kind.MAP),
        "unknown_odds": {
            "monster": round(unk_monster, 3),
            "shop": round(unk_shop, 3),
            "treasure": round(unk_treasure, 3),
            "event": round(unk_event, 3),
        },
        "weak_pool_remaining": weak_pool_rem,
        "recommended_branch_key": rec_key,
        "one_rest_value": rest_value,
        "branches": branches_out,
        "best_branch_counts": rec_branch["avg_counts"] if rec_branch else None,
        "max_reachable_elites_this_act": max((b["elites_range"][1] for b in branches_out), default=0),
        "comparison_bullets": comparison_bullets,
    }
    if return_hp_sweep:
        mr_out["_door_hp_sweep"] = (preds, eval_hp_to_row)
    return mr_out


# --------------------------------------------------------------------------- 3. Shop Per-100G, Top-3 Basket & Relic Dual Ledger


def evaluate_shop_and_relics(
    frame: Frame,
    state: dict[str, Any],
    radar_out: dict[str, Any],
    map_summary: dict[str, Any] | None,
    vocab: Any,
    engine: IndependentRadarEngine,
    lang: str = "zh",
) -> dict[str, Any] | None:
    """Full 14-item Shop evaluation: per-100G efficiency, Top-3 Knapsack baskets, Combat vs Macro relic dual ledger."""
    if int(frame.kind) != int(Kind.SHOP):
        return None
    l = normalize_lang(lang)
    is_en = (l == "en")
    gold = int(state.get("gold", 0))
    opts = frame.table(Table.OPTIONS)
    cards = frame.table(Table.CARDS)
    pots = frame.table(Table.POTIONS)
    rels = frame.table(Table.RELICS)
    rem_macro = _remaining_macro_counts(state, map_summary)
    a3_idxs = [ENCOUNTER_TO_IDX[b] for b in ACT_ENCOUNTERS["GLORY"]["bosses"]]

    # Pre-find best removable deck card for Card Removal service valuation (strictly excluding Eternal cards!)
    best_rem_card: tuple[str, int, str] | None = engine.pick_best_default_removal(state)

    items_meta: list[dict[str, Any]] = []
    batch_states: list[dict[str, Any]] = [state]
    batch_item_idxs: list[int] = []

    for oi in range(len(opts)):
        if int(opts[oi, OptionCol.KIND]) != int(OptionKind.SHOP_ENTRY):
            continue
        flags = int(opts[oi, OptionCol.FLAGS])
        if not (flags & int(OptionFlag.STOCKED)):
            continue
        price = max(0, int(opts[oi, OptionCol.PRICE]))
        on_sale = bool(flags & int(OptionFlag.ON_SALE))
        affordable = bool(flags & int(OptionFlag.AFFORDABLE)) and (gold >= price)
        rtbl = int(opts[oi, OptionCol.REF_TABLE])
        rrow = int(opts[oi, OptionCol.REF_ROW])
        sec = vocab.name("shop_section", int(opts[oi, OptionCol.KEY_ID])) if "shop_section" in vocab else ""

        entry: dict[str, Any] = {
            "opt_row": oi,
            "section": sec,
            "price": price,
            "on_sale": on_sale,
            "affordable": affordable,
            "gold_gap": max(0, price - gold),
            "tag": "[Counterfactual]" if is_en else "[反事实后果]",
            "macro_note": "",
        }
        if rtbl == int(Table.CARDS) and 0 <= rrow < len(cards):
            cid = vocab.name("card", int(cards[rrow, CardCol.CARD_ID]))
            upg = int(cards[rrow, CardCol.UPGRADE_LEVEL])
            ench_id = int(cards[rrow, CardCol.ENCHANT_ID])
            ench_nm = vocab.name("enchantment", ench_id) if (ench_id > 1 and "enchantment" in vocab) else ""
            if ench_nm in ("<PAD>", "<UNK>", "NONE"):
                ench_nm = ""
            entry["key"] = card_cf_key("shop", cid, upg, ench_nm)
            entry["item_kind"] = "card"
            entry["item_id"] = cid
            entry["upgrade"] = upg
            entry["enchantment"] = ench_nm
            entry["display_name"] = engine.card_label(cid, upg, lang=l)
            vst = dict(state)
            vst["deck"] = edit_deck(state["deck"], add_cards=[(cid, upg, ench_nm, 1)])
            vst["gold"] = max(0, gold - price)
            batch_item_idxs.append(len(items_meta))
            batch_states.append(vst)
        elif rtbl == int(Table.POTIONS) and 0 <= rrow < len(pots):
            pid = vocab.name("potion", int(pots[rrow, PotionCol.POTION_ID]))
            entry["key"] = f"shop_pot_{pid}"
            entry["item_kind"] = "potion"
            entry["item_id"] = pid
            entry["display_name"] = engine.potion_label(pid, lang=l)
            if len(state.get("potions", [])) < int(state.get("potion_slots", 2)):
                vst = dict(state)
                vst["potions"] = sorted(list(state.get("potions", [])) + [pid])
                vst["gold"] = max(0, gold - price)
                batch_item_idxs.append(len(items_meta))
                batch_states.append(vst)
            else:
                entry["affordable"] = False
                entry["macro_note"] = "Belt full" if is_en else "药槽已满"
        elif rtbl == int(Table.RELICS) and 0 <= rrow < len(rels):
            rid = vocab.name("relic", int(rels[rrow, RelicCol.RELIC_ID]))
            entry["key"] = f"shop_rel_{rid}"
            entry["item_kind"] = "relic"
            entry["item_id"] = rid
            entry["display_name"] = engine.relic_label(rid, lang=l)
            if rid in UPON_PICKUP_SIM_RELICS:
                # Track 2: Exact Upon-Pickup State Simulation (Lee's Waffle, Mango, Pear, Strawberry, Dolly's Mirror, War Paint, Whetstone, Potion Belt, Old Coin)
                entry["relic_ledger"] = "upon_pickup_sim"
                entry["tag"] = "[Pickup Sim]" if is_en else "[拾取模拟]"
                vst, sim_note, simulated = apply_upon_pickup_relic_state(state, rid, engine, price=price, lang=l)
                if not simulated:
                    entry.update(macro_note=sim_note, skipped_prediction=True)
                    items_meta.append(entry)
                    continue
                entry["macro_note"] = sim_note
                entry["_sim_state"] = vst
                if rid == "POTION_BELT":
                    entry["macro_bonus_utility"] = round(min(6.0, rem_macro["combats"] * 0.30), 2)
                elif rid == "OLD_COIN":
                    entry["macro_bonus_utility"] = round(max(0.0, (300 - price) / 35.0), 2)
                elif rid == "GOLDEN_PEARL":
                    entry["macro_bonus_utility"] = round(max(0.0, (150 - price) / 35.0), 2)
                batch_item_idxs.append(len(items_meta))
                batch_states.append(vst)
            elif rid in MACRO_RELIC_SPECS:
                # Track 3: Explicit physical macro discounting over remaining map nodes
                spec = MACRO_RELIC_SPECS[rid]
                entry["relic_ledger"] = "macro_discount"
                entry["tag"] = "[Macro Discount]" if is_en else "[宏观折现]"
                sk = spec["kind"]
                if sk == "shop_heal":
                    est_hp = round(rem_macro["shops"] * spec["heal"], 0)
                    entry["macro_note"] = (
                        f"~{rem_macro['shops']:.1f} shops left × +{spec['heal']} HP ≈ +{est_hp:.0f} HP sustain"
                        if is_en else f"预计剩余 {rem_macro['shops']:.1f} 家店 × +{spec['heal']} HP ≈ +{est_hp:.0f} HP 续航"
                    )
                    entry["macro_equiv_score"] = round(est_hp * 0.22, 2)
                elif sk == "rest_heal_bonus":
                    est_hp = round(rem_macro["rests"] * 0.55 * spec["heal"], 0)
                    entry["macro_note"] = (
                        f"~{rem_macro['rests']:.1f} rests left -> ≈ +{est_hp:.0f} HP extra healing"
                        if is_en else f"预计剩余 {rem_macro['rests']:.1f} 个火堆，额外回血约 +{est_hp:.0f} HP"
                    )
                    entry["macro_equiv_score"] = round(est_hp * 0.22, 2)
                elif sk == "rest_deck_heal":
                    d_sz = sum(int(x[3]) for x in state.get("deck", []))
                    per_r = 3 * (d_sz // 5)
                    est_hp = round(rem_macro["rests"] * per_r, 0)
                    entry["macro_note"] = (
                        f"~{rem_macro['rests']:.1f} rests × +{per_r} HP ≈ +{est_hp:.0f} HP"
                        if is_en else f"预计剩余 {rem_macro['rests']:.1f} 个火堆 × +{per_r} 血 ≈ +{est_hp:.0f} HP"
                    )
                    entry["macro_equiv_score"] = round(est_hp * 0.20, 2)
                elif sk == "shop_discount":
                    est_save = round(rem_macro["shops"] * 180.0 * spec["discount"], 0)
                    entry["macro_note"] = (
                        f"~{rem_macro['shops']:.1f} future shops -> saves ≈ {est_save:.0f}G (net {est_save - price:+.0f}G)"
                        if is_en else f"预计剩余 {rem_macro['shops']:.1f} 家店，约省 {est_save:.0f}G（扣成本净 {est_save - price:+.0f}G）"
                    )
                    entry["macro_equiv_score"] = round(max(0.0, (est_save - price) / 40.0), 2)
                elif sk in ("extra_reward", "extra_power_offer"):
                    entry["macro_note"] = (
                        f"~{rem_macro['card_rewards']:.0f} rewards left -> raises big-outs hit odds"
                        if is_en else f"预计剩余 {rem_macro['card_rewards']:.0f} 次选牌，显著抬升大听牌命中率"
                    )
                    entry["macro_equiv_score"] = round(rem_macro["card_rewards"] * (0.42 if sk == "extra_reward" else 0.28), 2)
                elif sk in ("combat_gold", "gold_pct", "floor_gold"):
                    if sk == "combat_gold":
                        est_g = round(rem_macro["combats"] * spec["gold"], 0)
                    elif sk == "gold_pct":
                        est_g = round(rem_macro["combats"] * 22.0 * spec["pct"] + rem_macro["elites"] * 30.0 * spec["pct"], 0)
                    else:
                        est_g = round(min(12.0, rem_macro["floors"]) * spec["gold_per_floor"], 0)
                    entry["macro_note"] = (
                        f"Est. +{est_g:.0f}G over remaining floors (net {est_g - price:+.0f}G)"
                        if is_en else f"预计后续多赚约 +{est_g:.0f}G（扣成本净 {est_g - price:+.0f}G）"
                    )
                    entry["macro_equiv_score"] = round(max(0.5, (est_g - 0.5 * price) / 38.0), 2)
                elif sk == "egg_upgrade":
                    entry["macro_note"] = (
                        f"~{rem_macro['card_rewards']:.0f} rewards left -> free {spec['card_type']}+ upgrades"
                        if is_en else f"预计剩余 {rem_macro['card_rewards']:.0f} 次选牌，后续新抓{spec['card_type']}自动升级"
                    )
                    entry["macro_equiv_score"] = round(min(8.5, rem_macro["card_rewards"] * 0.35), 2)
                elif sk == "instant_rewards":
                    entry["macro_note"] = spec["en"] if is_en else spec["zh"]
                    entry["macro_equiv_score"] = 6.5
                elif sk == "instant_potions":
                    open_slots = max(0, int(state.get("potion_slots", 2)) - len(state.get("potions", [])))
                    entry["macro_note"] = (
                        f"Brews 5 random potions ({open_slots} open slots)"
                        if is_en else f"立即酿 5 瓶随机药水（当前空槽 {open_slots} 个）"
                    )
                    entry["macro_equiv_score"] = round(2.0 + open_slots * 1.8, 2)
                elif sk == "instant_enchant":
                    entry["macro_note"] = spec["en"] if is_en else spec["zh"]
                    entry["macro_equiv_score"] = round(2.5 + float(spec.get("n", 1)) * 1.4, 2)
                else:
                    entry["macro_note"] = spec["en"] if is_en else spec["zh"]
                    entry["macro_equiv_score"] = round(max(1.5, rem_macro["floors"] * 0.15), 2)
            else:
                # Track 1: Combat-active relic via direct RadarNet CRN
                entry["relic_ledger"] = "combat_crn"
                vst = dict(state)
                vst["relics"] = sorted(list(state.get("relics", [])) + [[rid, initial_relic_counter(rid)]], key=lambda x: (x[0], x[1]))
                vst["gold"] = max(0, gold - price)
                batch_item_idxs.append(len(items_meta))
                batch_states.append(vst)
        elif sec == "CARD_REMOVAL" and best_rem_card is not None:
            entry["key"] = "shop_rem"
            entry["item_kind"] = "removal"
            entry["item_id"] = best_rem_card[0]
            rc_lbl = engine.card_label(best_rem_card[0], best_rem_card[1], lang=l)
            entry["display_name"] = f"Remove [{rc_lbl}]" if is_en else f"删牌 [{rc_lbl}]"
            vst = dict(state)
            vst["deck"] = edit_deck(state["deck"], remove_cards=[(*best_rem_card, 1)])
            vst["gold"] = max(0, gold - price)
            batch_item_idxs.append(len(items_meta))
            batch_states.append(vst)
        else:
            continue

        items_meta.append(entry)

    shop_hp = max(1, int(state.get("hp", 80)))
    row_hps_shop = [max(1, int(st.get("hp", shop_hp))) for st in batch_states]
    preds = engine._calibrate_per_row_hp_preds(engine.predict_states(batch_states), row_hps_shop, [int(st["max_hp"]) for st in batch_states])
    _, weights = engine._active_weights(state)
    base_wr = engine.weighted_risk_for_row(preds, 0, weights)
    base_a3 = float(np.mean([1.0 - float(preds["p_death"][0, bi]) for bi in a3_idxs]))

    for b_pos, item_idx in enumerate(batch_item_idxs, start=1):
        it = items_meta[item_idx]
        c_hp_it = row_hps_shop[b_pos]
        if c_hp_it > shop_hp:
            # Pure/hybrid HP-gain upon-pickup relic (e.g. Lee's Waffle, Mango, Pear, Strawberry):
            # avoid truncation bias so healing + MaxHP gain always reflects real survival reduction!
            d_wr = 0.0
            for en, w in weights.items():
                if w <= 0.0:
                    continue
                ei = ENCOUNTER_TO_IDX[en]
                d_wr += w * pure_hp_delta_enc_risk_delta(
                    shop_hp, c_hp_it,
                    float(preds["p_death"][0, ei]), float(preds["surv_mean_hp"][0, ei]),
                    float(preds["p_death"][b_pos, ei]), float(preds["surv_mean_hp"][b_pos, ei]),
                )
            # Also credit permanent Max HP value (scales future rests & endgame buffer)
            max_hp_gain = max(0, int(batch_states[b_pos].get("max_hp", 80)) - int(state.get("max_hp", 80)))
            heal_gain = max(0, c_hp_it - shop_hp)
            hp_macro_bonus = max_hp_gain * 0.25 + heal_gain * 0.14
        else:
            wr = engine.weighted_risk_for_row(preds, b_pos, weights)
            d_wr = wr - base_wr
            hp_macro_bonus = 0.0
        a3 = float(np.mean([1.0 - float(preds["p_death"][b_pos, bi]) for bi in a3_idxs]))
        d_a3 = a3 - base_a3
        util = (-d_wr) + 35.0 * d_a3 + hp_macro_bonus + float(it.get("macro_bonus_utility", 0.0))
        per_100g = util / max(0.25, it["price"] / 100.0) if it["price"] > 0 else util * 4.0
        it["delta_act_risk"] = round(d_wr, 2)
        it["delta_act3_pass"] = round(d_a3, 4)
        it["utility"] = round(util, 2)
        it["value_per_100g"] = round(per_100g, 2)

    # Fill utility for macro-discounted relics
    for it in items_meta:
        if "utility" not in it:
            util = float(it.get("macro_equiv_score", 0.0))
            it["delta_act_risk"] = 0.0
            it["delta_act3_pass"] = 0.0
            it["utility"] = round(util, 2)
            it["value_per_100g"] = round(util / max(0.25, it["price"] / 100.0), 2) if it["price"] > 0 else round(util, 2)

    # Budget Knapsack Top-3 Baskets (1..3 items within current gold) + Gold Opportunity Cost + Joint RadarNet batch!
    rem_shops = float(rem_macro.get("shops", 1.0))
    gold_opp_per_100g = 1.6 if rem_shops >= 1.5 else (0.9 if rem_shops >= 0.7 else 0.0)
    aff_items = [it for it in items_meta if it["affordable"] and it["utility"] > 0.4]
    aff_items.sort(key=lambda x: x["value_per_100g"], reverse=True)
    pool_knap = aff_items[:10]
    baskets: list[dict[str, Any]] = []
    for k in (1, 2, 3):
        for comb in itertools.combinations(pool_knap, k):
            cost = sum(x["price"] for x in comb)
            if cost > gold:
                continue
            n_rem = sum(1 for x in comb if x["item_kind"] == "removal")
            n_pot = sum(1 for x in comb if x["item_kind"] == "potion")
            if n_rem > 1 or len(state.get("potions", [])) + n_pot > int(state.get("potion_slots", 2)):
                continue
            tot_util = sum(x["utility"] for x in comb)
            tot_dr = sum(x["delta_act_risk"] for x in comb)
            tot_da3 = sum(x["delta_act3_pass"] for x in comb)
            net_util = tot_util - (cost / 100.0) * gold_opp_per_100g
            baskets.append({
                "_comb": comb,
                "items": [x["display_name"] for x in comb],
                "item_keys": [x.get("key", "") for x in comb],
                "total_price": cost,
                "gold_left": gold - cost,
                "total_utility": round(tot_util, 2),
                "net_utility": round(net_util, 2),
                "sum_delta_risk": round(tot_dr, 2),
                "sum_delta_act3": round(tot_da3, 4),
                "per_100g": round(tot_util / max(0.25, cost / 100.0), 2) if cost > 0 else round(tot_util, 2),
                "joint_evaluated": False,
            })
    baskets.sort(key=lambda b: (b["net_utility"], b["per_100g"]), reverse=True)
    top_baskets = baskets[:3]

    # Single joint RadarNet batch for multi-item Top-3 baskets (replaces naive linear sum!)
    joint_baskets_idx: list[int] = []
    joint_states: list[dict[str, Any]] = [state]
    joint_macro_add: list[float] = []
    for bi, bsk in enumerate(top_baskets):
        comb = bsk["_comb"]
        if len(comb) < 2:
            continue
        jst = dict(state)
        jst["deck"] = [list(x) for x in state["deck"]]
        jst["relics"] = [list(x) for x in state.get("relics", [])]
        jst["potions"] = list(state.get("potions", []))
        jst["gold"] = max(0, gold - bsk["total_price"])
        macro_extra = 0.0
        for it in comb:
            ik = it["item_kind"]
            if ik == "card":
                jst["deck"] = edit_deck(jst["deck"], add_cards=[(it["item_id"], int(it.get("upgrade", 0)), str(it.get("enchantment", "")), 1)])
            elif ik == "removal" and best_rem_card is not None:
                jst["deck"] = edit_deck(jst["deck"], remove_cards=[(*best_rem_card, 1)])
            elif ik == "potion":
                jst["potions"] = sorted(jst["potions"] + [it["item_id"]])
            elif ik == "relic":
                rid_b = it["item_id"]
                if rid_b in UPON_PICKUP_SIM_RELICS:
                    jst, _, _ = apply_upon_pickup_relic_state(jst, rid_b, engine, price=0, lang=l)
                    macro_extra += float(it.get("macro_bonus_utility", 0.0))
                elif it.get("relic_ledger") == "macro_discount":
                    macro_extra += float(it.get("macro_equiv_score", 0.0))
                else:
                    jst["relics"] = sorted(jst["relics"] + [[rid_b, initial_relic_counter(rid_b)]], key=lambda x: (x[0], x[1]))
        joint_baskets_idx.append(bi)
        joint_states.append(jst)
        joint_macro_add.append(macro_extra)

    if joint_baskets_idx:
        j_hps = [max(1, int(st.get("hp", shop_hp))) for st in joint_states]
        jpreds = engine._calibrate_per_row_hp_preds(engine.predict_states(joint_states), j_hps, [int(st["max_hp"]) for st in joint_states])
        j_base_wr = engine.weighted_risk_for_row(jpreds, 0, weights)
        j_base_a3 = float(np.mean([1.0 - float(jpreds["p_death"][0, bi]) for bi in a3_idxs]))
        for jpos, (bi, m_add) in enumerate(zip(joint_baskets_idx, joint_macro_add), start=1):
            bsk = top_baskets[bi]
            j_hp = j_hps[jpos]
            if j_hp > shop_hp:
                j_dwr = sum(
                    w * pure_hp_delta_enc_risk_delta(
                        shop_hp, j_hp,
                        float(jpreds["p_death"][0, ENCOUNTER_TO_IDX[en]]), float(jpreds["surv_mean_hp"][0, ENCOUNTER_TO_IDX[en]]),
                        float(jpreds["p_death"][jpos, ENCOUNTER_TO_IDX[en]]), float(jpreds["surv_mean_hp"][jpos, ENCOUNTER_TO_IDX[en]]),
                    )
                    for en, w in weights.items() if w > 0.0
                )
                mh_gain = max(0, int(joint_states[jpos].get("max_hp", 80)) - int(state.get("max_hp", 80)))
                m_add += mh_gain * 0.25 + max(0, j_hp - shop_hp) * 0.14
            else:
                j_dwr = engine.weighted_risk_for_row(jpreds, jpos, weights) - j_base_wr
            j_da3 = float(np.mean([1.0 - float(jpreds["p_death"][jpos, bi_a3]) for bi_a3 in a3_idxs])) - j_base_a3
            j_util = (-j_dwr) + 35.0 * j_da3 + m_add
            cost_b = bsk["total_price"]
            bsk["total_utility"] = round(j_util, 2)
            bsk["net_utility"] = round(j_util - (cost_b / 100.0) * gold_opp_per_100g, 2)
            bsk["sum_delta_risk"] = round(j_dwr, 2)
            bsk["sum_delta_act3"] = round(j_da3, 4)
            bsk["per_100g"] = round(j_util / max(0.25, cost_b / 100.0), 2) if cost_b > 0 else round(j_util, 2)
            bsk["joint_evaluated"] = True
        top_baskets.sort(key=lambda b: (b["net_utility"], b["per_100g"]), reverse=True)

    # Insert "Save Gold" baseline whenever future shops remain and best basket doesn't beat gold opportunity cost
    save_gold_basket = {
        "items": [
            f"Save Gold (~{rem_shops:.1f} shops left)" if is_en else f"省钱留金（预计还剩 {rem_shops:.1f} 家店）"
        ],
        "item_keys": [],
        "total_price": 0,
        "gold_left": gold,
        "total_utility": 0.0,
        "net_utility": 0.0,
        "sum_delta_risk": 0.0,
        "sum_delta_act3": 0.0,
        "per_100g": 0.0,
        "joint_evaluated": False,
    }
    if not top_baskets:
        top_baskets.append(save_gold_basket)
    elif rem_shops >= 1.0 and top_baskets[0]["net_utility"] < 0.5:
        top_baskets = ([save_gold_basket] + top_baskets)[:3]

    # Strip internal _comb/_sim_state keys before returning JSON
    top_baskets = [{k: v for k, v in b.items() if not k.startswith("_")} for b in top_baskets]
    for it in items_meta:
        it.pop("_sim_state", None)

    # Near-budget callout (high-value items just out of reach by <= 60G)
    near_miss = [
        {
            "display_name": it["display_name"],
            "price": it["price"],
            "gold_gap": it["gold_gap"],
            "value_per_100g": it["value_per_100g"],
        }
        for it in sorted(items_meta, key=lambda x: x["utility"], reverse=True)
        if not it["affordable"] and 0 < it["gold_gap"] <= 60 and it["utility"] >= 3.0
    ][:2]

    items_sorted = sorted(items_meta, key=lambda x: (x["affordable"], x["value_per_100g"]), reverse=True)
    return {
        "gold": gold,
        "remaining_macro": rem_macro,
        "items": items_sorted[:14],
        "top_baskets": top_baskets,
        "near_budget": near_miss,
    }


# --------------------------------------------------------------------------- 4. Live Outs, Speculative Synergy & 5D Deck Scores


def evaluate_outs_synergy_and_5d(
    state: dict[str, Any],
    radar_out: dict[str, Any],
    wishlist_out: dict[str, Any] | None,
    cf_candidates: list[dict[str, Any]],
    map_summary: dict[str, Any] | None,
    engine: IndependentRadarEngine,
    lang: str = "zh",
    include_speculative_synergy: bool = False,
) -> dict[str, Any]:
    """Compute Live Outs + hit probability, 2nd-order speculative synergy for offered cards, and 5D Deck Strength Scores."""
    l = normalize_lang(lang)
    is_en = (l == "en")
    rem_macro = _remaining_macro_counts(state, map_summary)
    rem_rewards = max(1, int(round(rem_macro["card_rewards"])))
    char_nm = str(state.get("character", "IRONCLAD"))
    pool = set(engine.char_pools.get(char_nm, []))
    a3_idxs = [ENCOUNTER_TO_IDX[b] for b in ACT_ENCOUNTERS["GLORY"]["bosses"]]

    # 1. Adaptive Live Outs from Wishlist scan (never penalizes strong decks with low base risk!)
    all_dr: dict[str, float] = wishlist_out.get("all_pool_delta_risk", {}) if wishlist_out else {}
    all_da3: dict[str, float] = wishlist_out.get("all_pool_delta_act3", {}) if wishlist_out else {}
    base_risk_wl = float(wishlist_out.get("base_weighted_risk", 20.0)) if wishlist_out else 20.0
    ranked_dr = sorted(all_dr.items(), key=lambda x: x[1] - 30.0 * all_da3.get(x[0], 0.0))
    if ranked_dr:
        adaptive_cut = -max(2.0, 0.15 * base_risk_wl)
        big_outs = [
            (cid, dr)
            for cid, dr in ranked_dr
            if (dr <= adaptive_cut) or (all_da3.get(cid, 0.0) >= 0.03)
        ][:12]
        if len(big_outs) < 3:
            big_outs = [(cid, dr) for cid, dr in ranked_dr[:5] if dr < -0.5 or all_da3.get(cid, 0.0) > 0.01] or ranked_dr[:3]
    else:
        big_outs = []

    # Act-adjusted STS2 rarity mix & exact without-replacement single-reward hit probability
    act_idx_cur = int(state.get("act_index", 0))
    rar_weights = (
        {"COMMON": 0.62, "UNCOMMON": 0.32, "RARE": 0.06}
        if act_idx_cur == 0
        else ({"COMMON": 0.55, "UNCOMMON": 0.35, "RARE": 0.10} if act_idx_cur == 1 else {"COMMON": 0.48, "UNCOMMON": 0.38, "RARE": 0.14})
    )
    rarity_counts = {"COMMON": 0, "UNCOMMON": 0, "RARE": 0}
    pool_by_rar = {"COMMON": 0, "UNCOMMON": 0, "RARE": 0}
    for cid in pool:
        r_str = str(engine.builder.card_meta_by_name.get(cid, {}).get("rarity", "COMMON")).upper()
        if r_str in pool_by_rar:
            pool_by_rar[r_str] += 1
    for cid, _ in big_outs:
        r_str = str(engine.builder.card_meta_by_name.get(cid, {}).get("rarity", "COMMON")).upper()
        if r_str in rarity_counts:
            rarity_counts[r_str] += 1

    # Exact without-replacement approximation across 3-card reward (conditioning on no duplicate cards in one reward)
    choices_per_reward = 3
    total_pool = max(1, sum(pool_by_rar.values()))
    p_slot_base = 0.0
    for r_str, w_r in rar_weights.items():
        if pool_by_rar[r_str] > 0:
            p_slot_base += w_r * (rarity_counts[r_str] / pool_by_rar[r_str])
    p_slot_base = min(0.95, p_slot_base)
    # Without replacement across k slots: each subsequent non-hit removes 1 non-out card from effective pool
    p_miss_reward = 1.0
    eff_n = float(total_pool)
    for slot_i in range(choices_per_reward):
        denom = max(1.0, eff_n - slot_i)
        p_s = min(0.98, p_slot_base * (eff_n / denom))
        p_miss_reward *= (1.0 - p_s)
    p_reward_hit = max(0.0, min(1.0, 1.0 - p_miss_reward))
    p_remaining_hit = 1.0 - (1.0 - p_reward_hit) ** rem_rewards

    live_outs = {
        "count": len(big_outs),
        "by_rarity": rarity_counts,
        "remaining_rewards": rem_rewards,
        "p_hit_at_least_one": round(p_remaining_hit, 4),
        "top_outs": [
            {"card_id": cid, "display_name": engine.card_label(cid, 0, lang=l), "delta_risk": round(dr, 2)}
            for cid, dr in big_outs[:5]
        ],
    }

    # 2. Speculative 2nd-Order Synergy for ALL 6 characters (sorted by pair total gain; residual gated until v2.1 passes!)
    add_cands = [c for c in cf_candidates if c.get("edit_kind") == "add_card" and c.get("card_id")][:4]
    speculative_out = []
    top_el_pd = float(radar_out["top_threat_elite"]["p_death"])
    char_graph = SYNERGY_GRAPH_BY_CHAR.get(char_nm, SYNERGY_GRAPH_BY_CHAR["IRONCLAD"])
    char_hubs = DEFAULT_SYNERGY_HUBS_BY_CHAR.get(char_nm, DEFAULT_SYNERGY_HUBS_BY_CHAR["IRONCLAD"])
    synergy_residual_calibrated = any(
        bool(m.get("synergy_2nd_calibrated", False)) for m in getattr(engine, "ckpt_meta", [])
    )
    if add_cands and (synergy_residual_calibrated or include_speculative_synergy):
        hp_ref = max(int(state.get("hp", 80)), round(0.80 * int(state.get("max_hp", 80))))
        base_ref = dict(state)
        base_ref["hp"] = hp_ref
        syn_states: list[dict[str, Any]] = [base_ref]
        single_row: dict[tuple[str, int, str], int] = {}

        def _ensure_single(cid: str, upg: int = 0, ench: str = "") -> int:
            k = (cid, upg, ench)
            if k in single_row:
                return single_row[k]
            st = dict(base_ref)
            st["deck"] = edit_deck(base_ref["deck"], add_cards=[(cid, upg, ench, 1)])
            single_row[k] = len(syn_states)
            syn_states.append(st)
            return single_row[k]

        pair_records: list[tuple[int, str, int, str, int]] = []
        for ci, cand in enumerate(add_cands):
            cid = str(cand["card_id"])
            upg = int(cand.get("upgrade", 0))
            ench = str(cand.get("enchantment") or "")
            _ensure_single(cid, upg, ench)
            partners = [p for p in char_graph.get(cid, char_hubs) if p != cid and p in pool][:6]
            if not partners:
                partners = [p for p in char_hubs if p != cid and p in pool][:6]
            for partner in partners:
                _ensure_single(partner, 0)
                st_pair = dict(base_ref)
                st_pair["deck"] = edit_deck(base_ref["deck"], add_cards=[(cid, upg, ench, 1), (partner, 0, 1)])
                pair_records.append((ci, cid, upg, partner, len(syn_states)))
                syn_states.append(st_pair)

        spreds = engine._calibrate_same_hp_preds(engine.predict_states(syn_states), hp_ref, int(state["max_hp"]))
        _, weights = engine._active_weights(state)
        base_a3 = float(np.mean([1.0 - float(spreds["p_death"][0, bi]) for bi in a3_idxs]))
        base_wr = engine.weighted_risk_for_row(spreds, 0, weights)

        by_cand: dict[int, list[dict[str, Any]]] = defaultdict(list)
        use_act_risk_scale = (base_a3 < 0.05)
        for ci, cid, upg, partner, prow in pair_records:
            c_row = single_row[(cid, upg, str(add_cands[ci].get("enchantment") or ""))]
            p_row = single_row[(partner, 0, "")]
            da3_c = float(np.mean([1.0 - float(spreds["p_death"][c_row, bi]) for bi in a3_idxs])) - base_a3
            da3_p = float(np.mean([1.0 - float(spreds["p_death"][p_row, bi]) for bi in a3_idxs])) - base_a3
            da3_both = float(np.mean([1.0 - float(spreds["p_death"][prow, bi]) for bi in a3_idxs])) - base_a3
            syn_res_a3 = da3_both - (da3_c + da3_p)

            dr_c = base_wr - engine.weighted_risk_for_row(spreds, c_row, weights)
            dr_p = base_wr - engine.weighted_risk_for_row(spreds, p_row, weights)
            dr_both = base_wr - engine.weighted_risk_for_row(spreds, prow, weights)
            syn_res_act = dr_both - (dr_c + dr_p)
            # Rank by verified pair total gain (until RadarNet v2.1 passes the 2nd-order residual gate)
            if synergy_residual_calibrated:
                skey = (syn_res_act * 0.01 + dr_both * 0.005) if use_act_risk_scale else (syn_res_a3 + da3_both * 0.35)
            else:
                skey = (dr_both * 0.01 + da3_both * 0.5) if use_act_risk_scale else (da3_both + dr_both * 0.005)
            by_cand[ci].append({
                "partner_id": partner,
                "partner_name": engine.card_label(partner, 0, lang=l),
                "synergy_residual": round(syn_res_a3, 4),
                "synergy_act_risk": round(syn_res_act, 2),
                "pair_act3_delta": round(da3_both, 4),
                "pair_act_risk_saved": round(dr_both, 2),
                "synergy_residual_calibrated": synergy_residual_calibrated,
                "_sort_key": skey,
            })

        for ci, cand in enumerate(add_cands):
            cid = str(cand["card_id"])
            upg = int(cand.get("upgrade", 0))
            c_row = single_row[(cid, upg, str(add_cands[ci].get("enchantment") or ""))]
            imm_dr = engine.weighted_risk_for_row(spreds, c_row, weights) - base_wr
            pieces_raw = sorted(by_cand[ci], key=lambda x: x["_sort_key"], reverse=True)[:3]
            pieces = [{k: v for k, v in p.items() if k != "_sort_key"} for p in pieces_raw]
            max_pair_up = max((p["pair_act3_delta"] for p in pieces), default=0.0)
            max_pair_saved = max((p["pair_act_risk_saved"] for p in pieces), default=0.0)
            p_piece_slot = sum(
                rar_weights.get(str(engine.builder.card_meta_by_name.get(p["partner_id"], {}).get("rarity", "UNCOMMON")).upper(), 0.25)
                / max(1, pool_by_rar.get(str(engine.builder.card_meta_by_name.get(p["partner_id"], {}).get("rarity", "UNCOMMON")).upper(), 25))
                for p in pieces
            )
            p_hit_piece = 1.0 - (1.0 - min(0.9, p_piece_slot)) ** (choices_per_reward * rem_rewards)

            if top_el_pd >= 0.28 and imm_dr > 0.5:
                lamp = "red"
                lamp_txt = "Survival critical: pick immediate power" if is_en else "🔴 当前生存告急·先抓即战力"
            elif (max_pair_up >= 0.08 or max_pair_saved >= 12.0) and p_hit_piece >= 0.45 and top_el_pd < 0.20:
                lamp = "green"
                lamp_txt = "Thick cushion: safe to speculate" if is_en else "🟢 安全垫厚·可战未来"
            else:
                lamp = "yellow"
                lamp_txt = "Speculative upside with transition risk" if is_en else "🟡 高回报但有过渡风险"

            speculative_out.append({
                "key": cand.get("key", f"pick_{cid}_{upg}"),
                "card_id": cid,
                "label": cand["label"],
                "immediate_delta_risk": round(imm_dr, 2),
                "top_puzzle_pieces": pieces,
                "p_hit_top3_piece": round(p_hit_piece, 4),
                "synergy_residual_calibrated": synergy_residual_calibrated,
                "lamp": lamp,
                "lamp_text": lamp_txt,
            })

    elif add_cands:
        # Zero-forward honest placeholder when 2nd-order synergy residual is uncalibrated (saves ~30 RadarNet forwards)
        for cand in add_cands:
            cid = str(cand["card_id"])
            speculative_out.append({
                "key": cand["key"],
                "card_id": cid,
                "display_name": engine.card_label(cid, int(cand.get("upgrade", 0)), lang=l),
                "top_puzzle_pieces": [],
                "p_hit_top3_piece": 0.0,
                "synergy_residual_calibrated": False,
                "lamp": "uncalibrated",
                "lamp_text": (
                    "2nd-order synergy residual uncalibrated (speculative forward skipped)"
                    if is_en else "二阶协同残差未校准（已跳过投机前向）"
                ),
            })

    # 3. Unified 5D Physical Deck Strength Scores (IDENTICAL formula to evaluate_counterfactuals hover preview!)
    dm = radar_out["deck_mechanics"]
    elites = radar_out.get("elites", [])
    eg = radar_out.get("act3_endgame") or {}
    cur_hp_5d = max(1, int(state.get("hp", 80)))
    max_hp_5d = max(1, int(state.get("max_hp", 80)))
    hp80_5d = max(1, round(0.80 * max_hp_5d))
    # Match evaluate_counterfactuals ref_hp = max(cur_hp, hp80) exactly!
    hp_sum_5d = eg.get("hp_summary") or {}
    if cur_hp_5d >= hp80_5d:
        a3_ref_pass_5d = float(hp_sum_5d.get("cur", {}).get("mean_pass", 0.5))
    else:
        a3_ref_pass_5d = float(hp_sum_5d.get("hp80", {}).get("mean_pass", 0.5))

    s4 = compute_5d_scores(state, elites, dm, a3_ref_pass_5d)
    raw_outs_score = min(1.0, len(big_outs) / 10.0) * 55.0 + p_remaining_hit * 45.0
    # Strong decks already near ceiling should not be penalized to low outs_ceiling
    outs_ceiling_score = int(round(max(0.0, min(100.0, max(raw_outs_score, a3_ref_pass_5d * 75.0)))))

    scores_5d = {
        "burst_aoe": {"score": s4["burst_aoe"], "label": "Burst & AoE" if is_en else "爆发清场"},
        "t1_stability": {"score": s4["t1_stability"], "label": "T1 Stability" if is_en else "首手稳定"},
        "endgame_scaling": {"score": s4["endgame_scaling"], "label": "Act-3 Scaling" if is_en else "终局成长"},
        "sustain": {"score": s4["sustain"], "label": "Run Sustain" if is_en else "道中续航"},
        "outs_ceiling": {"score": outs_ceiling_score, "label": "Outs Ceiling" if is_en else "听牌上限"},
    }

    return {
        "live_outs": live_outs,
        "speculative_synergy": speculative_out,
        "scores_5d": scores_5d,
    }


# --------------------------------------------------------------------------- 5. Delayed-Return Event Two-Stage Breakdown


def evaluate_delayed_events(
    frame: Frame,
    state: dict[str, Any],
    radar_out: dict[str, Any],
    map_summary: dict[str, Any] | None,
    vocab: Any,
    engine: IndependentRadarEngine,
    lang: str = "zh",
    precomputed_base_sweep: dict[str, np.ndarray] | None = None,
) -> dict[str, Any] | None:
    """Two-stage counterfactual breakdown for delayed-return events & Ancients."""
    if int(frame.kind) != int(Kind.EVENT) or int(frame.gvals[G.EVENT_FLAGS]) & 4:
        return None
    l = normalize_lang(lang)
    is_en = (l == "en")
    ev_id_val = int(frame.gvals[G.EVENT_ID])
    ev_id = vocab.name("event", ev_id_val) if ev_id_val > 1 else ""
    if not ev_id:
        return None

    # A page may contain locked buttons or just a synthetic Proceed action.
    # Never treat the compressed legal-action ordinal as the button position.
    opts = frame.table(Table.OPTIONS)
    legal = {pos: row for _, pos, row in legal_event_options(frame)}
    if not legal:
        return None
    page_id = int(frame.gvals[G.EVENT_PAGE_KEY])
    page = vocab.name("event_page", page_id) if page_id > 1 else ""
    initial = not page or ".pages.INITIAL." in page
    if not initial and ev_id not in {"COLOSSAL_FLOWER", "ABYSSAL_BATHS", "TABLET_OF_TRUTH"}:
        # A subsequent fight/second unlock/dialogue is not the initial fork.
        return None
    spec = dict(DELAYED_EVENTS.get(ev_id, {}))
    # Both formats produced by build_causal_priors (legacy_unverified and
    # exploratory) rank on the evaluation sample. Neither supplies an approved
    # runtime comparison. Do not read a stale file, even to choose an option.
    if not spec:
        return None
    delayed_opt_idx = spec.get("delayed_option_idx")
    if delayed_opt_idx is not None and delayed_opt_idx not in legal:
        return None

    a3_idxs = [ENCOUNTER_TO_IDX[b] for b in ACT_ENCOUNTERS["GLORY"]["bosses"]]
    rem_macro = _remaining_macro_counts(state, map_summary)
    cur_hp = max(1, int(state.get("hp", 80)))
    max_hp = max(1, int(state.get("max_hp", 80)))
    hp_ref = max(cur_hp, round(0.80 * max_hp))

    # Use only public option text/variables. In particular the bath's displayed
    # damage keeps growing even when the game has stopped incrementing its page.
    rel_names = {str(r[0]) for r in state.get("relics", [])}
    rod = int("TUNGSTEN_ROD" in rel_names)
    option_vars: dict[str, int] = {}
    option_key = ""
    lethal = False
    if delayed_opt_idx is not None:
        row = legal[delayed_opt_idx]
        key_id = int(opts[row, OptionCol.KEY_ID])
        option_key = vocab.name("event_option_key", key_id) if key_id > 1 else ""
        lethal = bool(int(opts[row, OptionCol.FLAGS]) & OptionFlag.LETHAL)
        for var in frame.table(Table.VARS):
            if int(var[VarCol.OWNER_TABLE]) == int(Table.OPTIONS) and int(var[VarCol.OWNER_ROW]) == row:
                option_vars[vocab.name("var_name", int(var[VarCol.VAR_ID]))] = int(var[VarCol.SHOWN])
    if ev_id == "COLOSSAL_FLOWER":
        # Cost for completing the branch from this page, not the entire event again.
        suffix = option_key.rsplit(".", 1)[-1]
        depth = {"REACH_DEEPER_1": 0, "REACH_DEEPER_2": 1, "POLLINOUS_CORE": 2}.get(suffix)
        if depth is None:
            return None
        cost = sum(hit - rod for hit in (5, 6, 7)[depth:])
        spec["hp_cost"] = cost
        spec["stage1_zh"] = f"从当前页继续挖到花粉核心还需 {cost} HP（含本次）。"
        spec["stage1_en"] = f"Reaching the core from this page costs {cost} HP including this dig."
    elif ev_id == "TABLET_OF_TRUTH":
        page_name = option_key.partition(".pages.")[2].partition(".options.")[0]
        costs = {"INITIAL": 3, "DECIPHER_1": 6, "DECIPHER_2": 12, "DECIPHER_3": 24, "DECIPHER_4": max_hp - 1}
        cost = option_vars.get("DecipherMaxHpLoss", costs.get(page_name))
        if cost is None:
            return None
        spec["max_hp_delta"] = -cost
        spec["stage1_zh"] = f"本次破译扣 {cost} 点最大生命。只估算血量代价，未计入升级收益。"
        spec["stage1_en"] = f"This reading costs {cost} Max HP. The estimate excludes upgrade benefits."
    elif ev_id == "ABYSSAL_BATHS":
        damage = option_vars.get("Damage", 3 if option_key.endswith(".IMMERSE") else None)
        if damage is not None:
            spec["max_hp_delta"] = 2
            spec["hp_cost"] = max(0, damage - rod)
            spec["stage1_zh"] = f"本次先增加 2 最大生命并回 2 血，再承受 {spec['hp_cost']} 点伤害。"
            spec["stage1_en"] = f"Gain 2 Max HP and heal 2, then take {spec['hp_cost']} damage."
    elif ev_id in {"THE_LANTERN_KEY", "WAR_HISTORIAN_REPY"} and len(legal) == 1:
        return None
    max1 = max_hp + int(spec.get("max_hp_delta", 0))
    hp1 = min(max1, cur_hp + max(0, max1 - max_hp)) - int(spec.get("hp_cost", 0))
    lethal = lethal or hp1 <= 0
    if lethal:
        spec.pop("payoff_relic", None)

    eval_states: list[dict[str, Any]] = [state]
    idx_s1 = -1
    idx_s2 = -1
    idx_ref_base = -1

    # Stage 1: immediate transition cost (HP loss and/or quest curse added to deck)
    if not lethal and (spec.get("hp_cost") or spec.get("max_hp_delta") or spec.get("curse_card")):
        st1 = dict(state)
        st1.update(hp=hp1, max_hp=max1)
        if spec.get("curse_card"):
            st1["deck"] = edit_deck(state["deck"], add_cards=[(str(spec["curse_card"]), 0, 1)])
        idx_s1 = len(eval_states)
        eval_states.append(st1)

    # Stage 2: fulfilled delayed payoff (equip payoff_relic at reference HP for Act-3 Boss jump!)
    if spec and spec.get("payoff_relic"):
        st_rb = dict(state)
        st_rb["hp"] = hp_ref
        idx_ref_base = len(eval_states)
        eval_states.append(st_rb)

        st2 = dict(st_rb)
        pay_r = str(spec["payoff_relic"])
        st2["relics"] = sorted(list(state.get("relics", [])) + [[pay_r, initial_relic_counter(pay_r)]])
        idx_s2 = len(eval_states)
        eval_states.append(st2)

    eval_hps_ev = [max(1, int(st.get("hp", cur_hp))) for st in eval_states]
    if len(eval_states) == 1 and precomputed_base_sweep is not None:
        preds = {k: v[0:1] for k, v in precomputed_base_sweep.items()}
    else:
        preds = engine._calibrate_per_row_hp_preds(
            engine.predict_states(eval_states), eval_hps_ev, [int(st["max_hp"]) for st in eval_states]
        )
        if idx_s1 >= 0 and spec.get("hp_cost") and not spec.get("max_hp_delta"):
            hp_preds = engine.predict_hp_sweep(state, [cur_hp, hp1])
            for key in preds.keys() & hp_preds.keys():
                preds[key][[0, idx_s1]] = hp_preds[key][:2]
    _, weights = engine._active_weights(state)
    base_wr = engine.weighted_risk_for_row(preds, 0, weights)

    stage1_bullets: list[str] = []
    stage1_delta_rem_hp: float | None = None
    if spec and spec.get("stage1_zh"):
        stage1_bullets.append(spec["stage1_en"] if is_en else spec["stage1_zh"])
    if lethal:
        stage1_bullets.append("Potentially lethal. No post-event forecast." if is_en else "该分支可能致死，未估算事件后战力。")
    if idx_s1 >= 0:
        hp1 = eval_hps_ev[idx_s1]
        if spec.get("hp_cost") and not spec.get("max_hp_delta") and hp1 != cur_hp:
            d_wr1 = 0.0
            for en, w in weights.items():
                if w <= 0.0:
                    continue
                ei = ENCOUNTER_TO_IDX[en]
                d_wr1 += w * pure_hp_delta_enc_risk_delta(
                    cur_hp, hp1,
                    float(preds["p_death"][0, ei]), float(preds["surv_mean_hp"][0, ei]),
                    float(preds["p_death"][idx_s1, ei]), float(preds["surv_mean_hp"][idx_s1, ei]),
                )
        else:
            d_wr1 = engine.weighted_risk_for_row(preds, idx_s1, weights) - base_wr
        if "exp_rem_hp_frac" in preds:
            rem_d = 0.0
            for en, w in weights.items():
                if w <= 0.0:
                    continue
                ei = ENCOUNTER_TO_IDX[en]
                rem_d += w * (float(preds["exp_rem_hp_frac"][idx_s1, ei]) * max1
                              - float(preds["exp_rem_hp_frac"][0, ei]) * max_hp)
            stage1_delta_rem_hp = round(rem_d, 1)
        rem_s = (
            f" (E[remHP] {stage1_delta_rem_hp:+.1f})" if (is_en and stage1_delta_rem_hp is not None and abs(stage1_delta_rem_hp) >= 0.5)
            else (f"（预期战后余血 {stage1_delta_rem_hp:+.1f}）" if (not is_en and stage1_delta_rem_hp is not None and abs(stage1_delta_rem_hp) >= 0.5) else "")
        )
        stage1_bullets.append(
            f"[Counterfactual] Immediate transition shifts Act risk {d_wr1:+.1f}{rem_s}"
            if is_en else f"[反事实后果] 过渡期即时使本幕综合风险 {d_wr1:+.1f}{rem_s}"
        )
        if spec and spec.get("curse_card"):
            comp = compare_deck_mechanics(
                state["deck"], eval_states[idx_s1]["deck"], state.get("relics", []),
                engine.builder, label=spec["curse_card"], max_energy=int(state.get("max_energy", 3)), lang=l,
            )
            stage1_bullets.extend(comp["bullets"][:1])

    # Trigger reachability (e.g. Sword of Stone needs 5 elites!)
    reachability_note = ""
    if spec and spec.get("need_elites"):
        need = int(spec["need_elites"])
        exp_el = rem_macro["elites"]
        ok_flag = exp_el >= need - 0.5
        reachability_note = (
            f"[Exact Mech] Needs {need} elites; estimated remaining elites ≈ {exp_el:.1f} ({'Reachable' if ok_flag else 'Tight/Unlikely'})"
            if is_en
            else f"[精确机制] 需击杀 {need} 个精英；当前估算剩余可达精英约 {exp_el:.1f} 个（{'可达' if ok_flag else '偏紧/可能来不及蜕变'}）"
        )

    stage2_bullets: list[str] = []
    payoff_a3_delta = None
    if not lethal and spec.get("payoff_zh"):
        stage2_bullets.append(spec["payoff_en"] if is_en else spec["payoff_zh"])
    if idx_s2 >= 0 and idx_ref_base >= 0:
        p0 = float(np.mean([1.0 - float(preds["p_death"][idx_ref_base, bi]) for bi in a3_idxs]))
        p2 = float(np.mean([1.0 - float(preds["p_death"][idx_s2, bi]) for bi in a3_idxs]))
        payoff_a3_delta = round(p2 - p0, 4)
        pr_name = engine.relic_label(str(spec["payoff_relic"]), lang=l)
        stage2_bullets.append(
            f"[Counterfactual] Fulfilled [{pr_name}] shifts Act-3 Boss pass {p0*100:.0f}%→{p2*100:.0f}% ({(p2-p0)*100:+.1f}%)"
            if is_en
            else f"[反事实后果] 兑现【{pr_name}】后三层 Boss 均通过率 {p0*100:.0f}%→{p2*100:.0f}%（{(p2-p0)*100:+.1f}%）"
        )

    ai_note = (
        "Check whether you can survive the upfront cost and meet the trigger. The payoff is conditional."
        if is_en
        else "先看付出代价后能否撑过接下来的战斗，再看能否达成触发条件。兑现后的收益仅在条件成立时适用。"
    )

    return {
        "event_id": ev_id,
        "potentially_lethal": lethal,
        "stage1_hp": hp1 if idx_s1 >= 0 else None,
        "stage1_max_hp": max1 if idx_s1 >= 0 else None,
        "display_name": (spec["en"] if is_en else spec["zh"]) if spec else ev_id,
        "is_ancient": bool(spec.get("is_ancient", False)) if spec else False,
        "delayed_option_idx": delayed_opt_idx,
        "stage1_bullets": stage1_bullets,
        "stage1_delta_exp_rem_hp": stage1_delta_rem_hp,
        "reachability_note": reachability_note,
        "stage2_bullets": stage2_bullets,
        "payoff_act3_delta": payoff_a3_delta,
        "causal_prior": None,
        "causal_prior_significant": False,
        "ai_explanation": ai_note,
    }


# --------------------------------------------------------------------------- 6. Rest Site Sleep vs Smith Reconciliation


def evaluate_rest_reconciliation(
    frame: Frame,
    state: dict[str, Any],
    radar_out: dict[str, Any],
    wishlist_out: dict[str, Any] | None,
    engine: IndependentRadarEngine,
    lang: str = "zh",
    vocab: Any = None,
    precomputed_base_sweep: dict[str, np.ndarray] | None = None,
    precomputed_hp_sweep_map: tuple[dict[str, np.ndarray], dict[int, int]] | None = None,
) -> dict[str, Any] | None:
    """Side-by-side Rest (+30% HP) vs Smith (Top-2 Upgrades) + extra Rest-site options accounting on REST screens."""
    if int(frame.kind) != int(Kind.REST):
        return None
    l = normalize_lang(lang)
    is_en = (l == "en")
    cur_hp = max(1, int(state.get("hp", 80)))
    max_hp = max(1, int(state.get("max_hp", 80)))
    rel_names = {str(r[0]) for r in state.get("relics", [])}

    # Inspect legal REST_OPTION entries from Table.ACTIONS / Table.OPTIONS
    legal_rest_opts: list[str] = []
    if vocab is not None and "rest_option" in vocab:
        acts_r = frame.table(Table.ACTIONS)
        opts_r = frame.table(Table.OPTIONS)
        seen_ro: set[str] = set()
        for ai in range(len(acts_r)):
            if int(acts_r[ai, ActionCol.VERB]) == int(Verb.CHOOSE_OPTION) and int(acts_r[ai, ActionCol.SRC_TABLE]) == int(Table.OPTIONS):
                srow = int(acts_r[ai, ActionCol.SRC_ROW])
                if 0 <= srow < len(opts_r) and int(opts_r[srow, OptionCol.KIND]) == int(OptionKind.REST_OPTION):
                    if int(opts_r[srow, OptionCol.FLAGS]) & OptionFlag.LOCKED:
                        continue
                    rnm = vocab.name("rest_option", int(opts_r[srow, OptionCol.KEY_ID]))
                    if rnm not in seen_ro:
                        seen_ro.add(rnm)
                        legal_rest_opts.append(rnm)

    # A Proceed-only page is a valid REST frame. The legal list is authoritative.
    can_rest = "HEAL" in legal_rest_opts
    can_smith = "SMITH" in legal_rest_opts
    extra_opt_names = [o for o in legal_rest_opts if o not in ("HEAL", "SMITH")]
    _EXTRA_REST_NOTES = {
        "HATCH": ("Hatch Byrdonis Egg -> BYRDPIP", "孵化异鸟蛋 → BYRDPIP"),
        "EVOLVE": ("Evolve BYRDPIP -> BYRDINE", "进化 BYRDPIP → BYRDINE"),
        "DIG": ("Dig for a random Relic (Shovel)", "铲子挖掘 1 件随机遗物"),
        "LIFT": ("Lift for +1 permanent Strength (Girya)", "举重永久 +1 力量"),
        "COOK": ("Cook (remove 2 cards, +9 MaxHP)", "烹饪（移除 2 张牌，+9 最大生命）"),
        "CLONE": ("Clone a card in deck", "复制卡组中的 1 张牌"),
        "KINDLE": ("Kindle (enchant/empower card)", "引火（强化/附魔卡牌）"),
        "MEND": ("Mend (heal ally / restore)", "修补/恢复"),
        "RESTORE": ("Restore", "复原"),
    }
    extra_options = [
        {
            "option_id": oid,
            "note": (_EXTRA_REST_NOTES[oid][0] if is_en else _EXTRA_REST_NOTES[oid][1]) if oid in _EXTRA_REST_NOTES else oid,
        }
        for oid in extra_opt_names
    ]

    heal_amt = rest_heal_amount(max_hp, rel_names) if can_rest else 0
    new_hp = min(max_hp, cur_hp + heal_amt)

    top_upgs = ((wishlist_out.get("top_upgrade") or [])[:2] if wishlist_out else []) if can_smith else []
    _, weights = engine._active_weights(state)
    el_idx = ENCOUNTER_TO_IDX[radar_out["top_threat_elite"]["encounter_id"]]
    bo_idx = ENCOUNTER_TO_IDX[radar_out["primary_boss"]["encounter_id"]]
    a3_idxs = [ENCOUNTER_TO_IDX[b] for b in ACT_ENCOUNTERS["GLORY"]["bosses"]]

    # 1. Calibrated pure-heal HP sweep on the exact same {cur_hp, hp60, hp80, max_hp} grid
    hp60 = max(1, round(0.60 * max_hp))
    hp80 = max(1, round(0.80 * max_hp))
    base_grid_r = {cur_hp: 0, hp60: 1, hp80: 2, max_hp: 3}
    req_r_hps = [cur_hp, new_hp, hp60, hp80]
    if precomputed_base_sweep is not None and precomputed_base_sweep["p_death"].shape[0] >= 4 and all(h in base_grid_r for h in req_r_hps):
        sel_r = [base_grid_r[h] for h in req_r_hps]
        hp_sweep = {k: v[sel_r] for k, v in precomputed_base_sweep.items()}
    elif precomputed_hp_sweep_map is not None and all(h in precomputed_hp_sweep_map[1] for h in req_r_hps):
        sw_r, hp_rmap = precomputed_hp_sweep_map
        sel_r = [hp_rmap[h] for h in req_r_hps]
        hp_sweep = {k: v[sel_r] for k, v in sw_r.items()}
    else:
        hp_sweep = engine.predict_hp_sweep(state, req_r_hps, extra_max_hp=True)

    has_rem_r = "exp_rem_hp_frac" in hp_sweep
    heal_d_wr = 0.0
    heal_d_rem_hp = 0.0
    for en, w in weights.items():
        if w <= 0.0:
            continue
        ei = ENCOUNTER_TO_IDX[en]
        heal_d_wr += w * pure_hp_delta_enc_risk_delta(
            cur_hp,
            new_hp,
            float(hp_sweep["p_death"][0, ei]),
            float(hp_sweep["surv_mean_hp"][0, ei]),
            float(hp_sweep["p_death"][1, ei]),
            float(hp_sweep["surv_mean_hp"][1, ei]),
        )
        if has_rem_r:
            heal_d_rem_hp += w * (float(hp_sweep["exp_rem_hp_frac"][1, ei]) - float(hp_sweep["exp_rem_hp_frac"][0, ei])) * float(max_hp)
    heal_d_el = float(hp_sweep["p_death"][1, el_idx] - hp_sweep["p_death"][0, el_idx])
    heal_d_bo = float(hp_sweep["p_death"][1, bo_idx] - hp_sweep["p_death"][0, bo_idx])
    heal_d_a3 = float(np.mean([1.0 - float(hp_sweep["p_death"][1, bi]) for bi in a3_idxs])) - float(
        np.mean([1.0 - float(hp_sweep["p_death"][0, bi]) for bi in a3_idxs])
    )
    heal_info: dict[str, Any] = {
        "available": can_rest,
        "label": (
            ("Rest unavailable" if is_en else "无法休息回血")
            if not can_rest
            else (f"Rest (+{new_hp - cur_hp} HP -> {new_hp}/{max_hp})" if is_en else f"休息回血 (+{new_hp - cur_hp} HP → {new_hp}/{max_hp})")
        ),
        "delta_act_risk": round(heal_d_wr, 2),
        "delta_elite_lethal": round(heal_d_el, 4),
        "delta_boss_lethal": round(heal_d_bo, 4),
        "delta_act3_pass": round(heal_d_a3, 4),
    }
    if has_rem_r:
        heal_info["delta_exp_rem_hp"] = round(heal_d_rem_hp, 1)

    # 2. Calibrated Top-2 Smith upgrades (supports multi-upgrade cards & non-destructive dominance clamp)
    smith_rows = []
    if top_upgs:
        upg_states: list[dict[str, Any]] = [state]
        upg_meta: list[tuple[str, str, int, str]] = []
        for u in top_upgs:
            cid = str(u["card_id"])
            cur_u = int(u["from_upgrade"])
            ench = str(u.get("enchantment") or "")
            st_u = dict(state)
            st_u["deck"] = upgrade_deck_card(state["deck"], cid, upg=cur_u, ench=ench)
            upg_states.append(st_u)
            upg_meta.append((cid, u["display_name"], cur_u, ench))
        upg_preds = engine._calibrate_same_hp_preds(engine.predict_states(upg_states), cur_hp, max_hp)
        has_rem_u = has_rem_r and ("exp_rem_hp_frac" in upg_preds)
        for idx_u, (cid, disp, from_u, ench) in enumerate(upg_meta, start=1):
            is_dom = cid in engine.strictly_dominant_upgrades
            d_wr = 0.0
            d_rem_u = 0.0
            for en, w in weights.items():
                if w <= 0.0:
                    continue
                ei = ENCOUNTER_TO_IDX[en]
                pd0 = float(hp_sweep["p_death"][0, ei])
                sh0 = float(hp_sweep["surv_mean_hp"][0, ei])
                dp = float(upg_preds["p_death"][idx_u, ei] - upg_preds["p_death"][0, ei])
                dh = float(upg_preds["surv_mean_hp"][idx_u, ei] - upg_preds["surv_mean_hp"][0, ei])
                if is_dom:
                    dp = min(0.0, dp)
                pd1 = max(0.0, min(1.0, pd0 + dp))
                sh1 = min(cur_hp - 1, max(0.0, sh0 + dh))
                if is_dom and composite_risk(pd1, sh1) > composite_risk(pd0, sh0):
                    dh = min(0.0, dh)
                    sh1 = max(0.0, sh0 + dh)
                d_wr += w * (composite_risk(pd1, sh1) - composite_risk(pd0, sh0))
                if has_rem_u:
                    drem_e = float(upg_preds["exp_rem_hp_frac"][idx_u, ei] - upg_preds["exp_rem_hp_frac"][0, ei])
                    if is_dom:
                        drem_e = max(0.0, drem_e)
                    rem0 = float(hp_sweep["exp_rem_hp_frac"][0, ei])
                    rem1 = min(cur_hp / max_hp, max(0.0, rem0 + drem_e))
                    d_rem_u += w * (rem1 - rem0) * max_hp

            dp_el = float(upg_preds["p_death"][idx_u, el_idx] - upg_preds["p_death"][0, el_idx])
            dp_bo = float(upg_preds["p_death"][idx_u, bo_idx] - upg_preds["p_death"][0, bo_idx])
            da3_list = [float(upg_preds["p_death"][0, bi] - upg_preds["p_death"][idx_u, bi]) for bi in a3_idxs]
            if is_dom:
                dp_el = min(0.0, dp_el)
                dp_bo = min(0.0, dp_bo)
                da3_list = [max(0.0, x) for x in da3_list]
            srow_d: dict[str, Any] = {
                "card_id": cid,
                "from_upgrade": from_u,
                "upgrade": from_u + 1,
                "enchantment": ench,
                "model_level_capped": from_u >= 3,
                "display_name": disp,
                "delta_act_risk": round(d_wr, 2),
                "delta_elite_lethal": round(dp_el, 4),
                "delta_boss_lethal": round(dp_bo, 4),
                "delta_act3_pass": round(float(np.mean(da3_list)), 4),
            }
            if has_rem_u:
                srow_d["delta_exp_rem_hp"] = round(d_rem_u, 1)
            smith_rows.append(srow_d)

    best_smith_dr = min((s["delta_act_risk"] for s in smith_rows), default=0.0)
    top_el_pd = float(radar_out["top_threat_elite"]["p_death"])
    if not can_rest and not can_smith:
        recommended_action = None
        verdict = ("Rest and Smith unavailable. Check other options or proceed." if is_en
                   else "当前无法休息或锻造，请查看其他选项或继续前进。")
    elif not can_rest and can_smith:
        recommended_action = "smith"
        verdict = "Rest disabled -> Smith" if is_en else "无法休息，直接敲牌"
    elif not can_smith and can_rest:
        recommended_action = "rest"
        verdict = "Smith disabled -> Rest" if is_en else "无法敲牌，优先休息回血"
    elif new_hp - cur_hp <= 0:
        recommended_action = "smith"
        verdict = "Full HP -> Smith" if is_en else "满血直接敲牌"
    elif (heal_info["delta_act_risk"] < best_smith_dr - 2.0) or (top_el_pd >= 0.25 and heal_info["delta_elite_lethal"] <= -0.05):
        recommended_action = "rest"
        verdict = "Survival pressure high -> favor Rest" if is_en else "血线风险偏高，优先考虑休息稳血"
    else:
        recommended_action = "smith"
        verdict = "HP cushion healthy -> favor Smith for permanent scaling" if is_en else "血量安全垫充足，敲牌永久增益更划算"

    return {
        "heal": heal_info,
        "top_smith": smith_rows,
        "recommended_action": recommended_action,
        "can_rest": can_rest,
        "can_smith": can_smith,
        "extra_options": extra_options,
        "verdict": verdict,
    }
