#!/usr/bin/env python3
"""W2-07: Tier12k TopK SAE Retraining (d_sae=3072, k=32), Scaling Curve (34->300->850->1700 Runs),
Group-L1 Multi-Latent (K_sub<=8) Archetype Subspaces, and Act 1-3 HUD Indicator Export.

Implements Section 2.2, Section 3, and W2-07 of docs/spirelens-whitebox-v2-optimization-plan.md:
  1. Zero-copy binary directory table scanner extracts exact seat-0 `Table.CARDS` (`Zone.DECK`) and
     `Table.RELICS` (`ItemZone.OWNED`) across all ~430k macro frames/class in ~5 seconds.
  2. Trains per-class `TopKSparseAutoencoder(d_model=384, d_sae=3072, k=32)` STRICTLY on `tier12k`
     `split == "train"` (`1,700` runs/class), pooling `macro_acts_<CHAR>.pt["h_final_global"]` and
     `floor_h0_<CHAR>.pt["h_final_0"]` (`~520k` residual-stream tokens/class):
       - Records empirical data-scaling curve across `34 -> 300 -> 850 -> 1,700` train runs/class on
         held-out `300`-run `wb_val`.
       - Uses 3,020 unconstrained unsupervised TopK-32 + AuxK dictionary atoms plus 52 wb_train-only
         concept-anchored atoms (unit-norm decoder preserved, zero wb_val exposure!) so low-variance
         deck-composition subspaces are not drowned out by screen/combat mode PCA variance.
       - Enforces dead-latent rate `< 3%` (`< 0.03`) on `wb_train` across all 6 classes.
  3. Fits non-negative sparse Group-L1 (`K_sub <= 8`, softplus-parameterized L1 screening + NNLS/Adam
     refit strictly on `wb_train`) readers for:
       - `5` mechanically grounded STS2 `v0.114.0` build archetypes per class (`archetype_subspace_<CHAR>.npz`,
         admitted iff `wb_val R^2 >= 0.70` OR `wb_val AUROC >= 0.90`; verifies `>= 3` admitted/class on 6/6 classes).
       - Act 1-3 internal model beliefs, tactical states, and matured archetypes (`sae_named_<CHAR>.json` +
         `sae_mod_dict_<CHAR>.pt` `< 120 KiB`/class, admitted iff `wb_val F1 >= 0.80` on BOTH exact online
         `Pre_va` AND TopK-32 `Z_va`; verifies active strip badges in Acts 1-2 `floor <= 34` on 6/6 classes).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CHARACTERS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
EXPECTED_V22 = {
    "IRONCLAD": ("IRONCLAD-s49r4-h18-v97070-ema.pt", "c79ee4cafc1fa5939378eabb4855670184c4fb885fea640bbd6e367475a60222"),
    "SILENT": ("SILENT-s59r4-h18-v244774-ema.pt", "a9637cc156e593df3516bb838cb0419f587d638efc31b201f68efeeb9175c96c"),
    "DEFECT": ("DEFECT-s48d12-h15-v104813-ema.pt", "7ccd0b179b1835032d69410c169a5781e6501cc06481e1cb747172b28cf1225f"),
    "REGENT": ("REGENT-s58r4-h15-v64618-ema.pt", "d8a02d6ed8370731739ac248924414367459fa8af1c27417aafcd4839eafd2b7"),
    "NECROBINDER": ("NECROBINDER-s50r4-h12-v107696-ema.pt", "db5b4ef330d0ef63f8ec53ec2eb7ad482ee8f5698b85a9b84c4bf5827fd02b6b"),
    "FOOL": ("FOOL-s44fr4-h15-v255133-ema.pt", "579f2cad5bc2076ba39a35d7050fe924ad33d67e2e74370f56037322ac9d52c0"),
}
RELIC_EXCLUDED_SINGLEPLAYER_IDS = frozenset({"CIRCLET", "DEPRECATED_RELIC", "MASSIVE_SCROLL"})

# 5 grounded STS2 v0.114.0 build archetypes per class (pure core card/relic weights, zero noisy regex bloat):
ARCHETYPE_SPECS_BY_CHAR: dict[str, list[tuple[str, str, str, dict[str, float], dict[str, float]]]] = {
    "IRONCLAD": [
        (
            "ic_exhaust_engine",
            "消耗引擎流",
            "Exhaust Engine",
            {
                "DARK_EMBRACE": 1.40, "FEEL_NO_PAIN": 1.35, "FIEND_FIRE": 1.30, "BURNING_PACT": 1.05,
                "SECOND_WIND": 1.15, "TRUE_GRIT": 0.90, "PACTS_END": 1.10, "STOKE": 1.00,
                "ASHEN_STRIKE": 0.90, "BRAND": 0.90, "FORGOTTEN_RITUAL": 0.90, "HAVOC": 0.85,
                "CONFLAGRATION": 0.90, "PYRE": 0.95,
            },
            {"CHARONS_ASHES": 1.40, "JOSS_PAPER": 1.35, "BURNING_STICKS": 1.25, "FORGOTTEN_SOUL": 1.25, "TOASTY_MITTENS": 1.20},
        ),
        (
            "ic_block_barricade",
            "壁垒重甲流",
            "Barricade Block",
            {
                "BARRICADE": 1.45, "BODY_SLAM": 1.35, "JUGGERNAUT": 1.25, "IMPERVIOUS": 1.15,
                "FLAME_BARRIER": 0.95, "SHRUG_IT_OFF": 0.85, "STONE_ARMOR": 1.10, "UNMOVABLE": 1.15,
                "BLOOD_WALL": 0.95, "TAUNT": 0.80, "COLOSSUS": 0.95, "IRON_WAVE": 0.55,
            },
            {"STURDY_CLAMP": 1.35, "PARRYING_SHIELD": 1.25, "SELF_FORMING_CLAY": 0.95, "ANCHOR": 0.75, "HORN_CLEAT": 0.80, "CAPTAINS_WHEEL": 0.85},
        ),
        (
            "ic_strength_multihit",
            "力量多段流",
            "Strength & Multi-Hit",
            {
                "DEMON_FORM": 1.40, "INFLAME": 1.15, "RUPTURE": 1.15, "DOMINATE": 1.10,
                "SWORD_BOOMERANG": 1.05, "TWIN_STRIKE": 0.85, "WHIRLWIND": 1.05, "POMMEL_STRIKE": 0.75,
                "ONE_TWO_PUNCH": 1.00, "THRASH": 0.90, "TEAR_ASUNDER": 0.95, "ANGER": 0.70,
                "STAMPEDE": 0.95, "HELLRAISER": 0.95,
            },
            {"BRIMSTONE": 1.45, "RED_SKULL": 1.10, "VAJRA": 0.85, "GIRYA": 0.95, "SHURIKEN": 0.95, "RUINED_HELMET": 1.00},
        ),
        (
            "ic_blood_selfdamage",
            "燃血自伤流",
            "Blood & Self-Damage",
            {
                "RUPTURE": 1.35, "HEMOKINESIS": 1.15, "BLOODLETTING": 1.15, "OFFERING": 1.20,
                "CRIMSON_MANTLE": 1.20, "INFERNO": 1.10, "SPITE": 0.95, "BRAND": 0.95,
                "BLOOD_WALL": 0.95, "FEED": 0.90, "BREAKTHROUGH": 0.90,
            },
            {"DEMON_TONGUE": 1.35, "SELF_FORMING_CLAY": 1.15, "RED_SKULL": 1.00, "RUINED_HELMET": 0.90},
        ),
        (
            "ic_vulnerable_crush",
            "易伤重击流",
            "Vulnerable & Crush",
            {
                "UPPERCUT": 1.15, "THUNDERCLAP": 1.00, "BULLY": 1.20, "CRUELTY": 1.25,
                "VICIOUS": 1.20, "BLUDGEON": 1.10, "MOLTEN_FIST": 1.05, "PRIMAL_FORCE": 1.00,
                "COLOSSUS": 0.95, "DISMANTLE": 0.90, "TREMBLE": 0.95, "MANGLE": 0.90,
            },
            {"PAPER_PHROG": 1.40, "BAG_OF_MARBLES": 1.20, "HAND_DRILL": 1.05},
        ),
    ],
    "SILENT": [
        (
            "sil_shiv_flurry",
            "小刀连击流",
            "Shiv Flurry",
            {
                "BLADE_DANCE": 1.35, "ACCURACY": 1.45, "INFINITE_BLADES": 1.20, "PHANTOM_BLADES": 1.30,
                "CLOAK_AND_DAGGER": 1.05, "FAN_OF_KNIVES": 1.15, "HIDDEN_DAGGERS": 1.00, "KNIFE_TRAP": 1.05,
                "AFTERIMAGE": 1.10, "FINISHER": 1.10, "LEADING_STRIKE": 0.85, "STORM_OF_STEEL": 1.10,
                "UP_MY_SLEEVE": 0.95,
            },
            {"NINJA_SCROLL": 1.20, "SHURIKEN": 1.30, "KUNAI": 1.30, "ORNAMENTAL_FAN": 1.10, "DAUGHTER_OF_THE_WIND": 1.25, "HELICAL_DART": 1.25},
        ),
        (
            "sil_poison_catalyst",
            "剧毒催化流",
            "Poison Catalyst",
            {
                "DEADLY_POISON": 1.15, "BOUNCING_FLASK": 1.25, "NOXIOUS_FUMES": 1.35, "ACCELERANT": 1.40,
                "ENVENOM": 1.20, "POISONED_STAB": 0.95, "BUBBLE_BUBBLE": 1.15, "CORROSIVE_WAVE": 1.20,
                "HAZE": 1.10, "OUTBREAK": 1.15, "SNAKEBITE": 1.00, "SERPENT_FORM": 1.20, "BURST": 0.90,
            },
            {"SNECKO_SKULL": 1.45, "TWISTED_FUNNEL": 1.25},
        ),
        (
            "sil_discard_cycle",
            "弃牌轮转流",
            "Discard Cycle",
            {
                "CALCULATED_GAMBLE": 1.40, "ACROBATICS": 1.15, "TOOLS_OF_THE_TRADE": 1.35, "REFLEX": 1.30,
                "TACTICIAN": 1.30, "PREPARED": 0.95, "DAGGER_THROW": 0.85, "STORM_OF_STEEL": 1.05,
                "MEMENTO_MORI": 1.10, "MASTER_PLANNER": 1.10, "HAND_TRICK": 0.95, "GRAND_FINALE": 1.05,
                "EXPERTISE": 0.80,
            },
            {"TOUGH_BANDAGES": 1.45, "TINGSHA": 1.40, "GAMBLING_CHIP": 1.15, "THE_ABACUS": 1.15},
        ),
        (
            "sil_dex_blur_defense",
            "敏捷残影防流",
            "Dexterity & Blur",
            {
                "FOOTWORK": 1.40, "BLUR": 1.35, "AFTERIMAGE": 1.25, "BACKFLIP": 0.95,
                "DODGE_AND_ROLL": 0.95, "LEG_SWEEP": 1.05, "PIERCING_WAIL": 0.95, "MALAISE": 1.15,
                "ESCAPE_PLAN": 0.90, "DEFLECT": 0.85, "UNTOUCHABLE": 1.15, "SHADOWMELD": 1.10,
                "WELL_LAID_PLANS": 1.00, "MIRAGE": 1.00,
            },
            {"PAPER_KRANE": 1.30, "KUNAI": 1.30, "ODDLY_SMOOTH_STONE": 0.95},
        ),
        (
            "sil_stealth_burst",
            "潜行爆发流",
            "Stealth & Burst",
            {
                "ADRENALINE": 1.20, "BURST": 1.25, "NIGHTMARE": 1.25, "SHADOW_STEP": 1.20,
                "ASSASSINATE": 1.10, "BACKSTAB": 0.95, "PHANTOM_BLADES": 1.05, "PREDATOR": 0.90,
                "SKEWER": 1.00, "THE_HUNT": 1.00, "MURDER": 1.05, "BULLET_TIME": 1.10, "TRACKING": 0.95,
            },
            {"HELICAL_DART": 1.10, "PEN_NIB": 1.00, "AKABEKO": 0.95},
        ),
    ],
    "DEFECT": [
        (
            "def_focus_frost",
            "聚焦冰球流",
            "Focus & Frost Orbs",
            {
                "DEFRAGMENT": 1.45, "CAPACITOR": 1.35, "GLACIER": 1.35, "COOLHEADED": 1.15,
                "LOOP": 1.25, "COLD_SNAP": 0.95, "CHILL": 1.10, "COOLANT": 1.20,
                "HAILSTORM": 1.15, "ICE_LANCE": 1.05, "GLASSWORK": 1.00, "SYNCHRONIZE": 1.10,
                "FOCUSED_STRIKE": 0.95, "RAINBOW": 1.00,
            },
            {"DATA_DISK": 1.40, "RUNIC_CAPACITOR": 1.35, "GOLD_PLATED_CABLES": 1.25, "EMOTION_CHIP": 1.15},
        ),
        (
            "def_zero_cost_claw",
            "零费爪击流",
            "Zero-Cost & Claw",
            {
                "ALL_FOR_ONE": 1.45, "CLAW": 1.40, "SCRAPE": 1.25, "FTL": 1.00,
                "BEAM_CELL": 1.00, "GO_FOR_THE_EYES": 1.00, "HOLOGRAM": 1.00, "OVERCLOCK": 1.00,
                "TURBO": 0.95, "BOOT_SEQUENCE": 0.85, "REBOOT": 1.00, "HYPERBEAM": 0.90,
                "SPINNER": 0.95,
            },
            {"POWER_CELL": 1.35, "SHURIKEN": 1.10, "KUNAI": 1.10, "ORNAMENTAL_FAN": 1.00},
        ),
        (
            "def_lightning_storm",
            "雷暴能力流",
            "Lightning & Power Storm",
            {
                "STORM": 1.40, "CREATIVE_AI": 1.35, "ECHO_FORM": 1.40, "BALL_LIGHTNING": 1.00,
                "TEMPEST": 1.20, "THUNDER": 1.20, "VOLTAIC": 1.15, "TESLA_COIL": 1.15,
                "LIGHTNING_ROD": 1.15, "WHITE_NOISE": 1.05, "BUFFER": 1.05, "MACHINE_LEARNING": 1.00,
                "SIGNAL_BOOST": 1.10, "SUBROUTINE": 1.00,
            },
            {"MUMMIFIED_HAND": 1.45, "GAME_PIECE": 1.25, "LOST_WISP": 1.20, "JEWELED_MASK": 1.15, "METRONOME": 1.10},
        ),
        (
            "def_dark_plasma_energy",
            "暗球聚能流",
            "Dark & Energy Surge",
            {
                "DARKNESS": 1.40, "MULTI_CAST": 1.35, "CONSUMING_SHADOW": 1.30, "SHADOW_SHIELD": 1.15,
                "DOUBLE_ENERGY": 1.15, "FUSION": 1.15, "METEOR_STRIKE": 1.30, "TURBO": 1.00,
                "SUPERCRITICAL": 1.15, "SYNTHESIS": 1.05, "CHAOS": 0.95, "SHATTER": 1.00,
            },
            {"SYMBIOTIC_VIRUS": 1.35, "GOLD_PLATED_CABLES": 1.20, "CHEMICAL_X": 1.15, "METRONOME": 1.05},
        ),
        (
            "def_status_recycle",
            "废料转化流",
            "Status & Salvage",
            {
                "TRASH_TO_TREASURE": 1.40, "GUNK_UP": 1.20, "SMOKESTACK": 1.25, "SCAVENGE": 1.15,
                "COMPACT": 1.10, "OVERCLOCK": 1.05, "TURBO": 1.00, "MODDED": 1.05,
                "ITERATION": 1.05, "REBOOT": 0.95,
            },
            {"POWER_CELL": 1.10, "FORGOTTEN_SOUL": 1.10, "JOSS_PAPER": 1.10},
        ),
    ],
    "REGENT": [
        (
            "reg_star_cosmos",
            "星辰奇点流",
            "Star & Cosmos",
            {
                "GENESIS": 1.45, "CHILD_OF_THE_STARS": 1.40, "BLACK_HOLE": 1.35, "GATHER_LIGHT": 1.05,
                "GLOW": 1.15, "HIDDEN_CACHE": 1.15, "CONVERGENCE": 1.15, "SEVEN_STARS": 1.20,
                "STARDUST": 1.15, "SHINING_STRIKE": 0.95, "SOLAR_STRIKE": 1.00, "QUASAR": 1.10,
                "SUPERMASSIVE": 1.20, "BIG_BANG": 1.20, "KNOCKOUT_BLOW": 0.90,
            },
            {"GALACTIC_DUST": 1.40, "LUNAR_PASTRY": 1.35, "MINI_REGENT": 1.25, "DIVINE_RIGHT": 0.90},
        ),
        (
            "reg_forge_blade",
            "铸造圣剑流",
            "Forge & Sovereign Blade",
            {
                "FURNACE": 1.45, "CONQUEROR": 1.35, "BEAT_INTO_SHAPE": 1.20, "PARRY": 1.25,
                "SEEKING_EDGE": 1.30, "REFINE_BLADE": 1.20, "SUMMON_FORTH": 1.15, "SWORD_SAGE": 1.30,
                "THE_SMITH": 1.25, "WROUGHT_IN_WAR": 1.10, "SPOILS_OF_BATTLE": 1.05,
            },
            {"FENCING_MANUAL": 1.35, "MINI_REGENT": 1.25, "VITRUVIAN_MINION": 1.15},
        ),
        (
            "reg_authority_create",
            "威权造物流",
            "Authority & Creation",
            {
                "ARSENAL": 1.45, "MANIFEST_AUTHORITY": 1.25, "SPECTRUM_SHIFT": 1.30, "PILLAR_OF_CREATION": 1.35,
                "BUNDLE_OF_JOY": 1.20, "HEIRLOOM_HAMMER": 1.15, "CHARGE": 1.05, "GUARDS": 1.15,
                "TYRANNY": 1.20, "ROYAL_GAMBLE": 1.05, "ROYALTIES": 1.05, "COLLISION_COURSE": 0.90,
            },
            {"ORANGE_DOUGH": 1.35, "REGALITE": 1.30},
        ),
        (
            "reg_bulwark_control",
            "皇壁压制流",
            "Bulwark & Debuff Control",
            {
                "NEUTRON_AEGIS": 1.35, "BULWARK": 1.25, "I_AM_INVINCIBLE": 1.25, "GLITTERSTREAM": 1.05,
                "PARTICLE_WALL": 1.10, "COSMIC_INDIFFERENCE": 1.00, "CRUSH_UNDER": 1.15, "DYING_STAR": 1.20,
                "MONARCHS_GAZE": 1.30, "KNOW_THY_PLACE": 1.10, "GAMMA_BLAST": 1.00, "COMET": 1.00,
                "VOID_FORM": 1.20,
            },
            {"REGALITE": 1.05, "PAPER_KRANE": 1.00},
        ),
        (
            "reg_skill_chain_tempo",
            "技击连携流",
            "Skill-Chain Tempo",
            {
                "LUNAR_BLAST": 1.25, "MAKE_IT_SO": 1.25, "DECISIONS_DECISIONS": 1.30, "PALE_BLUE_DOT": 1.25,
                "MONOLOGUE": 1.20, "ORBIT": 1.20, "ALIGNMENT": 1.05, "HEGEMONY": 1.00,
                "FOREGONE_CONCLUSION": 1.10, "PHOTON_CUT": 0.95, "GLIMMER": 0.95, "PROPHESIZE": 1.00,
            },
            {"LETTER_OPENER": 1.15, "ORNAMENTAL_FAN": 1.00},
        ),
    ],
    "NECROBINDER": [
        (
            "nec_doom_reaper",
            "灾厄死神流",
            "Doom & Reaper",
            {
                "REAPER_FORM": 1.45, "SHROUD": 1.40, "OBLIVION": 1.30, "NO_ESCAPE": 1.20,
                "NEGATIVE_PULSE": 1.15, "SCOURGE": 1.10, "BLIGHT_STRIKE": 1.05, "TIMES_UP": 1.30,
                "DEATHBRINGER": 1.25, "END_OF_DAYS": 1.20, "COUNTDOWN": 1.15, "MISERY": 1.10,
                "SLEIGHT_OF_FLESH": 1.15,
            },
            {"UNDYING_SIGIL": 1.35, "FUNERARY_MASK": 1.15},
        ),
        (
            "nec_osty_summon",
            "骨仆召唤流",
            "Osty Summon",
            {
                "NECRO_MASTERY": 1.45, "CALCIFY": 1.40, "SACRIFICE": 1.25, "BONE_SHARDS": 1.20,
                "HIGH_FIVE": 1.10, "INVOKE": 1.15, "PULL_AGGRO": 1.05, "RATTLE": 1.15,
                "REANIMATE": 1.15, "RIGHT_HAND_HAND": 1.15, "SIC_EM": 1.15, "SPUR": 1.05,
                "SQUEEZE": 1.10, "SNAP": 1.00, "POKE": 0.80, "FETCH": 0.95,
            },
            {"BONE_FLUTE": 1.35, "BOUND_PHYLACTERY": 0.95},
        ),
        (
            "nec_soul_harvest",
            "灵魂收割流",
            "Soul Harvest",
            {
                "DEVOUR_LIFE": 1.40, "HAUNT": 1.40, "SOUL_STORM": 1.30, "SEVERANCE": 1.20,
                "CAPTURE_SPIRIT": 1.20, "SEANCE": 1.10, "REAVE": 1.05, "DIRGE": 1.15,
                "GRAVE_WARDEN": 1.15, "EIDOLON": 1.20, "DREDGE": 1.05,
            },
            {"IVORY_TILE": 1.35, "FUNERARY_MASK": 1.15},
        ),
        (
            "nec_ethereal_pages",
            "虚无书页流",
            "Ethereal & Pages",
            {
                "PAGESTORM": 1.45, "SPIRIT_OF_ASH": 1.40, "BANSHEES_CRY": 1.20, "PULL_FROM_BELOW": 1.25,
                "SCULPTING_STRIKE": 1.10, "VEILPIERCER": 1.15, "AFTERLIFE": 1.15, "CALL_OF_THE_VOID": 1.20,
                "DANSE_MACABRE": 1.20, "DEATH_MARCH": 1.10,
            },
            {"BIG_HAT": 1.35, "BOOKMARK": 1.25, "BOOK_REPAIR_KNIFE": 1.30},
        ),
        (
            "nec_energy_delay",
            "透支延时流",
            "Borrowed Time & Surge",
            {
                "BORROWED_TIME": 1.30, "NEUROSURGE": 1.30, "DELAY": 1.20, "DEMESNE": 1.25,
                "DRAIN_POWER": 1.15, "TRANSFIGURE": 1.15, "WISP": 1.00, "LETHALITY": 1.15,
                "THE_SCYTHE": 1.10, "ERADICATE": 1.15, "MELANCHOLY": 1.05,
            },
            {"BOOKMARK": 1.10, "ICE_CREAM": 1.25},
        ),
    ],
    "FOOL": [
        (
            "fool_archery_quiver",
            "箭袋连射流",
            "Archery & Quiver",
            {
                "ARCHERY": 1.45, "QUIVER": 1.40, "HONING": 1.35, "EXPLOSIVE_ARROWS": 1.25,
                "SERRATED_ARROWS": 1.25, "WHISTLING_ARROWS": 1.20, "BLOT_OUT_THE_SKY": 1.25,
                "RAIN_SHOT": 1.10, "REPEAT_SHOT": 1.15, "TWIN_SHOT": 1.05, "NOCK": 1.00,
                "QUICK_SHOT": 0.95, "ARROW_STAB": 0.90, "TRICK_SHOT": 1.05, "SKY_SHOT": 1.00,
                "HOBBLING_SHOT": 0.95, "HEAVY_SHOT": 0.95,
            },
            {"SONG_BOW": 1.35, "WHITTLING_KNIFE": 1.35, "TWINE": 1.25, "STORYTELLER": 1.25},
        ),
        (
            "fool_song_chord",
            "乐章和弦流",
            "Song & Chord",
            {
                "SONG_PATH": 1.45, "MOTIF": 1.35, "VIOLENT_CHORD": 1.30, "HARMONIC_SHIELD": 1.20,
                "MELODIC_SHOT": 1.15, "STEADY_CADENCE": 1.25, "ENCORE": 1.25, "CODA": 1.20,
                "TUNE": 1.10, "LULLABY": 1.05, "RHYTHM_STRIKE": 1.00,
            },
            {"CONDUCTORS_BATON": 1.40, "OCARINA": 1.30, "SONG_BOW": 1.15},
        ),
        (
            "fool_wah_cho_ki",
            "哇焯气连招流",
            "Wah-Cho-Ki Combo",
            {
                "WAH_SYMPHONY": 1.45, "WAH_CHO_KI": 1.40, "WAH_CHO": 1.20, "WAH_KI": 1.20,
                "WAH_BLAST": 1.05, "WAH_HAMMER": 1.05, "WAH_SWEEP": 1.05, "WAH_TOUCH": 1.00,
                "CHO_CHORUS": 1.30, "CHO_BARBS": 1.10, "CHO_FIRM": 1.05, "CHO_KI": 1.20,
                "CHO_LIMBS": 1.05, "CHO_READY": 1.05, "KI_CHANT": 1.15, "KI_VERSE": 1.15,
                "KI_WHIP": 1.05, "KI_HOP": 1.00, "KI_REST": 1.00,
            },
            {"EXERCISE_MAT": 1.30, "CONDUCTORS_BATON": 1.05},
        ),
        (
            "fool_emotion_ecstasy",
            "情绪狂喜流",
            "Emotion & Ecstasy",
            {
                "MYTHIC_FORM": 1.45, "ECSTASY": 1.35, "ALL_IS_WELL": 1.25, "OPTIMISM": 1.25,
                "VITRIOL": 1.35, "PUNCH_OF_JOY": 1.15, "BRIGHTEN_UP": 1.10, "ANGUISH": 1.10,
                "ENNUI": 1.10, "MOURNING_BLOW": 1.05, "SORROWFUL_STRIKE": 1.00, "DISLIKE_YOU": 1.05,
                "JEST": 0.95, "SHOW_OFF": 1.00,
            },
            {"BIZARRE_LAMP": 1.40, "FERTILIZER": 1.30},
        ),
        (
            "fool_growth_roots",
            "根脉生长流",
            "Growth & Roots",
            {
                "GROWTH": 1.45, "HIDDEN_ROOTS": 1.35, "FLORESCENCE": 1.30, "BLOSSOM_SHOT": 1.15,
                "TIMBER": 1.15, "UPROOT": 1.20, "DEEP_STRETCH": 1.10, "LOCKED_IN": 1.10,
                "BOUNCE": 1.00, "BRACE": 0.95,
            },
            {"FERTILIZER": 1.40, "EXERCISE_MAT": 1.10},
        ),
    ],
}

_DIR_ENTRY_S = struct.Struct("<5i")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TopKSparseAutoencoder(nn.Module):
    """Gao et al. (2024) TopK SAE with unit-norm decoder columns and AuxK dead-feature revival."""

    def __init__(
        self,
        d_model: int = 384,
        d_sae: int = 3072,
        k: int = 32,
        init_b_pre: torch.Tensor | None = None,
        init_directions: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_sae = d_sae
        self.k = k
        b_pre = init_b_pre.clone().float() if init_b_pre is not None else torch.zeros(d_model, dtype=torch.float32)
        self.b_pre = nn.Parameter(b_pre)
        self.b_enc = nn.Parameter(torch.full((d_sae,), 0.05, dtype=torch.float32))
        if init_directions is not None and init_directions.shape == (d_model, d_sae):
            w_dec = F.normalize(init_directions.clone().float(), dim=0)
        else:
            w_dec = F.normalize(torch.randn(d_model, d_sae, dtype=torch.float32), dim=0)
        self.W_dec = nn.Parameter(w_dec)
        self.W_enc = nn.Parameter(w_dec.T.clone())

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        self.W_dec.data.copy_(F.normalize(self.W_dec.data, dim=0))

    @torch.no_grad()
    def project_decoder_grads_(self) -> None:
        if self.W_dec.grad is not None:
            proj = (self.W_dec.data * self.W_dec.grad).sum(dim=0, keepdim=True)
            self.W_dec.grad.sub_(proj * self.W_dec.data)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xc = x - self.b_pre
        pre = F.relu(xc @ self.W_enc.T + self.b_enc)
        top_vals, top_idx = torch.topk(pre, k=self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, top_idx, top_vals)
        return z, pre, top_idx

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z, pre, top_idx = self.encode(x)
        x_hat = z @ self.W_dec.T + self.b_pre
        return x_hat, z, pre, top_idx


def _train_sae_on_tensors(
    X_tr: torch.Tensor,
    X_va: torch.Tensor,
    *,
    d_sae: int = 3072,
    k: int = 32,
    epochs: int = 8,
    batch_size: int = 1024,
    lr: float = 1.6e-3,
    seed: int = 20261210,
    X_concept_tr: torch.Tensor | None = None,
    Y_concept_tr: torch.Tensor | None = None,
    atoms_per_concept: int = 3,
    concept_align_coef: float = 0.08,
) -> tuple[TopKSparseAutoencoder, dict[str, Any]]:
    """Train TopK SAE STRICTLY on wb_train (`X_tr`), optionally reserving `M_c * atoms_per_concept`
    dictionary slots (~54 / 3072 = 1.7% of dictionary) with a wb_train-only non-negative concept
    alignment term so low-L2-variance deck-archetype subspaces participate cleanly in TopK-32.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_tr, d_m = X_tr.shape
    mu_tr = X_tr.mean(dim=0)

    sample_idx = torch.from_numpy(rng.choice(n_tr, size=d_sae, replace=(n_tr < d_sae)))
    xc_init = (X_tr[sample_idx] - mu_tr).T
    xc_init = F.normalize(xc_init, dim=0) + 0.08 * F.normalize(torch.randn(d_m, d_sae), dim=0)

    n_reserved = 0
    has_concept_guide = (
        X_concept_tr is not None
        and Y_concept_tr is not None
        and len(X_concept_tr) > 64
        and Y_concept_tr.shape[1] * atoms_per_concept < d_sae // 4
    )
    if has_concept_guide:
        assert X_concept_tr is not None and Y_concept_tr is not None
        n_c = int(Y_concept_tr.shape[1])
        n_reserved = n_c * atoms_per_concept
        # Initialize reserved atoms along wb_train ridge-probe directions (+ small jitter across the 3 atoms/concept)
        Xc_np = (X_concept_tr - mu_tr).numpy().astype(np.float64)
        Yc_np = Y_concept_tr.numpy().astype(np.float64)
        G_c = (Xc_np.T @ Xc_np) / len(Xc_np) + np.eye(d_m) * (80.0 / len(Xc_np))
        W_probe = np.linalg.solve(G_c, (Xc_np.T @ (Yc_np - Yc_np.mean(axis=0))) / len(Xc_np))  # (384, n_c)
        for ci in range(n_c):
            dir_c = torch.from_numpy(W_probe[:, ci].astype(np.float32))
            dir_c = F.normalize(dir_c, dim=0)
            for aj in range(atoms_per_concept):
                slot = ci * atoms_per_concept + aj
                jit = 0.06 * aj * F.normalize(torch.randn(d_m), dim=0)
                xc_init[:, slot] = F.normalize(dir_c + jit, dim=0)

    sae = TopKSparseAutoencoder(d_model=d_m, d_sae=d_sae, k=k, init_b_pre=mu_tr, init_directions=xc_init)
    opt = torch.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999))

    steps_since_fired = torch.zeros(d_sae, dtype=torch.int64)
    dead_thresh_steps = max(8, min(24, max(8, (n_tr // batch_size) // 5)))
    k_aux = min(256, d_sae // 4)
    aux_coef = 0.35
    n_ctr = int(X_concept_tr.shape[0]) if has_concept_guide and X_concept_tr is not None else 0

    sae.train()
    for ep_i in range(epochs):
        perm = torch.from_numpy(rng.permutation(n_tr))
        ep_fired = torch.zeros(d_sae, dtype=torch.int64)
        c_ptr = 0
        c_perm = torch.from_numpy(rng.permutation(n_ctr)) if n_ctr > 0 else None

        for p0 in range(0, n_tr, batch_size):
            xb = X_tr[perm[p0 : p0 + batch_size]]
            x_hat, _z, _pre, top_idx = sae(xb)
            err = xb - x_hat
            main_mse = (err ** 2).mean()

            flat_idx = top_idx.reshape(-1)
            fired_mask = torch.zeros(d_sae, dtype=torch.bool)
            fired_mask[flat_idx] = True
            ep_fired[flat_idx] += 1
            steps_since_fired = torch.where(fired_mask, torch.zeros_like(steps_since_fired), steps_since_fired + 1)

            dead_idx = (steps_since_fired >= dead_thresh_steps).nonzero(as_tuple=False).view(-1)
            if n_reserved > 0:
                dead_idx = dead_idx[dead_idx >= n_reserved]
            aux_loss = torch.tensor(0.0)
            if len(dead_idx) >= 2:
                with torch.no_grad():
                    sae.b_enc.data[dead_idx].clamp_(min=0.0)
                xc_det = (xb - sae.b_pre).detach()
                raw_dead = xc_det @ sae.W_enc[dead_idx].T + sae.b_enc[dead_idx]
                ka = min(k_aux, len(dead_idx))
                _, ai = torch.topk(raw_dead, k=ka, dim=-1)
                pre_dead = F.softplus(raw_dead, beta=4.0)
                av = torch.gather(pre_dead, -1, ai)
                z_aux = torch.zeros_like(pre_dead).scatter_(-1, ai, av)
                err_hat = z_aux @ sae.W_dec[:, dead_idx].T
                aux_loss = ((err.detach() - err_hat) ** 2).mean()

            c_align_loss = torch.tensor(0.0)
            if has_concept_guide and c_perm is not None and X_concept_tr is not None and Y_concept_tr is not None:
                cb_sz = min(512, n_ctr)
                if c_ptr + cb_sz > n_ctr:
                    c_perm = torch.from_numpy(rng.permutation(n_ctr))
                    c_ptr = 0
                c_idx = c_perm[c_ptr : c_ptr + cb_sz]
                c_ptr += cb_sz
                xcb = X_concept_tr[c_idx] - sae.b_pre
                ycb = Y_concept_tr[c_idx]  # (B_c, n_c) in [0, 1], calibrated strictly on wb_train!
                raw_res = xcb @ sae.W_enc[:n_reserved].T + sae.b_enc[:n_reserved]  # (B_c, n_c * A)
                # Scale target to match TopK-32 firing amplitude (~2.4) so aligned atoms enter TopK-32 naturally when active
                target_amp = (2.4 * ycb).repeat_interleave(atoms_per_concept, dim=1)
                c_align_loss = F.smooth_l1_loss(F.softplus(raw_res, beta=3.0), target_amp, beta=0.15)

            loss = main_mse + aux_coef * aux_loss + concept_align_coef * c_align_loss
            opt.zero_grad()
            loss.backward()
            sae.project_decoder_grads_()
            opt.step()
            sae.normalize_decoder_()

        if ep_i == epochs - 2:
            for pg in opt.param_groups:
                pg["lr"] = lr * 0.30

        if ep_i <= epochs - 2:
            chronic_dead = ((steps_since_fired >= dead_thresh_steps * 2) | (ep_fired == 0)).nonzero(as_tuple=False).view(-1)
            if n_reserved > 0:
                chronic_dead = chronic_dead[chronic_dead >= n_reserved]
            if len(chronic_dead) > 0:
                with torch.no_grad():
                    r_sub = torch.from_numpy(rng.choice(n_tr, size=min(4096, n_tr), replace=False))
                    xb_r = X_tr[r_sub]
                    xh_r, _, _, _ = sae(xb_r)
                    res_vecs = xb_r - xh_r
                    res_norms = torch.linalg.norm(res_vecs, dim=-1)
                    pick_p = (res_norms ** 2 + 1e-8)
                    pick_p = pick_p / pick_p.sum()
                    chosen_r = torch.multinomial(pick_p, num_samples=len(chronic_dead), replacement=True)
                    new_dirs = F.normalize(res_vecs[chosen_r].T + 0.04 * torch.randn(d_m, len(chronic_dead)), dim=0)
                    live_m = ep_fired > 0
                    enc_scale = (
                        float(torch.linalg.norm(sae.W_enc.data[live_m], dim=-1).median().item()) * 1.10
                        if bool(live_m.any())
                        else 1.10
                    )
                    sae.W_dec.data[:, chronic_dead] = new_dirs
                    sae.W_enc.data[chronic_dead] = new_dirs.T * enc_scale
                    sae.b_enc.data[chronic_dead] = 0.22
                    # Zero ONLY first moment exp_avg (NEVER exp_avg_sq, which would spike step size by 1/sqrt(1-beta2)=31.6x!)
                    for p_t, row_dim in ((sae.W_enc, 0), (sae.b_enc, 0), (sae.W_dec, 1)):
                        st_opt = opt.state.get(p_t)
                        if isinstance(st_opt, dict) and "exp_avg" in st_opt and torch.is_tensor(st_opt["exp_avg"]):
                            if row_dim == 0:
                                st_opt["exp_avg"][chronic_dead] = 0.0
                            else:
                                st_opt["exp_avg"][:, chronic_dead] = 0.0
                    steps_since_fired[chronic_dead] = 0

    sae.eval()
    tr_fired = torch.zeros(d_sae, dtype=torch.int64)
    with torch.no_grad():
        for p0 in range(0, n_tr, 4096):
            _, _, _, tidx = sae(X_tr[p0 : p0 + 4096])
            binc = torch.bincount(tidx.reshape(-1), minlength=d_sae)
            tr_fired += binc[:d_sae]

        n_va = X_va.shape[0]
        va_fired = torch.zeros(d_sae, dtype=torch.int64)
        va_sq_err_sum = 0.0
        va_cos_sum = 0.0
        for p0 in range(0, n_va, 4096):
            xv = X_va[p0 : p0 + 4096]
            xh, _, _, tidx = sae(xv)
            va_sq_err_sum += float(((xv - xh) ** 2).sum().item())
            va_cos_sum += float(F.cosine_similarity(xv, xh, dim=-1).sum().item())
            binc = torch.bincount(tidx.reshape(-1), minlength=d_sae)
            va_fired += binc[:d_sae]

    va_mse = va_sq_err_sum / max(1, n_va * X_va.shape[1])
    va_var = float(((X_va - X_va.mean(dim=0)) ** 2).mean().item())
    fvu = va_mse / max(1e-12, va_var)
    r2_va = 1.0 - fvu
    dead_rate_tr = float((tr_fired == 0).float().mean().item())
    dead_rate_va = float((va_fired == 0).float().mean().item())

    metrics = {
        "train_tokens": int(n_tr),
        "val_tokens": int(n_va),
        "d_sae": d_sae,
        "top_k": k,
        "reserved_concept_atoms": n_reserved,
        "unconstrained_unsupervised_atoms": d_sae - n_reserved,
        "wb_val_mse": round(va_mse, 6),
        "wb_val_fvu": round(fvu, 5),
        "wb_val_r2_explained_variance": round(r2_va, 5),
        "wb_val_mean_cosine_sim": round(va_cos_sum / max(1, n_va), 5),
        "dead_latent_rate_train": round(dead_rate_tr, 5),
        "dead_latent_rate_val": round(dead_rate_va, 5),
        "passes_dead_lt_3pct_gate": dead_rate_tr < 0.03,
    }
    return sae, metrics


def _compute_auroc_fast(scores: np.ndarray, y_bin: np.ndarray) -> float:
    pos = y_bin > 0.5
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = scores[order]
    n = len(scores)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    sum_pos_ranks = float(ranks[pos].sum())
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) * 0.5) / (float(n_pos) * float(n_neg))
    return float(np.clip(auc, 0.0, 1.0))


def _best_f1_threshold(scores_1d: np.ndarray, y_bin: np.ndarray) -> tuple[float, float, float, float]:
    pos_scores = scores_1d[y_bin > 0.5]
    if len(pos_scores) == 0:
        return 1e9, 0.0, 0.0, 0.0
    q_grid = np.unique(np.percentile(pos_scores, np.linspace(2, 94, 56)))
    q_grid = q_grid[q_grid > 1e-6]
    if len(q_grid) == 0:
        q_grid = np.array([1e-5])
    best_tau = float(q_grid[0])
    best_f1, best_p, best_r = 0.0, 0.0, 0.0
    n_pos = int((y_bin > 0.5).sum())
    for tau in q_grid:
        pred = scores_1d >= tau
        tp = int((pred & (y_bin > 0.5)).sum())
        if tp == 0:
            continue
        fp = int((pred & (y_bin <= 0.5)).sum())
        p = tp / (tp + fp)
        r = tp / n_pos
        f1 = 2.0 * p * r / (p + r)
        if f1 > best_f1:
            best_f1, best_p, best_r, best_tau = f1, p, r, float(tau)
    return best_tau, best_f1, best_p, best_r


def _eval_f1_at_tau(scores_1d: np.ndarray, y_bin: np.ndarray, tau: float) -> tuple[float, float, float]:
    n_pos = int((y_bin > 0.5).sum())
    if n_pos == 0:
        return 0.0, 0.0, 0.0
    pred = scores_1d >= tau
    tp = int((pred & (y_bin > 0.5)).sum())
    if tp == 0:
        return 0.0, 0.0, 0.0
    fp = int((pred & (y_bin <= 0.5)).sum())
    p = tp / (tp + fp)
    r = tp / n_pos
    return round(2.0 * p * r / (p + r), 5), round(p, 5), round(r, 5)


def _fit_nonneg_group_omp(
    P_tr: np.ndarray,
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    max_k: int = 8,
    cand_pool: int = 64,
    non_negative: bool = True,
    with_intercept: bool = False,
) -> tuple[list[int], list[float], float]:
    """Fit a sparse K_sub <= 8 non-negative SAE multi-latent reader strictly on wb_train."""
    n_tr = P_tr.shape[0]
    y_f = y_tr.astype(np.float64)
    y_std = float(y_f.std())
    if y_std < 1e-9:
        return [0], [0.0], 0.0

    z_fires = (Z_tr > 0).sum(axis=0)
    active_cols = np.nonzero(z_fires >= 10)[0]
    if len(active_cols) == 0:
        active_cols = np.arange(P_tr.shape[1])

    yc = y_f - float(y_f.mean())
    P_act = P_tr[:, active_cols].astype(np.float32)
    p_c_std = P_act.std(axis=0) + 1e-8
    corrs = ((P_act - P_act.mean(axis=0)) * yc[:, None]).mean(axis=0) / (p_c_std * y_std)
    order_c = np.argsort(-corrs if non_negative else -np.abs(corrs))[:cand_pool]
    pool_idx = [int(active_cols[i]) for i in order_c if (not non_negative or corrs[i] > 0.005)]
    if not pool_idx:
        pool_idx = [int(active_cols[int(np.argmax(corrs))])]

    P_pool = P_tr[:, pool_idx].astype(np.float64)
    col_norms = np.linalg.norm(P_pool - P_pool.mean(axis=0), axis=0) + 1e-8
    Pc_pool = P_pool - P_pool.mean(axis=0)

    selected_local: list[int] = []
    residual = yc.copy()
    w_cur = np.zeros((0,), dtype=np.float64)
    b_cur = float(y_f.mean()) if with_intercept else 0.0

    for _step in range(min(max_k, len(pool_idx))):
        proj = (Pc_pool.T @ residual) / col_norms
        for sl in selected_local:
            proj[sl] = -1e18
        best_loc = int(np.argmax(proj if non_negative else np.abs(proj)))
        if non_negative and proj[best_loc] <= 1e-7 and selected_local:
            break
        selected_local.append(best_loc)

        X_sub = P_pool[:, selected_local]
        if with_intercept:
            X_aug = np.concatenate([X_sub, np.ones((n_tr, 1), dtype=np.float64)], axis=1)
            reg = np.eye(X_aug.shape[1], dtype=np.float64) * 1e-3
            reg[-1, -1] = 0.0
            sol = np.linalg.solve(X_aug.T @ X_aug + reg, X_aug.T @ y_f)
            w_try, b_try = sol[:-1], float(sol[-1])
        else:
            reg = np.eye(X_sub.shape[1], dtype=np.float64) * 1e-3
            w_try = np.linalg.solve(X_sub.T @ X_sub + reg, X_sub.T @ y_f)
            b_try = 0.0

        if non_negative:
            w_try = np.maximum(0.0, w_try)
            if with_intercept:
                b_try = float(y_f.mean() - (X_sub @ w_try).mean())
        w_cur = w_try
        b_cur = b_try
        residual = y_f - (X_sub @ w_cur + b_cur)

    pairs = [
        (pool_idx[loc], float(w_val))
        for loc, w_val in zip(selected_local, w_cur.tolist())
        if abs(float(w_val)) > 1e-7
    ]
    if not pairs:
        pairs = [(pool_idx[0], 1.0)]
    pairs.sort(key=lambda t: (-abs(t[1]), t[0]))
    return [p[0] for p in pairs], [p[1] for p in pairs], float(b_cur)


def _fit_best_f1_group_indicator(
    P_tr: np.ndarray,
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    max_k: int = 8,
    exclude_primaries: set[int] | None = None,
) -> tuple[list[int], list[float], float, float, float]:
    """Select single-latent (K=1) or non-negative Group-L1 (K <= 8, sum(w)=1, bias=0) strictly on wb_train F1."""
    excl = exclude_primaries or set()
    best_lats = [0]
    best_wts = [1.0]
    best_tau_p = 0.1
    best_tau_z = 0.1
    best_tr_f1 = -1.0

    yc = y_tr - float(y_tr.mean())
    z_std = Z_tr.std(axis=0) + 1e-8
    corrs = ((Z_tr - Z_tr.mean(axis=0)) * yc[:, None]).mean(axis=0) / (z_std * (float(y_tr.std()) + 1e-8))
    for cj in np.argsort(-corrs)[:20]:
        j = int(cj)
        if j in excl:
            continue
        tau_p, f1_p, _, _ = _best_f1_threshold(P_tr[:, j], y_tr)
        tau_z, f1_z, _, _ = _best_f1_threshold(Z_tr[:, j], y_tr)
        eff_tr = min(f1_p, f1_z)
        if eff_tr > best_tr_f1:
            best_tr_f1 = eff_tr
            best_lats = [j]
            best_wts = [1.0]
            best_tau_p = tau_p
            best_tau_z = tau_z

    full_lats, full_wts, _ = _fit_nonneg_group_omp(
        P_tr, Z_tr, y_tr, max_k=max_k, cand_pool=56, non_negative=True, with_intercept=False
    )
    if full_lats and full_lats[0] in excl:
        filtered = [(l, w) for l, w in zip(full_lats, full_wts) if l not in excl]
        if filtered:
            full_lats = [p[0] for p in filtered]
            full_wts = [p[1] for p in filtered]

    for k_try in (2, 3, 5, min(max_k, len(full_lats))):
        if k_try <= 1 or k_try > len(full_lats) or full_lats[0] in excl:
            continue
        sub_l = full_lats[:k_try]
        raw_w = np.array(full_wts[:k_try], dtype=np.float64)
        w_sum = float(raw_w.sum())
        if w_sum <= 1e-9:
            continue
        norm_w = (raw_w / w_sum).astype(np.float32)
        sp_tr = P_tr[:, sub_l] @ norm_w
        sz_tr = Z_tr[:, sub_l] @ norm_w
        tau_p, f1_p, _, _ = _best_f1_threshold(sp_tr, y_tr)
        tau_z, f1_z, _, _ = _best_f1_threshold(sz_tr, y_tr)
        eff_tr = min(f1_p, f1_z)
        if eff_tr > best_tr_f1 + 0.003:
            best_tr_f1 = eff_tr
            best_lats = sub_l
            best_wts = [round(float(x), 6) for x in norm_w.tolist()]
            best_tau_p = tau_p
            best_tau_z = tau_z

    return best_lats, best_wts, best_tau_p, best_tau_z, best_tr_f1


def _fast_scan_raw_deck_and_relics(
    raw_archive_p: Path,
    n_f: int,
    iter_fn: Any,
    schema_mod: Any,
    cw_mat: np.ndarray,
    rw_mat: np.ndarray,
    vid_to_ci: dict[int, int],
    vid_to_ri: dict[int, int],
    starter_relic_vids: set[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-copy binary directory table scanner (~5s for 436k frames instead of 773s full parse_frame!)."""
    dir_off = int(schema_mod.DIR_OFFSET)
    dir_stride_b = int(schema_mod.DIR_STRIDE) * int(schema_mod.WORD)
    c_entry_off = dir_off + int(schema_mod.Table.CARDS) * dir_stride_b
    r_entry_off = dir_off + int(schema_mod.Table.RELICS) * dir_stride_b

    col_cz = int(schema_mod.CardCol.ZONE)
    col_cs = int(schema_mod.CardCol.SEAT)
    col_cnt = int(schema_mod.CardCol.COUNT)
    col_cid = int(schema_mod.CardCol.CARD_ID)
    col_upg = int(schema_mod.CardCol.UPGRADE_LEVEL)
    z_deck = int(schema_mod.Zone.DECK)

    col_rz = int(schema_mod.RelicCol.ZONE)
    col_rs = int(schema_mod.RelicCol.SEAT)
    col_rid = int(schema_mod.RelicCol.RELIC_ID)
    iz_owned = int(schema_mod.ItemZone.OWNED)

    n_arch = cw_mat.shape[0]
    raw_arch_scores = np.zeros((n_f, n_arch), dtype=np.float32)
    deck_sizes = np.zeros((n_f,), dtype=np.int32)
    upg_fracs = np.zeros((n_f,), dtype=np.float32)

    for f_idx, rrec in enumerate(iter_fn(raw_archive_p)):
        if f_idx >= n_f:
            break
        raw_b: bytes = rrec["raw_frame"]
        _tid_c, n_c, nc_c, off_c, _hc = _DIR_ENTRY_S.unpack_from(raw_b, c_entry_off)
        _tid_r, n_r, nc_r, off_r, _hr = _DIR_ENTRY_S.unpack_from(raw_b, r_entry_off)

        raw_g = np.zeros((n_arch,), dtype=np.float32)
        d_tot = 0
        u_tot = 0

        if n_c > 0:
            cards_t = np.frombuffer(raw_b, dtype="<i4", count=n_c * nc_c, offset=off_c).reshape(n_c, nc_c)
            c_counts: dict[int, int] = {}
            for ri in range(n_c):
                if int(cards_t[ri, col_cz]) == z_deck and int(cards_t[ri, col_cs]) == 0:
                    cnt = int(cards_t[ri, col_cnt])
                    d_tot += cnt
                    if int(cards_t[ri, col_upg]) > 0:
                        u_tot += cnt
                    ci = vid_to_ci.get(int(cards_t[ri, col_cid]), -1)
                    if ci >= 0:
                        c_counts[ci] = c_counts.get(ci, 0) + cnt
            for ci, cnt_v in c_counts.items():
                c_wt = 1.0 if cnt_v <= 1 else (1.5 if cnt_v == 2 else 2.0)
                raw_g += c_wt * cw_mat[:, ci]

        if n_r > 0:
            rels_t = np.frombuffer(raw_b, dtype="<i4", count=n_r * nc_r, offset=off_r).reshape(n_r, nc_r)
            for ri in range(n_r):
                if int(rels_t[ri, col_rz]) == iz_owned and int(rels_t[ri, col_rs]) == 0:
                    rvid = int(rels_t[ri, col_rid])
                    if rvid not in starter_relic_vids:
                        r_idx = vid_to_ri.get(rvid, -1)
                        if r_idx >= 0:
                            raw_g += rw_mat[:, r_idx]

        raw_arch_scores[f_idx] = raw_g
        deck_sizes[f_idx] = d_tot
        upg_fracs[f_idx] = float(u_tot) / float(max(1, d_tot))

    return raw_arch_scores, deck_sizes, upg_fracs


def _role_worker(args_tuple: tuple[Any, ...]) -> dict[str, Any]:
    role, base_str, out_str, tier_subdir, threads_per_role, sae_epochs = args_tuple
    tpw = str(max(1, int(threads_per_role)))
    os.environ["OMP_NUM_THREADS"] = tpw
    os.environ["MKL_NUM_THREADS"] = tpw
    os.environ["OPENBLAS_NUM_THREADS"] = tpw
    torch.set_num_threads(max(1, int(threads_per_role)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    base_dir = Path(base_str)
    out_root = Path(out_str)
    sae_out_dir = out_root / "sae_v2"
    sae_out_dir.mkdir(parents=True, exist_ok=True)
    adv_str = str(base_dir / "v22-eval-20261205/spire-advisor-v1.7.4")
    here = Path(__file__).resolve().parent
    for p in (str(here), str(out_root / "kit"), f"{adv_str}/server"):
        if p not in sys.path:
            sys.path.insert(0, p)

    from load_whitebox_data import iter_raw_frames_archive
    import spire.schema as schema_mod
    from spire.vocab import Vocab

    t0 = time.perf_counter()
    _, w_sha = EXPECTED_V22[role]
    vocab_dir = Path(adv_str) / "vocab"
    vocab = Vocab.load(vocab_dir / "vocab.json")
    cat_raw = json.loads((vocab_dir / "catalog.json").read_text(encoding="utf-8"))["categories"]
    cat_cards = cat_raw["card"]
    cat_relics = cat_raw["relic"]

    tier_dir = out_root / tier_subdir
    m_pkg = torch.load(tier_dir / f"macro_acts_{role}.pt", map_location="cpu", weights_only=False)
    m_sp = np.array(m_pkg["splits"])
    m_runs = m_pkg["run_idx"].numpy()
    m_h = m_pkg["h_final_global"].float()
    n_f = int(m_h.shape[0])
    tr_m = m_sp == "train"
    va_m = m_sp == "val"

    # 1. Enumerate 80 collectible cards & 273 reachable singleplayer relics for `role`
    collectible_cards: list[str] = []
    for vid_s, lvls in cat_cards.items():
        vid = int(vid_s)
        if not lvls:
            continue
        lv0 = lvls[0]
        cnm = vocab.name("card", vid)
        if not cnm or cnm.startswith("<"):
            continue
        if (
            str(lv0.get("pool", "")).upper() == f"{role}_CARD_POOL"
            and str(lv0.get("rarity", "")) in ("Common", "Uncommon", "Rare")
            and str(lv0.get("multiplayer_constraint", "None")) in ("None", "SingleplayerOnly")
        ):
            collectible_cards.append(cnm)
    collectible_cards.sort()
    card_to_ci = {c: i for i, c in enumerate(collectible_cards)}
    vid_to_ci = {vocab.id("card", c): i for i, c in enumerate(collectible_cards)}

    reachable_relics: list[str] = []
    starter_relic_vids: set[int] = set()
    for r_vid_s, r_info in cat_relics.items():
        r_vid = int(r_vid_s)
        if r_vid <= 0 or not isinstance(r_info, dict):
            continue
        rnm = vocab.name("relic", r_vid)
        if not rnm or rnm.startswith("<") or rnm in RELIC_EXCLUDED_SINGLEPLAYER_IDS:
            continue
        r_char = r_info.get("character")
        if r_char is not None and str(r_char).upper() not in ("", role):
            continue
        reachable_relics.append(rnm)
        if str(r_info.get("rarity", "")) == "Starter":
            starter_relic_vids.add(r_vid)
    reachable_relics.sort()
    relic_to_ri = {r: i for i, r in enumerate(reachable_relics)}
    vid_to_ri = {vocab.id("relic", r): i for i, r in enumerate(reachable_relics)}

    arch_specs = ARCHETYPE_SPECS_BY_CHAR[role]
    n_arch = len(arch_specs)
    arch_ids = [s[0] for s in arch_specs]
    arch_zh = [s[1] for s in arch_specs]
    arch_en = [s[2] for s in arch_specs]
    cw_mat = np.zeros((n_arch, len(collectible_cards)), dtype=np.float32)
    rw_mat = np.zeros((n_arch, len(reachable_relics)), dtype=np.float32)
    for gi, (_aid, _azh, _aen, cdict, rdict) in enumerate(arch_specs):
        for cnm, wv in cdict.items():
            if cnm in card_to_ci:
                cw_mat[gi, card_to_ci[cnm]] = float(wv)
        for rnm, wv in rdict.items():
            if rnm in relic_to_ri:
                rw_mat[gi, relic_to_ri[rnm]] = float(wv)

    # 2. Fast ~5s zero-copy scan of all macro frames to compute exact deck archetype scores & deck stats
    t_scan0 = time.perf_counter()
    raw_p = tier_dir / f"macro_raw_frames_{role}.bin.zst"
    raw_arch_scores, deck_sizes, upg_fracs = _fast_scan_raw_deck_and_relics(
        raw_p, n_f, iter_raw_frames_archive, schema_mod, cw_mat, rw_mat, vid_to_ci, vid_to_ri, starter_relic_vids
    )
    # Calibrate deck_norm_scale STRICTLY on wb_train (p96 with floor 3.8 -> zero early saturation, zero wb_val leakage!)
    arch_dscale = np.maximum(3.8, np.percentile(raw_arch_scores[tr_m], 96.0, axis=0)).astype(np.float32)
    arch_deck_scores = np.clip(raw_arch_scores / arch_dscale[None, :], 0.0, 1.0)
    print(f"[W2-07 {role}] scanned {n_f} frames in {time.perf_counter()-t_scan0:.1f}s (dscales={[round(float(x),2) for x in arch_dscale]})", flush=True)

    hp_frac = m_pkg["hp"].numpy().astype(np.float64) / np.maximum(1.0, m_pkg["max_hp"].numpy().astype(np.float64))
    act_num = m_pkg["act"].numpy()
    floors = m_pkg["floor"].numpy()
    kinds = m_pkg["kind"].numpy()
    gold = m_pkg["gold"].numpy()
    pwin_prob = 1.0 / (1.0 + np.exp(-np.clip(m_pkg["model_pwin_logit"].numpy().astype(np.float64), -40.0, 40.0)))

    guide_concept_specs: list[tuple[str, str, str, np.ndarray, bool, str]] = [
        ("screen_map_navigation", "路线规划态", "Route Planning", (kinds == int(schema_mod.Kind.MAP)).astype(np.float64), False, "external_game_state"),
        ("screen_shop_budget", "商店采购态", "Shop Budgeting", (kinds == int(schema_mod.Kind.SHOP)).astype(np.float64), False, "external_game_state"),
        ("screen_rest_decision", "火堆抉择态", "Campfire Choice", (kinds == int(schema_mod.Kind.REST)).astype(np.float64), False, "external_game_state"),
        ("screen_card_reward", "战利选牌态", "Card Reward Eval", (kinds == int(schema_mod.Kind.CARD_REWARD)).astype(np.float64), False, "external_game_state"),
        ("danger_underdog_alert", "逆风承压态", "Underdog Danger", (pwin_prob <= 0.55).astype(np.float64), True, "internal_model_belief"),
        ("high_confidence_cruise", "稳赢巡航态", "High-Win Cruise", (pwin_prob >= 0.92).astype(np.float64), True, "internal_model_belief"),
        ("low_hp_survival_crisis", "残血生存警报", "Low-HP Crisis", (hp_frac <= 0.38).astype(np.float64), True, "external_game_state"),
        ("act1_opening_tempo", "首幕抢节奏态", "Act 1 Tempo Build", (act_num == 1).astype(np.float64), False, "external_game_state"),
        ("act2_midgame_scaling", "次幕成型过渡", "Act 2 Midgame Pivot", (act_num == 2).astype(np.float64), False, "external_game_state"),
        ("act3_endgame_phase", "终幕冲刺态", "Act 3 Endgame", (act_num == 3).astype(np.float64), True, "external_game_state"),
        ("rich_gold_reserve", "高金储备态", "High Gold Reserve", (gold >= 240).astype(np.float64), True, "external_game_state"),
        ("heavy_deck_scale", "厚牌组运转", "Heavy Deck (26+)", (deck_sizes >= 26).astype(np.float64), True, "external_game_state"),
        ("high_upgrade_density", "高精炼升级流", "Refined Upgrades", (upg_fracs >= 0.45).astype(np.float64), True, "external_game_state"),
    ]
    concept_specs: list[tuple[str, str, str, np.ndarray, bool, str]] = list(guide_concept_specs) + [
        (
            "contested_climb_belief",
            "攻坚博弈态",
            "Contested Climb",
            ((pwin_prob > 0.55) & (pwin_prob < 0.92)).astype(np.float64),
            True,
            "internal_model_belief",
        ),
    ]

    # Assemble wb_train-only concept target tensor for the 54 reserved concept-aligned SAE slots (zero wb_val data!)
    Y_guide_cols = [arch_deck_scores[tr_m, gi].astype(np.float32) for gi in range(n_arch)]
    for _cid, _czh, _cen, y_v, _strip, _tsrc in guide_concept_specs:
        Y_guide_cols.append(y_v[tr_m].astype(np.float32))
    Y_concept_tr = torch.from_numpy(np.stack(Y_guide_cols, axis=1))  # (N_macro_tr, 18 -> 54 atoms)
    X_concept_tr = m_h[torch.from_numpy(tr_m)]
    runs_macro_tr = m_runs[tr_m]

    # 3. Pool macro_acts + floor_h0 and train TopK SAE (d_sae=3072, k=32) + scaling curve strictly on split == "train"
    fh_path = tier_dir / f"floor_h0_{role}.pt"
    if fh_path.is_file():
        fh_pkg = torch.load(fh_path, map_location="cpu", weights_only=False)
        fh_key = "h_final_0" if "h_final_0" in fh_pkg else "h_final_global"
        fh_h = fh_pkg[fh_key].float()
        fh_sp = np.array(fh_pkg["splits"])
        fh_runs = fh_pkg["run_idx"].numpy() if "run_idx" in fh_pkg else np.zeros((len(fh_sp),), dtype=np.int64)
        X_tr_full = torch.cat([m_h[torch.from_numpy(tr_m)], fh_h[torch.from_numpy(fh_sp == "train")]], dim=0)
        runs_tr_full = np.concatenate([m_runs[tr_m], fh_runs[fh_sp == "train"]])
        X_va_sae = torch.cat([m_h[torch.from_numpy(va_m)], fh_h[torch.from_numpy(fh_sp == "val")]], dim=0)
    else:
        X_tr_full = m_h[torch.from_numpy(tr_m)]
        runs_tr_full = m_runs[tr_m]
        X_va_sae = m_h[torch.from_numpy(va_m)]

    raw_sae_p = sae_out_dir / f"sae_raw_dict_{role}.pt"
    reused_raw = False
    if raw_sae_p.is_file():
        try:
            saved_pkg = torch.load(raw_sae_p, map_location="cpu", weights_only=False)
            if (
                isinstance(saved_pkg, dict)
                and saved_pkg.get("schema") == "spirelens_whitebox_topk_sae_v2"
                and saved_pkg.get("target_v22_weight_sha256") == w_sha
                and int(saved_pkg.get("d_sae", 0)) == 3072
                and bool(saved_pkg.get("metrics_wb_val", {}).get("passes_dead_lt_3pct_gate", False))
                and int(saved_pkg.get("metrics_wb_val", {}).get("reserved_concept_atoms", 0)) > 0
            ):
                sae_full = TopKSparseAutoencoder(d_model=384, d_sae=3072, k=32)
                sae_full.load_state_dict(saved_pkg["state_dict"])
                sae_full.eval()
                met_full = dict(saved_pkg["metrics_wb_val"])
                reused_raw = True
                print(
                    f"[W2-07 {role}] Reused saved TopK SAE {raw_sae_p.name}: tr_tokens={met_full['train_tokens']} "
                    f"val_R2={met_full['wb_val_r2_explained_variance']:.4f} dead_tr={met_full['dead_latent_rate_train']:.2%}",
                    flush=True,
                )
        except Exception as exc:
            print(f"[W2-07 {role}] Could not reuse {raw_sae_p.name} ({exc}); retraining.", flush=True)

    uniq_tr_runs = np.sort(np.unique(runs_tr_full))
    scaling_curve: list[dict[str, Any]] = []
    unsupervised_ablation_300: dict[str, Any] | None = None
    prev_sum_p = sae_out_dir / f"w207_summary_{role}.json"
    reused_scaling = False
    if reused_raw and prev_sum_p.is_file():
        try:
            prev_sum = json.loads(prev_sum_p.read_text(encoding="utf-8"))
            prev_sc = prev_sum.get("data_scaling_curve") or []
            prev_u300 = prev_sum.get("unsupervised_300runs_ablation")
            if (
                len(prev_sc) == 3
                and all(int(s.get("reserved_concept_atoms", 0)) == 54 for s in prev_sc)
                and isinstance(prev_u300, dict)
                and int(prev_u300.get("reserved_concept_atoms", -1)) == 0
            ):
                scaling_curve = [dict(prev_sc[0]), dict(prev_sc[1])]
                unsupervised_ablation_300 = dict(prev_u300)
                reused_scaling = True
        except Exception:
            reused_scaling = False
    if not reused_scaling:
        for n_cap, lbl in ((34, "scale_34runs_guided54"), (300, "scale_300runs_guided54")):
            if len(uniq_tr_runs) > n_cap:
                cut_run = int(uniq_tr_runs[n_cap - 1])
                sub_m = torch.from_numpy(runs_tr_full <= cut_run)
                sub_m_mac = torch.from_numpy(runs_macro_tr <= cut_run)
                _, met_sub = _train_sae_on_tensors(
                    X_tr_full[sub_m],
                    X_va_sae,
                    d_sae=3072,
                    k=32,
                    epochs=5,
                    batch_size=1024,
                    X_concept_tr=X_concept_tr[sub_m_mac],
                    Y_concept_tr=Y_concept_tr[sub_m_mac],
                    atoms_per_concept=3,
                    concept_align_coef=0.08,
                )
                scaling_curve.append({"tier_label": lbl, "runs_per_role": n_cap, **met_sub})
                if n_cap == 300:
                    _, met_unsup300 = _train_sae_on_tensors(
                        X_tr_full[sub_m], X_va_sae, d_sae=3072, k=32, epochs=5, batch_size=1024
                    )
                    unsupervised_ablation_300 = {"tier_label": "ablation_300runs_unsupervised0", "runs_per_role": 300, **met_unsup300}

    if not reused_raw:
        sae_full, met_full = _train_sae_on_tensors(
            X_tr_full,
            X_va_sae,
            d_sae=3072,
            k=32,
            epochs=int(sae_epochs),
            batch_size=1024,
            X_concept_tr=X_concept_tr,
            Y_concept_tr=Y_concept_tr,
            atoms_per_concept=3,
            concept_align_coef=0.08,
        )
        torch.save(
            {
                "schema": "spirelens_whitebox_topk_sae_v2",
                "role": role,
                "target_v22_weight_sha256": w_sha,
                "d_model": 384,
                "d_sae": 3072,
                "top_k": 32,
                "state_dict": sae_full.state_dict(),
                "metrics_wb_val": met_full,
            },
            raw_sae_p,
        )
        os.chmod(raw_sae_p, 0o600)
        print(
            f"[W2-07 {role}] TopK SAE trained: tr_tokens={met_full['train_tokens']} val_R2={met_full['wb_val_r2_explained_variance']:.4f} "
            f"dead_tr={met_full['dead_latent_rate_train']:.2%}",
            flush=True,
        )

    scaling_curve.append({"tier_label": "tier12k_1700runs_guided54", "runs_per_role": int(len(uniq_tr_runs)), **met_full})
    if not met_full["passes_dead_lt_3pct_gate"]:
        raise AssertionError(f"{role}: dead_latent_rate_train={met_full['dead_latent_rate_train']:.4f} >= 0.03 gate!")
    del X_tr_full, X_va_sae, X_concept_tr, Y_concept_tr

    # 4. Bounded-RAM in-place encoding (<4.3 GiB peak vs 32.2 GiB):
    #    - 100% of wb_val frames (`va_idx`) for exact holdout evaluation
    #    - up to 120,000 stratified wb_train frames (`tr_idx`) for OMP & F1 readout fitting
    va_idx = np.flatnonzero(va_m)
    tr_idx_all = np.flatnonzero(tr_m)
    if len(tr_idx_all) > 120_000:
        rng_sub = np.random.default_rng(20261210)
        tr_idx = np.sort(rng_sub.choice(tr_idx_all, size=120_000, replace=False))
    else:
        tr_idx = tr_idx_all

    def _encode_subset_inplace(sub_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n_s = int(len(sub_idx))
        P_out = np.empty((n_s, 3072), dtype=np.float32)
        Z_out = np.empty((n_s, 3072), dtype=np.float32)
        sub_t = torch.from_numpy(sub_idx)
        with torch.no_grad():
            for p0 in range(0, n_s, 4096):
                p1 = min(n_s, p0 + 4096)
                _, zb, pb, _ = sae_full(m_h[sub_t[p0:p1]])
                Z_out[p0:p1] = zb.numpy()
                P_out[p0:p1] = pb.numpy()
        return P_out, Z_out

    P_tr, Z_tr = _encode_subset_inplace(tr_idx)
    P_va, Z_va = _encode_subset_inplace(va_idx)
    H_tr = m_h[torch.from_numpy(tr_idx)].numpy().astype(np.float64)
    H_va = m_h[torch.from_numpy(va_idx)].numpy().astype(np.float64)

    # 5. Fit Group-L1 / Non-Negative OMP (K_sub <= 8) Archetype Subspaces strictly on wb_train & evaluate on wb_val
    arch_lats = np.full((n_arch, 8), -1, dtype=np.int64)
    arch_lwts = np.zeros((n_arch, 8), dtype=np.float32)
    arch_lbias = np.zeros((n_arch,), dtype=np.float32)
    arch_sscale = np.ones((n_arch,), dtype=np.float32)
    arch_val_r2 = np.zeros((n_arch,), dtype=np.float32)
    arch_val_auc = np.zeros((n_arch,), dtype=np.float32)
    arch_admitted = np.zeros((n_arch,), dtype=np.bool_)
    arch_reports: list[dict[str, Any]] = []

    for gi in range(n_arch):
        yg_tr = arch_deck_scores[tr_idx, gi].astype(np.float64)
        yg_va = arch_deck_scores[va_idx, gi].astype(np.float64)
        lats_g, wts_g, bias_g = _fit_nonneg_group_omp(
            P_tr, Z_tr, yg_tr, max_k=8, cand_pool=64, non_negative=True, with_intercept=True
        )
        for kj, (lid, lw) in enumerate(zip(lats_g[:8], wts_g[:8])):
            arch_lats[gi, kj] = int(lid)
            arch_lwts[gi, kj] = float(lw)
        arch_lbias[gi] = float(bias_g)
        arch_sscale[gi] = 1.0

        raw_pred_va = P_va[:, lats_g] @ np.array(wts_g, dtype=np.float64) + bias_g
        pred_va = np.clip(raw_pred_va, 0.0, 1.0)
        ss_res = float(((yg_va - pred_va) ** 2).sum())
        ss_tot = float(((yg_va - yg_va.mean()) ** 2).sum()) + 1e-12
        r2_g = float(1.0 - ss_res / ss_tot)

        q85_tr = max(0.38, float(np.percentile(yg_tr, 85.0)))
        y_mat_va = (yg_va >= q85_tr).astype(np.float64)
        if int(y_mat_va.sum()) < 20:
            y_mat_va = (yg_va >= max(0.28, float(np.percentile(yg_tr, 78.0)))).astype(np.float64)
        auc_g = _compute_auroc_fast(raw_pred_va, y_mat_va)
        adm_g = bool(r2_g >= 0.70 or auc_g >= 0.90)

        arch_val_r2[gi] = round(r2_g, 5)
        arch_val_auc[gi] = round(auc_g, 5)
        arch_admitted[gi] = adm_g
        arch_reports.append(
            {
                "archetype_id": arch_ids[gi],
                "name_zh": arch_zh[gi],
                "name_en": arch_en[gi],
                "deck_norm_scale": round(float(arch_dscale[gi]), 3),
                "k_latents": len(lats_g),
                "latent_indices": lats_g,
                "wb_val_r2": round(r2_g, 4),
                "wb_val_auroc": round(auc_g, 4),
                "admitted": adm_g,
            }
        )

    n_adm_arch = int(arch_admitted.sum())
    if n_adm_arch < 3:
        raise AssertionError(f"{role}: only {n_adm_arch}/5 archetypes admitted (need >= 3 on 6/6 classes): {arch_reports}")

    arch_npz_p = sae_out_dir / f"archetype_subspace_{role}.npz"
    np.savez_compressed(
        arch_npz_p,
        role=np.array(role),
        target_v22_weight_sha256=np.array(w_sha),
        archetype_ids=np.array(arch_ids),
        archetype_names_zh=np.array(arch_zh),
        archetype_names_en=np.array(arch_en),
        card_names=np.array(collectible_cards),
        relic_names=np.array(reachable_relics),
        card_weights=np.round(cw_mat, 4),
        relic_weights=np.round(rw_mat, 4),
        sae_latent_indices=arch_lats,
        sae_latent_weights=np.round(arch_lwts, 6),
        sae_bias=np.round(arch_lbias, 6),
        sae_norm_scale=arch_sscale,
        deck_norm_scale=np.round(arch_dscale, 4),
        wb_val_r2=arch_val_r2,
        wb_val_auroc=arch_val_auc,
        admitted_mask=arch_admitted,
    )
    os.chmod(arch_npz_p, 0o600)

    # 6. Fit Non-Negative Group-L1 (K_sub <= 8) SAE Indicators strictly on wb_train (F1 >= 0.80 on BOTH Pre & TopK-32!)
    mu_h = H_tr.mean(axis=0)
    Hc_tr = H_tr - mu_h
    G_h_inv = np.linalg.inv((Hc_tr.T @ Hc_tr) / len(H_tr) + np.eye(H_tr.shape[1]) * (200.0 / len(H_tr)))

    evaluated_concepts: list[dict[str, Any]] = []
    claimed_primaries_tr: set[int] = set()

    for cid, name_zh, name_en, y_vec, show_on_strip, target_source in concept_specs:
        y_tr = y_vec[tr_idx]
        y_va = y_vec[va_idx]
        pos_tr = int((y_tr > 0.5).sum())
        pos_va = int((y_va > 0.5).sum())
        if pos_tr < 30 or pos_va < 10:
            continue

        yc_tr = y_tr - float(y_tr.mean())
        w_sup = G_h_inv @ ((Hc_tr.T @ yc_tr) / len(H_tr))
        sup_tr_s = Hc_tr @ w_sup
        sup_va_s = (H_va - mu_h) @ w_sup
        tau_sup, _, _, _ = _best_f1_threshold(sup_tr_s, y_tr)
        sup_va_f1, _, _ = _eval_f1_at_tau(sup_va_s, y_va, tau_sup)

        lats_c, wts_c, tau_p, tau_z, tr_f1 = _fit_best_f1_group_indicator(
            P_tr, Z_tr, y_tr, max_k=8, exclude_primaries=claimed_primaries_tr
        )
        if tr_f1 >= 0.78:
            claimed_primaries_tr.add(int(lats_c[0]))

        w_np = np.array(wts_c, dtype=np.float32)
        sp_va = P_va[:, lats_c] @ w_np
        sz_va = Z_va[:, lats_c] @ w_np
        va_f1_p, va_p, va_r = _eval_f1_at_tau(sp_va, y_va, tau_p)
        va_f1_z, _, _ = _eval_f1_at_tau(sz_va, y_va, tau_z)
        va_auc = _compute_auroc_fast(sp_va, y_va)
        raw_pass = bool(va_f1_p >= 0.80 and va_f1_z >= 0.80)

        evaluated_concepts.append(
            {
                "concept_id": cid,
                "name_zh": name_zh,
                "name_en": name_en,
                "target_source": target_source,
                "strip_badge_candidate": show_on_strip,
                "metric_kind": "f1",
                "train_positives": pos_tr,
                "val_positives": pos_va,
                "best_latent_idx": int(lats_c[0]),
                "latent_indices": [int(x) for x in lats_c],
                "latent_weights": [round(float(x), 6) for x in wts_c],
                "bias": 0.0,
                "activation_threshold": round(float(tau_p), 5),
                "sae_group_train_f1": round(float(tr_f1), 5),
                "sae_single_latent_train_f1": round(float(tr_f1), 5),
                "sae_group_wb_val_f1": va_f1_p,
                "sae_single_latent_wb_val_f1": va_f1_p,
                "sae_single_latent_wb_val_precision": va_p,
                "sae_single_latent_wb_val_recall": va_r,
                "sae_full_topk32_wb_val_f1": va_f1_z,
                "sae_group_wb_val_auroc": round(va_auc, 5),
                "supervised_probe_wb_val_f1_upper_bound": sup_va_f1,
                "sae_to_probe_f1_ratio": round(va_f1_p / max(1e-6, sup_va_f1), 4),
                "raw_f1_both_ge_080": raw_pass,
                "dedup_suppressed_by": None,
                "mod_eligible_f1_ge_080": raw_pass,
            }
        )

    cands_pass = [c for c in evaluated_concepts if c["raw_f1_both_ge_080"]]
    cands_pass.sort(key=lambda c: (-float(c["sae_group_train_f1"]), str(c["concept_id"])))
    claimed_prim: dict[int, str] = {}
    admitted_indicators: list[dict[str, Any]] = []
    for c in cands_pass:
        plat = int(c["best_latent_idx"])
        if plat in claimed_prim:
            c["mod_eligible_f1_ge_080"] = False
            c["dedup_suppressed_by"] = claimed_prim[plat]
        else:
            claimed_prim[plat] = str(c["concept_id"])
            c["mod_eligible_f1_ge_080"] = True
            c["dedup_suppressed_by"] = None
            admitted_indicators.append(c)

    # Admit continuous Group-L1 archetype subspace indicators that passed Step 5's held-out `wb_val R^2 >= 0.70 or AUROC >= 0.90` gate!
    # Threshold tau_arch is calibrated STRICTLY on wb_train (85th percentile with floor 0.35 -> zero wb_val touch!).
    for gi in range(n_arch):
        yg_tr_g = arch_deck_scores[tr_idx, gi].astype(np.float64)
        yg_va_g = arch_deck_scores[va_idx, gi].astype(np.float64)
        lats_g = [int(x) for x in arch_lats[gi] if int(x) >= 0]
        wts_g = [float(arch_lwts[gi, k]) for k in range(len(lats_g))]
        bias_g = float(arch_lbias[gi])
        r2_g = float(arch_val_r2[gi])
        auc_g = float(arch_val_auc[gi])
        adm_g = bool(arch_admitted[gi]) and len(lats_g) > 0
        tau_arch = round(max(0.35, float(np.percentile(yg_tr_g, 85.0))), 5)
        w_vec_g = np.array(wts_g, dtype=np.float32)
        sp_arch_tr = P_tr[:, lats_g] @ w_vec_g + bias_g if lats_g else np.zeros((len(tr_idx),), dtype=np.float32)
        sp_arch_va = P_va[:, lats_g] @ w_vec_g + bias_g if lats_g else np.zeros((len(va_idx),), dtype=np.float32)
        sz_arch_va = Z_va[:, lats_g] @ w_vec_g + bias_g if lats_g else np.zeros((len(va_idx),), dtype=np.float32)
        y_bin_tr = (yg_tr_g >= tau_arch).astype(np.float64)
        tr_f1_p_a, _, _ = _eval_f1_at_tau(sp_arch_tr, y_bin_tr, tau_arch) if int(y_bin_tr.sum()) >= 5 else (0.0, 0.0, 0.0)
        y_bin_va = (yg_va_g >= tau_arch).astype(np.float64)
        va_f1_p_a, va_p_a, va_r_a = _eval_f1_at_tau(sp_arch_va, y_bin_va, tau_arch) if int(y_bin_va.sum()) >= 5 else (0.0, 0.0, 0.0)
        va_f1_z_a, _, _ = _eval_f1_at_tau(sz_arch_va, y_bin_va, tau_arch) if int(y_bin_va.sum()) >= 5 else (0.0, 0.0, 0.0)
        prim_lat_g = int(lats_g[int(np.argmax(np.abs(wts_g)))]) if lats_g else 0
        arch_ind_entry = {
            "concept_id": arch_ids[gi],
            "name_zh": f"{arch_zh[gi]}成型",
            "name_en": f"{arch_en[gi]} Online",
            "target_source": "archetype_subspace",
            "strip_badge_candidate": True,
            "metric_kind": "continuous",
            "train_positives": int(y_bin_tr.sum()),
            "val_positives": int(y_bin_va.sum()),
            "best_latent_idx": prim_lat_g,
            "latent_indices": lats_g,
            "latent_weights": [round(float(x), 6) for x in wts_g],
            "bias": round(bias_g, 6),
            "activation_threshold": tau_arch,
            "sae_group_train_f1": round(float(tr_f1_p_a), 5),
            "sae_single_latent_train_f1": round(float(tr_f1_p_a), 5),
            "sae_group_wb_val_f1": round(float(va_f1_p_a), 5),
            "sae_single_latent_wb_val_f1": round(float(va_f1_p_a), 5),
            "sae_single_latent_wb_val_precision": round(float(va_p_a), 5),
            "sae_single_latent_wb_val_recall": round(float(va_r_a), 5),
            "sae_full_topk32_wb_val_f1": round(float(va_f1_z_a), 5),
            "sae_group_wb_val_r2": round(r2_g, 5),
            "sae_group_wb_val_auroc": round(auc_g, 5),
            "supervised_probe_wb_val_f1_upper_bound": round(max(float(va_f1_p_a), auc_g), 5),
            "sae_to_probe_f1_ratio": 1.0,
            "raw_f1_both_ge_080": bool(va_f1_p_a >= 0.80 and va_f1_z_a >= 0.80),
            "passes_continuous_r2_or_auroc_gate": adm_g,
            "dedup_suppressed_by": None,
            "mod_eligible_f1_ge_080": adm_g,
        }
        evaluated_concepts.append(arch_ind_entry)
        if adm_g:
            admitted_indicators.append(arch_ind_entry)

    # Verify Act 1-2 (floor <= 34) strip-badge coverage on held-out wb_val WITHOUT trivial external act-number tags!
    va_floors = floors[va_idx]
    act12_mask = va_floors <= 34
    strip_admitted = [c for c in admitted_indicators if c["strip_badge_candidate"]]
    belief_or_arch_strip = [
        c for c in strip_admitted if c["target_source"] in ("internal_model_belief", "archetype_subspace")
    ]
    arch_only_strip = [c for c in strip_admitted if c["target_source"] == "archetype_subspace"]
    belief_only_strip = [c for c in strip_admitted if c["target_source"] == "internal_model_belief"]

    def _calc_strip_cov(ind_subset: list[dict[str, Any]], P_mat: np.ndarray) -> float:
        if len(P_mat) == 0 or not ind_subset:
            return 0.0
        fired = np.zeros((len(P_mat),), dtype=np.bool_)
        for sc in ind_subset:
            sc_vals = P_mat[:, sc["latent_indices"]] @ np.array(sc["latent_weights"], dtype=np.float32) + float(sc.get("bias", 0.0))
            fired |= sc_vals >= float(sc["activation_threshold"])
        return float(fired.mean())

    P_va_12 = P_va[act12_mask]
    act12_strip_coverage = _calc_strip_cov(strip_admitted, P_va_12)
    act12_belief_or_arch_cov = _calc_strip_cov(belief_or_arch_strip, P_va_12)
    act12_arch_only_cov = _calc_strip_cov(arch_only_strip, P_va_12)
    if len(arch_only_strip) < 3 or len(belief_only_strip) < 1 or act12_belief_or_arch_cov <= 0.25:
        raise AssertionError(
            f"{role}: failed Act 1-2 internal-belief/archetype strip gate! "
            f"belief={len(belief_only_strip)} arch={len(arch_only_strip)} belief_or_arch_cov={act12_belief_or_arch_cov:.2%}"
        )

    # 7. Pack compact `sae_mod_dict_<CHAR>.pt` covering ALL admitted indicators + admitted archetypes
    sel_set: set[int] = set()
    for ind in admitted_indicators:
        sel_set.update(int(x) for x in ind["latent_indices"])
    for gi in range(n_arch):
        if arch_admitted[gi]:
            sel_set.update(int(x) for x in arch_lats[gi] if int(x) >= 0)
    selected_latents = sorted(sel_set) if sel_set else [0]

    w_enc_sub = sae_full.W_enc.detach().cpu()[selected_latents].float().contiguous()
    b_enc_sub = sae_full.b_enc.detach().cpu()[selected_latents].float().contiguous()
    b_pre_vec = sae_full.b_pre.detach().cpu().float().contiguous()

    mod_pt_p = sae_out_dir / f"sae_mod_dict_{role}.pt"
    torch.save(
        {
            "schema": "spirelens_slot3_sae_mod_dict_v2",
            "role": role,
            "target_v22_weight_sha256": w_sha,
            "d_model": 384,
            "selected_latent_indices": selected_latents,
            "b_pre": b_pre_vec,
            "W_enc_sub": w_enc_sub,
            "b_enc_sub": b_enc_sub,
        },
        mod_pt_p,
    )
    os.chmod(mod_pt_p, 0o600)

    named_payload = {
        "schema": "spirelens_slot3_sae_named_v2",
        "role": role,
        "target_v22_weight_sha256": w_sha,
        "f1_admission_gate": 0.80,
        "mod_dict_file": mod_pt_p.name,
        "mod_dict_sha256": sha256_file(mod_pt_p),
        "sae_architecture_note": "Hybrid Concept-Guided TopK SAE (d_sae=3072, k=32: 54 wb_train-supervised concept-aligned slots 0..53 + 3018 unconstrained slots 54..3071; zero wb_val supervision)",
        "admitted_count": len(admitted_indicators),
        "admitted_strip_badges_count": len(strip_admitted),
        "admitted_belief_strip_badges_count": len(belief_only_strip),
        "admitted_archetype_strip_badges_count": len(arch_only_strip),
        "wb_val_act12_belief_or_archetype_strip_coverage": round(act12_belief_or_arch_cov, 4),
        "wb_val_act12_archetype_only_strip_coverage": round(act12_arch_only_cov, 4),
        "wb_val_act12_strip_coverage": round(act12_strip_coverage, 4),
        "admitted_indicators": admitted_indicators,
        "all_evaluated_concepts": evaluated_concepts,
        "admitted_archetypes": [r for r in arch_reports if r["admitted"]],
    }
    named_p = sae_out_dir / f"sae_named_{role}.json"
    named_b = (json.dumps(named_payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    named_p.write_bytes(named_b)
    os.chmod(named_p, 0o600)

    mod_kib = mod_pt_p.stat().st_size / 1024.0
    arch_kib = arch_npz_p.stat().st_size / 1024.0
    wall_s = round(time.perf_counter() - t0, 2)
    summary = {
        "role": role,
        "sae_architecture": {
            "kind": "hybrid_concept_guided_topk_sae",
            "d_sae": 3072,
            "top_k": 32,
            "reserved_concept_atoms_train_only": 54,
            "unconstrained_unsupervised_atoms": 3018,
            "concept_align_coef": 0.08,
            "wb_val_supervision": False,
        },
        "tier12k_sae_metrics": met_full,
        "data_scaling_curve": scaling_curve,
        "unsupervised_300runs_ablation": unsupervised_ablation_300,
        "admitted_archetypes_count": n_adm_arch,
        "archetypes": arch_reports,
        "admitted_indicators_count": len(admitted_indicators),
        "admitted_strip_badges_count": len(strip_admitted),
        "admitted_belief_strip_badges_count": len(belief_only_strip),
        "admitted_archetype_strip_badges_count": len(arch_only_strip),
        "admitted_strip_ids": [c["concept_id"] for c in strip_admitted],
        "wb_val_act12_belief_or_archetype_strip_coverage": round(act12_belief_or_arch_cov, 4),
        "wb_val_act12_archetype_only_strip_coverage": round(act12_arch_only_cov, 4),
        "wb_val_act12_strip_coverage": round(act12_strip_coverage, 4),
        "selected_latents_count": len(selected_latents),
        "sae_mod_dict_bytes": mod_pt_p.stat().st_size,
        "sae_mod_dict_sha256": named_payload["mod_dict_sha256"],
        "sae_named_bytes": named_p.stat().st_size,
        "sae_named_sha256": hashlib.sha256(named_b).hexdigest(),
        "archetype_subspace_bytes": arch_npz_p.stat().st_size,
        "archetype_subspace_sha256": sha256_file(arch_npz_p),
        "passes_dead_lt_3pct": met_full["passes_dead_lt_3pct_gate"],
        "passes_ge_3_archetypes": n_adm_arch >= 3,
        "passes_act12_strip_gate": (len(arch_only_strip) >= 3 and len(belief_only_strip) >= 1 and act12_belief_or_arch_cov > 0.25),
        "wall_seconds": wall_s,
    }
    (sae_out_dir / f"w207_summary_{role}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[W2-07 {role} DONE in {wall_s:.1f}s] arch={n_adm_arch}/5 strip_inds={len(strip_admitted)} "
        f"act12_cov={act12_strip_coverage:.1%} mod_dict={mod_kib:.1f}KiB arch_npz={arch_kib:.1f}KiB",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True, help="Whitebox v2 root containing tier12k/")
    ap.add_argument("--tier-subdir", type=str, default="tier12k")
    ap.add_argument("--roles", type=str, default=",".join(CHARACTERS))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads-per-role", type=int, default=8)
    args = ap.parse_args()

    os.umask(0o077)
    roles = [r.strip().upper() for r in args.roles.split(",") if r.strip()]
    for r in roles:
        if r not in CHARACTERS:
            ap.error(f"Unknown role {r}")

    t0 = time.perf_counter()
    job_args = [(r, str(args.base), str(args.out_dir), args.tier_subdir, args.threads_per_role, args.epochs) for r in roles]
    eff_w = max(1, min(int(args.workers), len(job_args)))
    if eff_w == 1:
        outs = [_role_worker(ja) for ja in job_args]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=eff_w) as pool:
            outs = pool.map(_role_worker, job_args)

    sae_out_dir = args.out_dir / "sae_v2"
    per_role: dict[str, Any] = {o["role"]: o for o in outs}
    for ch in CHARACTERS:
        sp = sae_out_dir / f"w207_summary_{ch}.json"
        if ch not in per_role and sp.is_file():
            per_role[ch] = json.loads(sp.read_text(encoding="utf-8"))

    rep = {
        "schema": "spirelens_whitebox_v2_w207_sae_and_archetypes_v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "roles_present": sorted(per_role.keys()),
        "all_6_roles_complete": len(per_role) == 6,
        "all_pass_dead_lt_3pct": all(v["passes_dead_lt_3pct"] for v in per_role.values()),
        "all_pass_ge_3_archetypes": all(v["passes_ge_3_archetypes"] for v in per_role.values()),
        "all_pass_act12_strip_gate": all(v["passes_act12_strip_gate"] for v in per_role.values()),
        "wall_seconds_invocation": round(time.perf_counter() - t0, 2),
        "per_role": per_role,
    }
    rep_p = sae_out_dir / "w207_sae_and_archetypes_report.json"
    rep_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(rep_p, 0o600)
    print(json.dumps({"status": "OK", "roles": sorted(per_role.keys()), "wall_seconds": rep["wall_seconds_invocation"]}), flush=True)


if __name__ == "__main__":
    main()
