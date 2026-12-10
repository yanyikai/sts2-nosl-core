#!/usr/bin/env python3
"""Standalone, location-independent data loader & public feature builder for SpireLens RadarNet.

Zero imports from SpireNet or SpireAdvisor. Reads sharded .jsonl.gz truth files plus
canonical vocab.json and catalog.json to produce fixed-schema PyTorch tensors usable
identically during training, offline validation, Wishlist scanning, and live Mod serving.
"""
from __future__ import annotations

import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

ACT_ENCOUNTERS: dict[str, dict[str, list[str]]] = {
    "OVERGROWTH": {
        "elites": ["BYGONE_EFFIGY_ELITE", "BYRDONIS_ELITE", "PHROG_PARASITE_ELITE"],
        "bosses": ["CEREMONIAL_BEAST_BOSS", "THE_KIN_BOSS", "VANTOM_BOSS"],
    },
    "UNDERDOCKS": {
        "elites": ["PHANTASMAL_GARDENERS_ELITE", "SKULKING_COLONY_ELITE", "TERROR_EEL_ELITE"],
        "bosses": ["LAGAVULIN_MATRIARCH_BOSS", "SOUL_FYSH_BOSS", "WATERFALL_GIANT_BOSS"],
    },
    "HIVE": {
        "elites": ["DECIMILLIPEDE_ELITE", "ENTOMANCER_ELITE", "INFESTED_PRISMS_ELITE"],
        "bosses": ["KAISER_CRAB_BOSS", "KNOWLEDGE_DEMON_BOSS", "THE_INSATIABLE_BOSS"],
    },
    "GLORY": {
        "elites": ["KNIGHTS_ELITE", "MECHA_KNIGHT_ELITE", "SOUL_NEXUS_ELITE"],
        "bosses": ["AEONGLASS_BOSS", "QUEEN_BOSS", "TEST_SUBJECT_BOSS"],
    },
}

ENCOUNTERS_24: list[str] = [
    enc
    for act in ("OVERGROWTH", "UNDERDOCKS", "HIVE", "GLORY")
    for enc in (ACT_ENCOUNTERS[act]["elites"] + ACT_ENCOUNTERS[act]["bosses"])
]
ENCOUNTER_TO_IDX: dict[str, int] = {e: i for i, e in enumerate(ENCOUNTERS_24)}
ELITE_INDICES: set[int] = {
    ENCOUNTER_TO_IDX[e]
    for act in ACT_ENCOUNTERS.values()
    for e in act["elites"]
}
ACT_NAMES: tuple[str, ...] = ("OVERGROWTH", "UNDERDOCKS", "HIVE", "GLORY")
ACT_TO_IDX: dict[str, int] = {a: i for i, a in enumerate(ACT_NAMES)}

CARD_TYPES = ("Attack", "Skill", "Power", "Status", "Curse")
CARD_RARITIES = ("Basic", "Common", "Uncommon", "Rare", "Special", "Ancient", "Event", "Curse", "Status")
CARD_KEYWORDS = ("Exhaust", "Innate", "Ethereal", "Retain", "Unplayable", "Sly", "Eternal")
CARD_STATIC_DIM = 28  # fixed-width public card feature vector (v1.x / v2.0)
CARD_STATIC_DIM_V21 = 48
RELIC_STATIC_DIM_V21 = 24
POTION_STATIC_DIM_V21 = 20
GLOBAL_DIM = 24       # fixed-width public run-state vector

_RELIC_RARITIES = ("Starter", "Common", "Uncommon", "Rare", "Shop", "Event", "Ancient")
_POTION_RARITIES = ("Common", "Uncommon", "Rare")
_POTION_USAGES = ("CombatOnly", "AnyTime", "Automatic")
_POTION_TARGETS = ("AnyPlayer", "AnyEnemy", "AllEnemies")

_DEBUFF_VARS = {"VulnerablePower", "WeakPower", "PoisonPower", "DoomPower", "StrengthLoss"}
_DRAW_VARS = {"Cards", "CalculatedCards"}
_RESOURCE_VARS = {"Energy", "Stars", "BlockForStars"}
_MULTI_VARS = {"HitCount", "Repeat", "CalculatedHits"}
_AUX_DMG_BLK_VARS = {"ExtraDamage", "CalculatedDamage", "OstyDamage", "CalculationBase", "CalculatedBlock", "CalculationExtra"}
_RISKY_UPG_KWS = {"Innate", "Exhaust", "Ethereal", "Unplayable", "Eternal"}


def _var_val(vars_d: dict[str, Any], k: str) -> float:
    v = vars_d.get(k)
    if isinstance(v, dict):
        return float(v.get("base", 0) or 0)
    return 0.0


def _load_vocab_maps(vocab_json: str | Path) -> dict[str, dict[str, int]]:
    raw = json.loads(Path(vocab_json).read_text(encoding="utf-8"))
    cats = raw["categories"]
    out: dict[str, dict[str, int]] = {}
    for cat_name, entry in cats.items():
        if isinstance(entry, dict):
            if "name_to_id" in entry:
                out[cat_name] = {str(k): int(v) for k, v in entry["name_to_id"].items()}
            elif "id_to_name" in entry:
                id2n = entry["id_to_name"]
                if isinstance(id2n, list):
                    out[cat_name] = {str(nm): i for i, nm in enumerate(id2n) if nm is not None}
                else:
                    out[cat_name] = {str(nm): int(i) for i, nm in id2n.items()}
            elif "names" in entry:
                out[cat_name] = {str(nm): i for i, nm in enumerate(entry["names"]) if nm is not None}
            elif "entries" in entry and isinstance(entry["entries"], list):
                out[cat_name] = {str(nm): i for i, nm in enumerate(entry["entries"]) if nm is not None}
            else:
                # Try direct {name: id} or {id: name}
                first_k, first_v = next(iter(entry.items()))
                if isinstance(first_v, int):
                    out[cat_name] = {str(k): int(v) for k, v in entry.items()}
                else:
                    out[cat_name] = {str(v): int(k) for k, v in entry.items()}
        elif isinstance(entry, list):
            out[cat_name] = {str(nm): i for i, nm in enumerate(entry) if nm is not None}
    return out


class RadarFeatureBuilder:
    """Converts raw public game-state dicts into normalized RadarNet tensors.

    Uses only vocab.json and catalog.json; gracefully maps any unknown future ID to 0 (UNK).
    """

    def __init__(
        self,
        vocab_json: str | Path,
        catalog_json: str | Path,
        card_static_dim: int = CARD_STATIC_DIM,
        relic_static_dim: int = 0,
        potion_static_dim: int = 0,
    ):
        self.vocab_json = str(vocab_json)
        self.catalog_json = str(catalog_json)
        self.card_static_dim = int(card_static_dim)
        self.relic_static_dim = int(relic_static_dim)
        self.potion_static_dim = int(potion_static_dim)
        maps = _load_vocab_maps(vocab_json)

        self.card_to_id = maps["card"]
        self.relic_to_id = maps["relic"]
        self.potion_to_id = maps["potion"]
        self.enchant_to_id = maps["enchantment"]
        self.char_to_id = maps["character"]

        self.n_cards = max(self.card_to_id.values(), default=0) + 1
        self.n_relics = max(self.relic_to_id.values(), default=0) + 1
        self.n_potions = max(self.potion_to_id.values(), default=0) + 1
        self.n_enchants = max(self.enchant_to_id.values(), default=0) + 1
        self.n_chars = max(self.char_to_id.values(), default=0) + 1

        # Build static card/relic/potion feature tables (v2.0 28/0/0 OR v2.1 48/24/20)
        cat = json.loads(Path(catalog_json).read_text(encoding="utf-8"))["categories"]
        self.card_static = np.zeros((self.n_cards, 2, self.card_static_dim), dtype=np.float32)
        self.relic_static = np.zeros((self.n_relics, max(1, self.relic_static_dim)), dtype=np.float32)
        self.potion_static = np.zeros((self.n_potions, max(1, self.potion_static_dim)), dtype=np.float32)
        self.card_meta_by_name: dict[str, dict[str, Any]] = {}
        self.card_levels_by_name: dict[str, list[dict[str, Any]]] = {}
        id_to_card = {v: k for k, v in self.card_to_id.items()}

        type_idx = {t: i for i, t in enumerate(CARD_TYPES)}
        rar_idx = {r: i for i, r in enumerate(CARD_RARITIES)}
        kw_idx = {k: i for i, k in enumerate(CARD_KEYWORDS)}

        for cid_str, levels in cat["card"].items():
            cid = int(cid_str)
            if cid < 0 or cid >= self.n_cards or not levels:
                continue
            cname = id_to_card.get(cid, "")
            lv0 = levels[0]
            lv1 = levels[min(1, len(levels) - 1)]
            if cname:
                self.card_meta_by_name[cname] = lv0
                self.card_levels_by_name[cname] = levels

            v0 = lv0.get("vars", {}) or {}
            v1 = lv1.get("vars", {}) or {}
            cost0 = float(lv0.get("energy_cost", 0))
            cost1 = float(lv1.get("energy_cost", 0))
            dmg0 = _var_val(v0, "Damage")
            dmg1 = _var_val(v1, "Damage")
            blk0 = _var_val(v0, "Block")
            blk1 = _var_val(v1, "Block")
            other_pos_gain = 0.0
            for k in (set(v0) | set(v1)):
                if k in ("Damage", "Block", "HpLoss"):
                    continue
                dv = _var_val(v1, k) - _var_val(v0, k)
                if dv > 0:
                    other_pos_gain += dv
            kw0_s = set(lv0.get("keywords", ()))
            kw1_s = set(lv1.get("keywords", ()))
            kw_gain = 1.0 if (
                ("Exhaust" in kw0_s and "Exhaust" not in kw1_s)
                or ("Ethereal" in kw0_s and "Ethereal" not in kw1_s)
                or ("Unplayable" in kw0_s and "Unplayable" not in kw1_s)
                or ("Retain" in kw1_s and "Retain" not in kw0_s)
                or ("Innate" in kw1_s and "Innate" not in kw0_s)
            ) else 0.0

            for lv_slot in (0, 1):
                info = levels[min(lv_slot, len(levels) - 1)]
                vec = np.zeros(self.card_static_dim, dtype=np.float32)
                cost = float(info.get("energy_cost", 0))
                vec[0] = max(0.0, min(cost, 6.0)) / 3.0 if cost >= 0 else -0.5
                vec[1] = 1.0 if info.get("costs_x", False) else 0.0
                vec[2] = 1.0 if info.get("gains_block", False) else 0.0
                vec[3] = 1.0 if info.get("target_type") == "AllEnemies" else 0.0
                vec[4] = 1.0 if info.get("is_basic_strike_or_defend", False) else 0.0
                t = info.get("type", "")
                if t in type_idx:
                    vec[5 + type_idx[t]] = 1.0  # 5..9
                r = info.get("rarity", "")
                if r in rar_idx:
                    vec[10 + rar_idx[r]] = 1.0  # 10..18
                for kw in info.get("keywords", ()):
                    if kw in kw_idx:
                        vec[19 + kw_idx[kw]] = 1.0  # 19..25
                vars_d = info.get("vars", {}) or {}
                dmg = _var_val(vars_d, "Damage")
                blk = _var_val(vars_d, "Block")
                vec[26] = math.log1p(max(0.0, dmg)) / 3.5
                vec[27] = math.log1p(max(0.0, blk)) / 3.5

                if self.card_static_dim >= 40:
                    draw_s = sum(max(0.0, _var_val(vars_d, k)) for k in _DRAW_VARS)
                    res_s = sum(max(0.0, _var_val(vars_d, k)) for k in _RESOURCE_VARS)
                    mul_s = sum(max(0.0, _var_val(vars_d, k)) for k in _MULTI_VARS)
                    deb_s = sum(max(0.0, _var_val(vars_d, k)) for k in _DEBUFF_VARS)
                    aux_s = sum(max(0.0, _var_val(vars_d, k)) for k in _AUX_DMG_BLK_VARS)
                    buff_s = 0.0
                    for k, val_obj in vars_d.items():
                        if (
                            k in ("Damage", "Block", "HpLoss", "Gold")
                            or k in _DRAW_VARS
                            or k in _RESOURCE_VARS
                            or k in _MULTI_VARS
                            or k in _DEBUFF_VARS
                            or k in _AUX_DMG_BLK_VARS
                        ):
                            continue
                        if isinstance(val_obj, dict):
                            fv = float(val_obj.get("base", 0) or 0)
                            if fv > 0:
                                buff_s += fv
                    vec[28] = math.log1p(draw_s) / 2.5
                    vec[29] = math.log1p(res_s) / 2.0
                    vec[30] = math.log1p(mul_s) / 2.0
                    vec[31] = math.log1p(buff_s) / 3.0
                    vec[32] = math.log1p(deb_s) / 3.0
                    vec[33] = math.log1p(aux_s) / 3.5
                    vec[34] = 1.0 if lv_slot >= 1 else 0.0
                    if lv_slot >= 1:
                        vec[35] = max(0.0, cost0 - cost1) / 2.0 if (cost0 >= 0 and cost1 >= 0) else 0.0
                        vec[36] = max(0.0, dmg1 - dmg0) / 10.0
                        vec[37] = max(0.0, blk1 - blk0) / 10.0
                        vec[38] = math.log1p(max(0.0, other_pos_gain)) / 2.5
                        vec[39] = kw_gain
                if self.card_static_dim >= 48:
                    sc = float(info.get("star_cost", 0) or 0)
                    tags = set(info.get("tags") or ())
                    vec[40] = max(0.0, min(sc, 6.0)) / 3.0 if sc > 0 else 0.0
                    vec[41] = 1.0 if info.get("star_x", False) else 0.0
                    vec[42] = 1.0 if info.get("has_turn_end_in_hand_effect", False) else 0.0
                    vec[43] = 1.0 if str(info.get("orb_evoke_type", "None")) != "None" else 0.0
                    vec[44] = 1.0 if ("Strike" in tags or "Shoot" in tags) else 0.0
                    vec[45] = 1.0 if ("OstyAttack" in tags or "Minion" in tags) else 0.0
                    vec[46] = 1.0 if ("Cho" in tags or "Ki" in tags or "Wah" in tags) else 0.0
                    vec[47] = 1.0 if ("Shiv" in tags or "Defend" in tags) else 0.0
                self.card_static[cid, lv_slot] = vec

        if self.relic_static_dim >= RELIC_STATIC_DIM_V21 and "relic" in cat:
            rr_idx = {r: i for i, r in enumerate(_RELIC_RARITIES)}
            for rid_str, info in cat["relic"].items():
                rid = int(rid_str)
                if rid < 0 or rid >= self.n_relics or not isinstance(info, dict):
                    continue
                rv = np.zeros(self.relic_static_dim, dtype=np.float32)
                rr = str(info.get("rarity", ""))
                if rr in rr_idx:
                    rv[rr_idx[rr]] = 1.0
                rv[7] = 1.0 if info.get("has_upon_pickup_effect", False) else 0.0
                rv[8] = 1.0 if info.get("is_allowed_in_shops", False) else 0.0
                rv[9] = 1.0 if info.get("is_stackable", False) else 0.0
                rv[10] = 1.0 if (info.get("adds_pet", False) or info.get("spawns_pets", False)) else 0.0
                rv[11] = min(max(0.0, float(info.get("merchant_cost", 0) or 0)), 400.0) / 300.0
                pool = str(info.get("pool", ""))
                rv[12] = 1.0 if pool == "SHARED_RELIC_POOL" else 0.0
                vd = info.get("vars", {}) or {}
                rv[13] = math.log1p(max(0.0, _var_val(vd, "Cards"))) / 2.5
                rv[14] = math.log1p(max(0.0, _var_val(vd, "Energy") + _var_val(vd, "Stars"))) / 2.0
                rv[15] = math.log1p(max(0.0, _var_val(vd, "Block"))) / 3.0
                rv[16] = math.log1p(max(0.0, _var_val(vd, "Damage") + _var_val(vd, "ExtraDamage") + _var_val(vd, "Lightning"))) / 3.0
                rv[17] = math.log1p(max(0.0, _var_val(vd, "Heal") + _var_val(vd, "MaxHp"))) / 3.0
                rv[18] = math.log1p(max(0.0, _var_val(vd, "StrengthPower") + _var_val(vd, "DexterityPower") + _var_val(vd, "AimPower") + _var_val(vd, "Repeat"))) / 2.5
                rv[19] = math.log1p(max(0.0, _var_val(vd, "VulnerablePower") + _var_val(vd, "WeakPower") + _var_val(vd, "HpLoss"))) / 2.0
                rv[20] = math.log1p(max(0.0, _var_val(vd, "Gold") + _var_val(vd, "PotionSlots") + _var_val(vd, "Relics"))) / 3.0
                rv[21] = math.log1p(max(0.0, _var_val(vd, "Combats") + _var_val(vd, "Turns"))) / 2.5
                txt = str(info.get("text", "")).lower()
                rv[22] = 1.0 if any(w in txt for w in ("combat", "turn", "attack", "block", "damage", "enemy", "draw")) else 0.0
                rv[23] = 1.0 if (pool and pool not in ("SHARED_RELIC_POOL", "EVENT_RELIC_POOL", "FALLBACK_RELIC_POOL")) else 0.0
                self.relic_static[rid] = rv

        if self.potion_static_dim >= POTION_STATIC_DIM_V21 and "potion" in cat:
            pr_idx = {r: i for i, r in enumerate(_POTION_RARITIES)}
            pu_idx = {u: i for i, u in enumerate(_POTION_USAGES)}
            pt_idx = {t: i for i, t in enumerate(_POTION_TARGETS)}
            for pid_str, info in cat["potion"].items():
                pid = int(pid_str)
                if pid < 0 or pid >= self.n_potions or not isinstance(info, dict):
                    continue
                pv = np.zeros(self.potion_static_dim, dtype=np.float32)
                pr = str(info.get("rarity", ""))
                pv[pr_idx[pr] if pr in pr_idx else 3] = 1.0
                pu = str(info.get("usage", ""))
                if pu in pu_idx:
                    pv[4 + pu_idx[pu]] = 1.0
                pt = str(info.get("target_type", ""))
                pv[7 + (pt_idx[pt] if pt in pt_idx else 3)] = 1.0
                vd = info.get("vars", {}) or {}
                pv[11] = math.log1p(max(0.0, _var_val(vd, "Damage"))) / 3.5
                pv[12] = math.log1p(max(0.0, _var_val(vd, "Block") + _var_val(vd, "PlatingPower") + _var_val(vd, "BufferPower") + _var_val(vd, "IntangiblePower"))) / 3.0
                pv[13] = math.log1p(max(0.0, _var_val(vd, "StrengthPower") + _var_val(vd, "DexterityPower") + _var_val(vd, "FocusPower") + _var_val(vd, "Forge") + _var_val(vd, "ThornsPower") + _var_val(vd, "GigantificationPower"))) / 2.5
                pv[14] = math.log1p(max(0.0, _var_val(vd, "VulnerablePower") + _var_val(vd, "WeakPower"))) / 2.0
                pv[15] = math.log1p(max(0.0, _var_val(vd, "Cards"))) / 2.5
                pv[16] = math.log1p(max(0.0, _var_val(vd, "Energy") + _var_val(vd, "Repeat"))) / 2.0
                pv[17] = math.log1p(max(0.0, _var_val(vd, "HealPercent") + _var_val(vd, "MaxHp"))) / 3.5
                txt = str(info.get("text", "")).lower()
                pv[18] = 1.0 if any(w in txt for w in ("random", "choose", "chaos", "snecko", "entropic")) else 0.0
                pv[19] = 1.0 if any(w in txt for w in ("discard", "draw", "upgrade", "play", "copy", "duplicate")) else 0.0
                self.potion_static[pid] = pv

    def encode_state(self, rec: dict[str, Any]) -> dict[str, np.ndarray]:
        """Encode one public game state dict into numpy arrays (ready for batching)."""
        hp = float(rec["hp"])
        max_hp = max(1.0, float(rec["max_hp"]))
        gold = float(rec.get("gold", 0))
        act_idx = int(rec.get("act_index", 0))
        act_nm = str(rec.get("act_name", "OVERGROWTH"))
        act_floor = float(rec.get("act_floor", 1))
        total_floor = float(rec.get("total_floor", 1))
        pot_slots = float(rec.get("potion_slots", 2))
        max_energy = float(rec.get("max_energy", 3))
        combats_won = float(rec.get("combats_won", 0))
        elites_won = float(rec.get("elites_won", 0))
        bosses_won = float(rec.get("bosses_won", 0))

        deck_raw = rec["deck"]  # list of [card_name, upg, enchant_name, count]
        relics_raw = rec.get("relics", [])  # list of [relic_name, counter]
        potions_raw = rec.get("potions", [])  # list of potion_name

        # Deck-wide per-card_id totals (exact split invariance for v2.1 Count-Weighted Attention!)
        cid_totals: dict[int, float] = defaultdict(float)
        parsed_deck: list[tuple[int, int, int, int]] = []
        for item in deck_raw:
            cname, upg, ench, cnt = str(item[0]), int(item[1]), str(item[2] or ""), int(item[3])
            if cnt <= 0:
                continue
            cid = self.card_to_id.get(cname, 1)
            eid = self.enchant_to_id.get(ench, 1) if ench else 0
            cid_totals[cid] += float(cnt)
            parsed_deck.append((cid, upg, eid, cnt))

        # Compute summary deck statistics (exact public mechanics!)
        deck_size = 0
        n_atk = 0
        n_skl = 0
        n_pwr = 0
        n_curse_status = 0
        n_aoe = 0
        n_upg = 0
        cost_sum = 0.0
        playable_cnt = 0

        card_ids: list[int] = []
        card_upgs: list[int] = []
        card_enchs: list[int] = []
        card_cnts: list[float] = []
        card_total_cnts: list[float] = []
        card_statics: list[np.ndarray] = []

        for cid, upg, eid, cnt in parsed_deck:
            lv_slot = 1 if upg >= 1 else 0
            st = self.card_static[cid, lv_slot]

            card_ids.append(cid)
            card_upgs.append(min(upg, 3))
            card_enchs.append(eid)
            card_cnts.append(float(cnt))
            card_total_cnts.append(float(cid_totals[cid]))
            card_statics.append(st)

            deck_size += cnt
            if upg >= 1:
                n_upg += cnt
            if st[5] > 0.5:
                n_atk += cnt
            elif st[6] > 0.5:
                n_skl += cnt
            elif st[7] > 0.5:
                n_pwr += cnt
            else:
                n_curse_status += cnt
            if st[3] > 0.5:
                n_aoe += cnt
            if st[0] >= 0.0:
                cost_sum += st[0] * 3.0 * cnt
                playable_cnt += cnt

        if not card_ids:
            card_ids = [0]
            card_upgs = [0]
            card_enchs = [0]
            card_cnts = [0.0]
            card_total_cnts = [0.0]
            card_statics = [np.zeros(self.card_static_dim, dtype=np.float32)]

        relic_ids: list[int] = []
        relic_cnts: list[float] = []
        relic_statics: list[np.ndarray] = []
        for ritem in relics_raw:
            rname, rcnt = str(ritem[0]), float(ritem[1])
            rid = self.relic_to_id.get(rname, 1)
            relic_ids.append(rid)
            relic_cnts.append(math.copysign(math.log1p(abs(rcnt)), rcnt) / 3.0 if rcnt >= 0 else -0.5)
            if self.relic_static_dim > 0:
                relic_statics.append(self.relic_static[rid])
        if not relic_ids:
            relic_ids = [0]
            relic_cnts = [0.0]
            if self.relic_static_dim > 0:
                relic_statics = [np.zeros(self.relic_static_dim, dtype=np.float32)]

        potion_ids: list[int] = []
        potion_statics: list[np.ndarray] = []
        for p in potions_raw:
            if not p:
                continue
            pid = self.potion_to_id.get(str(p), 1)
            potion_ids.append(pid)
            if self.potion_static_dim > 0:
                potion_statics.append(self.potion_static[pid])
        n_pots = float(len(potion_ids))
        if not potion_ids:
            potion_ids = [0]
            if self.potion_static_dim > 0:
                potion_statics = [np.zeros(self.potion_static_dim, dtype=np.float32)]

        ds = max(1.0, float(deck_size))
        g = np.zeros(GLOBAL_DIM, dtype=np.float32)
        g[0] = hp / 100.0
        g[1] = max_hp / 100.0
        g[2] = hp / max_hp
        g[3] = (max_hp - hp) / 100.0
        g[4] = math.log1p(max(0.0, gold)) / 6.0
        g[5] = act_floor / 18.0
        g[6] = total_floor / 55.0
        g[7] = pot_slots / 5.0
        g[8] = n_pots / max(1.0, pot_slots)
        g[9] = max_energy / 5.0
        g[10] = combats_won / 25.0
        g[11] = elites_won / 10.0
        g[12] = bosses_won / 4.0
        g[13] = float(deck_size) / 35.0
        g[14] = float(n_atk) / ds
        g[15] = float(n_skl) / ds
        g[16] = float(n_pwr) / ds
        g[17] = float(n_curse_status) / ds
        g[18] = float(n_aoe) / ds
        g[19] = float(n_upg) / ds
        g[20] = (cost_sum / max(1, playable_cnt)) / 3.0
        g[21] = float(len(relics_raw)) / 20.0
        g[22] = float(act_idx) / 2.0
        g[23] = 1.0 if int(rec.get("ascension", 10)) >= 10 else 0.0

        pot_pol = int(rec.get("potion_policy", 1 if potions_raw else 0))
        res_d: dict[str, np.ndarray] = {
            "global_f": g,
            "char_id": np.int64(self.char_to_id.get(str(rec.get("character", "IRONCLAD")), 0)),
            "act_id": np.int64(ACT_TO_IDX.get(act_nm, 0)),
            "potion_policy": np.int64(max(0, min(2, pot_pol))),
            "card_ids": np.asarray(card_ids, dtype=np.int64),
            "card_upgs": np.asarray(card_upgs, dtype=np.int64),
            "card_enchs": np.asarray(card_enchs, dtype=np.int64),
            "card_cnts": np.asarray(card_cnts, dtype=np.float32),
            "card_total_cnts": np.asarray(card_total_cnts, dtype=np.float32),
            "card_static": np.stack(card_statics, axis=0).astype(np.float32),
            "relic_ids": np.asarray(relic_ids, dtype=np.int64),
            "relic_cnts": np.asarray(relic_cnts, dtype=np.float32),
            "potion_ids": np.asarray(potion_ids, dtype=np.int64),
            "has_potions": np.int64(1 if potions_raw else 0),
        }
        if self.relic_static_dim > 0:
            res_d["relic_static"] = np.stack(relic_statics, axis=0).astype(np.float32)
        if self.potion_static_dim > 0:
            res_d["potion_static"] = np.stack(potion_statics, axis=0).astype(np.float32)
        return res_d

    def extract_targets(
        self,
        rec: dict[str, Any],
        enc_to_idx: dict[str, int] | None = None,
        n_encounters: int = 24,
    ) -> dict[str, np.ndarray]:
        """Extract supervised labels & validity masks (24-enc v1.x or 36-enc v2.0 with P10/P50/P90)."""
        e_map = enc_to_idx if enc_to_idx is not None else ENCOUNTER_TO_IDX
        E = int(n_encounters)
        mask = np.zeros(E, dtype=np.float32)
        surv_mask = np.zeros(E, dtype=np.float32)
        p_death = np.zeros(E, dtype=np.float32)
        surv_mean_hp = np.zeros(E, dtype=np.float32)
        surv_p10_hp = np.zeros(E, dtype=np.float32)
        surv_p50_hp = np.zeros(E, dtype=np.float32)
        surv_p90_hp = np.zeros(E, dtype=np.float32)
        mean_pots = np.zeros(E, dtype=np.float32)
        exp_rem_hp_frac = np.zeros(E, dtype=np.float32)

        max_hp = max(1.0, float(rec.get("max_hp", 80)))
        targets = rec.get("targets", {})
        for enc_nm, t in targets.items():
            idx = e_map.get(enc_nm)
            if idx is None or idx >= E:
                continue
            outcomes = t["outcome_k"]
            hp_ends = t["hp_end_k"]
            pots_k = t["pots_used_k"]
            valid_idx = [j for j, o in enumerate(outcomes) if o in (1, 2)]
            if not valid_idx:
                continue
            mask[idx] = 1.0
            hp_fork = int(t["hp_fork"])
            n_wiped = sum(1 for j in valid_idx if outcomes[j] == 2)  # FIGHT_WIPED == 2
            p_death[idx] = float(n_wiped) / float(len(valid_idx))
            mean_pots[idx] = float(sum(pots_k[j] for j in valid_idx)) / float(len(valid_idx))
            rem_vals = [max(0.0, min(1.0, float(hp_ends[j]) / max_hp)) if outcomes[j] == 1 else 0.0 for j in valid_idx]
            exp_rem_hp_frac[idx] = float(sum(rem_vals)) / float(len(valid_idx))

            surv_losses = [max(0, hp_fork - int(hp_ends[j])) for j in valid_idx if outcomes[j] == 1]  # FIGHT_WON == 1
            if surv_losses:
                surv_mask[idx] = 1.0
                arr = np.asarray(surv_losses, dtype=np.float32)
                surv_mean_hp[idx] = float(np.mean(arr))
                surv_p10_hp[idx] = float(np.quantile(arr, 0.10))
                surv_p50_hp[idx] = float(np.quantile(arr, 0.50))
                surv_p90_hp[idx] = float(np.quantile(arr, 0.90))

        return {
            "mask": mask,
            "surv_mask": surv_mask,
            "p_death": p_death,
            "surv_mean_hp": surv_mean_hp,
            "surv_p10_hp": surv_p10_hp,
            "surv_p50_hp": surv_p50_hp,
            "surv_p90_hp": surv_p90_hp,
            "mean_pots": mean_pots,
            "exp_rem_hp_frac": exp_rem_hp_frac,
            "uncond_rem_hp_frac": exp_rem_hp_frac,
        }


def arrival_features(
    state: dict[str, Any],
    encoded: dict[str, Any],
    dag: dict[str, Any],
    enc_to_idx: dict[str, int],
    hard_normals_by_act: dict[str, list[str]],
    p_death: np.ndarray,
    surv_mean_hp: np.ndarray,
) -> np.ndarray:
    """The same public 44 inputs for arrival training and a single served branch."""
    act = str(state.get("act_name", "OVERGROWTH"))
    if act not in ACT_ENCOUNTERS:
        act = "OVERGROWTH"
    last = state.get("last_elite_encounter")
    elites = [e for e in ACT_ENCOUNTERS[act]["elites"] if e in enc_to_idx]
    elite = [enc_to_idx[e] for e in elites if e != last] or [enc_to_idx[e] for e in elites]
    boss = [enc_to_idx[e] for e in ACT_ENCOUNTERS[act]["bosses"] if e in enc_to_idx]
    hard = [enc_to_idx[e] for e in hard_normals_by_act.get(act, []) if e in enc_to_idx]
    end = [enc_to_idx[e] for e in ACT_ENCOUNTERS["GLORY"]["bosses"] if e in enc_to_idx]
    pd = np.asarray(p_death, dtype=np.float64)
    hp = np.asarray(surv_mean_hp, dtype=np.float64)
    act_oh = np.zeros(4, dtype=np.float32)
    act_oh[int(encoded["act_id"]) % 4] = 1.0
    extras = np.array([
        float(dag.get("e_elites", 1.0)) / 4.0,
        float(dag.get("e_rests", 1.5)) / 4.0,
        float(dag.get("e_shops", 1.0)) / 3.0,
        float(dag.get("e_combats", 5.0)) / 10.0,
        float(dag.get("forced_elites", 0.0)) / 3.0,
        min(15.0, float(dag.get("dist_rest", 4.0))) / 15.0,
        min(15.0, float(dag.get("dist_shop", 4.0))) / 15.0,
        float(dag.get("unk_monster", 0.25)),
        pd[elite].mean() if elite else 0.0,
        pd[elite].max() if elite else 0.0,
        (hp[elite].mean() if elite else 15.0) / 50.0,
        (hp[hard].mean() if hard else 8.0) / 50.0,
        pd[boss].mean() if boss else 0.0,
        (hp[boss].mean() if boss else 25.0) / 50.0,
        (1.0 - pd[end]).mean() if end else 0.5,
        float(bool(state.get("potions"))),
    ], dtype=np.float32)
    return np.concatenate((encoded["global_f"], act_oh, extras))


def load_radar_records(
    data_dir: str | Path,
    split: str | None = None,
    include_cf: bool = True,
) -> list[dict[str, Any]]:
    """Read flat, shards/ and split-partitioned layouts without scanning unrelated trees."""
    d = Path(data_dir)
    splits = ("train", "val", "test")
    roots = [(d, None), (d / "shards", None)]
    for key in splits:
        roots.extend([(d / key, key), (d / key / "shards", key), (d / "shards" / key, key)])
    files = [(p, part) for root, part in roots for p in sorted(root.glob("*.jsonl.gz"))]
    records: list[dict[str, Any]] = []
    seen: dict[str, dict[str, Any]] = {}
    for fp, part in files:
        with gzip.open(fp, "rt", encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if part and rec.setdefault("split", part) != part:
                    raise ValueError(f"{fp}:{n}: record split conflicts with {part} directory")
                if "split" in rec and rec["split"] not in splits:
                    raise ValueError(f"{fp}:{n}: unknown split {rec['split']!r}")
                sid = rec.get("state_id")
                if sid:
                    previous = seen.setdefault(sid, rec)
                    if previous is not rec:
                        if previous != rec:
                            raise ValueError(f"{fp}:{n}: conflicting state_id {sid!r}")
                        continue
                if split is not None and rec.get("split") != split:
                    continue
                if not include_cf and (rec.get("is_cf") or rec.get("cf_type", rec.get("variant_kind", "base")) != "base"):
                    continue
                records.append(rec)
    return records


class RadarDataset(Dataset):
    """In-memory pre-encoded PyTorch dataset for fast GPU training & evaluation."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        builder: RadarFeatureBuilder,
        encounters: list[str] | None = None,
    ):
        self.records = records
        self.builder = builder
        self.encounters = list(encounters) if encounters is not None else list(ENCOUNTERS_24)
        self.enc_to_idx = {e: i for i, e in enumerate(self.encounters)}
        self.encoded = [builder.encode_state(r) for r in records]
        self.targets = [builder.extract_targets(r, self.enc_to_idx, len(self.encounters)) for r in records]
        self.state_id_to_idx = {r["state_id"]: i for i, r in enumerate(records)}

        # Index paired CRN counterfactual -> base state for pairwise delta supervision
        self.cf_pairs: list[tuple[int, int]] = []
        self.strict_relic_pairs: list[tuple[int, int]] = []
        # Index 2-card synergy quartets (base, +A, +B, +A+B) for explicit 2nd-order synergy loss!
        quartet_buckets: dict[str, dict[str, int]] = {}
        for i, r in enumerate(records):
            cf_t = str(r.get("cf_type", ""))
            bid = r.get("base_state_id")
            if bid and bid in self.state_id_to_idx:
                bi = self.state_id_to_idx[bid]
                self.cf_pairs.append((bi, i))
                if cf_t in ("relic_add", "relic_remove", "relic_pickup_mut") or (
                    cf_t.startswith("relic_") and (str(bid).endswith("_crnbase") or str(bid).endswith("_rel_base"))
                ):
                    self.strict_relic_pairs.append((bi, i))
            qid = r.get("synergy_group_id")
            qrole = r.get("synergy_role")  # "base", "a", "b", "ab"
            if qid and qrole:
                quartet_buckets.setdefault(str(qid), {})[str(qrole)] = i
        self.synergy_quartets: list[tuple[int, int, int, int]] = []
        for bkt in quartet_buckets.values():
            if all(k in bkt for k in ("base", "a", "b", "ab")):
                self.synergy_quartets.append((bkt["base"], bkt["a"], bkt["b"], bkt["ab"]))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = dict(self.encoded[idx])
        item.update(self.targets[idx])
        item["idx"] = idx
        return item


def collate_radar_batch(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Pad variable-length card / relic / potion multisets cleanly into a single batch."""
    B = len(items)
    max_c = max(len(x["card_ids"]) for x in items)
    max_r = max(len(x["relic_ids"]) for x in items)
    max_p = max(len(x["potion_ids"]) for x in items)

    global_f = torch.from_numpy(np.stack([x["global_f"] for x in items], axis=0))
    char_id = torch.tensor([int(x["char_id"]) for x in items], dtype=torch.long)
    act_id = torch.tensor([int(x["act_id"]) for x in items], dtype=torch.long)

    c_sdim = int(items[0]["card_static"].shape[1])
    has_rs = "relic_static" in items[0]
    r_sdim = int(items[0]["relic_static"].shape[1]) if has_rs else 0
    has_ps = "potion_static" in items[0]
    p_sdim = int(items[0]["potion_static"].shape[1]) if has_ps else 0

    card_ids = torch.zeros((B, max_c), dtype=torch.long)
    card_upgs = torch.zeros((B, max_c), dtype=torch.long)
    card_enchs = torch.zeros((B, max_c), dtype=torch.long)
    card_cnts = torch.zeros((B, max_c), dtype=torch.float32)
    card_total_cnts = torch.zeros((B, max_c), dtype=torch.float32)
    card_static = torch.zeros((B, max_c, c_sdim), dtype=torch.float32)
    card_pad = torch.ones((B, max_c), dtype=torch.bool)  # True = padded

    relic_ids = torch.zeros((B, max_r), dtype=torch.long)
    relic_cnts = torch.zeros((B, max_r), dtype=torch.float32)
    relic_static = torch.zeros((B, max_r, r_sdim), dtype=torch.float32) if has_rs else None
    relic_pad = torch.ones((B, max_r), dtype=torch.bool)

    potion_ids = torch.zeros((B, max_p), dtype=torch.long)
    potion_static = torch.zeros((B, max_p, p_sdim), dtype=torch.float32) if has_ps else None
    potion_pad = torch.ones((B, max_p), dtype=torch.bool)

    for i, x in enumerate(items):
        nc = len(x["card_ids"])
        card_ids[i, :nc] = torch.from_numpy(x["card_ids"])
        card_upgs[i, :nc] = torch.from_numpy(x["card_upgs"])
        card_enchs[i, :nc] = torch.from_numpy(x["card_enchs"])
        card_cnts[i, :nc] = torch.from_numpy(x["card_cnts"])
        if "card_total_cnts" in x:
            card_total_cnts[i, :nc] = torch.from_numpy(x["card_total_cnts"])
        else:
            card_total_cnts[i, :nc] = torch.from_numpy(x["card_cnts"])
        card_static[i, :nc] = torch.from_numpy(x["card_static"])
        card_pad[i, :nc] = False

        nr = len(x["relic_ids"])
        relic_ids[i, :nr] = torch.from_numpy(x["relic_ids"])
        relic_cnts[i, :nr] = torch.from_numpy(x["relic_cnts"])
        if relic_static is not None:
            relic_static[i, :nr] = torch.from_numpy(x["relic_static"])
        relic_pad[i, :nr] = False

        if int(x["has_potions"]) == 1:
            npot = len(x["potion_ids"])
            potion_ids[i, :npot] = torch.from_numpy(x["potion_ids"])
            if potion_static is not None:
                potion_static[i, :npot] = torch.from_numpy(x["potion_static"])
            potion_pad[i, :npot] = False

    out = {
        "global_f": global_f,
        "char_id": char_id,
        "act_id": act_id,
        "potion_policy": torch.tensor([int(x.get("potion_policy", 1 if int(x.get("has_potions", 0)) else 0)) for x in items], dtype=torch.long),
        "card_ids": card_ids,
        "card_upgs": card_upgs,
        "card_enchs": card_enchs,
        "card_cnts": card_cnts,
        "card_total_cnts": card_total_cnts,
        "card_static": card_static,
        "card_pad": card_pad,
        "relic_ids": relic_ids,
        "relic_cnts": relic_cnts,
        "relic_pad": relic_pad,
        "potion_ids": potion_ids,
        "potion_pad": potion_pad,
    }
    if relic_static is not None:
        out["relic_static"] = relic_static
    if potion_static is not None:
        out["potion_static"] = potion_static
    if "mask" in items[0]:
        for k in (
            "mask",
            "surv_mask",
            "p_death",
            "surv_mean_hp",
            "surv_p10_hp",
            "surv_p50_hp",
            "surv_p90_hp",
            "mean_pots",
            "exp_rem_hp_frac",
            "uncond_rem_hp_frac",
        ):
            if k in items[0]:
                out[k] = torch.from_numpy(np.stack([x[k] for x in items], axis=0))
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Verify standalone loading of RadarNet v1 dataset")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--vocab-json", required=True)
    ap.add_argument("--catalog-json", required=True)
    ap.add_argument("--split", default=None)
    args = ap.parse_args()

    builder = RadarFeatureBuilder(args.vocab_json, args.catalog_json)
    recs = load_radar_records(args.data_dir, split=args.split, include_cf=True)
    ds = RadarDataset(recs, builder)
    print(f"Loaded {len(ds)} records (split={args.split or 'ALL'}), paired_cf={len(ds.cf_pairs)}")
    if len(ds) > 0:
        batch = collate_radar_batch([ds[i] for i in range(min(8, len(ds)))])
        print("Sample batch tensor shapes:", {k: tuple(v.shape) for k, v in batch.items()})
