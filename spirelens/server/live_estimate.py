"""Immutable CPU tree extension. No pickled objects, model downloads or gameplay hooks."""
import gzip
import json
import logging
import math
from pathlib import Path
from functools import lru_cache
from struct import Struct

from combat_features import combat_features, ROLES

VERSION = 1
SUPPORTED_VERSIONS = (1, 2)
MODEL = Path(__file__).resolve().parents[1] / "models" / "live_combat.json.gz"
NUMERIC = ("act floor turn round hp max_hp hp_frac block enemy_hp enemy_max_hp enemy_block "
           "enemy_count incoming unblocked potions deck_size energy max_energy hand draw discard "
           "exhaust relic_count stars playable free hand_up hand_cost hand_ench played loss_events "
           "burning black blood_vial fairy").split()
CATEGORICAL = ["character", "room", "lineup"]
_F32 = Struct("<f")


def phase(s):
    return "opening" if s["turn"] == 1 and not s["played"] and s["round"] <= 1 else "ongoing"


def signature(s):
    return f'{s["act"]}/{s["room"]}/{s["lineup"]}'


def vector(s, columns):
    v = [s[k] if s[k] is not None else -1 for k in NUMERIC]
    hp = s["hp"]
    if hp is None or hp <= 0:
        raise ValueError("Live estimates require a living player")
    incoming = s["unblocked"]
    enemy = s["enemy_hp"]
    v.extend([int(phase(s) == "opening"), s["max_hp"] - hp, -999 if incoming is None else hp - incoming,
              -1 if incoming is None else incoming / hp, -1 if enemy is None else enemy / hp,
              -1 if enemy is None or not s["enemy_max_hp"] else enemy / s["enemy_max_hp"]])
    for key in CATEGORICAL:
        v.extend(int(s[key] == val) for val in columns[key])
    cards = set(s["hand_ids"])
    v.extend(int(cid in cards) for cid in columns["hand_ids"])
    return v


def margin(head, row):
    total = head["offset"]
    for tree in head["trees"]:
        i = 0
        while isinstance(tree[i], list):
            j, cut, yes, no = tree[i]
            i = yes if row[j] < cut else no
        total += tree[i]
    return total


def evaluate(bundle, s):
    row = [_F32.unpack(_F32.pack(x))[0] for x in vector(s, bundle["columns"])]
    a, b = bundle["calibration"][phase(s)]
    logit = a * margin(bundle["death"], row) + b
    p = 1.0 / (1.0 + math.exp(-max(-40, min(40, logit))))
    hp_alive = min(s["max_hp"], max(1.0, s["hp"] - margin(bundle["loss"], row)))
    loss = s["hp"] - (1.0 - p) * hp_alive
    spent = None
    if s["potions"] > 0:
        z = margin(bundle["spent"], row)
        spent = 1.0 / (1.0 + math.exp(-max(-40, min(40, z))))
    return p, loss, spent


def evaluate_extras(bundle, s, fewer_probability=None):
    """Reward-endpoint belt net decrease and conditional surviving loss quantile."""
    if not bundle or bundle.get("schema", 1) < 2:
        return None, None
    row = [_F32.unpack(_F32.pack(x))[0] for x in vector(s, bundle["columns"])]
    exp_pots = None
    if s["potions"] > 0 and "spent_count" in bundle:
        raw_cnt = margin(bundle["spent_count"], row)
        # If N is net decrease, P(N>0) <= E[N] <= starting_count * P(N>0).
        if fewer_probability is None and "spent" in bundle:
            z = margin(bundle["spent"], row)
            fewer_probability = 1.0 / (1.0 + math.exp(-max(-40, min(40, z))))
        n = float(s["potions"])
        lo, hi = (0.0, n) if fewer_probability is None else (fewer_probability, n * fewer_probability)
        exp_pots = max(lo, min(hi, float(raw_cnt)))
    loss_q90 = None
    if "loss_q90" in bundle:
        loss_q90 = max(-float(s["max_hp"]), min(float(s["hp"]) - 1.0, float(margin(bundle["loss_q90"], row))))
    return exp_pots, loss_q90


@lru_cache(maxsize=1)
def load_bundle():
    try:
        with gzip.open(MODEL, "rt", encoding="utf-8") as stream:
            b = json.load(stream)
        if b.get("schema") in SUPPORTED_VERSIONS and b.get("game") == "v0.114.0" and b.get("features") == NUMERIC:
            return b
    except (OSError, ValueError, EOFError):
        logging.warning("No usable live-combat extension")
    return None


def current_estimate(frame, vocab):
    """Keep the identity visible when we cannot defend a numeric prediction."""
    try:
        s = combat_features(frame, vocab)
        if not s:
            return {"reason": "unsupported"}
        b = load_bundle()
        if not b or (int(frame.vocab_hash) & 0xffffffff) != b["vocab_hash"]:
            return {"reason": "version"}
        key = signature(s)
        support = b["support"].get(key, {})
        n, role_n = support.get("total", 0), support.get(s["character"], 0)
        info = {"phase": phase(s), "support": n, "character_support": role_n,
                "turn": s["turn"], "scope": "visible_only"}
        if n < b["min_support"] or not role_n:
            return {**info, "reason": "rare" if n else "unseen"}
        if s["enemy_hp"] is None or s["enemy_max_hp"] is None:
            return {**info, "reason": "hidden_hp"}
        p, loss, spent = evaluate(b, s)
        exp_pots, loss_q90 = evaluate_extras(b, s, spent)
        if not all(math.isfinite(x) for x in (p, loss)):
            return {**info, "reason": "invalid"}
        out = {
            **info,
            "scope": "historical_policy",
            "death": round(p, 6),
            "net_loss": round(loss, 2),
            "survival_hp": round((s["hp"] - loss) / (1.0 - p), 2) if p < .99999 else None,
            "fewer_potions_if_alive": None if spent is None else round(spent, 5),
            "risk": "high" if p >= .15 else "watch" if p >= .03 else "low",
        }
        if exp_pots is not None and math.isfinite(exp_pots):
            out["expected_pots_spent"] = round(exp_pots, 5)
            out["potion_target"] = "net_decrease_at_reward"
        if loss_q90 is not None and math.isfinite(loss_q90):
            out["loss_q90_scope"] = "if_alive"
            out["loss_q90"] = round(loss_q90, 2)
        return out
    except (ValueError, TypeError, ArithmeticError, IndexError, KeyError, AttributeError):
        logging.exception("Combat estimate not available")
        return {"reason": "invalid"}
