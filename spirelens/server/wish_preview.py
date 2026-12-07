"""Reward-only, read-only comparisons. Matchups are direct fights, not route or policy values."""
from __future__ import annotations

import logging
import math

from radar_engine import edit_deck, normalize_lang


def _prob(x):
    return type(x) in (float, int) and math.isfinite(x) and 0 <= x <= 1


def _pool(state, engine, snapshot):
    # Validate against this character's single-player collectible catalog. Neither a
    # missing snapshot nor a different class authorizes falling back to a full pool.
    char = state.get("character")
    if not isinstance(snapshot, dict) or snapshot.get("character") != char:
        return []
    cards = snapshot.get("cards")
    if not isinstance(cards, list) or not all(isinstance(cid, str) for cid in cards):
        return []
    return sorted(set(cards).intersection(engine.char_pools.get(char, ())))


def _targets(radar, state):
    for group in ("elites", "hard_normals", "bosses"):
        for foe in radar.get(group, ()):
            eid = foe.get("encounter_id")
            if not eid or not _prob(foe.get("p_death")):
                continue
            if group == "elites" and (foe.get("is_last_elite") or eid == state.get("last_elite_encounter")):
                continue
            if group == "bosses" and not foe.get("is_visible_boss"):
                continue
            yield eid, group, foe


def _identity(row):
    return row.get("card_id"), row.get("upgrade", 0), row.get("enchantment") or ""


def _add(state, cid, upgrade=0, enchantment=""):
    return dict(state, deck=edit_deck(state["deck"], add_cards=[(cid, upgrade, enchantment, 1)]))


def _followups(state, pool, engine, lang, targets):
    """For each fight measure D+c+x against D+c, never reuse the D+x ranking."""
    candidates = [dict(edit_kind="add_card", card_id=cid, upgrade=0, enchantment="",
                       label=cid, state=_add(state, cid)) for cid in pool]
    rows = engine.evaluate_counterfactuals(state, candidates, lang=lang)
    owned = {cid for cid, _, _, count in state["deck"] if count > 0}
    result = {}
    for eid in targets:
        options = []
        for row in rows:
            pair = row.get("per_encounter_after", {}).get(eid, {})
            before, after = pair.get("p_death_before"), pair.get("p_death_after")
            if not (_prob(before) and _prob(after)):
                continue
            dp = pair.get("delta_p_death", round(after - before, 4))
            hp0, hp1 = pair.get("exp_rem_hp_before"), pair.get("exp_rem_hp_after")
            dh = round(hp1 - hp0, 1) if hp0 is not None and hp1 is not None else None
            # A display threshold, not a significance test. Do not promote a lethal
            # regression as a solution simply because surviving runs look better.
            if dp > 0 or (dp > -.01 and (dh is None or dh < 1)):
                continue
            cid = row["card_id"]
            options.append(dict(card_id=cid, display_name=engine.card_label(cid, 0, lang=lang),
                                another_copy=cid in owned, delta_p_death=dp, delta_exp_rem_hp=dh))
        options.sort(key=lambda x: (x["delta_p_death"], -(x["delta_exp_rem_hp"] or 0), x["card_id"]))
        result[eid] = options[:3]
    return result


def build_wish_preview(state, radar, choices, counterfactuals, engine, pool, lang="zh"):
    """Preserve every legal reward action, including identical offers and non-pick alternatives."""
    def tr(zh, en):
        return en if normalize_lang(lang) == "en" else zh

    targets = dict((eid, (group, foe)) for eid, group, foe in _targets(radar, state))
    confirmed = _pool(state, engine, pool)
    note = (tr(f"已解锁职业池 {len(confirmed)} 张，按未升级版试算，不保证出现。",
               f"{len(confirmed)} unlocked class cards. Base copies only. Offers not guaranteed.")
            if confirmed else tr("未确认解锁牌池，仅比较对局。", "Unlocks unknown. Matchups only."))
    relics = {row[0] for row in state.get("relics", ()) if row}
    if confirmed and relics & {"PRISMATIC_GEM", "DINGY_RUG"}:
        note += tr(" 未计遗物扩充的牌池。", " Extra relic pools excluded.")
    if confirmed and relics & {"FROZEN_EGG", "MOLTEN_EGG", "TOXIC_EGG", "FRESNEL_LENS"}:
        note += tr(" 未计遗物对新牌的改动。", " Relic changes to future cards excluded.")
    by_card = {_identity(row): row for row in counterfactuals if row.get("edit_kind") == "add_card"}
    original = dict(kind="original", action_idx=-1, name=tr("原牌组", "Current deck"))
    branches, scans = [], {}
    for choice in [original, *choices]:
        kind = choice["kind"]
        branch = dict(action_idx=choice["action_idx"], kind=kind, name=choice["name"],
                      offer_pos=choice.get("offer_pos", -1), needs=[], summary="")
        branches.append(branch)
        if kind not in ("original", "skip", "take"):
            branch["summary"] = (tr("重掷后的牌尚未揭示。", "Rerolled cards are unknown.")
                                 if kind == "reroll" else
                                 tr("独立奖励，不能按跳过估计。", "Separate reward. No skip assumption."))
            continue
        key = _identity(choice) if kind == "take" else None
        cf = by_card.get(key) if key else None
        if (radar.get("character_calibrated") is False or
                (key and (not cf or cf.get("model_level_capped") or key[1] > 3 or
                          (choice.get("cf_key") and choice["cf_key"] != cf.get("key"))))):
            branch["summary"] = tr("缺少可靠的同条件对照。", "No comparable estimate.")
            continue
        needs = branch["needs"]
        for eid, (group, foe) in targets.items():
            pair = cf.get("per_encounter_after", {}).get(eid, {}) if cf else {}
            before = pair.get("p_death_before") if cf else foe["p_death"]
            after = pair.get("p_death_after") if cf else before
            if not (_prob(before) and _prob(after)):
                continue
            needs.append(dict(encounter_id=eid, group=group, display_name=foe.get("display_name") or eid,
                              p_death_before=before, p_death_after=after,
                              delta_p_death=pair.get("delta_p_death", round(after-before, 4)),
                              exp_rem_hp_after=pair.get("exp_rem_hp_after") if cf else foe.get("exp_rem_hp"),
                              followups=[]))
        if not needs:
            branch["summary"] = tr("暂无逐战对照。", "No matchup comparison.")
            continue
        # A remote, near-saturated boss should not always eclipse the next local fight.
        needs.sort(key=lambda n: (n["group"] == "bosses", -n["p_death_after"], n["encounter_id"]))
        priority = needs[0] if needs[0]["p_death_after"] >= .01 else max(needs, key=lambda n: n["p_death_after"])
        worst = priority["display_name"]
        eased = min(needs, key=lambda n: n["delta_p_death"])
        hurt = max(needs, key=lambda n: n["delta_p_death"])
        parts = []
        if kind == "skip":
            parts.append(tr("跳过不加牌", "Skip adds no card"))
        if eased["delta_p_death"] <= -.01:
            name = eased["display_name"]
            parts.append(tr(f"缓解最多的是{name}", f"Most relief against {name}"))
        if hurt["delta_p_death"] >= .01:
            name = hurt["display_name"]
            parts.append(tr(f"{name}变险", f"Higher risk against {name}"))
        if not parts and kind == "take":
            parts.append(tr("死亡估计变化均不足 1 个百分点", "All death estimates shift by under 1 pp"))
        if priority["p_death_after"] >= .01:
            parts.append(tr(f"仍要留意{worst}", f"Watch {worst}"))
        else:
            parts.append(tr("当前对照死亡估计较低，留意余血", "Low estimated death risk. Check remaining HP"))
        branch["summary"] = tr("，", ". ").join(parts)
        if not confirmed:
            continue
        if key not in scans:
            try:
                deck = _add(state, *key) if key else state
                scans[key] = _followups(deck, confirmed, engine, lang, targets)
            except Exception as exc:
                # A failed optional scan must not discard the actual offer or its measured comparison.
                logging.getLogger(__name__).warning("Wish scan unavailable (%s)", type(exc).__name__)
                scans[key] = None
        if scans[key] is None:
            branch["summary"] += tr("。后续补强试算不可用。", ". Follow-up estimates unavailable.")
            continue
        for need in needs:
            need["followups"] = scans[key].get(need["encounter_id"], [])
    return dict(pool_size=len(confirmed), pool_note=note, branches=branches)
