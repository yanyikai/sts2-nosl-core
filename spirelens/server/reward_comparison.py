"""Pair a visible reward with the policy's actual top row. No motive inference.

Numbers below describe a conditional sequence of plays at printed costs, never
an expected draw, run outcome, selected card in the future, or policy score.
"""
from __future__ import annotations

from collections import Counter

from choice_explainer import _level, _var
from pick_history import POISON


# v0.114.0 single-player catalog. Some other Cards variables count *discards*.
# Knife Trap replays existing Shivs. Neither it nor a Shiv buff generates any.
_FIXED = {
    "BLADE_DANCE": "Cards", "CLOAK_AND_DAGGER": "Cards", "BLADE_OF_INK": "Cards",
    "HIDDEN_DAGGERS": "Shivs", "LEADING_STRIKE": "Shivs", "FAN_OF_KNIVES": "Shivs",
    "UP_MY_SLEEVE": "Cards",
}
_VARIABLE = {"INFINITE_BLADES", "STORM_OF_STEEL", "THE_MOON"}


def _pick_pair(choices, policy, focus):
    if not policy or policy.get("mounted") is False or policy.get("ok") is False:
        return None
    by_id = {row["action_idx"]: row for row in choices}
    top = policy.get("top_action_idx")
    if len(by_id) != len(choices) or type(top) is not int or top < 0 or top not in by_id:
        return None
    ranked = policy.get("candidates") or ()
    banned = {c["action_idx"] for c in ranked if c.get("banned")}
    if top in banned:
        return None
    if focus is not None:
        if type(focus) is not int or focus not in by_id or focus == top or focus in banned:
            return None
        return by_id[top], by_id[focus]
    ranks = {c["action_idx"]: i for i, c in enumerate(ranked)}
    alternatives = [r for r in choices if r["action_idx"] != top and r["action_idx"] not in banned]
    if not alternatives:
        return None
    return by_id[top], min(alternatives, key=lambda r: (
        r.get("card_id") != "ACCURACY", r["kind"] != "take",
        ranks.get(r["action_idx"], len(ranks)), r.get("offer_pos", -1), r["action_idx"]))


def _describe(row, tr):
    name = row["name"]
    brief = row.get("brief", "").strip().rstrip("。.")
    if not brief:
        return tr(f"{name}的具体效果未核实。", f"The effect of {name} is unverified.")
    return tr(f"{name} · {brief}。", f"{name} — {brief}.")


def _sources(state, engine):
    """Group by exact card level. Never silently price an enchanted or unknown variant."""
    deck = Counter()
    unknown = 0
    for cid, level, enchantment, count in state.get("deck", ()):
        if count <= 0:
            continue
        info = _level(engine.builder, cid, level)
        if not info or enchantment:
            unknown += count
        elif cid in _FIXED or cid in _VARIABLE:
            deck[cid, level] += count
    sources = []
    for (cid, level), count in sorted(deck.items()):
        info = _level(engine.builder, cid, level)
        n = _var(info, _FIXED[cid]) if cid in _FIXED else None
        fee = info.get("energy_cost")
        if ((cid in _FIXED and not (isinstance(n, int) and n > 0))
                or not isinstance(fee, int) or fee < 0 or info.get("costs_x")
                or info.get("multiplayer_constraint") == "MultiplayerOnly"):
            unknown += count
            continue
        sources.append((cid, level, count, n, fee))
    return sources, unknown


def _shiv_example(source, bonus, setup, budget, engine, lang, tr):
    cid, level, copies, n, fee = source
    name = engine.card_label(cid, level, lang=lang)
    if copies > 1:
        name += f" ×{copies}"
    if cid == "INFINITE_BLADES":
        return tr(f"{name}启动后，每回合开始给 1 把。打出才多 {bonus} 伤，启动当下不给刀。",
                  f"{name} gives one Shiv at turn start, not on setup. Playing it adds {bonus} damage.")
    if cid == "STORM_OF_STEEL":
        return tr(f"{name}每弃一张给一把。若弃 2 张、两把都打出，基础多 {2 * bonus} 伤。",
                  f"{name} gives one Shiv per discard. Discard two and play both for +{2 * bonus} base damage.")
    if cid == "THE_MOON":
        return tr(f"{name}只填空余手牌位。若能放下并打出 2 把，基础多 {2 * bonus} 伤。",
                  f"{name} fills free hand slots. Room for two Shivs and playing both means +{2 * bonus} base damage.")
    qualifier = ""
    if cid == "HIDDEN_DAGGERS":
        discard = _var(_level(engine.builder, cid, level), "Cards")
        if discard is None:
            return tr(f"{name}还要弃牌，实际收益未核实。", f"{name} also discards cards. Exact benefit unverified.")
        qualifier = tr(f"要弃 {discard} 张，", f"discard {discard}, ")
    elif cid == "BLADE_DANCE":
        qualifier = tr("打出会消耗，", "exhausts, ")
    elif cid == "FAN_OF_KNIVES":
        qualifier = tr("小刀改打全体，", "Shivs hit all enemies, ")
    total = setup + fee
    extra = tr("每个目标", " per target") if cid == "FAN_OF_KNIVES" else ""
    result = tr(f"以{name}为例，{qualifier}每次产 {n} 把。若本轮全打，{extra}基础多 {bonus * n} 伤。",
                f"{name} — {qualifier}{n} Shivs per play. Play all this turn for +{bonus * n} base damage{extra}.")
    if budget and total > budget:
        result += tr(f"同轮启动共需 {total} 费，超过基础 {budget} 费。",
                     f"Both cost {total} energy together, above your base {budget}.")
    return result


def _accuracy(state, accuracy, other, engine, lang, tr):
    info = _level(engine.builder, "ACCURACY", accuracy.get("upgrade", 0))
    fee, bonus = info.get("energy_cost"), _var(info, "AccuracyPower")
    if accuracy.get("enchantment") or not isinstance(fee, int) or fee < 0 or not isinstance(bonus, int) or bonus <= 0:
        return (_describe(other, tr),
                tr("精准的等级或附魔效果未核实，不估算每把增伤。",
                   "Accuracy's level or enchantment is unverified. No bonus estimate."))
    sources, unknown = _sources(state, engine)
    count = sum(s[2] for s in sources)
    accuracy_name = accuracy["name"] if lang.lower().startswith("en") else ("精准+" if accuracy.get("upgrade") else "精准")
    setup = tr(f"{accuracy_name}先花 {fee} 费，之后每把小刀加 {bonus} 伤。",
               f"{accuracy_name} costs {fee} energy, then adds {bonus} per Shiv.")
    if count:
        # Use one actual producer as an example. Combining the entire deck
        # assumes simultaneous draws, enough hand slots, energy and play count.
        budget = state.get("max_energy", 0)
        example = min(sources, key=lambda s: (s[3] is None, bool(budget and fee + s[4] > budget), -s[2], s[4], s[0]))
        evidence = tr(f"牌组有 {count} 张已确认的产刀牌。", f"{count} confirmed Shiv generator(s). ")
        evidence += _shiv_example(example, bonus, fee, budget, engine, lang, tr)
    else:
        evidence = tr("现有牌组未确认产刀牌。", "No confirmed Shiv generator in the current deck.")
        scroll = any(r and r[0] == "NINJA_SCROLL" for r in state.get("relics", ()))
        potion = "CUNNING_POTION" in state.get("potions", ())
        # v0.114.0 catalog: NINJA_SCROLL.Shivs and CUNNING_POTION.Cards are both 3.
        if scroll:
            evidence += tr(f"卷轴开局给 3 把，若先启动再全打，基础多 {3 * bonus} 伤。",
                           f" The scroll gives 3 opening Shivs. Set up before all three for +{3 * bonus} base damage.")
        if potion:
            evidence += tr(f"药水一次给 3 把小刀+，启动后全打基础多 {3 * bonus} 伤。",
                           f" The potion gives 3 upgraded Shivs once, +{3 * bonus} base damage if all follow setup.")
        if not scroll and not potion:
            evidence += tr("只拿精准不会得到小刀。", " Accuracy does not make Shivs.")
    if unknown:
        evidence += tr(f"另有 {unknown} 张附魔或未知牌未计。", f" Excludes {unknown} enchanted or unknown cards.")
    opportunity = tr("先用掉的刀不补伤，没接刀就没增伤。", "Earlier Shivs gain nothing. No follow-up means no bonus.")
    contrast = _describe(other, tr)
    if not other.get("enchantment") and other.get("card_id") in POISON:
        cid = other["card_id"]
        info = _level(engine.builder, cid, other.get("upgrade", 0))
        amount = _var(info, "PoisonPower")
        if amount:
            name = other["name"]
            if cid == "OUTBREAK":
                contrast = tr(f"{name}能直接给全体上 {amount} 层毒并立刻结算。",
                              f"{name} applies {amount} Poison to all enemies and triggers it immediately.")
            elif cid == "HAZE" and _var(info, "WeakPower"):
                contrast = tr(f"{name}不用等刀，给全体上毒的同时还能用虚弱减伤。",
                              f"{name} needs no Shivs and applies Weak as well as Poison to all enemies.")
            elif cid == "BOUNCING_FLASK" and _var(info, "Repeat"):
                contrast = tr(f"{name}能单独上毒，但多个目标时毒层可能分散。",
                              f"{name} works alone, though random hits may split the Poison.")
            elif cid == "POISONED_STAB":
                contrast = tr(f"{name}单独抽到就能打伤害并上毒，毒伤要等结算。",
                              f"{name} deals damage on its own, with Poison damage later.")
            else:
                contrast = tr(f"{name}单独抽到就能上 {amount} 层毒，但伤害要等结算。",
                              f"{name} applies {amount} Poison on its own, with damage later.")
    if not other.get("enchantment") and other.get("card_id") in _FIXED:
        cid = other["card_id"]
        source = _level(engine.builder, cid, other.get("upgrade", 0))
        amount = _var(source, _FIXED[cid])
        if amount and cid in ("LEADING_STRIKE", "BLADE_OF_INK", "UP_MY_SLEEVE"):
            contrast = tr(f"{other['name']}本身就给 {amount} 把刀。", f"{other['name']} itself gives {amount} Shivs.")
    return tr("", " ").join((setup, opportunity, contrast)), evidence


def _deck_trade(state, preferred, focus, engine, lang, tr):
    """A specific mechanism in the current deck takes precedence over generic counts."""
    deck = Counter()
    for cid, level, ench, count in state.get("deck", ()):
        if count > 0 and not ench and _level(engine.builder, cid, level):
            deck[cid, level] += count
    for row in (focus, preferred):
        if row["kind"] != "take" or row.get("enchantment"):
            continue
        fit = row.get("fit") or ""
        if any(engine.card_label(cid, level, lang=lang) in fit for cid, level in deck):
            return fit
    for row in (focus, preferred):
        if row["kind"] != "take" or row.get("enchantment"):
            continue
        cid = row["card_id"]
        info = _level(engine.builder, cid, row.get("upgrade", 0))
        if not info:
            continue
        copies = sum(n for (name, _), n in deck.items() if name == cid)
        if copies:
            name = engine.card_label(cid, 0, lang=lang)
            return tr(f"已有 {copies} 张{name}。再拿更容易抽到，也可能同手重复。",
                      f"Existing copies of {name} total {copies}. Another improves access but may duplicate a draw.")
        if info.get("gains_block"):
            n = sum(count for (name, level), count in deck.items()
                    if _level(engine.builder, name, level).get("gains_block"))
            return tr(f"已有 {n} 张基础牌面能给格挡的牌。{row['name']}再添一个来源，触发条件仍要满足。",
                      f"{n} known cards can grant Block. {row['name']} adds another source, subject to its conditions.")
        if info.get("type") == "Attack":
            n = sum(count for (name, level), count in deck.items()
                    if _level(engine.builder, name, level).get("type") == "Attack")
            return tr(f"已有 {n} 张可确认的攻击牌。拿{row['name']}再加一张，也占一次抽牌。",
                      f"{n} known Attacks already. {row['name']} adds another and uses a draw.")
    return tr("没有可核实的额外配合，无法从排序判断原因。",
              "No further verified interaction. The ranking alone cannot explain the preference.")


def _tradeoff(preferred, focus, engine, tr):
    """Describe what changes when choosing one option over the other, without repeating both rows."""
    if any(row.get("enchantment") for row in (preferred, focus)):
        return tr("附魔可能改变这次比较，只列基础牌面。", "Enchantments may change the comparison. Base effects only.")
    by_id = {row.get("card_id"): row for row in (preferred, focus)}
    if any(row["kind"] == "skip" for row in (preferred, focus)):
        card = next((r for r in (preferred, focus) if r["kind"] == "take"), None)
        if card:
            return tr(f"跳过能维持原来的抽牌频率。拿{card['name']}会占一个抽牌位，换来{card.get('now') or card['brief']}",
                      f"Skipping preserves draw density. {card['name']} uses a draw to provide {card.get('now') or card['brief']}")
    if not all(row["kind"] == "take" and _level(engine.builder, row["card_id"], row["upgrade"])
               for row in (preferred, focus)):
        return tr("", " ").join(_describe(r, tr) for r in (preferred, focus))
    if "HIDDEN_DAGGERS" in by_id and "DAGGER_THROW" in by_id:
        hidden = by_id["HIDDEN_DAGGERS"]["name"]
        throw = by_id["DAGGER_THROW"]["name"]
        return tr(f"手里有两张闲牌，{hidden}能省下能量，分开补刀。只舍得弃一张时，{throw}先抽再弃，能留下关键牌。",
                  f"With two spare cards, {hidden} saves energy and splits damage. With only one to spare, {throw} draws before discarding.")
    if "HIDDEN_DAGGERS" in by_id and "ANTICIPATE" in by_id:
        return tr("两张都不花能量。想补刀要舍得弃两张，想靠敏捷少掉血则要同回合再打格挡牌。",
                  "Both cost zero. Shivs need two discards. Dexterity needs a Block card this turn.")
    if "PIERCING_WAIL" in by_id and "ANTICIPATE" in by_id:
        return tr("多段、多敌攻击时，减力能逐段生效。敏捷要配合格挡牌，优势是不用多付能量。",
                  "Strength loss can affect multiple hits and enemies. Dexterity needs Block cards but costs no extra energy.")
    # An actual printed limitation is more useful than repeating both names and damage lines.
    for row in (preferred, focus):
        if row.get("future") and row["future"] != row.get("brief"):
            return tr(f"{row['name']}的取舍 · {row['future']}", f"{row['name']} trade-off · {row['future']}")
    return tr("", " ").join(_describe(r, tr) for r in (preferred, focus))


def build_reward_comparison(state, choices, engine, lang, policy, *, focus_action=None):
    """Return one pair keyed by *native* action indices, or None without a valid contrast."""
    pair = _pick_pair(choices, policy, focus_action)
    if pair is None:
        return None
    preferred, focus = pair
    lang = lang or "zh"
    english = lang.lower().startswith("en")

    def tr(zh, en):
        return en if english else zh

    a, b = preferred["name"], focus["name"]
    question = tr(f"为什么首选{a}，不选{b}？", f"Why is {a} ranked above {b}?")
    if (preferred["kind"] == focus["kind"] == "take"
            and all(preferred.get(k) == focus.get(k) for k in ("card_id", "upgrade", "enchantment"))):
        answer = tr("两张的牌名、升级和附魔标识相同。", "Same card, upgrade and enchantment ID.")
        evidence = tr("没有证据表明拿其中一张更好。", "No evidence that either copy is better.")
    elif "ACCURACY" in (preferred.get("card_id"), focus.get("card_id")):
        accuracy, other = (preferred, focus) if preferred.get("card_id") == "ACCURACY" else (focus, preferred)
        answer, evidence = _accuracy(state, accuracy, other, engine, lang, tr)
    else:
        answer = _tradeoff(preferred, focus, engine, tr)
        evidence = _deck_trade(state, preferred, focus, engine, lang, tr)
    return dict(focus_action=focus["action_idx"], preferred_action=preferred["action_idx"],
                question=question, answer=answer, evidence=evidence)


def build_advisor_choice_views(
    state,
    choices,
    engine,
    lang,
    policy,
    flips,
    pick_history=None,
):
    """Build single-screen P5 views per native action_idx (collapsed summary + detailed evidence).

    Collapsed view exposes strictly: one concise difference, one limitation, and a
    prominent "何时改选" line, tagged by source (实测 / 机制 / 规则 / 尚未验证).
    Raw score gaps, shares, replay errors, versioned historical counts, and scope
    notes live strictly in ``details``.
    """
    lang = lang or "zh"
    en = lang.lower().startswith("en")

    def tr(zh, en_s):
        return en_s if en else zh

    mounted = bool(policy and policy.get("mounted") is True)
    audit = (policy or {}).get("audit") or {}
    gaps = (policy or {}).get("gaps") or {}
    gap_by_row = gaps.get("by_action") or {}
    conflict = bool(audit.get("external_conflict", False))
    top_idx = int(policy.get("top_action_idx", -1)) if mounted else -1
    by_idx = {int(c["action_idx"]): c for c in choices}
    top_choice = by_idx.get(top_idx)

    # Choose default comparison focus (matches existing _pick_pair priority).
    default_pair = None if (conflict or not mounted) else build_reward_comparison(state, choices, engine, lang, policy)
    default_focus = default_pair["focus_action"] if default_pair else (top_idx if top_idx in by_idx else (choices[0]["action_idx"] if choices else -1))

    flips_status = (flips or {}).get("status", "unavailable")
    flips_by_act = (flips or {}).get("by_action") or {}
    rule_changed = bool(audit.get("rule_changed_choice", False))
    raw_top_idx = audit.get("raw_top_action_idx")
    raw_top_choice = by_idx.get(raw_top_idx) if isinstance(raw_top_idx, int) else None
    rule_change_text = str(audit.get("rule_change_text") or "")

    views = {}
    for choice in choices:
        b_idx = int(choice["action_idx"])
        b_name = choice["name"]
        g = gap_by_row.get(str(b_idx)) or {}
        fb = flips_by_act.get(str(b_idx)) or {}
        is_banned = bool(g.get("banned", False))

        if conflict:
            note = str(audit.get("alignment_note") or tr("外部 Advisor 与本地复算首选冲突，已停止生成理由。",
                                                         "External Advisor conflicts with local recompute; reasons paused."))
            views[str(b_idx)] = {
                "action_idx": b_idx,
                "title": tr("首选冲突 · 已暂停解释", "Choice conflict — paused"),
                "difference": tr(f"冲突 · {note}", f"Conflict · {note}"),
                "limitation": tr(f"机制 · {b_name}：{choice.get('brief', '')}", f"Mech · {b_name}: {choice.get('brief', '')}"),
                "when_switch": tr("何时改选 · 首选冲突，暂不推断改选条件", "Switch · Paused due to conflict"),
                "details": note,
            }
            continue

        if not mounted or top_choice is None:
            brief = choice.get("brief", "")
            future = choice.get("future", "")
            views[str(b_idx)] = {
                "action_idx": b_idx,
                "title": tr(f"选牌 · {b_name}", f"Reward · {b_name}"),
                "difference": tr(f"机制 · {brief}", f"Mech · {brief}") if brief else "",
                "limitation": tr(f"机制 · {future}", f"Mech · {future}") if (future and future != brief) else "",
                "when_switch": tr("何时改选 · 未挂载策略，仅比较机制与对局", "Switch · Policy not mounted"),
                "details": "\n".join(x for x in (
                    tr(f"[机制] {choice.get('now', '')}", f"[Mech] {choice.get('now', '')}") if choice.get("now") else "",
                    choice.get("fit", ""),
                    choice.get("future", ""),
                    tr(f"[对局参考] {choice.get('threat', '')}", f"[Matchup ref] {choice.get('threat', '')}") if choice.get("threat") else "",
                    choice.get("cost", ""),
                ) if x),
            }
            continue

        a_name = top_choice["name"]
        if is_banned:
            ban_reason = str(g.get("ban_reason") or tr("被规则限制屏蔽", "Masked by rule"))
            views[str(b_idx)] = {
                "action_idx": b_idx,
                "title": tr(f"规则限制 · {b_name}", f"Restricted · {b_name}"),
                "difference": tr(f"规则 · {b_name}未参与最终排序：{ban_reason}。", f"Rule · {b_name} masked: {ban_reason}."),
                "limitation": tr(f"机制 · {b_name}：{choice.get('brief', '')}", f"Mech · {b_name}: {choice.get('brief', '')}"),
                "when_switch": tr(f"何时改选 · 规则限制（{ban_reason}）", f"Switch · Restricted ({ban_reason})"),
                "details": fb.get("details") or tr(
                    f"[规则] {ban_reason}。被屏蔽动作不使用数值哨兵计算分差。",
                    f"[Rule] {ban_reason}. Masked rows never use sentinel values as score gaps.",
                ),
            }
            continue

        # Legal action (either B == A or B != A).
        pair = (
            build_reward_comparison(state, choices, engine, lang, policy, focus_action=b_idx)
            if b_idx != top_idx
            else default_pair
        )
        if b_idx == top_idx:
            if rule_changed:
                title = tr(f"规则改选 · {a_name}", f"Rule pick · {a_name}")
            elif pair and pair.get("question"):
                title = pair["question"]
            else:
                title = tr(f"本地首选 · {a_name}", f"Local pick · {a_name}")
        elif top_choice["kind"] == "skip":
            title = tr(f"为什么首选跳过，不拿{b_name}？", f"Why Skip over {b_name}?")
        elif choice["kind"] == "skip":
            title = tr(f"为什么首选{a_name}，不跳过？", f"Why {a_name} over Skip?")
        else:
            title = pair["question"] if (pair and pair.get("question")) else tr(f"为什么首选{a_name}，不选{b_name}？", f"Why {a_name} over {b_name}?")

        # Default line 1: one concise difference (rule override OR mechanism + verified vs-Skip fact).
        if rule_changed and (b_idx == top_idx or b_idx == raw_top_idx):
            raw_nm = raw_top_choice["name"] if raw_top_choice else f"#{raw_top_idx}"
            diff_line = tr(
                f"规则 · 原始评分领先{raw_nm}，因「{rule_change_text}」最终改选{a_name}。",
                f"Rule · Raw score favored {raw_nm}; {rule_change_text} changed final pick to {a_name}.",
            )
        else:
            ans = (pair or {}).get("answer") or choice.get("brief", "")
            diff_line = tr(f"机制 · {ans}", f"Mech · {ans}") if ans else ""
            # Answer "B vs Skip" concisely when A != Skip and B != Skip and Skip exists.
            if b_idx != top_idx and not g.get("a_is_skip") and not g.get("is_skip"):
                if g.get("d_b_s") is not None:
                    vs_skip = (
                        tr(f"实测 · {b_name}当前排在跳过之后。", f"Tested · {b_name} ranks behind Skip.")
                        if g["d_b_s"] < 0
                        else tr(f"实测 · {b_name}高于跳过，但仍落后{a_name}。", f"Tested · {b_name} beats Skip, still behind {a_name}.")
                    )
                    if fb.get("probe_note_short"):
                        vs_skip = fb["probe_note_short"]
                    diff_line = (diff_line + (" " if en else "") + vs_skip).strip()
                elif gaps.get("skip_action_idx") is None:
                    no_skip = tr("实测 · 本帧无合法跳过。", "Tested · No legal Skip here.")
                    diff_line = (diff_line + (" " if en else "") + no_skip).strip()

        # Default line 2: one concise limitation / deck condition.
        ev_text = (pair or {}).get("evidence") or choice.get("future") or choice.get("fit") or ""
        lim_line = tr(f"机制 · {ev_text}", f"Mech · {ev_text}") if ev_text else ""

        # Default line 3: prominent "何时改选" for THIS choice B!
        if flips_status == "pending":
            when_line = tr("何时改选 · 尚未验证（正在复核…）", "Switch · Not yet verified (checking…)")
        elif fb.get("when_switch_short"):
            when_line = tr("何时改选 · ", "Switch · ") + fb["when_switch_short"]
        elif flips_status == "partial":
            when_line = tr("何时改选 · 尚未验证（", "Switch · Not yet verified (") + str((flips or {}).get("summary", "")) + tr("）", ")")
        else:
            when_line = tr("何时改选 · 尚未验证（", "Switch · Not yet verified (") + str((flips or {}).get("summary", tr("本帧未完成复核", "not verified"))) + tr("）", ")")

        # Details pane: numbers, replay error, alignment/scope, mechanism details, matchup ref, versioned history.
        detail_parts = []
        align_lbl = str(audit.get("alignment_label") or "")
        align_note = str(audit.get("alignment_note") or "")
        model_file = str(audit.get("model_file") or policy.get("model_file") or "")
        if align_lbl or model_file:
            detail_parts.append(
                tr(f"[范围] {align_lbl} · {model_file}（{audit.get('precision', 'float32')}）",
                   f"[Scope] {align_lbl} · {model_file} ({audit.get('precision', 'float32')})")
            )
            if align_note:
                detail_parts.append(align_note)
        if fb.get("details"):
            detail_parts.append(tr("[实测] ", "[Tested] ") + fb["details"])
        elif g:
            rank_s = f"#{g.get('rank')}" if g.get("rank") else "—"
            d_ab = g.get("d_a_b")
            d_bs = g.get("d_b_s")
            gap_bits = [tr(f"策略排序第 {rank_s}（份额 {float(g.get('share', 0.0))*100:.2f}%）",
                           f"Policy rank {rank_s} (share {float(g.get('share', 0.0))*100:.2f}%)")]
            if d_ab is not None and b_idx != top_idx:
                gap_bits.append(f"D(A,B)={d_ab:+.3f}")
            if d_bs is not None and not g.get("a_is_skip"):
                gap_bits.append(f"D(B,S)={d_bs:+.3f}")
            detail_parts.append(tr("[实测] ", "[Tested] ") + " · ".join(gap_bits))

        # Mechanism & matchup reference (clearly separated from Advisor motive!).
        mech_bits = []
        seen_m = {choice.get("brief", "")}
        for field in ("now", "fit", "future", "cost"):
            val = choice.get(field)
            if val and val not in seen_m:
                seen_m.add(val)
                mech_bits.append(val)
        if mech_bits:
            detail_parts.append(tr("[机制] ", "[Mech] ") + " ".join(mech_bits))
        if choice.get("threat"):
            detail_parts.append(tr("[对局参考] ", "[Matchup ref] ") + choice["threat"])

        # Historical counts strictly in Details, only when applicable and version-labeled!
        if pick_history and (
            choice.get("card_id") == "ACCURACY"
            or (b_idx == top_idx and any(c.get("card_id") == "ACCURACY" for c in choices))
        ):
            v22_r = pick_history.get("v22_rescore")
            mounted_sha = str(audit.get("model_sha256") or "")
            if (
                isinstance(v22_r, dict)
                and v22_r.get("summary")
                and mounted_sha
                and mounted_sha == v22_r.get("weight_sha256")
            ):
                detail_parts.append(tr("[实测·同权重重打分] ", "[Tested · same-weight rescore] ") + str(v22_r["summary"]))
            detail_parts.append(
                tr("[历史·旧策略对照] ", "[History · legacy policy] ")
                + str(pick_history.get("summary", ""))
                + ("\n" + str(pick_history.get("details", "")) if pick_history.get("details") else "")
            )

        views[str(b_idx)] = {
            "action_idx": b_idx,
            "title": title,
            "difference": diff_line,
            "limitation": lim_line,
            "when_switch": when_line,
            "details": "\n".join(p for p in detail_parts if p).strip(),
        }

    return {
        "default_action_idx": int(default_focus),
        "alignment": str(audit.get("alignment") or ("unmounted" if not mounted else "local_policy")),
        "alignment_label": str(audit.get("alignment_label") or (tr("纯教练", "Coach") if not mounted else tr("本地策略", "Local"))),
        "conflict": conflict,
        "by_action": views,
    }
