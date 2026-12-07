"""Bilingual card-reward contrasts. Never infer a motive from a policy logit.

The action table is authoritative. The radar may coalesce identical deck edits,
and has no rows for alternatives such as reroll or skip.
"""
from __future__ import annotations

import re
from collections import Counter

from spire.schema import ActionCol, CardCol, Kind, OptionCol, OptionKind, Table, Verb


def _identity(row):
    return row.get("card_id", ""), int(row.get("upgrade", 0)), row.get("enchantment") or ""


def _offers(frame, vocab, cfs, labels):
    edits = [r for r in cfs if r.get("edit_kind") == "add_card" and r.get("card_id")]
    if frame is None or vocab is None:
        for pos, r in enumerate(sorted(edits, key=lambda r: r["action_idx"])):
            yield r["action_idx"], pos, "take", _identity(r), r
        return
    if int(frame.kind) != Kind.CARD_REWARD:
        return
    by_card = {_identity(r): r for r in edits}
    cards = frame.table(Table.CARDS)
    opts = frame.table(Table.OPTIONS)
    for i, action in enumerate(frame.table(Table.ACTIONS)):
        verb, src, row = (int(action[c]) for c in (ActionCol.VERB, ActionCol.SRC_TABLE, ActionCol.SRC_ROW))
        if verb == Verb.PICK_OFFER_CARD and src == Table.CARDS and 0 <= row < len(cards):
            offer = cards[row]
            eid = int(offer[CardCol.ENCHANT_ID])
            key = (vocab.name("card", int(offer[CardCol.CARD_ID])), int(offer[CardCol.UPGRADE_LEVEL]),
                   vocab.name("enchantment", eid) if eid > 1 else "")
            yield i, int(offer[CardCol.POS]), "take", key, by_card.get(key, {})
            continue
        if verb == Verb.SKIP:
            alt = "SKIP"
        elif (verb == Verb.CHOOSE_OPTION and src == Table.OPTIONS and 0 <= row < len(opts)
              and int(opts[row, OptionCol.KIND]) == OptionKind.CARD_REWARD_ALT):
            alt = vocab.name("card_reward_alt", int(opts[row, OptionCol.KEY_ID]))
        else:
            # Potion actions may coexist with a reward. They are not reward alternatives.
            continue
        kind = alt.lower() if alt in ("SKIP", "REROLL", "SACRIFICE") else "alternative"
        yield i, -1, kind, ("", 0, ""), {"label": labels[i] if i < len(labels) else alt}


def _level(builder, cid, up):
    # Do not silently explain a +3 card with the +1 text or values.
    levels = builder.card_levels_by_name.get(cid, ())
    return next((r for r in levels if r.get("level") == up), {})


def _var(info, name):
    return info.get("vars", {}).get(name, {}).get("base")


def _clauses(base):
    text = base.get("text", "").replace("[gold]", "").replace("[/gold]", "")
    return [s.strip() for s in text.splitlines()]


# In these cards a valid-looking standalone damage, block or resource clause
# leaves out the cost of using it. Keep each trade in one sentence in the
# overview. The detail pane also needs the restriction on its own.
_TRADES = {
    "THE_GAMBIT": ("本战此后受到未格挡的攻击伤害就会死亡", "any subsequent unblocked attack damage this combat kills you",
                   "本次挡 {Block}", "gain {Block} Block now"),
    "CLASH": ("手牌必须全是攻击牌", "requires an all-Attack hand",
              "打 {Damage}", "deal {Damage} damage"),
    "ENCORE": ("本回合只能再出 {EncorePower} 张牌", "only {EncorePower} more card this turn",
               "抽 {Cards} 张并获得 {Energy} 能量", "draw {Cards} and gain {Energy} energy"),
    "BORROWED_TIME": ("本回合每张牌额外耗 {ExtraCost} 费", "cards cost {ExtraCost} extra energy this turn",
                      "获得 {Energy} 能量", "gain {Energy} energy"),
    "PANIC_BUTTON": ("之后 {Turns} 回合不能从牌获得格挡", "then no Block from cards for {Turns} turns",
                     "挡 {Block}", "gain {Block} Block"),
    "BRIGHTEST_FLAME": ("失去 {MaxHp} 点生命上限", "lose {MaxHp} max HP",
                        "获 {Energy} 能量并抽 {Cards} 张", "gain {Energy} energy and draw {Cards}"),
    "BULK_UP": ("失去 {OrbSlots} 个充能球槽", "lose {OrbSlots} orb slot",
                "力量加 {StrengthPower}，敏捷加 {DexterityPower}", "gain {StrengthPower} Strength and {DexterityPower} Dexterity"),
    "HYPERBEAM": ("本回合失去 {FocusPower} 集中", "lose {FocusPower} Focus this turn",
                  "群伤 {Damage}", "deal {Damage} to all"),
    "FRIENDSHIP": ("失去 {StrengthPower} 力量", "lose {StrengthPower} Strength",
                   "每回合开始获得 {Energy} 能量", "gain {Energy} energy at each turn start"),
    "SHARED_FATE": ("自己失去 {PlayerStrengthLoss} 力量", "lose {PlayerStrengthLoss} Strength yourself",
                    "敌人失去 {EnemyStrengthLoss} 力量", "the enemy loses {EnemyStrengthLoss} Strength"),
    "BONE_SHARDS": ("奥斯提随后死亡", "Osty then dies",
                    "仅奥斯提存活时群伤 {OstyDamage} 并挡 {Block}", "if Osty is alive, deal {OstyDamage} to all and gain {Block} Block"),
    "FIEND_FIRE": ("消耗全部剩余手牌", "exhaust your remaining hand",
                   "每消耗一张打 {Damage}", "deal {Damage} per card exhausted"),
    "SECOND_WIND": ("消耗手中全部非攻击牌", "exhaust all non-Attacks in hand",
                    "每消耗一张挡 {Block}", "gain {Block} Block per card exhausted"),
    "FLAK_CANNON": ("消耗所有状态牌", "exhaust all your Status cards",
                    "每消耗一张随机打 {Damage}", "deal {Damage} to a random enemy per card exhausted"),
    "VOID_FORM": ("立即结束你的回合", "end your turn immediately",
                  "以后每回合前 {VoidFormPower} 张牌免费", "the first {VoidFormPower} cards each turn are free"),
    "CRIMSON_MANTLE": ("己方回合开始时失去 1 生命", "lose 1 HP at the start of your turn",
                       "同时获得 {CrimsonMantlePower} 格挡", "also gain {CrimsonMantlePower} Block"),
    "INFERNO": ("己方回合开始时失去 1 生命", "lose 1 HP at the start of your turn",
                "己方回合每次失血群伤 {InfernoPower}", "each HP loss on your turn deals {InfernoPower} to all"),
    "FIGHT_THROUGH": ("弃牌堆加入 2 张伤口", "add 2 Wounds to discard", "挡 {Block}", "gain {Block} Block"),
    "BOOST_AWAY": ("弃牌堆加入 1 张晕眩", "add a Dazed to discard", "挡 {Block}", "gain {Block} Block"),
    "GUNK_UP": ("弃牌堆加入 1 张黏液", "add a Slimed to discard", "打 {Damage} × {HitCount}", "deal {Damage} × {HitCount}"),
    "MIGHTY_SHIELD": ("抽牌堆加入 {Cards} 张晕眩", "add {Cards} Dazed to draw", "挡 {Block}", "gain {Block} Block"),
    "MIGHTY_WEAPON": ("抽牌堆加入 {Cards} 张晕眩", "add {Cards} Dazed to draw", "群伤 {Damage}", "deal {Damage} to all"),
    "TURBO": ("弃牌堆加入 1 张虚空", "add a Void to discard", "获得 {Energy} 能量", "gain {Energy} energy"),
}


def _trade(cid, info, tr):
    template = _TRADES.get(cid)
    if not template:
        return None
    risk, risk_en, gain, gain_en = template
    values = {k: v["base"] for k, v in info["vars"].items() if v.get("base") is not None}
    try:
        cost = tr(risk, risk_en).format_map(values)
        effect = tr(gain, gain_en).format_map(values)
    except KeyError:
        warning = tr("缺少该等级的代价数据，先核对牌面限制。", "Check this level's restrictions before playing.")
        return warning, warning
    first = cid in {"THE_GAMBIT", "CLASH", "FIEND_FIRE", "SECOND_WIND", "FLAK_CANNON",
                    "VOID_FORM", "INFERNO", "CRIMSON_MANTLE", "FRIENDSHIP", "BULK_UP", "SHARED_FATE"}
    return tr("，", ", ").join((cost, effect) if first else (effect, cost)), cost


# Preserve the trigger as part of the bonus. Values are from the selected
# catalog level, never an estimate of resources at an upcoming combat.
_BONUSES = {
    "FEED": ("致命时生命上限加 {MaxHp}", "on Fatal, gain {MaxHp} max HP"),
    "THE_HUNT": ("致命时额外获得一次卡牌奖励", "on Fatal, gain another card reward"),
    "SHOW_OFF": ("本回合若有非爪牙敌人死亡，此牌瞄准永久加 {ShowOffPower}",
                 "if a non-minion enemy dies this turn, this card permanently gains {ShowOffPower} Aim"),
    "SUNDER": ("此牌击杀时获得 {Energy} 能量", "gain {Energy} energy if this kills an enemy"),
    "ESCAPE_PLAN": ("若抽到技能牌则挡 {Block}", "gain {Block} Block if you draw a Skill"),
    "EVIL_EYE": ("本回合若已消耗过牌，再挡 {Block}", "gain {Block} more Block if you exhausted a card this turn"),
    "CHO_FIRM": ("若有箭，再挡 {Block}", "gain another {Block} Block if you have an Arrow"),
    "DEATHS_DOOR": ("本回合若施加过灾厄，额外挡 {Repeat} 次", "gain Block {Repeat} more times if you applied Doom this turn"),
    "DISMANTLE": ("目标易伤时一共打 {HitCount} 次", "hit {HitCount} times in total if the target is Vulnerable"),
    "SPITE": ("本回合若失去过生命，一共打 {HitCount} 次", "hit {HitCount} times in total if you lost HP this turn"),
    "FTL": ("本回合已出牌少于 {PlayMax} 张时抽 1 张", "draw one if you played fewer than {PlayMax} cards this turn"),
    "HEAVY_SHOT": ("瞄准加成生效 {AimMultiplier} 次", "Aim applies {AimMultiplier} times"),
    "COMPILE_DRIVER": ("每种不同的充能球抽 1 张", "draw one per distinct orb type"),
    "DELAY": ("下回合获得 {Energy} 能量", "gain {Energy} energy next turn"),
    "BOMBARDMENT": ("回合开始时若在消耗堆，自动打出", "play it from the exhaust pile at turn start if there"),
    "HOWL_FROM_BEYOND": ("回合结束时若在消耗堆，自动打出", "play it from the exhaust pile at turn end if there"),
    "FLAME_BARRIER": ("本回合每次受攻击反伤 {DamageBack}", "deal {DamageBack} back per attack this turn"),
    "SETUP_STRIKE": ("本回合获得 {StrengthPower} 力量", "gain {StrengthPower} Strength this turn"),
    "FOCUSED_STRIKE": ("本回合获得 {FocusPower} 集中", "gain {FocusPower} Focus this turn"),
    "STRANGLE": ("本回合此后每出一张牌目标失去 {StranglePower} 生命", "each further play this turn costs the target {StranglePower} HP"),
}


def _facts(cid, info, base, tr):
    """Only extract unconditional printed clauses. A Damage variable alone
    also occurs on conditional attacks, triggered powers and per-orb effects.
    """
    clauses = _clauses(base)
    facts = []
    loss = _var(info, "HpLoss")
    if "Lose {HpLoss:diff()} HP." in clauses and loss is not None:
        facts.append(tr(f"失去 {loss} 生命", f"lose {loss} HP"))
    dmg = _var(info, "Damage")
    if cid == "BOUNCING_FLASK":
        poison, repeats = _var(info, "PoisonPower"), _var(info, "Repeat")
        if poison and repeats:
            return tr(f"随机施毒 {repeats} 次，每次 {poison} 层", f"apply {poison} Poison to a random enemy {repeats} times")
    if cid == "HAZE":
        poison, weak = _var(info, "PoisonPower"), _var(info, "WeakPower")
        if poison and weak:
            return tr(f"全体中毒 {poison}、虚弱 {weak}", f"apply {poison} Poison and {weak} Weak to all enemies")
    if cid == "ASHEN_STRIKE":
        dmg = _var(info, "CalculationBase")
        extra = _var(info, "ExtraDamage")
        facts.append(tr(f"基础 {dmg} 伤，消耗堆每张再加 {extra}", f"{dmg} base damage, +{extra} per exhausted card"))
    elif cid == "BODY_SLAM":
        facts.append(tr("伤害取决于出牌时的格挡", "damage equals current Block"))
    elif cid == "PERFECTED_STRIKE":
        extra = _var(info, "ExtraDamage")
        facts.append(tr(f"每张名称含打击的牌额外加 {extra} 伤", f"+{extra} damage per card with Strike in its name"))
    elif dmg is not None:
        for line in clauses:
            line = line.replace("{HitCount:diff()}", "{HitCount}")
            if not re.fullmatch(r"(?:Deal|Shoot an Arrow to deal) \{Damage:diff\(\)\} damage(?: to ALL enemies| to a random enemy)?"
                                r"(?: twice| X times| \{HitCount:choose\(2\):twice\|\{HitCount\} times\}| \{HitCount\} times)?\.", line):
                continue
            times = ("X" if " X times" in line else 2 if " twice" in line else
                     _var(info, "HitCount") if "HitCount" in line else None)
            hit = f"{dmg} × {times}" if times else str(dmg)
            if "random enemy" in line:
                facts.append(tr(f"随机攻击 {hit}", f"{hit} to random enemies"))
            elif "ALL enemies" in line:
                facts.append(tr(f"群伤 {hit}", f"{hit} to all"))
            elif line.startswith("Shoot"):
                facts.append(tr(f"射箭打 {hit}", f"shoot an Arrow for {hit}"))
            else:
                facts.append(tr(f"打 {hit}", f"{hit} damage"))
            break
    for clause, var, zh, en in (
        ("Gain {Block:diff()} Block.", "Block", "挡", "Block"),
        ("Draw {Cards:diff()} card.", "Cards", "抽牌", "draw"),
        ("Draw {Cards:diff()} cards.", "Cards", "抽牌", "draw"),
        ("Draw {Cards:diff()} {Cards:plural:card|cards}.", "Cards", "抽牌", "draw"),
        ("Discard {Cards:diff()} {Cards:plural:card|cards}.", "Cards", "弃牌", "discard"),
        ("Apply {PoisonPower:diff()} Poison.", "PoisonPower", "施加中毒", "Poison"),
        ("Apply {VulnerablePower:diff()} Vulnerable.", "VulnerablePower", "施加易伤", "Vulnerable"),
        ("Apply {WeakPower:diff()} Weak.", "WeakPower", "施加虚弱", "Weak"),
        ("Gain {Stars:starIcons()}.", "Stars", "获得星星", "Stars"),
        ("Forge {Forge:diff()}.", "Forge", "锻造", "Forge"),
        ("Gain {StrengthPower:diff()} Strength.", "StrengthPower", "获得力量", "Strength"),
        ("Gain {DexterityPower:diff()} Dexterity.", "DexterityPower", "获得敏捷", "Dexterity"),
        ("Gain {FocusPower:diff()} Focus.", "FocusPower", "获得集中", "Focus"),
        ("Gain {Energy:energyIcons()}.", "Energy", "获得能量", "gain energy"),
        ("Next turn, gain {Energy:energyIcons()}.", "Energy", "下回合获得能量", "energy next turn"),
        ("Next turn, gain {Block:diff()} Block.", "Block", "下回合再挡", "Block next turn"),
        ("Next turn, draw {Cards:diff()} {Cards:plural:card|cards}.", "Cards", "下回合抽", "draw next turn"),
        ("Apply {Doom:diff()} Doom.", "Doom", "施加灾厄", "Doom"),
        ("Whenever a card is Exhausted, gain {Power:diff()} Block.", "Power", "每消耗一张牌获得格挡", "Block per exhaust"),
        ("Whenever you play a card, gain {AfterimagePower:diff()} Block.", "AfterimagePower", "每出一张牌获得格挡", "Block per card played"),
        ("Shivs deal {AccuracyPower:diff()} additional damage.", "AccuracyPower", "每把小刀增伤", "extra damage per Shiv"),
        ("At the start of your turn, apply {PoisonPerTurn:diff()} Poison to ALL enemies.", "PoisonPerTurn", "回合开始时全体中毒", "Poison to all at turn start"),
        ("Gain {DexterityPower:diff()} Dexterity this turn.", "DexterityPower", "本回合获得敏捷", "Dexterity this turn"),
        ("Whenever you draw a card this turn, apply {CorrosiveWave:diff()} Poison to ALL enemies.", "CorrosiveWave", "本回合每抽一张牌给全体上毒", "Poison to all per draw this turn"),
        ("Whenever an Attack deals unblocked damage, apply {EnvenomPower:diff()} Poison.", "EnvenomPower", "攻击造成未被格挡的伤害时上毒", "Poison per unblocked attack hit"),
        ("Whenever you draw a card during your turn, deal {SpeedsterPower:diff()} damage to ALL enemies.", "SpeedsterPower", "己方回合每抽一张牌群伤", "damage to all per draw on your turn"),
        ("Whenever you play a card, deal {SerpentFormPower:diff()} damage to a random enemy.", "SerpentFormPower", "每出一张牌随机打", "damage to a random enemy per card played"),
        ("Whenever you are attacked, deal {ThornsPower:diff()} damage back.", "ThornsPower", "每次受攻击反伤", "damage back per attack"),
        ("Apply {PoisonPower:diff()} Poison to ALL enemies.", "PoisonPower", "全体上毒", "Poison to all"),
        ("If the enemy has Poison, apply {PoisonPower:diff()} Poison.", "PoisonPower", "目标已中毒时再上毒", "additional Poison if already poisoned"),
        ("Apply {Power:diff()} Vulnerable.", "Power", "施加易伤", "Vulnerable"),
        ("Apply {DoomPower:diff()} Doom.", "DoomPower", "施加灾厄", "Doom"),
        ("The first Shiv you play each turn deals {PhantomBladesPower:diff()} additional damage.", "PhantomBladesPower", "每回合第一把小刀增伤", "bonus damage on the first Shiv each turn"),
        ("Add {Shivs:diff()} Shivs into your Hand.", "Shivs", "获得小刀", "add Shivs"),
        ("Can only be played if there are no cards in your Draw Pile. Deal {Damage:diff()} damage to ALL enemies.", "Damage", "仅抽牌堆为空时可用，群伤", "damage to all only with an empty draw pile"),
        ("Deal {Damage:diff()} damage to the enemy with the lowest HP.", "Damage", "对生命最低的敌人打", "damage to the lowest-HP enemy"),
        ("Gain {AimPower:diff()} Aim.", "AimPower", "获得瞄准", "Aim"),
        ("Summon {Summon:diff()}.", "Summon", "召唤", "Summon"),
        ("Osty deals {OstyDamage:diff()} damage.", "OstyDamage", "奥斯提攻击", "Osty damage"),
    ):
        value = _var(info, var)
        if value is not None and clause in clauses:
            facts.append(tr(f"{zh} {value}", f"{en} {value}"))
    for clause, zh, en in (
        ("Channel 1 Frost.", "生成一个冰霜球", "channel one Frost"),
        ("Channel 1 Lightning.", "生成一个闪电球", "channel one Lightning"),
        ("Channel 2 Frost.", "生成两个冰霜球", "channel two Frost"),
        ("Channel 1 Dark.", "生成一个黑暗球", "channel one Dark"),
        ("Double your Block.", "当前格挡翻倍", "double current Block"),
        ("Block is not removed at the start of your next turn.", "下回合保留格挡", "keep Block next turn"),
        ("You cannot draw additional cards this turn.", "本回合不能再抽牌", "no further draws this turn"),
        ("Retain your Hand this turn.", "本回合保留手牌", "retain your hand this turn"),
        ("Add a copy of this card into your Discard Pile.", "复制一张放进弃牌堆", "add a copy to discard"),
        ("Damage ALL other enemies equal to the damage dealt.", "其他敌人受到等量伤害", "deal the same damage to all other enemies"),
        ("The first card you play each turn is played an extra time.", "每回合第一张牌额外打出一次", "play the first card of each turn twice"),
        ("Shivs gain Retain.", "小刀可保留", "Shivs gain Retain"),
        ("Shivs now hit ALL enemies.", "小刀改为攻击全体", "Shivs now hit all enemies"),
        ("Remove all Artifact and Block from the enemy.", "移除敌人全部人工制品和格挡", "remove all enemy Artifact and Block"),
        ("Poison triggers immediately.", "立刻结算中毒", "trigger Poison immediately"),
        ("At the start of your turn, draw 1 card and discard 1 card.", "回合开始时抽一弃一", "draw one and discard one at turn start"),
        ("At the start of your turn, add 1 Shiv into your Hand.", "回合开始时获得一把小刀", "add one Shiv at turn start"),
        ("At the end of your turn, you no longer discard your Hand.", "回合结束时不再弃掉手牌", "keep your hand at turn end"),
        ("Next turn, add 3 copies of that card into your Hand.", "下回合获得所选牌的三张复制", "add three copies of the chosen card next turn"),
        ("Next turn, Attacks deal double damage.", "下回合攻击伤害翻倍", "double attack damage next turn"),
        ("Discard your Hand.", "弃掉所有手牌", "discard the whole hand"),
        ("You cannot draw additional cards this turn. ALL cards in your Hand are free to play this turn.", "本回合手牌免费，但不能再抽牌", "cards in hand are free this turn but further draws stop"),
        ("Draw 1 card.", "抽 1 张", "draw 1"),
        ("Draw 2 cards.", "抽 2 张", "draw 2"),
        ("Exhaust 1 card at random.", "随机消耗一张手牌", "exhaust a random card"),
        ("Exhaust 1 card.", "消耗一张牌", "exhaust one"),
        ("Discard 1 card.", "弃一张牌", "discard one"),
        ("Add a Soul into your Draw Pile.", "往抽牌堆加入灵魂", "add a Soul to the draw pile"),
        ("Apply Doom equal to damage dealt.", "按实际伤害施加灾厄", "apply Doom equal to damage dealt"),
    ):
        if clause in clauses:
            facts.append(tr(zh, en))
    if cid in _BONUSES:
        values = {k: v["base"] for k, v in info["vars"].items() if v.get("base") is not None}
        try:
            facts.append(tr(*_BONUSES[cid]).format_map(values))
        except KeyError:
            facts.append(tr("附加效果请核对牌面", "check the card for its additional effect"))
    elif cid in ("DYING_STAR", "CRUSH_UNDER"):
        loss = _var(info, "StrengthLoss")
        facts.append(tr(f"群伤 {dmg}，全体敌人本回合失去 {loss} 力量",
                        f"{dmg} damage to all, all enemies lose {loss} Strength this turn"))
    elif cid == "ARMAMENTS":
        facts.append(tr("升级所有手牌", "upgrade your whole hand") if info["level"] else tr("升级一张手牌", "upgrade one card in hand"))
    elif cid == "REAVE":
        token = tr("灵魂", "Soul") + ("+" if info["level"] else "")
        facts.append(tr(f"将一张{token}加入抽牌堆", f"add a {token} to the draw pile"))
    elif cid in ("BLADE_DANCE", "CLOAK_AND_DAGGER"):
        n = _var(info, "Cards")
        facts.append(tr(f"获得 {n} 张小刀", f"add {n} Shivs"))
    elif cid == "STORM_OF_STEEL":
        facts.append(tr("每弃一张得一把小刀", "one Shiv per discard") + ("+" if info["level"] else ""))
    elif cid == "MIRAGE":
        facts.append(tr("按全体敌人中毒总数获得格挡", "gain Block equal to total enemy Poison"))
    elif cid == "BURST":
        n = _var(info, "Skills")
        facts.append(tr(f"本回合接下来的 {n} 张技能额外打出一次", f"play the next {n} Skills twice this turn"))
    elif cid == "TRUE_GRIT":
        facts.append(tr("自选消耗一张", "exhaust a chosen card") if info["level"] else
                     tr("随机消耗一张", "exhaust a random card"))
    elif cid == "FINISHER":
        facts.append(tr(f"本回合已打出的每张攻击使它打一次 {dmg} 伤", f"{dmg} per prior Attack this turn"))
    elif cid == "FLECHETTES":
        facts.append(tr(f"手中每张技能打 {dmg}", f"{dmg} per Skill in hand"))
    elif cid in ("PROTECTOR", "UNLEASH"):
        n = _var(info, "CalculatedDamage")
        facts.append(tr(f"奥斯提打 {n} 加自身生命上限", f"Osty deals {n} plus its max HP") if cid == "PROTECTOR" else
                     tr(f"奥斯提打 {n} 加自身当前生命", f"Osty deals {n} plus its current HP"))
    elif cid == "BARRAGE":
        facts.append(tr(f"每个已生成的球打 {dmg}", f"{dmg} damage per channeled orb"))
    elif cid == "CLAW":
        facts.append(tr("本场所有爪击增伤", "boosts all Claws this fight"))
    elif cid == "DARK_EMBRACE":
        facts.append(tr("每消耗一张牌就抽一张", "draw one per exhausted card"))
    elif cid == "BARRICADE":
        facts.append(tr("回合开始保留格挡", "keep Block at turn start"))
    elif cid == "DEMON_FORM":
        n = _var(info, "StrengthPower")
        facts.append(tr(f"回合开始时获得 {n} 力量", f"gain {n} Strength at turn start"))
    elif cid == "WRAITH_FORM":
        n, loss = _var(info, "IntangiblePower"), _var(info, "WraithFormPower")
        facts.append(tr(f"获得 {n} 无实体，此后每回合开始失去 {loss} 敏捷",
                        f"gain {n} Intangible, then lose {loss} Dexterity at turn start"))
    elif cid == "KI_CHANT":
        n = _var(info, "Cards")
        facts.append(tr(f"看抽牌堆顶 {n} 张，选一张入手，弃掉其余", f"look at the top {n}, keep one and discard the rest"))
    elif cid == "RUPTURE":
        n = _var(info, "StrengthPower")
        facts.append(tr(f"己方回合每次失去生命获得 {n} 力量", f"gain {n} Strength on HP loss during your turn"))
    elif cid == "PRIMAL_FORCE":
        facts.append(tr("把手中攻击牌全部变为巨石", "transform all attacks in hand into Giant Rocks") + ("+" if info["level"] else ""))
    elif cid == "STOKE":
        facts.append(tr("消耗整手牌，每消耗一张换一张随机升级牌", "exhaust your hand for a random upgraded card per exhaust") if info["level"]
                     else tr("消耗整手牌，每消耗一张换一张随机牌", "exhaust your hand for a random card per exhaust"))
    if not facts:
        for key, zh, en in (("Innate", "开局入手，占一个起手位置", "Innate, takes an opening slot"),
                            ("Retain", "能留到需要的回合再出", "can be held for a later turn"),
                            ("Ethereal", "回合末留在手中会消耗", "exhausts if held at turn end"),
                            ("Exhaust", "打出后消耗，通常每战只能用一次", "exhausts after use")):
            if key in info.get("keywords", ()):
                facts.append(tr(zh, en))
        if not facts:
            facts.append(tr("具体触发条件请看牌面", "check the card for its trigger"))
    return tr("，", ", ").join(facts)


def _threat(state, radar, cf, skip, tr):
    unavailable = tr("当前没有可比的精英预测。", "No comparable elite estimate.")
    if radar.get("character_calibrated") is False or cf.get("model_level_capped"):
        return unavailable, ""
    pairs = cf.get("per_encounter_after", {})
    rows = []
    for elite in radar.get("elites", []):
        eid = elite["encounter_id"]
        if elite.get("is_last_elite") or eid == state.get("last_elite_encounter"):
            continue
        pair = pairs.get(eid, {})
        before = elite.get("p_death") if skip else pair.get("p_death_before")
        after = before if skip else pair.get("p_death_after")
        if not all(isinstance(p, (int, float)) and 0 <= p <= 1 for p in (before, after)):
            continue
        name = elite.get("display_name") or elite.get("name_zh") or eid
        rows.append((eid, name, before - after, after))
    if not rows:
        return unavailable, ""
    hardest = max(rows, key=lambda r: r[3])
    if skip:
        return tr(f"按原牌组直打，{hardest[1]}死亡风险估计最高。",
                  f"Current deck: highest estimated death risk vs {hardest[1]}."), hardest[0]
    # Report a meaningful change, including harms, without using the mixed
    # elite/boss score. Sub-1pp differences stay in the numeric drilldown.
    eid, name, delta, after = max(rows, key=lambda r: abs(r[2]))
    if abs(delta) < 0.01:
        return tr("直打各候选精英的死亡率变化都不到 1 个百分点。",
                  "Estimated death risk shifts by under 1 point per elite."), hardest[0]
    direction = tr("降低", "down") if delta > 0 else tr("增加", "up")
    note = tr(f"直打{name}，预计死亡率{direction} {abs(delta)*100:.1f} 个百分点。",
              f"Vs {name}: estimated death risk {direction} {abs(delta)*100:.1f} pp.")
    if hardest[0] != eid and hardest[3] > after + .01:
        note += tr(f"{hardest[1]}仍更险。", f" {hardest[1]} remains riskier.")
    return note, eid


def _draw(size, state, tr):
    # Specify a uniform hand, not a claim about a particular opening. Innate,
    # encounter-only extra draws and generated cards are not part of this test.
    if size <= 5:
        return tr("加牌后牌组多一张。", "Adds one card to the deck.")
    text = tr(f"只看随机抽 5 张，抽到原有某一张的机会从 5/{size} 变为 5/{size+1}。",
              f"Uniform draw of 5: chance of one particular old copy goes from 5/{size} to 5/{size+1}.")
    if any(r[0] == "BOOMING_CONCH" for r in state.get("relics", ())):
        text += tr("海螺的精英首抽另算。", "Elite opener with Conch differs.")
    return text


def _partner(state, engine, lang, *ids):
    """Only use a known, unenchanted level of an explicitly relevant card."""
    for cid in ids:
        for name, level, ench, count in state.get("deck", ()):
            if name == cid and count > 0 and not ench:
                info = _level(engine.builder, name, level)
                if info:
                    return cid, engine.card_label(cid, level, lang=lang), info
    return "", "", {}


def _upgrade_hint(builder, cid, info, tr):
    """Use a real printed change when no more specific long-term rule applies."""
    upgraded = _level(builder, cid, info["level"] + 1)
    if not upgraded:
        return ""
    before, after = info.get("energy_cost", -1), upgraded.get("energy_cost", -1)
    if 0 <= after < before and not (info.get("costs_x") or upgraded.get("costs_x")):
        return tr(f"升级后从 {before} 费降到 {after} 费，同回合能给别的牌留费。",
                  f"Upgrading cuts the cost from {before} to {after}, leaving more energy for other plays.")
    old, new = set(info.get("keywords", ())), set(upgraded.get("keywords", ()))
    if "Retain" in new - old:
        return tr("升级获得保留，可以等到合适的回合再打。", "Upgrading adds Retain so you can wait for the right turn.")
    if "Exhaust" in old - new:
        return tr("升级会移除消耗，长战中有机会再抽到。", "Upgrading removes Exhaust, allowing another draw in longer fights.")
    if "Innate" in new - old:
        return tr("升级后固有，开局能用，也会占一个起手位置。", "Upgrading adds Innate and reserves an opening hand slot.")
    for key, zh, en in (("Damage", "伤害", "damage"), ("Block", "格挡", "Block"),
                        ("PoisonPower", "中毒", "Poison"), ("Summon", "召唤", "Summon"),
                        ("Forge", "锻造", "Forge"), ("AimPower", "瞄准", "Aim"),
                        ("StrengthPower", "力量", "Strength"), ("FocusPower", "集中", "Focus"),
                        ("DoomPower", "灾厄", "Doom"), ("HitCount", "攻击次数", "hit count")):
        a, b = _var(info, key), _var(upgraded, key)
        if (a is not None and b is not None and a != b and key in info.get("printed_vars", ())
                and key in upgraded.get("printed_vars", ())):
            return tr(f"升级后牌面{zh}从 {a} 变为 {b}。", f"Upgrading changes printed {en} from {a} to {b}.")
    return ""


def _discard_fit(state, engine, tr, lang):
    cid, name, info = _partner(state, engine, lang, "REFLEX", "TACTICIAN")
    if "Sly" not in info.get("keywords", ()):
        return ""
    if cid == "REFLEX":
        n = _var(info, "Cards")
        return tr(f"弃掉{name}可触发抽 {n} 张，补回手牌。", f"Discarding {name} can draw {n} via Sly.")
    n = _var(info, "Energy")
    return tr(f"弃掉{name}可触发获得 {n} 能量，接着出牌。", f"Discarding {name} can supply {n} energy via Sly.")


def _shiv_fit(state, engine, tr, lang):
    cid, name, info = _partner(state, engine, lang, "ACCURACY", "PHANTOM_BLADES", "FAN_OF_KNIVES",
                               "AFTERIMAGE", "FINISHER", "KNIFE_TRAP")
    if cid == "ACCURACY":
        n = _var(info, "AccuracyPower")
        return tr(f"{name}生效后，每把小刀额外打 {n}。", f"With {name} active, each Shiv deals {n} extra damage.")
    if cid == "PHANTOM_BLADES":
        return tr(f"{name}让小刀能保留，每回合第一把增伤。", f"{name} gives Shivs Retain and boosts the first each turn.")
    if cid == "FAN_OF_KNIVES":
        return tr(f"{name}生效后，每把小刀都能打全体。", f"{name} makes each Shiv hit all enemies.")
    if cid == "AFTERIMAGE":
        return tr(f"{name}生效后，每打出一把小刀都能叠格挡。", f"With {name} active, each Shiv played adds Block.")
    if cid == "FINISHER":
        return tr(f"先打小刀，每把都能让本回合的{name}多打一次。", f"Each Shiv played first adds a hit to {name} this turn.")
    if cid == "KNIFE_TRAP":
        return tr(f"小刀打出后进消耗堆，之后可用{name}再打。", f"{name} can replay Shivs from the exhaust pile.")
    return ""


def _silent_choice(cid, info, state, engine, tr, lang):
    """The upgraded Gamble retains *and* exhausts in v0.114.0."""
    energy = info["energy_cost"]
    if cid == "HIDDEN_DAGGERS":
        discard, n = _var(info, "Cards"), _var(info, "Shivs")
        up = info["level"]
        damage = _var(_level(engine.builder, "SHIV", up), "Damage")
        if None in (discard, n, damage):
            return None
        token = "小刀+" if up else "小刀"
        shiv = "Shiv+" if up else "Shiv"
        brief = tr(f"{energy} 费弃 {discard} 换 {n} 把{token}，全打基础 {n * damage} 伤。",
                   f"{energy} energy. Discard {discard} for {n} {shiv} cards, {n * damage} base damage in all.")
        now = tr(f"手里有用不上的牌时，换成每把打 {damage} 的{token}，可以分开补刀。",
                 f"Turn spare cards into {shiv} cards for {damage} each. Split them between low-HP targets.")
        fit = (_discard_fit(state, engine, tr, lang) or _shiv_fit(state, engine, tr, lang)
               or tr("手里若只剩防御和关键牌，换刀会挤掉这一轮的防守。",
                     "If only defense and key cards remain, trading them for Shivs can leave you exposed."))
        future = tr("两把小刀都能吃到逐刀增伤。必须留的牌越多，越难凑出两张弃牌。",
                    "Two Shivs benefit twice from a per-Shiv bonus. Finding two expendable cards gets harder as key cards accumulate.")
        cost = tr("连同两把小刀共要出三张牌，出牌次数受限时要留余量。",
                  "Playing this and both Shivs takes three plays. Check any play limit first.")
        return brief, now, future, fit, cost
    if cid == "CALCULATED_GAMBLE":
        retain = "Retain" in info.get("keywords", ())
        brief = tr(f"{energy} 费整手换等量新牌，" + ("可保留到卡手时用。" if retain else "卡手时找攻防。"),
                   f"{energy} energy. Redraw the whole hand. " + ("Retain for a bad hand." if retain else "Dig for an answer."))
        now = tr("先打要用的牌，再把余牌全弃。剩 4 张就抽 4 张，剩 1 张只抽 1 张。",
                 "Play what you need first, then discard the rest. Four cards left draw four, one draws one.")
        fit = _discard_fit(state, engine, tr, lang)
        if not fit:
            partner, name, _ = _partner(state, engine, lang, "CORROSIVE_WAVE", "SPEEDSTER", "BULLET_TIME")
            if partner == "CORROSIVE_WAVE":
                fit = tr(f"先打{name}，这回合每抽回一张都能给全体上毒。", f"Play {name} first so each redraw adds Poison to all enemies this turn.")
            elif partner == "SPEEDSTER":
                fit = tr(f"{name}生效后，自己回合每抽回一张都能打全体。", f"With {name} active, each redraw on your turn hits all enemies.")
            elif partner == "BULLET_TIME":
                fit = tr(f"要在{name}前换手，之后本回合不能再抽牌。", f"Redraw before {name}. It stops further draws this turn.")
            else:
                fit = tr("想找防御时先留下能量。若已经打空手牌，这张就换不到牌。",
                         "Save energy for the defense you hope to find. An empty hand draws nothing.")
        future = (tr("升级后可跨回合等坏手牌，打出仍消耗。", "Retain lets you wait for a bad hand. It still Exhausts.")
                  if retain else tr("打出就消耗。升级后能保留到卡手的回合，打出仍消耗。",
                                    "Exhausts on use. Upgrading adds Retain so you can wait for a weak hand."))
        cost = tr("弃掉全部余牌，不能挑一张留下。换牌本身不增加手牌数。",
                  "You cannot keep a particular card. Redrawing the same count gives no net cards.")
        return brief, now, future, fit, cost
    if cid == "PIERCING_WAIL":
        loss = _var(info, "StrengthLoss")
        if loss is None:
            return None
        brief = tr(f"{energy} 费让全体本回合减 {loss} 力量，专防围攻和多段。",
                   f"{energy} energy. All enemies lose {loss} Strength this turn. Best against groups or repeated hits.")
        now = tr("减力会影响每一段吃力量的攻击。多名敌人同时出手，一张就能一起压低伤害。",
                 "Strength loss applies to each Strength-based hit, including attacks from multiple enemies.")
        _, name, _ = _partner(state, engine, lang, "NEUTRALIZE")
        fit = (tr(f"{name}只给单体虚弱。几只怪同时攻击时，尖啸还能管到其余敌人。",
                  f"{name} weakens one target. Wail can also cover the other attackers.")
               if name else tr("先看敌人的攻击次数。单次重击减力后仍可能需要格挡。",
                               "Count incoming hits. A single heavy blow may still need Block after the debuff."))
        future = tr("打出后消耗。长战优先留给最危险的一轮连击，下一回合不会继续减力。",
                    "Exhausts. In long fights, save it for the dangerous multi-hit turn. The debuff expires this turn.")
        cost = tr("敌人不攻击时很难省血。减力不等于直接获得格挡。",
                  "Little value on a nonattacking turn. It grants no Block.")
        return brief, now, future, fit, cost
    return None


def _card_text(state, engine, key, counts, tr, lang):
    cid, up, ench = key
    info = _level(engine.builder, cid, up)
    base = _level(engine.builder, cid, 0)
    size = sum(counts.values())
    old = counts[cid]
    fit = (tr(f"已有 {old} 张同名牌，再拿更容易抽到，也更可能同手重复。", f"{old} copies already. Another improves access but can duplicate a draw.")
           if old else tr("未找到能确认的牌组联动。", "No verified interaction in the current deck."))
    draw = _draw(size, state, tr)
    if not info:
        unknown = tr("该等级缺少牌面数据，请以游戏为准。", "No text for this level. Check the card.")
        return unknown, unknown, tr("后续收益待验证。", "Long-term impact unknown."), fit, draw
    energy, stars = info.get("energy_cost", -1), info.get("star_cost", -1)
    pay = []
    if info.get("costs_x"):
        pay.append(tr("X 费", "X energy"))
    elif energy >= 0:
        pay.append(tr(f"{energy} 费", f"{energy} energy"))
    if info.get("star_x") or stars > 0:
        n = "X" if info.get("star_x") else stars
        pay.append(tr(f"{n} 星", f"{n} stars"))
    trade = _trade(cid, info, tr)
    facts = trade[0] if trade else _facts(cid, info, base, tr)
    now = " · ".join(pay + [facts])
    kws = set(info.get("keywords", ()))
    effect = info.get("type")
    aoe = info.get("target_type") == "AllEnemies"
    if "Unplayable" in kws:
        future = tr("不能主动打出，价值取决于触发条件。", "Unplayable. Value depends on its trigger.")
    elif effect == "Power":
        future = tr("打出后离开抽牌循环，要给启动留出机会。", "Leaves the draw cycle once played. Allow time to set up.")
    elif "Exhaust" in kws:
        future = tr("打出后消耗，后续轮转通常不会再抽到它。", "Exhausts on use and normally stays out of later cycles.")
    elif "Ethereal" in kws:
        future = tr("有虚无，留在手中到回合末就会消耗。", "Ethereal: exhausts if left in hand at turn end.")
    elif aoe:
        future = tr("多目标时更能发挥覆盖优势，单体战要另看。", "Covers groups. Recheck its value against one enemy.")
    elif info.get("costs_x"):
        future = tr("和其他牌争能量，先花费会改变 X 的大小。", "Competes for energy. Earlier plays change X.")
    elif stars > 0 or info.get("star_x"):
        future = tr("看星星供应，只有能量还不够。", "Needs a star budget as well as energy.")
    elif energy >= 2:
        future = tr("费用偏高，同回合还要给其他关键牌留费。", "Costs at least two. Budget for other key plays.")
    elif "Retain" in kws:
        future = tr("可保留，能等到合适的回合再用。", "Retain lets you wait for the right turn.")
    elif info.get("gains_block"):
        future = tr("后续要看需要防守的回合能否抽到它。", "Depends on drawing it when you need Block.")
    elif energy == 0:
        future = tr("不占基础能量，但仍会占用一次抽牌。", "Saves energy but still takes a draw.")
    elif effect == "Attack":
        future = tr("以后若已有足够输出，再看它是否值得占一抽。", "Reassess its draw slot once damage is covered.")
    else:
        future = tr("后续取决于新牌和路线，尚无整局收益对照。", "Future value depends on later picks and the route.")
    upgrade = _upgrade_hint(engine.builder, cid, info, tr)
    if upgrade:
        future = upgrade
    brief = now
    cost = draw
    silent = _silent_choice(cid, info, state, engine, tr, lang)
    if trade:
        cost = trade[1]
        if cid == "THE_GAMBIT":
            fit = tr("要能持续挡住后续攻击。仅靠这次的大额格挡无法保证整场安全。",
                     "This Block alone cannot cover the whole fight. Fully block every later attack.")
            future = tr("这一回合挡住了也不解除致死条件，风险持续到本战结束。",
                        "The lethal condition lasts for the rest of combat, even after a fully blocked turn.")
        elif cid == "CLASH":
            fit = tr("先处理手里的非攻击牌。若有无法打出或移走的技能、状态或诅咒，这张也会卡住。",
                     "Clear non-Attacks first. A stranded Skill, Status or Curse can lock this card out.")
        elif cid == "ENCORE":
            fit = tr("先打其他准备牌，再用它找最后一张关键牌。", "Play setup cards first, then look for a final key play.")
        elif cid == "BORROWED_TIME":
            fit = tr("先打低费准备牌，再拿能量付大牌。之后出牌越多，额外费用越高。",
                     "Play cheap setup first. Each later card consumes more of the energy gained.")
        elif cid == "PANIC_BUTTON":
            fit = tr("先用其他牌叠格挡，再打这张。后续防守需要考虑禁挡时间。",
                     "Play other Block cards first and plan for the turns when cards cannot supply Block.")
        elif cid == "BRIGHTEST_FLAME":
            future = tr("代价会降低生命上限，后续休息也不能靠回血补回这部分上限。",
                        "Lower max HP persists. Ordinary healing cannot restore the lost capacity.")
        elif cid in ("MIGHTY_SHIELD", "MIGHTY_WEAPON", "FIGHT_THROUGH", "BOOST_AWAY", "GUNK_UP", "TURBO"):
            future = tr("加入的状态牌会挤占后续抽牌。战斗拖得越久，越可能抽到。",
                        "The added Status can take up a draw, especially in a longer fight.")
    elif silent:
        brief, now, future, fit, cost = silent
    elif cid == "ASHEN_STRIKE":
        future = tr("消耗堆越厚伤害越高，短战可能来不及。", "Scales with the exhaust pile. Short fights may end too soon.")
        if counts["ASCENDERS_BANE"]:
            bane = engine.card_label("ASCENDERS_BANE", lang=lang)
            bonus = _var(info, "ExtraDamage")
            fit = tr(f"{bane}先消耗，之后这张牌多打 {bonus}。", f"Exhausting {bane} first adds {bonus} damage.")
            brief = tr(f"{energy} 费，{fit}", f"{energy} energy. {fit}")
    elif cid == "CINDER":
        future = tr("适合抢击杀。已有爆发后仍要承担随机消耗的代价。",
                    "Helps race for a kill. Random exhaust remains a cost even with other burst.")
        if counts["BASH"]:
            bash = engine.card_label("BASH", lang=lang)
            fit = tr(f"若{bash}还在手中，也可能被随机消耗。", f"{bash} could be exhausted if still in hand.")
        cost = tr("先检查手里有没有必须保留的牌。", "Check for cards you need to keep in hand.")
    elif cid == "IRON_WAVE":
        future = tr("一张兼顾攻防，面对大额伤害仍需额外格挡。", "One draw covers both jobs. Large hits still need more Block.")
        if counts["DEFEND_IRONCLAD"]:
            fit = tr("与基础防御相比，同一张牌还能出伤。", "Adds damage to a defensive play, unlike basic Defend.")
    elif cid in ("BARRICADE", "ENTRENCH"):
        future = tr("能把上一轮多余的格挡带到下一轮，挡得刚好时没有余量可存。",
                    "Carry surplus Block into later turns. Blocking exactly enough leaves nothing to bank.") if cid == "BARRICADE" else tr(
                        "格挡越厚，翻倍收益越高。起手没有格挡时要等别的牌。",
                        "Doubling a large block pays more. At zero Block you need another card first.")
        _, name, _ = _partner(state, engine, lang, "BODY_SLAM")
        fit = (tr(f"积下的格挡能直接提高{name}的伤害。", f"Stored Block directly raises {name} damage.")
               if name else tr("先要有格挡可存。这张牌本身不能从零开始叠格挡。",
                               "You need another source of Block. This card cannot build it from zero."))
        if cid == "BARRICADE":
            cost = tr("启动时要花能量，又要在同一轮挡下攻击。", "Pay to set up while still defending that turn.")
    elif cid == "BODY_SLAM":
        fit = tr("要先叠格挡，再打这张牌。", "Build Block before playing this card.")
        future = tr("能持续叠甲时，防守也能变成输出。没有格挡时打不出伤害。",
                    "Repeated Block can double as damage. Zero Block means zero base damage.")
    elif cid in ("BLADE_DANCE", "CLOAK_AND_DAGGER"):
        fit = _shiv_fit(state, engine, tr, lang) or tr(
            "小刀能分给不同目标补刀，手牌满时要先腾位置。", "Split Shivs between targets. Make room in hand before generating them.")
        future = tr("每把小刀单独出牌，能多次触发出牌效果，也会占用出牌次数。",
                    "Each Shiv can trigger play effects separately and counts against play limits.")
    elif cid in ("ACROBATICS", "DAGGER_THROW", "PREPARED", "SURVIVOR"):
        fit = _discard_fit(state, engine, tr, lang) or tr(
            "弃牌能处理当回合用不到的牌。手里只剩关键牌时，弃牌反而有代价。",
            "Discard an unneeded card. If only key cards remain, the discard can cost you a useful play.")
        future = tr("弃牌只是暂时移走，洗牌后可能再抽到。", "Discard is temporary. Those cards may return after a reshuffle.")
    elif cid in ("REFLEX", "TACTICIAN") and "Sly" in kws:
        _, name, _ = _partner(state, engine, lang, "CALCULATED_GAMBLE", "HIDDEN_DAGGERS", "ACROBATICS",
                              "DAGGER_THROW", "PREPARED", "SURVIVOR")
        fit = (tr(f"能用{name}主动弃掉它，触发效果。", f"Discard it with {name} to trigger Sly.") if name else
               tr("需要主动弃牌手段，单靠回合结束弃手牌不够。", "Needs an active discard, not regular turn-end cleanup."))
        future = tr("主动弃牌手段越稳定，越少需要按原价打出。", "Reliable discards reduce the need to pay the printed cost.")
        brief = tr(f"主动弃掉也能触发，{facts}。", f"Sly triggers on discard. {facts}.")
    elif cid == "ACCURACY":
        bonus = _var(info, "AccuracyPower")
        if bonus and not ench:
            fit = tr(f"要先启动，再打出小刀。之后打出两把就多 {2 * bonus} 点基础伤害。",
                     f"Set up first. Two later Shivs add {2 * bonus} base damage.")
            future = tr("长战能等下一批刀。若唯一的产刀牌已消耗，增伤可能整场落空。",
                        "Longer fights allow another draw. If the only generator is exhausted, the bonus may go unused.")
    elif cid == "DEADLY_POISON" or cid == "NOXIOUS_FUMES":
        future = tr("战斗拖得越久，毒越有时间结算。需要立刻击杀时，伤害来得晚。",
                    "Poison has more time to tick in long fights. It cannot deliver an immediate kill on play.")
        fit = tr("把毒叠在能存活数轮的目标上，优先用直接伤害处理残血敌人。",
                 "Stack Poison on a durable target. Use immediate damage for enemies near death.") if cid == "DEADLY_POISON" else tr(
                     "要等下个己方回合才开始上毒，本轮仍需另找防守。", "Poison starts on your next turn. Defend this turn separately.")
    elif cid in ("INFLAME", "DEMON_FORM"):
        _, name, _ = _partner(state, engine, lang, "WHIRLWIND", "TWIN_STRIKE", "SWORD_BOOMERANG", "DAGGER_SPRAY", "TWIN_SHOT")
        fit = (tr(f"力量能提高{name}每一段的伤害。", f"Strength boosts each hit of {name}.") if name else
               tr("要靠后续攻击兑现力量，打出这张牌的当下没有伤害。", "Follow with attacks to convert Strength into damage. No immediate hit."))
        future = tr("越早启动，后续越多次攻击能吃到加成。短战可能赶不上回本。",
                    "Earlier setup boosts more attacks. Short fights may end before the investment pays off.")
    elif cid in ("DARK_EMBRACE", "FEEL_NO_PAIN"):
        _, name, _ = _partner(state, engine, lang, "BURNING_PACT", "TRUE_GRIT", "CINDER", "ASCENDERS_BANE")
        fit = (tr(f"先让这张能力生效，{name}引发的消耗才能触发它。",
                  f"Set up the Power before the exhaust from {name} to get the trigger.") if name else
               tr("要有牌进入消耗堆，普通弃牌不会触发。", "Requires an exhaust. Ordinary discards do not trigger it."))
        future = tr("已经消耗的牌不能补触发。越早启动，越能利用之后的消耗。",
                    "Past exhausts do not trigger it. Early setup catches more future exhausts.")
    elif cid == "CLAW" and counts[cid]:
        fit = tr(f"已有 {old} 张爪击，共享本场的爪击增伤。", f"Your {old} existing Claw copies share the damage increase.")
    elif info.get("gains_block") and counts["BODY_SLAM"]:
        partner = engine.card_label("BODY_SLAM", lang=lang)
        fit = tr(f"先获得格挡，再打{partner}，当前格挡决定伤害。",
                 f"Gain Block first. {partner} deals damage based on current Block.")
    elif cid in ("BALL_LIGHTNING", "COLD_SNAP", "GLACIER", "ZAP"):
        partner, name, _ = _partner(state, engine, lang, "BARRAGE", "DEFRAGMENT", "LOOP")
        if partner == "BARRAGE":
            fit = tr(f"生成的球若填入空槽，能增加{name}的攻击次数。", f"Filling an empty orb slot adds a hit to {name}.")
        elif partner == "DEFRAGMENT":
            fit = tr(f"{name}增加集中，可提高这些球的被动和激发效果。", f"Focus from {name} strengthens these orbs' passive and evoke effects.")
        elif partner == "LOOP":
            fit = tr(f"这些球排到最右侧时，{name}能额外触发被动。", f"{name} can trigger the orb again in the rightmost slot.")
        else:
            fit = tr("有空槽时可保留球的被动。满槽时继续生成会顶出旧球。",
                     "An empty slot keeps the passive. Channeling at capacity pushes out an older orb.")
        future = (tr("冰霜留在槽里能持续补格挡，激发则把防守集中到当回合。",
                     "Frost supplies ongoing Block. Evoking concentrates defense into one turn.") if cid in ("COLD_SNAP", "GLACIER")
                  else tr("闪电留在槽里能持续出伤。多目标时，普通闪电不能指定补刀对象。",
                          "Lightning keeps dealing damage. Against a group, ordinary Lightning cannot target a specific finisher."))
    elif "Exhaust" in kws and counts["DARK_EMBRACE"]:
        embrace = engine.card_label("DARK_EMBRACE", lang=lang)
        fit = tr(f"若{embrace}已生效，这张牌消耗时可抽牌。", f"With {embrace} active, exhausting this card draws a card.")
    elif _var(info, "Summon") and "Summon {Summon:diff()}." in _clauses(base):
        _, name, _ = _partner(state, engine, lang, "UNLEASH")
        fit = (tr(f"若召唤提高奥斯提当前生命，{name}也会增伤。", f"More current Osty HP increases {name} damage.")
               if name else tr("补的是奥斯提的生命，不能直接回复角色失去的血。", "Adds Osty HP without directly healing the player."))
        future = tr("奥斯提能分担后续伤害，但受伤后依赖它当前生命的攻击会变弱。",
                    "Osty can absorb later hits. Losing HP also weakens attacks based on its current HP.")
    elif _var(info, "AimPower") and "Gain {AimPower:diff()} Aim." in _clauses(base):
        _, name, _ = _partner(state, engine, lang, "HEAVY_SHOT", "TWIN_SHOT", "FOOLISH_SHOT", "QUICK_SHOT", "RAIN_SHOT")
        fit = (tr(f"先提高瞄准，再用{name}射箭。", f"Build Aim before shooting with {name}.") if name else
               tr("要有能射出的箭和射箭牌，瞄准才能转成伤害。", "Turning Aim into damage requires an Arrow and a shot."))
        future = tr("后续能否稳定射箭，决定这次瞄准能兑现多少。", "Reliable access to shots determines how much Aim pays off.")
    elif _var(info, "Stars") and "Gain {Stars:starIcons()}." in base.get("text", "").splitlines():
        fit = tr("星星要靠有星费的牌花出去，不能替代普通能量。", "Bank stars for cards with a star cost. They cannot pay ordinary energy costs.")
        future = tr("星费牌拿得越多，越需要稳定产星。没有花星手段时，额外星星用不上。",
                    "Star costs need reliable income. Extra stars have no payoff without a spender.")
        for c, lvl, existing_ench, num in state.get("deck", ()):
            if num > 0 and not existing_ench and _level(engine.builder, c, lvl).get("star_cost", -1) > 0:
                partner = engine.card_label(c, lvl, lang=lang)
                fit = tr(f"能为{partner}补充星星。", f"Supplies stars for {partner}.")
                break
    if not silent and facts == tr("具体触发条件请看牌面", "check the card for its trigger") and upgrade:
        brief = upgrade
    if ench:
        # Enchantments can change cost, output and even the draw model.
        brief = now = tr("有附魔，仅看基础牌面。", "Enchanted. Base card only.") + " " + now
        fit = tr("附魔联动未单独验证。", "Enchantment interactions unverified.")
        cost = tr("实际费用和效果以附魔后的牌面为准。", "Check the enchanted cost and effect.")
    return brief, now, future, fit, cost


def build_choice_explanations(state, radar, counterfactuals, engine, lang, policy=None,
                              *, frame=None, vocab=None, action_labels=None):
    """One explanation per reward action. Never sort by recommendation."""
    english = (lang or "zh").lower().startswith("en")

    def tr(zh, en):
        return en if english else zh

    counts = Counter()
    for cid, _, _, n in state.get("deck", ()):
        if n > 0:
            counts[cid] += int(n)
    size = sum(counts.values())
    rows = []
    for idx, pos, kind, key, cf in _offers(frame, vocab, counterfactuals, action_labels or []):
        cid, up, ench = key
        target_id = ""
        if kind == "take":
            name = engine.card_label(cid, up, lang=lang)
            brief, now, future, fit, cost = _card_text(state, engine, key, counts, tr, lang)
            threat, target_id = _threat(state, radar, cf, False, tr)
        elif kind == "skip":
            name = tr("跳过", "Skip")
            brief = now = tr(f"保持 {size} 张，不补新牌的战力。", f"Keep {size} cards. No new card effect.")
            fit = tr("原牌组的配合和缺口都保留。", "Keeps existing interactions and gaps.")
            future = tr("不新增抽牌负担，也放弃这次补强。", "Avoids draw dilution and gives up this pick.")
            cost = tr("仍需应对当前最难的战斗。", "Existing difficult fights remain.")
            threat, target_id = _threat(state, radar, cf, True, tr)
        else:
            name = {"reroll": tr("重掷", "Reroll"), "sacrifice": tr("献祭", "Sacrifice")}.get(kind, cf["label"])
            brief = now = (tr("更换本次候选，新牌尚未揭示。", "Replace the offer. New cards are unknown.")
                           if kind == "reroll" else tr("独立奖励，具体效果以按钮说明为准。", "Separate reward. Check the option text."))
            future = tr("后续结果未揭示。", "Later outcome unknown.")
            fit = tr("不能按普通拿牌或跳过计算。", "Not modeled as taking or skipping a card.")
            threat = tr("未计算此项的对局变化。", "No matchup comparison for this option.")
            cost = tr("确认按钮显示的代价。", "Check the displayed cost.")
        rows.append(dict(action_idx=int(idx), offer_pos=pos, kind=kind, cf_key=cf.get("key"), card_id=cid, upgrade=up,
                         enchantment=ench, name=name, brief=brief, now=now, future=future,
                         fit=fit, threat=threat, cost=cost, target_id=target_id))
    return rows
