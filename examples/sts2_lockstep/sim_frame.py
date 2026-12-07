"""Translate real PolicyProbe callbacks into public identities and executable native slots."""

from collections import defaultdict
from dataclasses import dataclass

if __package__:
    from .protocol import Unsupported, key, rank_reward_claims
else:
    from protocol import Unsupported, key, rank_reward_claims


@dataclass
class BoundFrame:
    frame: dict
    bindings: dict
    # A choice of SMITH or remove opens a real second-stage selection on SpireHost.
    # sts2-sim combines both into one model action; defer executing its slot.
    groups: dict


def card_list(cards):
    return sorted([c["id"], c["upgrades"]] for c in cards or ())


def combat_fields(d, obs):
    enemies = []
    for e in d["enemies"] or ():
        intents = [[it["type"], it["singleDamage"], it["hits"]] for it in e["intents"] or ()]
        powers = [[pw["id"], pw["renderedAmount"]] for pw in e["powers"]]
        hp, maximum = (e["hp"], e["maxHp"]) if e["maxHp"] < 9999 else (-1, -1)
        enemies.append([e["id"], hp, maximum, e["block"], intents, powers])
    return dict(energy=obs["player"]["energy"], block=obs["player"]["block"], turn=d["turn"],
                stars=d["stars"], hand=[[c["id"],c["upgrades"],0 if c["xCost"] else c["cost"]] for c in d["hand"]],
                draw=card_list(d["draw"]), discard=card_list(d["discard"]), exhaust=card_list(d["exhaust"]),
                enemies=enemies, player_powers=[[p["id"],p["renderedAmount"]] for p in d["playerPowers"]],
                orb_capacity=d["orbCapacity"], orbs=[[o["id"],o["passive"],o["evoke"]] for o in d["orbs"]],
                arrows=d["arrows"], pets=[[a["id"],a["hp"] if a["maxHp"] < 9999 else -1,
                                          a["maxHp"] if a["maxHp"] < 9999 else -1,a["block"]]
                                         for a in d["allies"] if a["isPet"]])


def canonical(raw):
    if raw["type"] == "unsupported":
        raise Unsupported(raw["reason"])
    if raw["type"] == "terminal":
        outcomes = {"Victory": "win", "PlayerDefeated": "loss"}
        if raw["outcome"] not in outcomes:
            raise Unsupported("Simulator stopped without a natural win or loss: " + raw["outcome"])
        return BoundFrame({"type": "terminal", "public": {"outcome": outcomes[raw["outcome"]],
                          "hp": raw["hp"], "floor": raw["floor"]}}, {}, {})
    screens = {"Event":"event","LockstepEventExit":"event","MapPoint":"map","Combat":"combat","CardSelection":"select",
               "Reward":"reward","Shop":"shop","RestSite":"rest","Treasure":"treasure",
               "LockstepRewardList":"reward_list","LockstepCardReward":"reward","LockstepCrystal":"crystal",
               "LockstepFakeMerchant":"shop","LockstepBundle":"bundle"}
    if raw.get("screen") not in screens:
        raise Unsupported(f"Simulator screen {raw.get('screen')} is not mapped")
    screen, d, obs = screens[raw["screen"]], raw["detail"], raw["obs"]
    p = obs["player"]
    public = dict(character=d["character"],ascension=obs["ascensionLevel"],act=d["act"],floor=d["floor"],
                  hp=p["currentHp"],max_hp=p["maxHp"],gold=p["gold"],
                  relics=[r["modelId"].removeprefix("RELIC.") for r in obs["relics"]],
                  potions=d["potionSlots"])
    if screen == "combat" or (screen == "select" and d["context"]["isLiveCombatSelection"]):
        public.update(combat_fields(d, obs))
    else:
        public["deck"] = card_list(d["deck"])
    if screen == "map":
        public["map"] = sorted([n["col"], n["row"], n["type"],
                                sorted([c["col"],c["row"]] for c in n["children"])] for n in d["map"])
    if screen == "event":
        public["event"] = d["eventId"]
    if screen == "bundle":
        public["bundles"] = [[[c["id"], c["upgrades"]] for c in bundle] for bundle in d["context"]["bundles"]]
    if screen == "crystal":
        ctx = d["context"]
        cells = []
        for cell in ctx["cells"]:
            kind, index = cell["kind"], cell["index"]
            if cell["hidden"] and (kind is not None or index != -1):
                raise Unsupported("Crystal fog contains visible item information")
            good = -1 if kind is None else int(kind != "Curse")
            cells.append([cell["x"], cell["y"], cell["hidden"], kind, good, index])
        public["crystal"] = dict(divinations=ctx["divinations"], tool=ctx["tool"], cells=cells)
    actions, bindings, groups = [], defaultdict(list), defaultdict(list)
    by_slot = {c["slot"]: c for c in d["context"]} if raw["screen"] in ("Combat", "Reward") else {}
    event = d["context"] if raw["screen"] == "Event" else []
    event_by_slot = {option["slot"]: option for option in event if "slot" in option}
    shop = {a["slot"]: a for a in d["context"]["actions"]} if raw["screen"] == "Shop" else {}
    belt = {a["slot"]: a["key"] for a in d.get("beltActions", [])}
    reward_menu = d["context"] if raw["screen"] in ("LockstepRewardList", "LockstepCardReward") else []
    if raw["screen"] == "LockstepRewardList":
        reward_menu = rank_reward_claims(reward_menu, range(len(reward_menu)))
    for i, choice in enumerate(obs["candidates"]):
        slot, name = choice["slotIndex"], choice["label"]
        action = None
        group = None
        if slot in belt:
            action = belt[slot]
        elif raw["screen"] in ("LockstepRewardList","LockstepCardReward"):
            action = reward_menu[i]
        elif screen == "map":
            col, row = name.split(":")[0].split(",")
            action = ["map", int(col), int(row)]
        elif raw["screen"] == "LockstepEventExit" and name == "proceed":
            action = ["leave"]
        elif screen == "event":
            option = event_by_slot.get(slot) if event_by_slot else event[i]
            if option is None or option["key"] != name:
                raise Unsupported("Event candidate does not identify its actual displayed option")
            if not option.get("enabled", True):
                continue
            if option["textKey"] == "THE_FUTURE_OF_POTIONS.pages.INITIAL.options.POTION":
                if not option.get("tradePotion") or not isinstance(option.get("position"), int):
                    raise Unsupported("Potion trade button lacks its visible potion, target card type or display position")
                if option.get("tradeCardType") is None:
                    if option.get("hasStructRefs", True):
                        raise Unsupported("Potion trade button lacks its visible potion, target card type or display position")
                    action = ["event_potion", option["tradePotion"], option["position"]]
                else:
                    action = ["event_potion", option["tradePotion"], option["tradeCardType"], option["position"]]
            elif (d["eventId"] == "THE_ARCHITECT" and option["key"].startswith("THE_ARCHITECT.dialogue.")
                  and option["key"].removeprefix("THE_ARCHITECT.dialogue.").isdigit()):
                # SpireHost's VocabExport maps every numbered dialogue line to one public key.
                action = ["event", "THE_ARCHITECT.dialogue"]
            else:
                action = ["event_relic",option["relic"]] if option["relic"] else ["event",option["textKey"]]
        elif screen == "combat":
            move = by_slot[slot]
            target = ["none", -1]
            if move["enemyIndex"] >= 0:
                target = ["enemy",move["enemyIndex"]]
            elif move["allyIndex"] >= 0:
                target = ["ally",move["allyIndex"]]
            if move["kind"] == "PlayCard":
                action = ["play",move["handIndex"],*target]
            elif move["kind"] == "UsePotion":
                action = ["potion",move["potionIndex"],*target]
            elif move["kind"] == "EndTurn":
                action = ["end"]
        elif screen == "select":
            if name.startswith("CARD."):
                chosen = d["context"]["choices"][i]
                rank = sum(a[0] == "select" for a in actions)
                action = ["select",chosen["id"],chosen["upgrades"],rank]
            elif name == "confirm_selection":
                action = ["confirm"]
            elif name == "cancel_selection":
                action = ["cancel"]
        elif screen == "reward":
            if name.startswith(("take_card:", "resolve_extra_card:")):
                card = by_slot[slot]["card"]
                action = ["pick",card["id"],card["upgrades"]]
            elif name == "skip_card" or (name == "skip_extra_card" and
                    any(c["label"].startswith("resolve_extra_card:") for c in obs["candidates"])):
                action = ["skip"]
            elif name.startswith("card_reward_alternative:"):
                action = ["reward_alt",name.split(":")[-1].upper()]
        elif screen == "bundle":
            if name.startswith("bundle:") and i < len(public["bundles"]):
                action = ["bundle", i]
        elif screen == "crystal":
            click = d["context"]["choices"][slot]
            action = ["crystal_click", click["x"], click["y"], "Big" if click["big"] else "Small"]
        elif screen == "treasure":
            if name in ("open_chest", "leave"):
                action = [name]
            elif name == "skip_relic":
                action = ["skip"]
            elif name.startswith("relic:"):
                action = ["treasure", name.removeprefix("relic:")]
        elif raw["screen"] == "LockstepFakeMerchant":
            action = d["context"]["actions"][slot]
        elif screen == "shop":
            item = shop[slot]
            if item["kind"] == "Leave":
                action = ["leave"]
            elif item["kind"] == "BuyCardRemoval":
                action = ["remove"]
                group = item["card"]
            elif item["kind"] in ("BuyCard", "BuyPotion", "BuyRelic"):
                action = ["buy",item["kind"][3:].lower(),item["id"],item["price"]]
        elif screen == "rest":
            option = name.split(":")[0].upper()
            action = ["leave"] if option == "PROCEED" else ["rest",option]
            if option == "SMITH":
                group = d["deck"][int(name.split(":")[1])]
        if action is None:
            raise Unsupported(f"Unsupported simulator action on {screen}: {name}")
        sig = key(action)
        if group is not None:
            if not groups[sig]:
                actions.append(action)
            groups[sig].append((["select",group["id"],group["upgrades"]],slot))
        else:
            actions.append(action)
            bindings[sig].append(slot)
    if screen == "event":
        public["event_options"] = [a for a in actions if a[0] in ("event", "event_relic", "event_potion")]
    if screen == "select":
        public["select_options"] = [a[1:3] for a in actions if a[0] == "select"]
    return BoundFrame({"type":"decision","screen":screen,"public":public,"actions":actions},bindings,groups)


def selection(parent, group_key):
    entries = parent.groups[group_key]
    actions = []
    slots = defaultdict(list)
    for rank, (identity, slot) in enumerate(entries):
        action = [*identity, rank]
        actions.append(action)
        slots[key(action)].append(slot)
    public = dict(parent.frame["public"])
    public["select_options"] = [a[1:3] for a in actions]
    # Smith and card removal have a cancel button before the selected deck card is committed.
    actions.append(["cancel"])
    slots[key(["cancel"])] = []
    return BoundFrame({"type":"decision","screen":"select","public":public,"actions":actions},slots,{})
