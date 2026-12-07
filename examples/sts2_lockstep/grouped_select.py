"""Bind a visible pile-choice class to its first equivalent native member."""
from collections import defaultdict
import json

if __package__:
    from .protocol import key, Unsupported
else:
    from protocol import key, Unsupported


def card_class(card):
    identity = (card["id"], card["upgrades"])
    if not card.get("enchantments"):
        return identity
    details = card.get("enchantmentDetails", [])
    if len(details) != 1 or card["enchantments"] != [details[0]["id"]]:
        raise Unsupported("Cannot identify the displayed enchantment on a selectable card")
    enchant = details[0]
    amount = enchant["magnitude"]
    if type(amount) is not int or amount < 0:
        raise Unsupported("Unverified enchantment display amount")
    # In v0.114.0 DisplayAmount is Amount. The original encoder hides zero for enchants
    # whose ShowAmount is false. Only these six override the default to show it.
    visible_zero = {"ADROIT", "MOMENTUM", "NIMBLE", "SHARP", "SWIFT", "VIGOROUS"}
    shown = amount if amount or enchant["id"] in visible_zero else -1
    return (*identity, "enchantment", enchant["id"], shown, enchant["status"])


def align_grouped(original, view, raw, from_parent):
    if original.get("screen") != "select" or view.frame.get("screen") != "select":
        return view
    if not any(a[0] == "select_group" for a in original["actions"]):
        return view

    detail = raw["detail"]
    if from_parent:
        # The simulator's shop/smith menu already collapses eligible deck equivalents.
        cards = detail["deck"]
    else:
        cards = detail["context"]["choices"]
    groups, actions, bindings = [], [], {}
    choices = []
    if from_parent and raw["screen"] == "Shop":
        offered = {a["slot"]: a["card"] for a in detail["context"]["actions"] if a["kind"] == "BuyCardRemoval"}
    elif from_parent and raw["screen"] == "RestSite":
        offered = {a["slotIndex"]: cards[int(a["label"].split(":")[1])] for a in raw["obs"]["candidates"]
                   if a["label"].upper().startswith("SMITH:")}
    else:
        offered = None
    for a in view.frame["actions"]:
        if a[0] == "select":
            slots = view.bindings[key(a)]
            if len(slots) != 1:
                raise Unsupported("Multiple native slots for a single card position")
            choice = offered[slots[0]] if offered is not None else cards[a[3]]
            if (choice["id"], choice["upgrades"]) != tuple(a[1:3]):
                raise Unsupported("Selection row does not name the native card")
            choices.append((choice, slots))
        else:
            actions.append(a)
            bindings[key(a)] = view.bindings[key(a)]
    costs = defaultdict(set)
    def visible_cost(card):
        return 0 if card.get("xCost") else card.get("cost")
    for choice, _ in choices:
        costs[card_class(choice)].add(visible_cost(choice))
    def with_cost(card):
        base = card_class(card)
        if len(costs[base]) <= 1:
            return base
        cost = visible_cost(card)
        if type(cost) is not int:
            raise Unsupported("Missing displayed cost of a distinct selectable card")
        return (*base, "cost", cost)
    keywords = defaultdict(set)
    for choice, _ in choices:
        keywords[with_cost(choice)].add("+".join(sorted(choice.get("keywords", ()))))
    def with_keywords(card):
        identity = with_cost(card)
        if len(keywords[identity]) <= 1:
            return identity
        if "keywords" not in card:
            raise Unsupported("Missing printed keywords of a distinct selectable card")
        return (*identity, "keywords", "+".join(sorted(card["keywords"])))
    highlights = defaultdict(set)
    for choice, _ in choices:
        if "TEZCATARAS_EMBER" in choice.get("enchantments", ()):
            highlights[with_keywords(choice)].add(choice["emberCostHighlight"])
    def with_highlight(card):
        identity = with_keywords(card)
        if len(highlights[identity]) <= 1:
            return identity
        return (*identity, "highlight_cost", int(card["emberCostHighlight"]))
    def affliction_of(card):
        af = card.get("affliction")
        return (af["id"], af["amount"]) if af else ("", 0)
    afflictions = defaultdict(set)
    for choice, _ in choices:
        afflictions[with_highlight(choice)].add(affliction_of(choice))
    def with_affliction(card):
        identity = with_highlight(card)
        if len(afflictions[identity]) <= 1:
            return identity
        af_id, af_amt = affliction_of(card)
        return (*identity, "affliction", af_id, af_amt)
    replays = defaultdict(set)
    for choice, _ in choices:
        replays[with_affliction(choice)].add(card_replay(choice))
    def with_replay(card):
        identity = with_affliction(card)
        if len(replays[identity]) <= 1:
            return identity
        return (*identity, "replay", card_replay(card))
    star_costs = defaultdict(set)
    for choice, _ in choices:
        star_costs[with_replay(choice)].add(card_star_cost(choice))
    def with_star_cost(card):
        identity = with_replay(card)
        if len(star_costs[identity]) <= 1:
            return identity
        return (*identity, "star_cost", card_star_cost(card))
    var_buckets = defaultdict(list)
    for choice, _ in choices:
        var_buckets[with_star_cost(choice)].append(choice.get("comparisonVars") or {})
    varying_vars = {}
    for identity, bucket_vars in var_buckets.items():
        if len(bucket_vars) <= 1:
            continue
        names = sorted({vn for vd in bucket_vars for vn in vd})
        varying = [vn for vn in names if len({vd.get(vn, -1) for vd in bucket_vars}) > 1]
        if varying:
            varying_vars[identity] = varying
    def identity_for(card):
        identity = with_star_cost(card)
        varying = varying_vars.get(identity)
        if not varying:
            return identity
        vd = card.get("comparisonVars") or {}
        extra = []
        for vn in varying:
            extra.extend(("var", vn, vd.get(vn, -1)))
        return (*identity, *extra)
    buckets, selected = defaultdict(list), defaultdict(list)
    for c in cards:
        buckets[identity_for(c)].append(c)
    for choice, slots in choices:
        selected[identity_for(choice)].extend(slots)
    for identity, slots in selected.items():
        members = buckets[identity]
        expected_slots = 1 if from_parent else len(members)
        if not members or len(slots) != expected_slots:
            raise Unsupported("Native pile selection does not expose the expected class members")
        if len(members) > 1:
            # The original groups cards by the complete printed card row and visible variables.
            if len({json.dumps(c,sort_keys=True) for c in members}) != 1:
                raise Unsupported("Native pile class contains distinct visible card variants")
        action = ["select_group",*identity]
        groups.append([*identity,len(members)])
        actions.append(action)
        # Original CardSelection.Build appends raw members in input order and selects member zero.
        # The simulator exposes the same first representative for a deduplicated rest/shop option.
        bindings[key(action)] = [slots[0]]
    frame = dict(view.frame, public=dict(view.frame["public"], select_options=sorted(groups, key=lambda g: g[:-1])), actions=actions)
    return type(view)(frame,bindings,{})


def card_replay(card):
    return card.get("replayCount", 0)


def card_star_cost(card):
    return card.get("visibleStarCost", -1)


def align_selection(original, view, raw, from_parent):
    view = align_grouped(original, view, raw, from_parent)
    sel_kind = original.get("selection_kind")
    if (original.get("screen") != "select" or view.frame.get("screen") != "select"
            or from_parent or sel_kind not in (1, 2, 3, 4, 5, 6, 8, 10, 11, 12)):
        return view
    # Original CardSelectKind.SimpleGrid, CombatPile, Hand, ChooseACard, and non-cancelable
    # min=0 DeckTransform/DeckRemoval/DeckGeneric screens (e.g. Claws) display an empty
    # selection as SKIP. Cancelable deck dialogs keep CANCEL.
    if raw["detail"]["context"]["selected"]:
        return view
    if sel_kind in (8, 10, 11):
        if ["cancel"] in view.frame["actions"]:
            return view
        empty = [a for a in view.frame["actions"] if a == ["confirm"]]
    else:
        empty = [a for a in view.frame["actions"] if a in (["confirm"], ["cancel"])]
    if not empty:
        return view
    native = next((a for a in empty if a == ["confirm"]), empty[0])
    slots = view.bindings[key(native)]
    if len(slots) != 1:
        raise Unsupported("Ambiguous native empty result")
    actions = [a for a in view.frame["actions"] if a not in empty] + [["skip"]]
    bindings = {key(a):view.bindings[key(a)] for a in actions if a != ["skip"]}
    bindings[key(["skip"])] = slots
    return type(view)(dict(view.frame, actions=actions), bindings, view.groups)


def forced_choice(original, view, raw):
    actions = view.frame.get("actions", [])
    if len(actions) == 1:
        return actions[0]
    if raw.get("screen") == "CardSelection":
        context = raw["detail"]["context"]
        choices = context.get("choices", ())
        same_pick = (len(actions) == len(choices) > 1
                     and all(a[0] == "select" and a[1:3] == actions[0][1:3] for a in actions))
        orig_pub = original.get("public", {})
        orig_floor = orig_pub.get("floor")
        sim_floor = raw.get("detail", {}).get("floor")
        floor_advanced = isinstance(orig_floor, int) and isinstance(sim_floor, int) and orig_floor > sim_floor
        if context.get("equivalentEventChoices") is True and same_pick:
            if original.get("screen") not in ("select", "event") or floor_advanced:
                return actions[0]
            if original.get("screen") == "event" and orig_pub.get("event") == context.get("source"):
                return actions[0]
        if context.get("equivalentCombatPileChoices") is True and same_pick:
            if original.get("screen") != "select":
                return actions[0]
            orig_turn = orig_pub.get("turn")
            sim_turn = raw.get("detail", {}).get("turn")
            if isinstance(orig_turn, int) and isinstance(sim_turn, int) and orig_turn > sim_turn:
                return actions[0]
            orig_sel = orig_pub.get("select_options") or ()
            if not (len(orig_sel) == 1 and orig_sel[0][:2] == actions[0][1:3]):
                return actions[0]
    if (original.get("screen") == "combat" and raw.get("screen") == "CardSelection" and
            raw["detail"]["context"].get("equivalentHeadbuttChoices") is True and
            len(actions) > 1 and all(a[0] == "select" and a[1:3] == actions[0][1:3] for a in actions)):
        return actions[0]
    return None
