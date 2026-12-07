"""Shared public-state comparison for the original SpireHost and sts2-sim."""

from collections import Counter, defaultdict
import json


class Unsupported(ValueError):
    """The current public projection cannot identify this decision unambiguously."""


BASE = {"character", "ascension", "act", "floor", "hp", "max_hp", "gold", "relics", "potions"}
COMBAT = {"energy", "block", "turn", "stars", "hand", "draw", "discard", "exhaust", "enemies",
          "player_powers", "orb_capacity", "orbs", "arrows", "pets"}
SCREENS = {"event", "map", "combat", "select", "reward", "shop", "rest", "treasure", "reward_list", "crystal", "bundle"}


def key(action):
    if not isinstance(action, list) or not action or not isinstance(action[0], str):
        raise Unsupported("Action must be a nonempty JSON array beginning with a verb")
    if action[0] == "claim":
        if (len(action) not in (4, 5) or not isinstance(action[1], str) or type(action[3]) is not int
                or (len(action) == 5 and (type(action[4]) is not int or action[4] < 0))
                or (action[2] is not None and not (isinstance(action[2], list) and len(action[2]) == 2
                    and all(isinstance(v, str) for v in action[2])))):
            raise Unsupported("Invalid reward identity")
    elif any(type(part) not in (int, str) for part in action):
        raise Unsupported("Invalid action identity")
    return json.dumps(action, ensure_ascii=False, separators=(",", ":"))


def rank_reward_claims(actions, positions):
    """Identify identical closed reward buttons by visible position within the matching group."""
    result = list(actions)
    groups = defaultdict(list)
    for index, (action, pos) in enumerate(zip(actions, positions, strict=True)):
        if action[0] != "claim":
            continue
        if len(action) != 4 or type(pos) is not int or pos < 0:
            raise Unsupported("Reward has no original visible button position")
        groups[key(action)].append((pos, index))
    for group in groups.values():
        if len(group) < 2:
            continue
        if len({pos for pos, _ in group}) != len(group):
            raise Unsupported("Identical reward buttons have ambiguous public positions")
        for rank, (_, index) in enumerate(sorted(group)):
            result[index] = [*actions[index], rank]
    return result


def check(frame):
    if not isinstance(frame, dict) or not isinstance(frame.get("public"), dict):
        raise Unsupported("Missing public frame")
    if frame["type"] == "terminal":
        if set(frame["public"]) != {"outcome", "hp", "floor"} or frame["public"]["outcome"] not in ("win", "loss"):
            raise Unsupported("Missing or unsupported terminal observation")
        return
    screen = frame.get("screen")
    if frame["type"] != "decision" or screen not in SCREENS:
        raise Unsupported("Unknown decision screen")
    expected = set(BASE)
    if screen == "combat":
        expected.update(COMBAT)
    elif screen == "select":
        # Card selection can interrupt combat, when SpireHost omits the persistent deck.
        expected.update(COMBAT if "turn" in frame["public"] else {"deck"})
    else:
        expected.add("deck")
    if screen == "map":
        expected.add("map")
    if screen == "select":
        expected.add("select_options")
    if screen == "event":
        expected.update(("event", "event_options"))
    if screen == "crystal":
        expected.add("crystal")
    if screen == "bundle":
        expected.add("bundles")
    if set(frame["public"]) != expected:
        raise Unsupported(f"Public fields for {screen} differ from the contract: {sorted(set(frame['public']) ^ expected)}")
    if not frame.get("actions"):
        raise Unsupported("Empty legal candidate list")
    for action in frame["actions"]:
        key(action)


def first_difference(left, right, path="public"):
    """Return the first differing leaf, including the exact side and index; bound large values."""
    if type(left) is not type(right):
        return {"path": path, "original": left, "simulator": right}
    if isinstance(left, dict):
        if left.keys() != right.keys():
            return {"path": path + ".keys", "original": sorted(left), "simulator": sorted(right)}
        for name in sorted(left):
            diff = first_difference(left[name], right[name], f"{path}.{name}")
            if diff:
                return diff
    elif isinstance(left, list):
        if len(left) != len(right):
            return {"path": path + ".length", "original": len(left), "simulator": len(right)}
        for i, (a, b) in enumerate(zip(left, right)):
            diff = first_difference(a, b, f"{path}[{i}]")
            if diff:
                return diff
    elif left != right:
        return {"path": path, "original": left, "simulator": right}
    return None


def compare(original, shadow):
    check(original)
    check(shadow)
    if (original["type"], original.get("screen")) != (shadow["type"], shadow.get("screen")):
        return {"status": "screen_difference", "original": original.get("screen", original["type"]),
                "simulator": shadow.get("screen", shadow["type"])}
    diff = first_difference(original["public"], shadow["public"])
    if original["type"] == "terminal":
        return {"status": "terminal_difference", **diff} if diff else None
    ref, sim = (Counter(map(key, f["actions"])) for f in (original, shadow))
    if diff or ref != sim:
        def excess(counts):
            return [[json.loads(k), n] for k, n in sorted(counts.items())]
        return {"status": "public_difference" if diff else "candidate_difference",
                "first_field": diff, "original_only": excess(ref - sim), "simulator_only": excess(sim - ref)}
    return None
