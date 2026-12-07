"""Confirm a campfire upgrade or merchant removal before committing the combined native action."""

if __package__:
    from .protocol import key
    from .sim_frame import BoundFrame
else:
    from protocol import key
    from sim_frame import BoundFrame


def deck_confirmation(view, raw, action, native_slot):
    if action[0] not in ("select", "select_group"):
        return None
    prefix = {"RestSite": "smith:", "Shop": "remove_card:"}.get(raw.get("screen"))
    if prefix is None:
        return None
    candidate = next((r for r in raw["obs"]["candidates"] if r["slotIndex"] == native_slot), None)
    if candidate is None or not candidate["label"].startswith(prefix):
        return None
    # Both native dialogs use one target with manual confirmation. Cancel leaves the deck,
    # gold and parent action untouched. No additional card buttons remain after the pick.
    frame = {"type":"decision", "screen":"select",
             "public":dict(view.frame["public"], select_options=[]), "actions":[["confirm"], ["cancel"]]}
    return BoundFrame(frame, {key(["confirm"]):[native_slot], key(["cancel"]):[]}, {})
