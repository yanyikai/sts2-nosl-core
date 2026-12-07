"""Public A10 combat snapshot, shared by the live HUD and the offline wire reader.

Only the current observation is needed. No policy output, chosen row, history
identifier, hidden pile ordering, action count or endpoint enters this record.
"""
from spire.schema import (
    Zone, CardCol as C, HandFlag, CreatureCol as F, CreatureKind, G, IntentCol as I, ItemZone, Kind,
    PotionCol as P, RelicCol as R, SeatCol as S, Table as T,
)

ROLES = frozenset(("IRONCLAD", "SILENT", "DEFECT", "NECROBINDER", "REGENT", "FOOL"))


def _name(vocab, category, value):
    if int(value) <= 1:
        return None
    name = vocab.name(category, int(value))
    return None if name in ("<PAD>", "<UNK>") else name


def _incoming(frame, vocab, alive):
    """Displayed damage before block, not a simulation of end-of-turn effects."""
    shown = set()
    total = 0
    for row in frame.table(T.INTENTS):
        owner = int(row[I.OWNER_ROW])
        if owner not in alive:
            continue
        shown.add(owner)
        kind = _name(vocab, "enum:IntentType", row[I.INTENT_TYPE])
        if kind in (None, "Unknown", "Hidden"):
            return None
        hits, damage = int(row[I.HITS]), int(row[I.DMG_SEAT0])
        if hits or kind in ("Attack", "DeathBlow"):
            if damage < 0 or hits <= 0:
                return None
            total += damage * hits
    return total if shown == alive else None


def combat_features(frame, vocab):
    """Return one JSON-safe observation, or None for unsupported/nondecision states."""
    g = frame.gvals
    if (g[G.N_SEATS] != 1 or g[G.ASCENSION] != 10 or not g[G.IN_COMBAT]
            or g[G.KIND] != Kind.COMBAT or getattr(frame, "hd_rows", -1) >= 0
            or _name(vocab, "enum:GameMode", g[G.GAME_MODE]) != "Standard"):
        return None
    seats = frame.table(T.SEATS)
    if len(seats) != 1:
        return None
    seat = seats[0]
    role = _name(vocab, "character", seat[S.CHARACTER_ID])
    room = _name(vocab, "enum:RoomType", g[G.ROOM_TYPE])
    hp, max_hp = int(seat[S.HP]), int(seat[S.MAX_HP])
    if (role not in ROLES or room not in ("Monster", "Elite", "Boss", "Event")
            or not 0 < hp <= max_hp or seat[S.TURN_NUMBER] < 1):
        return None

    alive = {idx: row for idx, row in enumerate(frame.table(T.CREATURES))
             if row[F.KIND] == CreatureKind.ENEMY and row[F.ALIVE]}
    names = [_name(vocab, "monster", row[F.MODEL_ID]) for row in alive.values()]
    if not names or not all(names):
        return None

    def enemy_sum(column):
        values = [int(r[column]) for r in alive.values()]
        return sum(values) if min(values) >= 0 else None

    slots = [None] * int(seat[S.POTION_SLOTS])
    for row in frame.table(T.POTIONS):
        if row[P.ZONE] == ItemZone.OWNED:
            index = int(row[P.SLOT])
            if not 0 <= index < len(slots) or slots[index] is not None:
                return None
            slots[index] = _name(vocab, "potion", row[P.POTION_ID]) or "<UNK>"
    relics = [r for r in frame.table(T.RELICS) if r[R.ZONE] == ItemZone.OWNED]
    hand = [r for r in frame.table(T.CARDS) if r[C.ZONE] == Zone.HAND]
    playable = [r for r in hand if int(r[C.HAND_FLAGS]) & HandFlag.CAN_PLAY]
    own = [_name(vocab, "relic", r[R.RELIC_ID]) for r in relics]
    incoming, block = _incoming(frame, vocab, set(alive)), int(seat[S.BLOCK])
    return dict(
        playable=len(playable), free=sum(int(r[C.ENERGY_COST]) == 0 for r in playable),
        hand_up=sum(int(r[C.UPGRADE_LEVEL]) > 0 for r in hand),
        hand_cost=sum(max(0, int(r[C.ENERGY_COST])) for r in hand),
        hand_ids=sorted(int(r[C.CARD_ID]) for r in hand),
        hand_ench=sum(int(r[C.ENCHANT_ID]) > 1 for r in hand),
        played=int(seat[S.CARDS_PLAYED_TURN]), loss_events=int(seat[S.HP_LOSS_EVENTS_COMBAT]),
        burning=int("BURNING_BLOOD" in own), black=int("BLACK_BLOOD" in own),
        blood_vial=int("BLOOD_VIAL" in own), fairy=int("FAIRY_IN_A_BOTTLE" in slots),
        character=role, act=int(g[G.ACT_INDEX]) + 1, floor=int(g[G.TOTAL_FLOOR]), room=room,
        lineup="|".join(names), turn=int(seat[S.TURN_NUMBER]), round=int(g[G.COMBAT_ROUND]),
        hp=hp, max_hp=max_hp, hp_frac=hp / max_hp, block=block,
        enemy_hp=enemy_sum(F.HP), enemy_max_hp=enemy_sum(F.MAX_HP),
        enemy_block=enemy_sum(F.BLOCK), enemy_count=len(alive), incoming=incoming,
        unblocked=None if incoming is None else max(0, incoming - block),
        potions=sum(p is not None for p in slots), potion_slots=slots,
        deck_size=int(seat[S.DECK_COUNT]), energy=int(seat[S.ENERGY]),
        max_energy=int(seat[S.MAX_ENERGY]), hand=int(seat[S.HAND_COUNT]),
        draw=int(seat[S.DRAW_COUNT]), discard=int(seat[S.DISCARD_COUNT]),
        exhaust=int(seat[S.EXHAUST_COUNT]), relic_count=len(relics), stars=int(seat[S.STARS]),
    )
