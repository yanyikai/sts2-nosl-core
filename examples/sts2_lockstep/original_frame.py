"""Allowlisted observations and semantic actions from the original SpireHost protocol."""
from collections import defaultdict

from spire.schema import (
    ActionCol as A, ArrowCol, CardCol as C, CellCol, CreatureCol as F, CreatureKind,
    G, IntentCol as I, ItemZone, Kind, MapEdgeCol as E, MapNodeCol as N,
    OptionCol as O, OptionKind, OrbCol, PotionCol as P, PowerCol as W,
    RefCategory, RefCol, RelicCol as R, SeatCol as S, StructRefCol as U, StructRefRole,
    Table as T, TerminalReason, VarCol as V, VarFlag, Verb, Zone,
)


SCREENS = {Kind.MAP: "map", Kind.COMBAT: "combat", Kind.CARD_SELECT: "select",
           Kind.REWARD: "reward_list", Kind.CARD_REWARD: "reward", Kind.EVENT: "event",
           Kind.SHOP: "shop", Kind.REST: "rest", Kind.TREASURE: "treasure",
           Kind.CONFIRM: "confirm", Kind.BUNDLE: "bundle", Kind.CRYSTAL: "crystal"}


class ProjectionGap(ValueError):
    """A native public choice lacks a supported semantic identity."""


def project(frame, vocab):
    if frame.hd_rows >= 0:
        raise RuntimeError("Hidden draw trailer in original evaluation frame")
    g = frame.gvals
    if g[G.N_SEATS] != 1:
        raise ValueError("Expected one original player")
    if frame.is_terminal:
        reason = TerminalReason(g[G.TERMINAL_REASON])
        outcome = {TerminalReason.WIN: "win", TerminalReason.DEATH: "loss"}.get(reason)
        if outcome is None:
            return {"type": "interrupted", "reason": reason.name.lower()}
        seat = frame.table(T.SEATS)[0]
        return {"type": "terminal", "auto_steps": int(frame.auto_steps),
                "public": {"outcome": outcome, "floor": int(g[G.TOTAL_FLOOR]), "hp": int(seat[S.HP])}}

    seat = frame.table(T.SEATS)[0]
    screen = SCREENS[Kind(g[G.KIND])]
    table = frame.table

    def name(category, value):
        result = vocab.name(category, int(value))
        if result in ("<UNK>", "<PAD>"):
            raise ProjectionGap(f"Unknown public {category} identity")
        return result

    def card(row):
        return [name("card", row[C.CARD_ID]), int(row[C.UPGRADE_LEVEL])]

    def selection_class(row):
        identity = card(row)
        if int(row[C.ENCHANT_ID]) != 0:
            identity.extend(("enchantment", name("enchantment", row[C.ENCHANT_ID]),
                             int(row[C.ENCHANT_AMOUNT]), name("enum:EnchantmentStatus", row[C.ENCHANT_STATUS])))
        return identity

    def pile(zone):
        values = []
        for row in table(T.CARDS):
            if row[C.ZONE] == zone:
                values.extend([card(row)] * int(row[C.COUNT]))
        return sorted(values)

    def physical(rows, index):
        return sorted(rows, key=lambda r: int(r[index]))

    def coordinates(node):
        return [int(node[N.COL]), int(node[N.ROW])]

    def owned(t, column):
        return [r for r in table(t) if r[column] == ItemZone.OWNED]

    potions = [None] * int(seat[S.POTION_SLOTS])
    for row in owned(T.POTIONS, P.ZONE):
        potions[int(row[P.SLOT])] = name("potion", row[P.POTION_ID])
    public = {"character": name("character", seat[S.CHARACTER_ID]), "ascension": int(g[G.ASCENSION]),
              "act": int(g[G.ACT_INDEX])+1, "floor": int(g[G.TOTAL_FLOOR]),
              "hp": int(seat[S.HP]), "max_hp": int(seat[S.MAX_HP]), "gold": int(seat[S.GOLD]),
              "relics": [name("relic", r[R.RELIC_ID]) for r in physical(owned(T.RELICS, R.ZONE), R.POS)],
              "potions": potions}
    creatures = table(T.CREATURES)
    if g[G.IN_COMBAT]:
        powers = defaultdict(list)
        intents = defaultdict(list)
        for row in physical(table(T.POWERS), W.ORDER):
            if int(row[W.VISIBLE_MASK]) & 1:
                powers[int(row[W.OWNER_ROW])].append([name("power", row[W.POWER_ID]), int(row[W.AMOUNT])])
        for row in physical(table(T.INTENTS), I.IDX):
            damage, hits = int(row[I.DMG_SEAT0]), int(row[I.HITS])
            intents[int(row[I.OWNER_ROW])].append([name("enum:IntentType", row[I.INTENT_TYPE]),
                                                   damage if damage >= 0 else None, hits or None])
        enemies, pets, player_powers = [], [], []
        for i, row in enumerate(creatures):
            kind = CreatureKind(row[F.KIND])
            if kind == CreatureKind.PLAYER:
                player_powers = powers[i]
                continue
            entity = [name("monster", row[F.MODEL_ID]), int(row[F.HP]), int(row[F.MAX_HP]), int(row[F.BLOCK])]
            if kind == CreatureKind.ENEMY:
                enemies.append(entity + [intents[i], powers[i]])
            else:
                pets.append(entity)
        hand = physical((r for r in table(T.CARDS) if r[C.ZONE] == Zone.HAND), C.POS)
        public.update(energy=int(seat[S.ENERGY]), block=int(seat[S.BLOCK]), turn=int(seat[S.TURN_NUMBER]),
                      stars=int(seat[S.STARS]), hand=[card(r) + [int(r[C.ENERGY_COST])] for r in hand],
                      draw=pile(Zone.DRAW), discard=pile(Zone.DISCARD), exhaust=pile(Zone.EXHAUST),
                      enemies=enemies, pets=pets, player_powers=player_powers, orb_capacity=int(seat[S.ORB_CAPACITY]),
                      orbs=[[name("orb", r[OrbCol.ORB_ID]), int(r[OrbCol.PASSIVE]), int(r[OrbCol.EVOKE])]
                            for r in physical(table(T.ORBS), OrbCol.POS)],
                      arrows=[name("enum:ArrowStatus", r[ArrowCol.STATUS]) for r in physical(table(T.ARROWS), ArrowCol.SLOT)])
    else:
        public["deck"] = pile(Zone.DECK)
    if screen == "map":
        nodes = table(T.MAP_NODES)
        edges = defaultdict(list)
        for r in table(T.MAP_EDGES):
            edges[int(r[E.FROM_NODE_ROW])].append(coordinates(nodes[int(r[E.TO_NODE_ROW])]))
        public["map"] = sorted(coordinates(r) + [name("enum:MapPointType", r[N.POINT_TYPE]), sorted(edges[i])]
                               for i, r in enumerate(nodes))
    if screen == "event":
        public["event"] = name("event", g[G.EVENT_ID])
    if screen == "bundle":
        bundles = []
        for row in physical(table(T.OPTIONS), O.POS):
            if row[O.KIND] != OptionKind.BUNDLE:
                continue
            pos = int(row[O.POS])
            cards = [c for c in table(T.CARDS) if c[C.ZONE] == Zone.OFFER and c[C.AUX] == pos]
            if pos != len(bundles) or not cards:
                raise ProjectionGap("Bundle lacks ordered public card contents")
            bundles.append([card(c) for c in physical(cards, C.POS)])
        public["bundles"] = bundles
    if screen == "crystal":
        cells = []
        for r in table(T.CELLS):
            hidden = bool(r[CellCol.HIDDEN])
            item, good, index = (int(r[col]) for col in (CellCol.ITEM_TYPE, CellCol.ITEM_GOOD, CellCol.ITEM_IDX))
            if hidden and (item, good, index) != (-1, -1, -1):
                raise ProjectionGap("Crystal fog contains item details")
            kind = name("enum:CrystalSphereItemType", item) if item > 0 else None
            cells.append([int(r[CellCol.X]), int(r[CellCol.Y]), hidden, kind, good, index])
        public["crystal"] = dict(divinations=int(g[G.CRYSTAL_DIVINATIONS]),
                                 tool=name("enum:CrystalSphereToolType", g[G.CRYSTAL_TOOL]), cells=cells)

    def model_ref(option):
        ref_table, ref_row = int(option[O.REF_TABLE]), int(option[O.REF_ROW])
        if ref_row < 0:
            return None
        identity = {T.CARDS: ("card", C.CARD_ID), T.POTIONS: ("potion", P.POTION_ID),
                    T.RELICS: ("relic", R.RELIC_ID)}
        if ref_table not in identity:
            raise ProjectionGap("Unmapped public option reference")
        category, column = identity[ref_table]
        return [category, name(category, table(ref_table)[ref_row, column])]

    def option_key(index):
        row = table(T.OPTIONS)[index]
        kind = OptionKind(row[O.KIND])
        ref = model_ref(row)
        if kind == OptionKind.EVENT_OPTION:
            if ref and ref[0] == "relic":
                return ["event_relic", ref[1]]
            key = name("event_option_key", row[O.KEY_ID])
            if key == "THE_FUTURE_OF_POTIONS.pages.INITIAL.options.POTION":
                potions = [name("potion", r[RefCol.VOCAB_ID]) for r in table(T.REFS)
                           if r[RefCol.OWNER_TABLE] == T.OPTIONS and r[RefCol.OWNER_ROW] == index
                           and r[RefCol.CATEGORY] == RefCategory.POTION]
                refs = frame.struct_refs
                if refs is None:
                    if len(potions) != 1 or row[O.POS] < 0:
                        raise ProjectionGap("Potion trade button lacks its visible potion or display position")
                    return ["event_potion", potions[0], int(row[O.POS])]
                types = [name("enum:CardType", r[U.VOCAB_ID]) for r in refs
                          if r[U.OWNER_TABLE] == T.OPTIONS and r[U.OWNER_ROW] == index and r[U.ROLE] == StructRefRole.OPTION_CARD_TYPE]
                if len(potions) != 1 or len(types) != 1 or row[O.POS] < 0:
                    raise ProjectionGap("Potion trade button lacks its visible potion, target card type or display position")
                return ["event_potion", potions[0], types[0], int(row[O.POS])]
            if key == "RELIC_OPTION":
                icons = {name("relic", r[RefCol.VOCAB_ID]) for r in table(T.REFS)
                         if r[RefCol.OWNER_TABLE] == T.OPTIONS and r[RefCol.OWNER_ROW] == index
                         and r[RefCol.CATEGORY] == RefCategory.RELIC}
                if len(icons) != 1:
                    raise ProjectionGap("Event relic icon is ambiguous")
                return ["event_relic", icons.pop()]
            return ["event", key]
        if kind == OptionKind.REST_OPTION:
            return ["rest", name("rest_option", row[O.KEY_ID])]
        if kind == OptionKind.SHOP_ENTRY:
            if name("shop_section", row[O.KEY_ID]) == "CARD_REMOVAL":
                return ["remove"]
            if ref:
                return ["buy", *ref, int(row[O.PRICE])]
        if kind == OptionKind.TREASURE_RELIC and ref and ref[0] == "relic":
            return ["treasure", ref[1]]
        if kind == OptionKind.REWARD_ITEM:
            return ["claim", name("enum:RewardType", row[O.KEY_ID]), ref, int(row[O.AMOUNT])]
        if kind == OptionKind.CARD_REWARD_ALT:
            alternative = name("card_reward_alt", row[O.KEY_ID])
            return ["skip"] if alternative == "SKIP" else ["reward_alt", alternative]
        if kind == OptionKind.CONFIRM_CHOICE:
            return ["answer", name("confirm_key", row[O.KEY_ID])]
        if kind == OptionKind.BUNDLE:
            return ["bundle", int(row[O.POS])]
        raise ProjectionGap(f"Unmapped option kind {kind.name}")

    rows = table(T.ACTIONS)
    ranks = {}
    group_identity = {}
    if screen == "select":
        options = []
        grouped = []
        for row in rows:
            if row[A.VERB] != Verb.SELECT_CARD:
                continue
            index = int(row[A.SRC_ROW])
            if row[A.SRC_TABLE] != T.CARDS or index < 0:
                raise ProjectionGap("Selection lacks a visible card source")
            source = table(T.CARDS)[index]
            if source[C.POS] < 0:
                remaining = int(source[C.COUNT]) - int(source[C.SEL_COUNT])
                if remaining < 1:
                    raise ProjectionGap("Selectable group has no remaining visible member")
                grouped.append((index, selection_class(source), remaining))
            else:
                if source[C.COUNT] != 1:
                    raise ProjectionGap("An ordered selection position contains multiple cards")
                options.append((int(source[C.POS]), index, card(source)))
        if grouped and options:
            raise ProjectionGap("Mixed ordered and grouped card selection")
        costs = defaultdict(set)
        for index, identity, _ in grouped:
            costs[tuple(identity)].add(int(table(T.CARDS)[index, C.ENERGY_COST]))
        keywords = defaultdict(set)
        for index, identity, _ in grouped:
            if len(costs[tuple(identity)]) > 1:
                identity.extend(("cost", int(table(T.CARDS)[index, C.ENERGY_COST])))
            keywords[tuple(identity)].add(int(table(T.CARDS)[index, C.KEYWORD_BITS]))
        for index, identity, _ in grouped:
            if len(keywords[tuple(identity)]) > 1:
                bits = int(table(T.CARDS)[index, C.KEYWORD_BITS])
                words = sorted(name("enum:CardKeyword", i+3) for i in range(7) if bits & (1 << i))
                identity.extend(("keywords", "+".join(words)))
        highlights = defaultdict(set)
        for index, identity, _ in grouped:
            if "TEZCATARAS_EMBER" in identity:
                highlights[tuple(identity)].add(bool(int(table(T.CARDS)[index, C.COST_FLAGS]) & 2))
        for index, identity, _ in grouped:
            if len(highlights[tuple(identity)]) > 1:
                identity.extend(("highlight_cost", int(bool(int(table(T.CARDS)[index, C.COST_FLAGS]) & 2))))
        def row_affliction(idx):
            af_id = int(table(T.CARDS)[idx, C.AFFLICTION_ID])
            return (name("affliction", af_id), int(table(T.CARDS)[idx, C.AFFLICTION_AMOUNT])) if af_id != 0 else ("", 0)
        afflictions = defaultdict(set)
        for index, identity, _ in grouped:
            afflictions[tuple(identity)].add(row_affliction(index))
        for index, identity, _ in grouped:
            if len(afflictions[tuple(identity)]) > 1:
                af_name, af_amt = row_affliction(index)
                identity.extend(("affliction", af_name, af_amt))
        replays = defaultdict(set)
        for index, identity, _ in grouped:
            replays[tuple(identity)].add(int(table(T.CARDS)[index, C.REPLAY_COUNT]))
        for index, identity, _ in grouped:
            if len(replays[tuple(identity)]) > 1:
                identity.extend(("replay", int(table(T.CARDS)[index, C.REPLAY_COUNT])))
        star_costs = defaultdict(set)
        for index, identity, _ in grouped:
            star_costs[tuple(identity)].add(int(table(T.CARDS)[index, C.STAR_COST]))
        for index, identity, _ in grouped:
            if len(star_costs[tuple(identity)]) > 1:
                identity.extend(("star_cost", int(table(T.CARDS)[index, C.STAR_COST])))
        by_id = defaultdict(list)
        for index, identity, _ in grouped:
            by_id[tuple(identity)].append((index, identity))
        if any(len(bucket) > 1 for bucket in by_id.values()):
            card_vars = defaultdict(dict)
            for vrow in table(T.VARS):
                if (int(vrow[V.OWNER_TABLE]) == T.CARDS and int(vrow[V.TARGET_ROW]) == -1
                        and not (int(vrow[V.FLAGS]) & VarFlag.ENCHANTMENT)):
                    card_vars[int(vrow[V.OWNER_ROW])][name("var_name", vrow[V.VAR_ID])] = int(vrow[V.BASE])
            for bucket in by_id.values():
                if len(bucket) <= 1:
                    continue
                all_names = sorted({vn for idx, _ in bucket for vn in card_vars[idx]})
                varying = [vn for vn in all_names if len({card_vars[idx].get(vn, -1) for idx, _ in bucket}) > 1]
                for idx, identity in bucket:
                    for vn in varying:
                        identity.extend(("var", vn, card_vars[idx].get(vn, -1)))
        for index, identity, _ in grouped:
            group_identity[index] = identity
        if len({tuple(identity) for _, identity, _ in grouped}) != len(grouped):
            raise ProjectionGap("Multiple public card variants share their card, upgrade and enchantment")
        if len({pos for pos, _, _ in options}) != len(options):
            raise ProjectionGap("Selection has repeated public positions")
        options.sort()
        ranks = {index: rank for rank, (_, index, _) in enumerate(options)}
        public["select_options"] = (sorted(([*identity, n] for _, identity, n in grouped), key=lambda g: g[:-1]) if grouped else
                                    [identity for _, _, identity in options])

    def action_key(action):
        verb = Verb(action[A.VERB])
        singles = {Verb.END_TURN: "end", Verb.UNDO_END_TURN: "undo_end", Verb.CONFIRM_SELECTION: "confirm",
                   Verb.CANCEL: "cancel", Verb.SKIP: "skip", Verb.PROCEED: "leave", Verb.OPEN_CHEST: "open_chest"}
        if verb in singles:
            return [singles[verb]]
        i, t = int(action[A.SRC_ROW]), int(action[A.SRC_TABLE])
        if t < 0 or i < 0:
            raise ProjectionGap(f"Missing action source for {verb.name}")
        src = table(t)[i]
        if verb == Verb.TRAVEL and t == T.MAP_NODES:
            return ["map", *coordinates(src)]
        if verb in (Verb.PLAY_CARD, Verb.USE_POTION):
            target = int(action[A.TGT_ROW])
            side, pos = "none", -1
            if target >= 0:
                creature = creatures[target]
                side = "enemy" if creature[F.KIND] == CreatureKind.ENEMY else "ally"
                pos = int(creature[F.POS])
            if verb == Verb.PLAY_CARD and t == T.CARDS:
                return ["play", int(src[C.POS]), side, pos]
            if verb == Verb.USE_POTION and t == T.POTIONS:
                return ["potion", int(src[P.SLOT]), side, pos]
        if verb == Verb.DISCARD_POTION and t == T.POTIONS:
            return ["discard_potion", int(src[P.SLOT])]
        if verb == Verb.SELECT_CARD and t == T.CARDS:
            if src[C.POS] < 0:
                return ["select_group", *group_identity[i]]
            return ["select", *card(src), ranks[i]]
        if verb == Verb.PICK_OFFER_CARD and t == T.CARDS:
            return ["pick", *card(src)]
        if verb == Verb.CHOOSE_OPTION and t == T.OPTIONS:
            return option_key(i)
        if verb == Verb.CRYSTAL_CLICK and t == T.CELLS:
            return ["crystal_click", int(src[CellCol.X]), int(src[CellCol.Y]),
                    name("enum:CrystalSphereToolType", action[A.AUX])]
        raise ProjectionGap(f"Unmapped action {verb.name}")

    actions = [action_key(row) for row in rows]
    if screen == "reward_list":
        if __package__:
            from .protocol import Unsupported, rank_reward_claims
        else:
            from protocol import Unsupported, rank_reward_claims
        positions = [int(table(T.OPTIONS)[int(row[A.SRC_ROW]), O.POS]) if action[0] == "claim" else None
                     for row, action in zip(rows, actions)]
        try:
            actions = rank_reward_claims(actions, positions)
        except Unsupported as error:
            raise ProjectionGap(str(error)) from error
    if screen == "event":
        ordered = [(int(table(T.OPTIONS)[int(r[A.SRC_ROW]), O.POS]), action) for r, action in zip(rows, actions)
                   if action[0] in ("event", "event_relic", "event_potion")]
        public["event_options"] = [key for _, key in sorted(ordered)]
    result = {"type": "decision", "screen": screen, "public": public, "actions": actions,
              "auto_steps": int(frame.auto_steps)}
    if screen == "select":
        result["selection_kind"] = int(g[G.KIND_SUB])
    return result
