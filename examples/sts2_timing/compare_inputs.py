"""Offline comparisons of exact policy inputs and selected public actions from independent games."""
from itertools import zip_longest


def public_openings(path, vocab):
    from spire.schema import (ActionCol as A, CardCol as C, CreatureCol as F, CreatureKind, G, Kind,
                              OptionCol as O, OptionKind, PotionCol as P, RelicCol as R, Table as T, Verb, Zone)
    from sts2_timing.measured_policy import observations
    result = {}
    for frame, chosen in observations(path):
        screen = Kind(int(frame.gvals[G.KIND])).name
        if screen not in ("EVENT", "COMBAT") or screen in result:
            continue
        if screen == "EVENT" and vocab.name("event", int(frame.gvals[G.EVENT_ID])) != "NEOW":
            continue
        table = frame.table
        def describe(row):
            verb = Verb(int(row[A.VERB]))
            source, index = int(row[A.SRC_TABLE]), int(row[A.SRC_ROW])
            if verb == Verb.CHOOSE_OPTION and source == T.OPTIONS and index >= 0:
                item = table(T.OPTIONS)[index]
                if item[O.KIND] == OptionKind.EVENT_OPTION:
                    ref = int(item[O.REF_ROW])
                    if ref >= 0 and item[O.REF_TABLE] == T.RELICS:
                        return ["event_relic",vocab.name("relic",int(table(T.RELICS)[ref,R.RELIC_ID]))]
                    key = vocab.name("event_option_key",int(item[O.KEY_ID]))
                    return None if key in ("<UNK>","<PAD>") else ["event",key]
            if verb == Verb.END_TURN: return ["end"]
            if verb in (Verb.PLAY_CARD,Verb.USE_POTION) and index >= 0:
                target = int(row[A.TGT_ROW])
                side,pos = "none",-1
                if target >= 0:
                    creature = table(T.CREATURES)[target]
                    side = "enemy" if creature[F.KIND] == CreatureKind.ENEMY else "ally"
                    pos = int(creature[F.POS])
                if verb == Verb.PLAY_CARD and source == T.CARDS:
                    card = table(T.CARDS)[index]
                    return ["play",int(card[C.POS]),vocab.name("card",int(card[C.CARD_ID])),int(card[C.UPGRADE_LEVEL]),side,pos]
                if verb == Verb.USE_POTION and source == T.POTIONS:
                    potion = table(T.POTIONS)[index]
                    return ["potion",int(potion[P.SLOT]),vocab.name("potion",int(potion[P.POTION_ID])),side,pos]
            if verb == Verb.DISCARD_POTION and source == T.POTIONS and index >= 0:
                return ["discard_potion",int(table(T.POTIONS)[index,P.SLOT])]
            return None
        actions=[describe(row) for row in table(T.ACTIONS)]
        hand=sorted((int(card[C.POS]),vocab.name("card",int(card[C.CARD_ID])),int(card[C.UPGRADE_LEVEL]))
                    for card in table(T.CARDS) if card[C.ZONE]==Zone.HAND)
        result[screen]=dict(floor=int(frame.gvals[G.TOTAL_FLOOR]), actions=actions, chosen=actions[chosen],hand=hand,
                            calc=list(frame.cc_rows or ()),struct_rows=int(frame.sr_rows),public_tables=list(frame.pub_rows or ()))
        if len(result)==2:break
    return result


def simulator_prefix(old,new):
    from sts2_timing.measured_policy import observations
    count=0
    for a,b in zip_longest(observations(old),observations(new)):
        if a is None or b is None:return count,"decision_count"
        if bytes(a[0].payload)!=bytes(b[0].payload):return count,"model_observation"
        if a[1]!=b[1]:return count,"selected_action_row"
        count+=1
    return count,"identical_decisions"


def compare_openings(left,right,left_input,right_input):
    import json
    out={}
    for screen in ("EVENT","COMBAT"):
        if screen not in left or screen not in right:continue
        a,b=left[screen],right[screen]
        options_a,options_b=a["actions"],b["actions"]
        known=all(x is not None for x in options_a+options_b)
        same_set=sorted(map(json.dumps,options_a))==sorted(map(json.dumps,options_b)) if known else None
        out[screen]=dict(same_candidate_set=same_set,
                         same_chosen=(a["chosen"]==b["chosen"]) if a["chosen"] is not None and b["chosen"] is not None else None,
                         same_hand=a["hand"]==b["hand"],same_floor=a["floor"]==b["floor"],
                         exact_model_tensors=left_input.get(screen)==right_input.get(screen),
                         differing_model_fields=sorted(k for k in set(left_input[screen])|set(right_input[screen])
                                                       if left_input[screen].get(k)!=right_input[screen].get(k)),
                         left_calc_rows=sum(a["calc"]),right_calc_rows=sum(b["calc"]),
                         left_struct_rows=a["struct_rows"],right_struct_rows=b["struct_rows"])
    return out
