"""Player-visible combat identity and conditional estimates, isolated from policy state."""
from live_estimate import current_estimate
from spire.schema import CreatureCol, CreatureKind, G, Table


def visible_combat(frame, vocab, engine, lang, state):
    enemies = []
    for row in frame.table(Table.CREATURES):
        if int(row[CreatureCol.KIND]) != int(CreatureKind.ENEMY) or not row[CreatureCol.ALIVE]:
            continue
        mid = int(row[CreatureCol.MODEL_ID])
        name = vocab.name("monster", mid) if mid > 1 else ""
        hp = int(row[CreatureCol.HP])
        enemies.append({
            "id": name, "position": int(row[CreatureCol.POS]), "slot": int(row[CreatureCol.SLOT_ID]),
            "name": engine.monster_label(name, lang=lang) if name else ("Unknown" if lang == "en" else "未知"),
            "hp": hp if hp >= 0 else None,
        })
    return {"enemies": enemies, "round": int(frame.gvals[G.COMBAT_ROUND]),
            "room": state["room_type"], "scope": "visible_only",
            "death": None, "net_loss": None, **current_estimate(frame, vocab)}


def upgrade_targets(engine, state, rest, lang):
    if not rest or not rest.get("can_smith"):
        return []
    rows = []
    for cid, level, enchantment, count in state["deck"]:
        limit = engine.max_upgrade_level.get(cid, int(cid in engine.upgradable_cards))
        if int(level) < limit and count > 0:
            rows.append({"card_id": cid, "upgrade": int(level), "enchantment": enchantment or "",
                         "display_name": engine.card_label(cid, int(level), lang=lang), "count": int(count)})
    return rows
