"""Apply the Ironclad panel's player-view rules to a private Spire Mentor host.

Run on a fresh copy of sts2-pycli/src/Sts2Headless at upstream 7d6d9e97.
The evaluation host must also enable RefereeView and use the game's original RNG.
"""

from pathlib import Path


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Unexpected Instinct host source around {before[:80]!r}")
    return source.replace(before, after)


def patch_instinct_visibility(host_source_dir):
    host = Path(host_source_dir)
    view_path = host / "RefereeView.cs"
    simulator_path = host / "RunSimulator.cs"
    view = view_path.read_text(encoding="utf-8-sig")
    simulator = simulator_path.read_text(encoding="utf-8-sig")

    # The v0.114.0 engine moves Innate and initial bottom cards in hidden
    # shuffle order. Upstream observes these same MoveTo*Internal callbacks
    # when the player explicitly places a card, so its pins lack provenance.
    view = replace_once(view,
        '        if (state["draw_pile"] is not JsonArray pile) return;',
        '''        state.Remove("draw_pile_top");
        state.Remove("draw_pile_bottom");
        if (state["draw_pile"] is not JsonArray pile) return;''')

    # Raw base damage can distinguish moves with identical displayed damage.
    # Preserve the visible damage, hit count, status count and intent icons.
    intent_fields = 'intents[]", "type damage hits base_damage card_count"'
    if view.count(intent_fields) != 3:
        raise ValueError("Unexpected enemy intent fields in Instinct referee")
    view = view.replace(intent_fields, 'intents[]", "type damage hits card_count"')
    view = replace_once(view, '        "draw_pile[].index",',
        '''        "draw_pile[].index",
        "enemies[].intents[].base_damage", "dead_enemies[].intents[].base_damage",
        "removed_enemies[].intents[].base_damage",''')
    view = replace_once(view, '                if (enemy["intents"] is not JsonArray intents) continue;',
        '''                if (enemy["intents"] is not JsonArray intents)
                {
                    if (list == "enemies") enemy["intends_attack"] = false;
                    continue;
                }''')
    view = replace_once(view, '                if (intents.Count == 0) enemy.Remove("intents");',
        '''                if (list == "enemies")
                    enemy["intends_attack"] = intents.OfType<JsonObject>()
                        .Any(intent => intent["type"]?.GetValue<string>() is "Attack" or "DeathBlow");
                if (intents.Count == 0) enemy.Remove("intents");''')

    # Canonicalize draw-derived offers and their physical card references
    # together. Legal actions and the continuation now index the same list.
    # Hand, shop, reward and other public screen orders are preserved.
    sort_choices = '''    internal static void OrderDrawChoices<T>(
        List<Dictionary<string, object?>> options, List<T> pending)
    {
        var ordered = options.Select((option, index) =>
        {
            var card = JsonSerializer.SerializeToNode(option)!.AsObject();
            card.Remove("index");
            var key = Project(card, "cards[]")!.ToJsonString();
            return (Option: option, Card: pending[index], Key: key);
        }).OrderBy(entry => entry.Key, StringComparer.Ordinal).ToList();
        options.Clear();
        pending.Clear();
        foreach (var entry in ordered)
        {
            entry.Option["index"] = options.Count;
            options.Add(entry.Option);
            pending.Add(entry.Card);
        }
    }

'''
    sort_pile = "    private static void SortDrawPile(JsonObject state)"
    view = replace_once(view, sort_pile, sort_choices + sort_pile)
    select_start = '            var selectState = new Dictionary<string, object?>'
    simulator = replace_once(simulator, select_start,
        '''            if (Referee.Mode && _cardSelector.PendingOptions.Any(card => card.Pile?.Type == PileType.Draw))
                RefereeView.OrderDrawChoices(opts, _cardSelector.PendingOptions);

''' + select_start)

    view_path.write_text(view, encoding="utf-8")
    simulator_path.write_text(simulator, encoding="utf-8")
