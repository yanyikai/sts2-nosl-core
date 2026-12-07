// Exercise the projection compiled into the panel's host, using synthetic decisions only.
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using Sts2Headless;

static class Program
{
    static void Check(bool passed, string label)
    {
        if (!passed) throw new InvalidOperationException(label);
    }

    static JsonObject Project(JsonObject input) =>
        JsonNode.Parse(RefereeView.Render(input, new JsonSerializerOptions()))!.AsObject();

    static JsonObject Card(string id, int index) => new() { ["id"] = id, ["index"] = index };

    static JsonObject Input(bool alternate, bool nested)
    {
        var ids = alternate ? new[] { "B", "A", "B" } : new[] { "A", "B", "B" };
        var enemy = new JsonObject {
            ["id"] = "MONSTER", ["move_state"] = alternate ? "MOVE_1" : "MOVE_2",
            ["ai"] = new JsonObject { ["next"] = alternate ? 1 : 2 },
            ["intends_attack"] = alternate,
            ["intents"] = new JsonArray(
                new JsonObject { ["type"] = "Hidden", ["damage"] = alternate ? 200 : 100 },
                new JsonObject { ["type"] = "Attack", ["damage"] = 3, ["hits"] = 2,
                                 ["base_damage"] = alternate ? 6 : 7 })
        };
        var board = new JsonObject {
            ["type"] = "decision", ["decision"] = "combat_play", ["energy"] = 3,
            ["seed"] = alternate ? "QA-A" : "QA-B",
            ["rng"] = new JsonObject { ["shuffle"] = alternate ? 12 : 21 },
            ["draw_pile"] = new JsonArray(ids.Select((id, i) => (JsonNode)Card(id, i)).ToArray()),
            ["draw_pile_top"] = new JsonArray(Card(ids[0], 0)),
            ["draw_pile_bottom"] = new JsonArray(Card(ids[^1], ids.Length - 1)),
            ["enemies"] = new JsonArray(enemy), ["dead_enemies"] = new JsonArray(enemy.DeepClone()),
            ["removed_enemies"] = new JsonArray(enemy.DeepClone())
        };
        return nested ? new JsonObject { ["type"] = "decision", ["decision"] = "card_select", ["combat"] = board } : board;
    }

    static void CheckProjection(bool nested)
    {
        var visible = Project(Input(false, nested));
        Check(JsonNode.DeepEquals(visible, Project(Input(true, nested))), "Hidden state changed the observation");
        var board = nested ? visible["combat"]!.AsObject() : visible;
        foreach (var hidden in new[] { "seed", "rng", "draw_pile_top", "draw_pile_bottom" })
            Check(!board.ContainsKey(hidden), hidden);
        Check(board["draw_pile"]!.AsArray().Select(c => (string)c!["id"]!).SequenceEqual(new[] { "A", "B", "B" }),
              "Visible draw-pile multiset");
        foreach (var group in new[] { "enemies", "dead_enemies", "removed_enemies" })
        {
            var enemy = board[group]![0]!.AsObject();
            Check(!enemy.ContainsKey("ai") && !enemy.ContainsKey("move_state"), "Internal move state");
            var intents = enemy["intents"]!.AsArray();
            Check(intents.Count == 1 && (int)intents[0]!["damage"]! == 3 && (int)intents[0]!["hits"]! == 2
                  && intents[0]!["base_damage"] == null, "Displayed intent");
        }
    }

    static void CheckSelection(string[] identities)
    {
        var cards = identities.Select((id, i) => new Dictionary<string, object?> { ["index"] = i, ["id"] = id }).ToList();
        var pending = identities.Select((id, i) => (Id: id, Physical: i)).ToList();
        RefereeView.OrderDrawChoices(cards, pending);
        for (var i = 0; i < cards.Count; i++)
            Check((int)cards[i]["index"]! == i && (string)cards[i]["id"]! == identities[pending[i].Physical],
                  "Displayed option disagrees with physical card selected");
        Check(pending.Select(c => c.Id).SequenceEqual(new[] { "A", "B", "B" }), "Draw option order");
        var decision = new JsonObject {
            ["type"] = "decision", ["decision"] = "card_select", ["cards"] = JsonSerializer.SerializeToNode(cards),
            ["min_select"] = 1, ["max_select"] = 2
        };
        var legal = Project(decision)["legal_actions"]![0]!["choose"]!["from"]!.AsArray();
        Check(legal.Select(i => (int)i!).SequenceEqual(new[] { 0, 1, 2 }), "Legal indices");
        Check(RefereeView.IsLegal("select_cards", new JsonObject { ["indices"] = "2,0" }), "Ordered multi-select");
    }

    static void Main()
    {
        CheckProjection(false);
        CheckProjection(true);
        var concealed = Input(false, false);
        concealed["enemies"]![0]!["intents"] = new JsonArray(new JsonObject { ["type"] = "Hidden" });
        var enemy = Project(concealed)["enemies"]![0]!.AsObject();
        Check(!enemy.ContainsKey("intents") && !(bool)enemy["intends_attack"]!, "Concealed move");
        CheckSelection(new[] { "B", "A", "B" });
        CheckSelection(new[] { "A", "B", "B" });
        Console.WriteLine("Passed combat and nested views, concealed intent, and two draw-selection permutations.");
    }
}
