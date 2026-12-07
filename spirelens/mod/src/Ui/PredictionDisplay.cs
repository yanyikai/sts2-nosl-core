using System;
using System.Text.Json.Nodes;

namespace SpireLens.Ui;

// Keep the wire-to-display rules independent of Godot so the loopback suite can test them.
internal static class PredictionDisplay
{
    internal static double? Act3Delta(JsonObject option)
    {
        var after = option["act3_endgame_after"] as JsonObject;
        return Number(after?["delta_mean_pass_cur"]) ?? Number(option["delta_act3_pass"]);
    }

    private static double? Number(JsonNode? value) =>
        value is JsonValue v && v.TryGetValue<double>(out var d) && double.IsFinite(d) ? d :
        value is JsonValue i && i.TryGetValue<int>(out var n) ? n : null;

    internal static string? ProbePair(JsonObject boundary, string name, bool chinese)
    {
        if (Number(boundary["threshold"]) is not double flip ||
            Number(boundary["adjacent_keep"]) is not double keep ||
            Math.Abs(flip - keep) != 1 || string.IsNullOrWhiteSpace(name))
            return null;
        string dim = boundary["dim"]?.ToString() ?? "";
        string label = dim switch
        {
            "hp" => chinese ? "血量" : "HP",
            "gold" => chinese ? "金币" : "Gold",
            "price" => (boundary["item_label"]?.ToString() ?? "") + (chinese ? "价格" : " price"),
            "var_cost" => boundary["var_label"]?.ToString() ?? (chinese ? "代价" : "Cost"),
            "intent_dmg" => chinese ? "来袭伤害" : "Incoming damage",
            _ => dim
        };
        return chinese
            ? $"{label} {flip:F0} 时改选 [{name}]，{keep:F0} 时保留原选项"
            : $"{label} {flip:F0} switches to [{name}]. {keep:F0} keeps the original choice";
    }
}
