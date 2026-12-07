using System;
using System.Collections.Generic;
using System.Text;
using System.Text.Json.Nodes;
using Godot;
using SpireLens.Decisions;

namespace SpireLens.Ui;

public sealed partial class LensHud
{
    private static string PassText(JsonNode? n) => n?.GetValue<double>() is double v
        ? v < .01 ? "<1%" : v > .99 ? ">99%" : $"{v * 100:F0}%" : "—";

    private static string PctText(double v) =>
        v < 0.005 ? "<1%" : v > 0.995 ? ">99%" : $"{v * 100.0:F0}%";

    private static string Esc(string? s)
    {
        if (string.IsNullOrEmpty(s)) return "";
        return s.Replace("[", "[lb]").Replace("]", "[rb]");
    }

    private static string ColorHex(Color c) => "#" + c.ToHtml(false);

    private static string ExpectedHpNote(JsonObject item, string field = "delta_exp_rem_hp")
    {
        string note = item[field]?.GetValue<double>() is double hp
            ? T($"期望余血 Δ{hp:+0.0;-0.0;0.0}（阵亡计 0）", $"Expected HP Δ{hp:+0.0;-0.0;0.0} (death = 0)")
            : "";
        if (item["model_level_capped"]?.GetValue<bool>() == true)
            note += (note.Length > 0 ? "\n" : "") + T("模型按 +3 估算更高等级", "Model treats levels above +3 as +3");
        return note;
    }

    // ----------------------------------------------------------------------- Helpers & Colors

    private static string ScreenDisplayName(string s) => s switch
    {
        "COMBAT" => T("战斗", "COMBAT"),
        "MAP" => T("地图", "MAP"),
        "SHOP" => T("商店", "SHOP"),
        "REST" => T("火堆", "REST"),
        "EVENT" => T("事件", "EVENT"),
        "CARD_REWARD" or "REWARD" => T("选牌", "REWARD"),
        "CARD_SELECT" => T("牌库", "SELECT"),
        _ => string.IsNullOrEmpty(s) ? "—" : s,
    };

    private static string ShortName(string s) => s.Replace(" (Boss)", "").Replace("（Boss）", "").Trim();

    private static string CompactEncounterName(string s) => ShortName(s)
        .Replace("（精英）", "")
        .Replace(" (Elite)", "")
        .Replace("(精英)", "")
        .Replace("(Elite)", "")
        .Replace(" (高危小怪)", "")
        .Replace("(高危小怪)", "")
        .Trim();

    private static Color SeverityColorVal(string sev) => sev switch
    {
        "lethal" => Bad,
        "danger" => WarnOrange,
        "caution" or "watch" => Mid,
        _ => Good,
    };

    private static Color DeathColorVal(double pDeath)
    {
        if (pDeath >= 0.35) return Bad;
        if (pDeath >= 0.15) return WarnOrange;
        if (pDeath >= 0.04) return Mid;
        return Good;
    }

    private static Color PassColorVal(double passFrac)
    {
        if (passFrac >= 0.85) return Good;
        if (passFrac >= 0.65) return Mid;
        if (passFrac >= 0.45) return WarnOrange;
        return Bad;
    }

    private static Color Score5dColor(double score)
    {
        if (score >= 70.0) return Good;
        if (score >= 45.0) return Mid;
        return Bad;
    }

    private static double? OptDouble(JsonNode? n)
    {
        if (n == null) return null;
        try { return n.GetValue<double>(); } catch { return null; }
    }

    private static int? OptInt(JsonNode? n)
    {
        if (n == null) return null;
        try { return n.GetValue<int>(); } catch { return null; }
    }

    private static bool OptBool(JsonNode? n)
    {
        if (n == null) return false;
        try { return n.GetValue<bool>(); } catch { return false; }
    }
}
