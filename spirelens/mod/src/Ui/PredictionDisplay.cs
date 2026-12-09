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

    internal static bool ShouldShowCombatKpi(
        string? screenKind,
        bool hasCombatPayload,
        bool combatOverlaySuppressed,
        bool expanded,
        int activeTab,
        int decisionTabIndex = 0)
    {
        if (!hasCombatPayload || combatOverlaySuppressed) return false;
        if (!string.Equals(screenKind, "COMBAT", StringComparison.Ordinal)) return false;
        if (expanded && activeTab != decisionTabIndex) return false;
        return true;
    }

    internal static bool ShouldSuppressCombatOverlayForBusyNote(string? note, bool combatInProgress, bool hasCoveringUi = false)
    {
        if (!combatInProgress || hasCoveringUi) return true;
        return note switch
        {
            "paused" or "map preview" or "map" or "popup" or "overlay" or "capstone"
                or "deck view" or "card grid" or "selection screen opening" or "card select" or "hand selection"
                or "crystal sphere" or "room change"
                or "rewards" or "card reward" or "card reward without options" or "relic picking" or "chest opening"
                or "event" or "event loading" or "event option running" or "rest" or "no decision" => true,
            _ => false,
        };
    }

    internal readonly record struct HotkeySpec(string KeyName, bool Alt, bool Ctrl, bool Shift)
    {
        internal bool IsNone => string.IsNullOrWhiteSpace(KeyName)
            || string.Equals(KeyName, "None", StringComparison.OrdinalIgnoreCase);

        internal bool ModifiersMatch(bool alt, bool ctrl, bool shift) =>
            Alt == alt && Ctrl == ctrl && Shift == shift;

        internal static HotkeySpec Parse(string? spec)
        {
            if (string.IsNullOrWhiteSpace(spec))
                return new HotkeySpec("None", false, false, false);

            bool alt = false, ctrl = false, shift = false;
            string keyToken = "";
            string[] parts = spec.Split('+', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            foreach (string part in parts)
            {
                if (part.Equals("Alt", StringComparison.OrdinalIgnoreCase)) alt = true;
                else if (part.Equals("Ctrl", StringComparison.OrdinalIgnoreCase) || part.Equals("Control", StringComparison.OrdinalIgnoreCase)) ctrl = true;
                else if (part.Equals("Shift", StringComparison.OrdinalIgnoreCase)) shift = true;
                else keyToken = part;
            }
            if (string.IsNullOrWhiteSpace(keyToken) || keyToken.Equals("None", StringComparison.OrdinalIgnoreCase))
                return new HotkeySpec("None", false, false, false);
            return new HotkeySpec(keyToken, alt, ctrl, shift);
        }
    }

    internal readonly record struct MarkClipResult(bool Visible, float FrameTop, float FrameBottom, bool PinBadgeInsideTop);

    internal static MarkClipResult EvaluateMarkClip(
        float rectLeft,
        float rectTop,
        float rectWidth,
        float rectHeight,
        float clipLeft,
        float clipTop,
        float clipRight,
        float clipBottom,
        float badgeClearanceAbove,
        float minVisibleHeightFraction = 0.45f,
        float minVisibleWidthFraction = 0.35f)
    {
        if (rectWidth < 4f || rectHeight < 4f || clipRight <= clipLeft || clipBottom <= clipTop)
        {
            return new MarkClipResult(false, 0f, 0f, false);
        }
        float rectRight = rectLeft + rectWidth;
        float rectBottom = rectTop + rectHeight;
        float visLeft = MathF.Max(rectLeft, clipLeft);
        float visRight = MathF.Min(rectRight, clipRight);
        float visTop = MathF.Max(rectTop, clipTop);
        float visBottom = MathF.Min(rectBottom, clipBottom);
        float visW = MathF.Max(0f, visRight - visLeft);
        float visH = MathF.Max(0f, visBottom - visTop);
        if (visH < rectHeight * minVisibleHeightFraction || visW < rectWidth * minVisibleWidthFraction)
        {
            return new MarkClipResult(false, 0f, 0f, false);
        }
        bool pinInsideTop = (rectTop - badgeClearanceAbove) < clipTop;
        return new MarkClipResult(true, visTop, visBottom, pinInsideTop);
    }

    internal enum HudViewMode
    {
        Minimal = 0,
        Compact = 1,
        Expanded = 2,
    }

    internal static HudViewMode ResolveHudViewMode(bool minimalMode, bool expanded, bool isIdle = false) =>
        (!isIdle && expanded) ? HudViewMode.Expanded : (minimalMode ? HudViewMode.Minimal : HudViewMode.Compact);

    internal static float ComputeDesiredPanelWidth(
        bool minimalMode,
        bool expanded,
        bool onLeftCardReward,
        float scale,
        float minimalWidth = 268f,
        float baseWidth = 444f,
        float expandedWidth = 516f,
        bool isIdle = false)
    {
        if (!isIdle && expanded)
            return (onLeftCardReward ? baseWidth : expandedWidth) * scale;
        return (minimalMode ? minimalWidth : baseWidth) * scale;
    }

    internal static bool ShouldRenderInWorldHighlights(bool enableInWorldOverlays, bool showHighlights) =>
        enableInWorldOverlays && showHighlights;

    internal static (float X, float Y) ClampPanelPosition(
        float desiredX,
        float desiredY,
        float scaledWidth,
        float scaledHeight,
        float viewportWidth,
        float viewportHeight,
        float scale = 1.0f)
    {
        if (viewportWidth <= 0f || viewportHeight <= 0f)
            return (desiredX, desiredY);
        float maxX = scaledWidth <= viewportWidth
            ? MathF.Max(0f, viewportWidth - scaledWidth)
            : MathF.Max(0f, viewportWidth - MathF.Min(scaledWidth, 180f * scale));
        float maxY = scaledHeight <= viewportHeight
            ? MathF.Max(0f, viewportHeight - scaledHeight)
            : MathF.Max(0f, viewportHeight - MathF.Min(scaledHeight, 44f * scale));
        float x = Math.Clamp(desiredX, 0f, maxX);
        float y = Math.Clamp(desiredY, 0f, maxY);
        return (x, y);
    }
}
