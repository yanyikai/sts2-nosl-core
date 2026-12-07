using System;
using System.Collections.Generic;
using System.Text;
using System.Text.Json.Nodes;
using MegaCrit.Sts2.Core.Localization;

namespace SpireLens.Decisions;

/// <summary>
/// Read-only extractor that snapshots official localized display titles directly from the live
/// game's LocManager tables (< 2 ms, zero game-state mutation, zero copyrighted asset unpacking).
/// Pushed to the local SpireLens server via op "sync_loc" so Wishlist, Radar, Counterfactuals,
/// and Potion Retention display exact official game names matching the player's client language.
/// </summary>
public static class LocalizationSync
{
    public static string CurrentGameLanguage()
    {
        try
        {
            return LocManager.Instance?.Language ?? "";
        }
        catch
        {
            return "";
        }
    }

    public static JsonObject BuildSyncLocHeader(string uiLang)
    {
        string gameLang = CurrentGameLanguage();
        JsonObject header = new JsonObject
        {
            ["op"] = "sync_loc",
            ["game_lang"] = gameLang,
            ["ui_lang"] = uiLang,
            ["cards"] = ExtractTable("cards", ".title"),
            ["potions"] = ExtractTable("potions", ".title"),
            ["relics"] = ExtractTable("relics", ".title"),
            ["encounters"] = ExtractTable("encounters", ".title"),
            ["acts"] = ExtractTable("acts", ".title"),
            ["monsters"] = ExtractTable("monsters", ".name"),
        };
        return header;
    }

    private static JsonObject ExtractTable(string tableName, string suffix)
    {
        JsonObject map = new JsonObject();
        try
        {
            LocManager? loc = LocManager.Instance;
            if (loc == null || !loc._tables.TryGetValue(tableName, out LocTable? tbl) || tbl == null)
            {
                return map;
            }
            foreach (string key in tbl.Keys)
            {
                if (!key.EndsWith(suffix, StringComparison.Ordinal))
                {
                    continue;
                }
                string id = key.Substring(0, key.Length - suffix.Length);
                if (id.Length == 0 || id.IndexOf('.') >= 0)
                {
                    continue;
                }
                string? raw = tbl.GetRawText(key);
                if (string.IsNullOrWhiteSpace(raw) || raw.IndexOf('{') >= 0)
                {
                    continue;
                }
                string cleaned = StripRichTags(raw);
                if (cleaned.Length > 0)
                {
                    map[id] = cleaned;
                }
            }
        }
        catch (Exception ex)
        {
            Log.Warn($"LocalizationSync skipped table '{tableName}': {ex.Message}");
        }
        return map;
    }

    private static string StripRichTags(string raw)
    {
        if (raw.IndexOf('[') < 0)
        {
            return raw.Trim();
        }
        StringBuilder sb = new StringBuilder(raw.Length);
        int depth = 0;
        foreach (char ch in raw)
        {
            if (ch == '[')
            {
                depth++;
                continue;
            }
            if (ch == ']' && depth > 0)
            {
                depth--;
                continue;
            }
            if (depth == 0)
            {
                sb.Append(ch);
            }
        }
        return sb.ToString().Trim();
    }
}
