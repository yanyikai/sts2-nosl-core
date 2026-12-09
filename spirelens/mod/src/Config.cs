using System;
using System.IO;
using System.Text;
using System.Text.Json;

namespace SpireLens;

public sealed class Config
{
    public string ServerHost { get; set; } = "127.0.0.1";
    public int ServerPort { get; set; } = 47820;
    public bool AutoManageServer { get; set; } = true;
    public bool AllowAutoBootstrap { get; set; } = true;
    public string PythonPath { get; set; } = "";
    public string RadarWeights { get; set; } = "";
    public string PolicyWeights { get; set; } = "";
    public bool AutoDiscoverAdvisorPolicy { get; set; } = true;
    public string Device { get; set; } = "cpu";
    public int CpuThreads { get; set; } = 4;

    public const int CurrentHotkeySchemaVersion = 3;

    public bool StartVisible { get; set; } = true;
    // 0 and legacy 1 = inline, 2 = hidden. CycleTabKey opens the deck/wishlist tab.
    public int ChoiceView { get; set; } = 0;
    public int ThreatView { get; set; } = 0;
    public int WishView { get; set; } = 0;
    public bool MinimalMode { get; set; } = false;
    public bool StartExpanded { get; set; } = false;
    // In-world floating overlays outside the HUD panel are temporarily hidden by default.
    public bool EnableInWorldOverlays { get; set; } = false;
    public bool ShowHighlights { get; set; } = false;
    // Defaults stay outside SpireAdvisor (F6-F11), STS2 Feedback (F2), Rewind (F4), and Steam (F12).
    public int HotkeySchemaVersion { get; set; } = 0;
    public string ToggleExpandKey { get; set; } = "F3";
    public string ToggleKey { get; set; } = "F1";
    public string CycleTabKey { get; set; } = "BracketLeft";
    public string ToggleHighlightKey { get; set; } = "F5";
    public string ScreenshotKey { get; set; } = "BracketRight";
    public string ToggleMinimalKey { get; set; } = "Backslash";
    public float HudScale { get; set; } = 1.0f;
    public float HudX { get; set; } = 24f;
    public float HudY { get; set; } = 68f;
    public string Language { get; set; } = "auto";
    public int ScanIntervalMs { get; set; } = 120;

    private static readonly JsonSerializerOptions JsonOpts = new JsonSerializerOptions
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true,
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    private static bool IsKeyIn(string? val, params string[] targets)
    {
        if (string.IsNullOrWhiteSpace(val)) return false;
        string trimmed = val.Trim();
        foreach (string t in targets)
        {
            if (string.Equals(trimmed, t, StringComparison.OrdinalIgnoreCase)) return true;
        }
        return false;
    }

    public bool RepairHotkeySelfCollisions()
    {
        bool changed = false;
        var seen = new System.Collections.Generic.HashSet<string>(StringComparer.OrdinalIgnoreCase);

        string Norm(string? s) => string.IsNullOrWhiteSpace(s) ? "" : s.Trim();
        bool IsNone(string s) => s.Length == 0 || string.Equals(s, "None", StringComparison.OrdinalIgnoreCase);

        string kToggle = Norm(ToggleKey);
        if (!IsNone(kToggle)) seen.Add(kToggle);

        string kExpand = Norm(ToggleExpandKey);
        if (!IsNone(kExpand) && !seen.Add(kExpand))
        {
            ToggleExpandKey = !seen.Contains("F3") ? "F3" : "None";
            if (!IsNone(ToggleExpandKey)) seen.Add(ToggleExpandKey);
            changed = true;
        }

        string kHl = Norm(ToggleHighlightKey);
        if (!IsNone(kHl) && !seen.Add(kHl))
        {
            ToggleHighlightKey = !seen.Contains("F5") ? "F5" : "None";
            if (!IsNone(ToggleHighlightKey)) seen.Add(ToggleHighlightKey);
            changed = true;
        }

        string kTab = Norm(CycleTabKey);
        if (!IsNone(kTab) && !seen.Add(kTab))
        {
            CycleTabKey = !seen.Contains("BracketLeft") ? "BracketLeft" : "None";
            if (!IsNone(CycleTabKey)) seen.Add(CycleTabKey);
            changed = true;
        }

        string kShot = Norm(ScreenshotKey);
        if (!IsNone(kShot) && !seen.Add(kShot))
        {
            ScreenshotKey = !seen.Contains("BracketRight") ? "BracketRight" : "None";
            if (!IsNone(ScreenshotKey)) seen.Add(ScreenshotKey);
            changed = true;
        }

        string kMin = Norm(ToggleMinimalKey);
        if (!IsNone(kMin) && !seen.Add(kMin))
        {
            ToggleMinimalKey = !seen.Contains("Backslash") ? "Backslash" : "None";
            if (!IsNone(ToggleMinimalKey)) seen.Add(ToggleMinimalKey);
            changed = true;
        }

        return changed;
    }

    public bool MigrateLegacyHotkeys()
    {
        bool changed = false;
        if (HotkeySchemaVersion < CurrentHotkeySchemaVersion)
        {
            if (IsKeyIn(ToggleExpandKey, "F6", "F11")) ToggleExpandKey = "F3";
            if (IsKeyIn(ToggleKey, "F8", "F2", "F11")) ToggleKey = "F1";
            if (IsKeyIn(CycleTabKey, "F7", "F1", "F11")) CycleTabKey = "BracketLeft";
            if (IsKeyIn(ToggleHighlightKey, "F9", "F4", "F11")) ToggleHighlightKey = "F5";
            if (IsKeyIn(ScreenshotKey, "F10", "Alt+F2", "F2", "F11")) ScreenshotKey = "BracketRight";
            HotkeySchemaVersion = CurrentHotkeySchemaVersion;
            changed = true;
        }
        if (RepairHotkeySelfCollisions())
        {
            changed = true;
        }
        return changed;
    }

    public static Config Load(string path)
    {
        if (File.Exists(path))
        {
            string raw = File.ReadAllText(path, Encoding.UTF8);
            Config? parsed = JsonSerializer.Deserialize<Config>(raw, JsonOpts);
            if (parsed != null)
            {
                if (parsed.MigrateLegacyHotkeys())
                {
                    parsed.Save(path);
                }
                return parsed;
            }
        }
        Config def = new Config { HotkeySchemaVersion = CurrentHotkeySchemaVersion };
        try
        {
            string? dir = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            File.WriteAllText(path, JsonSerializer.Serialize(def, JsonOpts), new UTF8Encoding(false));
        }
        catch { }
        return def;
    }

    public void Save(string path)
    {
        try
        {
            string? dir = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            File.WriteAllText(path, JsonSerializer.Serialize(this, JsonOpts), new UTF8Encoding(false));
        }
        catch { }
    }
}
