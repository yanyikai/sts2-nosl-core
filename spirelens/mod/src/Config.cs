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

    public bool StartVisible { get; set; } = true;
    // 0 and legacy 1 = inline, 2 = hidden. CycleTabKey is the legacy F7 binding for wishes.
    public int ChoiceView { get; set; } = 0;
    public int ThreatView { get; set; } = 0;
    public int WishView { get; set; } = 0;
    public bool StartExpanded { get; set; } = false;
    public bool ShowHighlights { get; set; } = true;
    public string ToggleExpandKey { get; set; } = "F6";
    public string ToggleKey { get; set; } = "F8";
    public string CycleTabKey { get; set; } = "F7";
    public string ToggleHighlightKey { get; set; } = "F9";
    public string ScreenshotKey { get; set; } = "F10";
    public float HudScale { get; set; } = 1.0f;
    public float HudX { get; set; } = 24f;
    public float HudY { get; set; } = 68f;
    public string Language { get; set; } = "auto";
    public int ScanIntervalMs { get; set; } = 120;

    private static readonly JsonSerializerOptions JsonOpts = new JsonSerializerOptions
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true,
    };

    public static Config Load(string path)
    {
        if (File.Exists(path))
        {
            string raw = File.ReadAllText(path, Encoding.UTF8);
            Config? parsed = JsonSerializer.Deserialize<Config>(raw, JsonOpts);
            if (parsed != null)
            {
                return parsed;
            }
        }
        Config def = new Config();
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
