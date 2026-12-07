using System;
using System.IO;
using System.Text;
using System.Text.Json;

namespace SpireTrace;

public sealed class Config
{
    public bool Enabled { get; set; } = true;
    public bool RecordBinaryFrames { get; set; } = true;
    public bool RecordMacroSteps { get; set; } = true;
    public bool ShowBadge { get; set; } = true;
    public string ToggleBadgeKey { get; set; } = "F8";
    public string OpenFolderKey { get; set; } = "F9";
    public string Language { get; set; } = "auto";
    public int ScanIntervalMs { get; set; } = 50;
    public string OutputDirOverride { get; set; } = "";

    private static readonly JsonSerializerOptions JsonOpts = new JsonSerializerOptions
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true,
    };

    public static Config Load(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                string raw = File.ReadAllText(path, Encoding.UTF8);
                Config? parsed = JsonSerializer.Deserialize<Config>(raw, JsonOpts);
                if (parsed != null)
                {
                    if (parsed.ScanIntervalMs < 20) parsed.ScanIntervalMs = 20;
                    if (parsed.ScanIntervalMs > 500) parsed.ScanIntervalMs = 500;
                    return parsed;
                }
            }
        }
        catch (Exception ex)
        {
            Log.Warn("Config load failed, using defaults: " + ex.Message);
        }

        Config def = new Config();
        def.Save(path);
        return def;
    }

    public void Save(string path)
    {
        try
        {
            string? dir = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(dir))
            {
                Directory.CreateDirectory(dir);
            }
            File.WriteAllText(path, JsonSerializer.Serialize(this, JsonOpts), new UTF8Encoding(false));
        }
        catch (Exception ex)
        {
            Log.Warn("Config save failed: " + ex.Message);
        }
    }
}
