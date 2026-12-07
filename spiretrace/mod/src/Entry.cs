using System;
using System.IO;
using System.Threading.Tasks;
using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.Debug;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Localization.Fonts;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Nodes;
using SpireTrace.Advisor;
using SpireTrace.Decisions;
using SpireTrace.Game;
using SpireTrace.Recorder;
using SpireTrace.Ui;

namespace SpireTrace;

/// <summary>
/// Standalone mod entry point for SpireTrace (v0.114.0).
/// Pure-local, zero-network read-only combat & run trace logger for offline imitation learning.
/// Never modifies saves, rules, or RNG; never makes any network connection or external process call.
/// </summary>
[ModInitializer("Init")]
public static class Entry
{
    public const string Version = "1.0.1";

    public static string ModDir = "";
    public static string DataDir = "";
    public static string RunsDir = "";
    public static Config Config = null!;
    public static RunWriter? Writer;
    public static TraceLoop? Loop;

    public static void Init()
    {
        try
        {
            ModDir = Path.GetDirectoryName(typeof(Entry).Assembly.Location) ?? "";
            DataDir = ResolveDataDir();
            Log.Open(DataDir);

            string configPath = Path.Combine(DataDir, "SpireTrace.config.json");
            Config = Config.Load(configPath);
            RunsDir = string.IsNullOrWhiteSpace(Config.OutputDirOverride)
                ? Path.Combine(DataDir, "runs")
                : Config.OutputDirOverride;

            Log.Info($"SpireTrace {Version} init (OFFLINE ONLY): mod={ModDir} data={DataDir} runs={RunsDir}");

            Writer = new RunWriter(RunsDir);
            AppDomain.CurrentDomain.ProcessExit += (_, _) => Shutdown();

            Harmony h = new Harmony("spiretrace.mod");
            TryInstallPatch("SelectionCapture", () => SelectionCapture.Install(h));
            TryInstallPatch("IntentTracker", () => IntentTracker.Install(h));
            TryInstallPatch("DrawKnowledgeTracker", () => DrawKnowledgeTracker.Install(h));
            TryInstallPatch("InputLog", () => InputLog.Install(h));

            string drawStatus = DrawKnowledgeTracker.IsFullyInstalled
                ? $"{DrawKnowledgeTracker.PatchCount}/{DrawKnowledgeTracker.ExpectedPatchCount} Pandora-safe draw hooks"
                : "DISABLED (KnownDrawPositions masked off)";
            Log.Info($"Read-only patches installed: SelectionCapture={SelectionCapture.PatchCount}, InputLog={InputLog.PatchCount}, IntentTracker=ok, DrawKnowledge={drawStatus}");

            Callable.From(() => { _ = StartAsync(configPath); }).CallDeferred();
        }
        catch (Exception ex)
        {
            Log.Error("SpireTrace.Init failed: " + ex);
        }
    }

    public static void Shutdown()
    {
        try { Loop?.Dispose(); } catch { }
        try { Writer?.Dispose(); } catch { }
    }

    private static string ResolveDataDir()
    {
        string? envDir = System.Environment.GetEnvironmentVariable("SPIRETRACE_DATA_DIR");
        if (!string.IsNullOrWhiteSpace(envDir))
        {
            return envDir;
        }
        string localApp = System.Environment.GetFolderPath(System.Environment.SpecialFolder.LocalApplicationData);
        if (!string.IsNullOrWhiteSpace(localApp))
        {
            return Path.Combine(localApp, "SpireTrace");
        }
        string home = System.Environment.GetFolderPath(System.Environment.SpecialFolder.UserProfile);
        return Path.Combine(home, ".spiretrace");
    }

    private static void TryInstallPatch(string name, Action install)
    {
        try
        {
            install();
        }
        catch (Exception ex)
        {
            Log.Error($"Patch '{name}' failed (continuing safely): {ex.Message}");
        }
    }

    private static async Task StartAsync(string configPath)
    {
        try
        {
            SceneTree? tree = Engine.GetMainLoop() as SceneTree;
            for (int i = 0; NGame.Instance == null && i < 60 && tree != null; i++)
            {
                await tree.ToSignal(tree, SceneTree.SignalName.ProcessFrame);
            }
            NGame game = NGame.Instance ?? throw new InvalidOperationException("NGame.Instance missing");
            await game.GameStartupComplete;

            string version = ReleaseInfoManager.Instance?.ReleaseInfo?.Version ?? "unknown";
            Labels.Detect(Config.Language);
            FrameSource frames = new FrameSource(Path.Combine(ModDir, "vocab"), version);
            Log.Info($"FrameSource ready: vocab=0x{frames.VocabHash:X8} catalog=0x{unchecked((uint)frames.CatalogHash):X8} rf={frames.EffectiveResetFlags} game={version}");

            tree ??= (SceneTree)Engine.GetMainLoop();
            TryLoadFonts(LocManager.Instance?.Language ?? "");

            string toggleKey = Config.ToggleBadgeKey;
            string openKey = Config.OpenFolderKey;
            if (IsModLoaded("SpireLens")
                && string.Equals(toggleKey, "F8", StringComparison.OrdinalIgnoreCase)
                && string.Equals(openKey, "F9", StringComparison.OrdinalIgnoreCase))
            {
                toggleKey = "F11";
                openKey = "F10";
                Log.Info("Detected SpireLens loaded alongside SpireTrace: auto-remapping default hotkeys to F10 (open folder) / F11 (toggle badge) to avoid conflict.");
            }

            Loop = new TraceLoop(Config, configPath, frames, Writer!, tree.Root, toggleKey, openKey);
            tree.Root.TreeExiting += Shutdown;
            tree.Connect(SceneTree.SignalName.ProcessFrame, Callable.From(Loop.OnFrame));
            Log.Info("SpireTrace local recorder loop started.");
        }
        catch (Exception ex)
        {
            Log.Error("SpireTrace.StartAsync failed: " + ex);
        }
    }

    private static bool IsModLoaded(string modId)
    {
        try
        {
            foreach (Mod m in ModManager.Mods)
            {
                if (m.state == ModLoadState.Loaded
                    && string.Equals(m.manifest?.id, modId, StringComparison.OrdinalIgnoreCase))
                {
                    return true;
                }
            }
        }
        catch { }
        return false;
    }

    private static void TryLoadFonts(string lang)
    {
        try
        {
            if (Labels.Chinese || FontManager.NeedsFontSubstitution(lang))
            {
                string set = FontManager.NeedsFontSubstitution(lang) ? lang : "zhs";
                StatusBadge.BodyFont = set == "zhs"
                    ? ResourceLoader.Load<Font>("res://themes/fonts/zhs/source_han_serif_sc_medium_shared.tres")
                    : FontManager.GetSubstituteFont(set, FontType.Regular);
            }
        }
        catch (Exception ex)
        {
            Log.Warn("Font load fallback: " + ex.Message);
        }
    }
}
