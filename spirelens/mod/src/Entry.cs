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
using SpireLens.Advisor;
using SpireLens.Decisions;
using SpireLens.Game;
using SpireLens.Net;
using SpireLens.Ui;

namespace SpireLens;

/// <summary>
/// Standalone mod entry point for SpireLens (v0.114.0).
/// Read-only observation only: installs SelectionCapture, IntentTracker, and Pandora-safe
/// DrawKnowledgeTracker; launches the managed local SpireLens TCP server (127.0.0.1:47820);
/// and attaches the 4-tab pure-code Godot 4 teaching advisor HUD.
/// </summary>
[ModInitializer("Init")]
public static class Entry
{
    public const string Version = "3.4.1";

    public static string ModDir = "";
    public static string DataDir = "";
    public static Config Config = null!;
    public static LensServerManager? Server;
    public static LensLoop? Loop;

    public static void Init()
    {
        try
        {
            ModDir = Path.GetDirectoryName(typeof(Entry).Assembly.Location) ?? "";
            string? envLogDir = System.Environment.GetEnvironmentVariable("SPIRELENS_DATA_DIR");
            DataDir = string.IsNullOrEmpty(envLogDir)
                ? Path.Combine(System.Environment.GetFolderPath(System.Environment.SpecialFolder.LocalApplicationData), "SpireLens")
                : envLogDir;
            Log.Open(DataDir);

            string normModDir = ModDir.Replace('\\', '/');
            bool isWorkshop = normModDir.Contains("/workshop/content/2868840/", StringComparison.OrdinalIgnoreCase)
                || normModDir.Contains("/mods_steamtest/", StringComparison.OrdinalIgnoreCase);
            string localCfg = Path.Combine(ModDir, "SpireLens.config.json");
            string configPath = (isWorkshop || !File.Exists(localCfg))
                ? Path.Combine(DataDir, "SpireLens.config.json")
                : localCfg;
            Config = Config.Load(configPath);
            Log.Info($"SpireLens {Version} init: mod={ModDir} data={DataDir} tcp={Config.ServerHost}:{Config.ServerPort} autoManage={Config.AutoManageServer}");

            Server = new LensServerManager(Config, ModDir, DataDir);
            AppDomain.CurrentDomain.ProcessExit += OnProcessExit;
            // Defer Server.Start() until after NGame.GameStartupComplete in StartAsync()
            // so child process startup never races with DoCloudSync() / ExecuteEssential().

            Harmony h = new Harmony("spirelens.mod");
            TryInstallPatch("SelectionCapture", () => SelectionCapture.Install(h));
            TryInstallPatch("IntentTracker", () => IntentTracker.Install(h));
            TryInstallPatch("DrawKnowledgeTracker", () => DrawKnowledgeTracker.Install(h));
            string drawStatus = DrawKnowledgeTracker.IsFullyInstalled
                ? $"{DrawKnowledgeTracker.PatchCount}/{DrawKnowledgeTracker.ExpectedPatchCount} Pandora-safe draw hooks"
                : "DISABLED (KnownDrawPositions masked off)";
            Log.Info($"Read-only patches installed: SelectionCapture={SelectionCapture.PatchCount}, IntentTracker=ok, DrawKnowledge={drawStatus}");

            Callable.From(() => { _ = StartAsync(configPath); }).CallDeferred();
        }
        catch (Exception ex)
        {
            Log.Error("SpireLens.Init failed: " + ex);
        }
    }

    // ProcessExit can run on a CLR worker thread after Godot has shut down.
    private static void OnProcessExit(object? sender, EventArgs args)
    {
        try { Loop?.StopNetwork(); } catch { }
        try { Server?.Dispose(); } catch { }
    }

    public static void Shutdown()
    {
        AppDomain.CurrentDomain.ProcessExit -= OnProcessExit;
        if (Loop != null && Engine.GetMainLoop() is SceneTree tree && GodotObject.IsInstanceValid(tree))
        {
            tree.ProcessFrame -= Loop.OnFrame;
            if (GodotObject.IsInstanceValid(tree.Root)) tree.Root.TreeExiting -= Shutdown;
        }
        try { Loop?.Dispose(); } catch { }
        try { Server?.Dispose(); } catch { }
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
        SceneTree? tree = null;
        try
        {
            tree = Engine.GetMainLoop() as SceneTree;
            for (int i = 0; NGame.Instance == null && i < 60 && tree != null; i++)
            {
                await tree.ToSignal(tree, SceneTree.SignalName.ProcessFrame);
            }
            NGame game = NGame.Instance ?? throw new InvalidOperationException("NGame.Instance missing");
            await game.GameStartupComplete;

            Server?.Start();

            string version = ReleaseInfoManager.Instance?.ReleaseInfo?.Version ?? "unknown";
            Labels.Detect(Config.Language);
            FrameSource frames = new FrameSource(Path.Combine(ModDir, "vocab"), version);
            Log.Info($"FrameSource ready: vocab=0x{frames.VocabHash:X8} catalog=0x{unchecked((uint)frames.CatalogHash):X8} game={version}");

            tree ??= (SceneTree)Engine.GetMainLoop();
            TryLoadFonts(LocManager.Instance?.Language ?? "");

            Loop = new LensLoop(Config, configPath, frames, tree.Root);
            tree.Root.TreeExiting += Shutdown;
            tree.ProcessFrame += Loop.OnFrame;
            Log.Info("SpireLens HUD and advisor loop started.");
        }
        catch (Exception ex)
        {
            Log.Error("SpireLens.StartAsync failed: " + ex);
            ShowErrorBanner(tree ?? Engine.GetMainLoop() as SceneTree, ex);
        }
    }

    private static void TryLoadFonts(string lang)
    {
        try
        {
            // Always load a CJK-capable font (which also renders Latin crisply) so clicking [中/EN]
            // inside an English STS2 client never shows missing Chinese glyph boxes.
            string set = FontManager.NeedsFontSubstitution(lang) ? lang : "zhs";
            LensHud.BodyFont = set == "zhs"
                ? ResourceLoader.Load<Font>("res://themes/fonts/zhs/source_han_serif_sc_medium_shared.tres")
                : FontManager.GetSubstituteFont(set, FontType.Regular);
            LensHud.BoldFont = FontManager.GetSubstituteFont(set, FontType.Bold);
        }
        catch (Exception ex)
        {
            Log.Warn("Font load fallback: " + ex.Message);
        }
    }

    private static void ShowErrorBanner(SceneTree? tree, Exception ex)
    {
        try
        {
            if (tree?.Root == null) return;
            CanvasLayer layer = new CanvasLayer { Layer = 92, Name = "SpireLensError" };
            tree.Root.AddChild(layer);
            PanelContainer panel = new PanelContainer { Position = new Vector2(24, 24), MouseFilter = Control.MouseFilterEnum.Ignore };
            StyleBoxFlat box = new StyleBoxFlat { BgColor = new Color(0.16f, 0.05f, 0.06f, 0.94f), BorderColor = new Color(0.95f, 0.42f, 0.36f, 0.95f) };
            box.SetBorderWidthAll(2);
            box.SetCornerRadiusAll(8);
            box.SetContentMarginAll(10);
            panel.AddThemeStyleboxOverride("panel", box);
            Label lbl = new Label
            {
                Text = $"SpireLens startup error: {ex.Message}\nLog: {Path.Combine(Log.Dir, "spirelens.log")}",
                MouseFilter = Control.MouseFilterEnum.Ignore,
            };
            lbl.AddThemeColorOverride("font_color", new Color(0.98f, 0.90f, 0.85f));
            lbl.AddThemeFontSizeOverride("font_size", 14);
            panel.AddChild(lbl);
            layer.AddChild(panel);
        }
        catch { }
    }
}
