using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text.Json;
using System.Text.Json.Nodes;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using SpireLens.Advisor;
using SpireLens.Decisions;
using SpireLens.Net;
using SpireLens.Ui;
using SpireHost.Driver;

namespace SpireLens;

/// <summary>
/// Per-frame main-thread coordinator:
///   1. Polls F8 / F7 hotkeys passively (never consumes game inputs).
///   2. Throttled read-only scan via Scanner.Scan() -> FrameSource.Encode().
///   3. Sends only changed decision frames asynchronously via LensClient to 127.0.0.1:47820.
///   4. Renders replies on the single-screen LensHud.
/// </summary>
public sealed class LensLoop : IDisposable
{
    private readonly Config _cfg;
    private readonly string _configPath;
    private readonly FrameSource _frames;
    private readonly Scanner _scanner;
    private readonly LensClient _client;
    private readonly LensHud _hud;
    private readonly LensHighlighter _highlighter;
    private readonly Node _uiRoot;
    private sealed class BoundHotkey
    {
        public readonly Key Key;
        public readonly bool Alt;
        public readonly bool Ctrl;
        public readonly bool Shift;
        public readonly string Display;
        public bool PrevKeyDown;
        public bool Pending;
        public long LastTriggerMs = -1000;

        public BoundHotkey(Key key, bool alt, bool ctrl, bool shift, string display)
        {
            Key = key;
            Alt = alt;
            Ctrl = ctrl;
            Shift = shift;
            Display = display;
        }

        public bool ModifiersMatch(bool alt, bool ctrl, bool shift) =>
            Alt == alt && Ctrl == ctrl && Shift == shift;
    }

    private readonly BoundHotkey _toggleExpandHotkey;
    private readonly BoundHotkey _toggleHotkey;
    private readonly BoundHotkey _wishHotkey;
    private readonly BoundHotkey _toggleHighlightHotkey;
    private readonly BoundHotkey _screenshotHotkey;
    private readonly BoundHotkey _toggleMinimalHotkey;
    private readonly Stopwatch _clock = Stopwatch.StartNew();

    private long _lastFrameMs;
    private long _lastScanMs;
    private long _lastHoverMs;
    private long _lastAdvisorCheckMs = -10000;
    private bool _scanBlocked;
    private bool _highlightsClearedForOverlay;
    private long _connectionEpoch;
    private bool _hasConnectedBefore;
    private bool _reconnectedSinceLastInfer;
    private bool _externalAdvisorActive;
    private string? _lastHoverKey;
    private int? _lastHoveredRewardAction;
    private byte[]? _lastEncodedFrameBytes;
    private readonly Window _inputWindow;
    private int _lastEpisode = -1;
    private int _stepId;
    private ulong _lastFrameHash;
    private string _lastFrameFingerprint = "";
    private string _quickPolicySignature = "";
    private long _serial;
    private long _latestInferSerial;
    private bool _quickRendered;
    private List<string>? _latestLocalLabels;
    private DecisionKind _lastDecisionKind;
    private List<LegalAction>? _lastActions;
    private JsonObject? _lastReply;
    private bool _showingIdle = true;
    private bool _prevConnected;
    private string _lastDisconnectedDetail = "";
    private string _lastGameLang = "";
    private bool _disposed;

    private sealed class DecisionSnapshot
    {
        public int Episode;
        public string RoomKey = "";
        public DecisionKind Kind;
        public List<LegalAction> Actions = new List<LegalAction>();
        public Dictionary<string, int> DeckCounts = new Dictionary<string, int>(StringComparer.Ordinal);
        public List<string?> PotionSlots = new List<string?>();
        public CardReward? ActiveCardReward;
        public List<CardModel> CardRewardOptions = new List<CardModel>();
        public List<Reward> UntakenRewards = new List<Reward>();
        public Dictionary<MerchantEntry, bool> ShopStocked = new Dictionary<MerchantEntry, bool>();
    }

    private DecisionSnapshot? _prevSnap;

    private static string T(string zh, string en) => Labels.Chinese ? zh : en;

    public RunContext? CurrentRunContext => _scanner.EnsureRunContext();

    public LensLoop(Config cfg, string configPath, FrameSource frames, Node uiRoot)
    {
        _cfg = cfg;
        _configPath = configPath;
        _frames = frames;
        _scanner = new Scanner(frames);
        _client = new LensClient(cfg.ServerHost, cfg.ServerPort);
        _hud = new LensHud(uiRoot, cfg, configPath);
        _highlighter = new LensHighlighter(
            uiRoot,
            cfg.HudScale,
            PredictionDisplay.ShouldRenderInWorldHighlights(cfg.EnableInWorldOverlays, cfg.ShowHighlights));
        _uiRoot = uiRoot;
        _hud.LanguageToggled += OnLanguageToggled;
        _hud.ExportCaseRequested += OnExportCaseRequested;
        _hud.ExportRecapRequested += OnExportRecapRequested;
        _hud.HighlightToggled += OnHighlightToggled;
        _hud.ScaleChanged += OnScaleChanged;
        _toggleExpandHotkey = ParseHotkey(cfg.ToggleExpandKey, "F3");
        _toggleHotkey = ParseHotkey(cfg.ToggleKey, "F1");
        _wishHotkey = ParseHotkey(cfg.CycleTabKey, "BracketLeft");
        _toggleHighlightHotkey = ParseHotkey(cfg.ToggleHighlightKey, "F5");
        _screenshotHotkey = ParseHotkey(cfg.ScreenshotKey, "BracketRight");
        _toggleMinimalHotkey = ParseHotkey(cfg.ToggleMinimalKey, "Backslash");
        Log.Info($"SpireLens hotkeys: toggle={_toggleHotkey.Display} expand={_toggleExpandHotkey.Display} minimal={_toggleMinimalHotkey.Display} wish={_wishHotkey.Display} screenshot={_screenshotHotkey.Display} inWorldOverlays={cfg.EnableInWorldOverlays}");
        _lastFrameMs = _clock.ElapsedMilliseconds;

        _lastGameLang = LocalizationSync.CurrentGameLanguage();
        PushLocalizationSnapshot();

        SyncExternalAdvisorState(force: true);
        _inputWindow = uiRoot.GetWindow();
        _inputWindow.WindowInput += OnWindowInput;
    }

    // A loaded assembly can have a hidden HUD. Only visible companion controls suppress our policy.
    private bool DetectExternalAdvisorActive()
    {
        try
        {
            if (GodotObject.IsInstanceValid(_uiRoot))
            {
                int n = _uiRoot.GetChildCount();
                for (int i = 0; i < n; i++)
                {
                    Node child = _uiRoot.GetChild(i);
                    if (child is not CanvasLayer cl || !GodotObject.IsInstanceValid(cl) || !cl.Visible) continue;
                    string nm = cl.Name.ToString();
                    if (nm.Equals("SpireAdvisorHud", StringComparison.OrdinalIgnoreCase)
                        || nm.Equals("SpireCombatHud", StringComparison.OrdinalIgnoreCase))
                        return true;
                    if (!LensHighlighter.IsAdvisorHighlightLayer(nm)) continue;
                    for (int j = 0; j < cl.GetChildCount(); j++)
                    {
                        if (cl.GetChild(j) is Control mark && GodotObject.IsInstanceValid(mark)
                            && !mark.IsQueuedForDeletion() && mark.IsVisibleInTree()) return true;
                    }
                }
            }
        }
        catch
        {
            // Strictly passive detection.
        }
        return false;
    }

    private void SyncExternalAdvisorState(bool force = false)
    {
        bool active = DetectExternalAdvisorActive();
        if (!force && active == _externalAdvisorActive) return;
        _externalAdvisorActive = active;
        _hud.SetExternalAdvisorActive(active);
        _highlighter.SetExternalAdvisorActive(active);
        if (!force && _lastReply != null && !_showingIdle)
        {
            _highlighter.ApplyReply(_lastReply, _lastDecisionKind, _lastActions);
        }
        Log.Info($"SpireLens companion mode (SpireAdvisor co-running) -> {(active ? "ACTIVE" : "STANDALONE")}");
    }

    private void PushLocalizationSnapshot()
    {
        string uiLang = Labels.Chinese ? "zh" : "en";
        _client.SetLocPayload(LocalizationSync.BuildSyncLocHeader(uiLang));
    }

    private void OnLanguageToggled()
    {
        Labels.Chinese = !Labels.Chinese;
        _cfg.Language = Labels.Chinese ? "zh" : "en";
        _cfg.Save(_configPath);
        _hud.ApplyLanguage();
        InvalidateFrame();
        PushLocalizationSnapshot();
        _lastScanMs = -10000;
        Log.Info($"SpireLens UI language toggled to {_cfg.Language} (game_lang={_lastGameLang})");
    }

    private void OnHighlightToggled()
    {
        if (!_cfg.EnableInWorldOverlays) return;
        _cfg.ShowHighlights = !_cfg.ShowHighlights;
        _cfg.Save(_configPath);
        bool eff = PredictionDisplay.ShouldRenderInWorldHighlights(_cfg.EnableInWorldOverlays, _cfg.ShowHighlights);
        _highlighter.Enabled = eff;
        _hud.SetHighlightState(eff);
        if (eff && _lastReply != null && !_showingIdle)
        {
            _highlighter.ApplyReply(_lastReply, _lastDecisionKind, _lastActions);
        }
        Log.Info($"SpireLens in-world highlights toggled -> {eff}");
    }

    private void OnScaleChanged(float scale)
    {
        _highlighter.SetScale(scale);
        Log.Info($"SpireLens UI scale changed -> {scale:F2}x");
    }

    private void OnExportCaseRequested()
    {
        try
        {
            RunManager? rm = RunManager.Instance;
            RunState? run = rm?.DebugOnlyGetState();
            if (rm == null || run == null)
            {
                _hud.SetStatus(T("无进行中对局可导出", "No active run to export"));
                return;
            }
            SerializableRun save = rm.ToSave(null);
            string saveJson = JsonSerializer.Serialize(save, JsonSerializationUtility.GetTypeInfo<SerializableRun>());
            string dir = Path.Combine(
                System.Environment.GetFolderPath(System.Environment.SpecialFolder.LocalApplicationData),
                "SpireLens",
                "exported_cases"
            );
            Directory.CreateDirectory(dir);
            string ts = DateTime.Now.ToString("yyyyMMdd_HHmmss");
            string screen = _hud.LastScreenKind ?? "RUN";
            string baseName = $"case_{ts}_{screen}";
            string savePath = Path.Combine(dir, $"{baseName}.save.json");
            File.WriteAllText(savePath, saveJson);

            JsonObject meta = new JsonObject
            {
                ["schema"] = "spire_referee_export_v1",
                ["exported_at"] = DateTimeOffset.Now.ToString("O"),
                ["screen_kind"] = screen,
                ["save_path"] = savePath,
                ["act_floor"] = run.TotalFloor,
                ["frame_b64"] = _lastEncodedFrameBytes != null ? Convert.ToBase64String(_lastEncodedFrameBytes) : "",
                ["action_labels"] = _latestLocalLabels != null ? new JsonArray(Array.ConvertAll(_latestLocalLabels.ToArray(), s => (JsonNode)JsonValue.Create(s)!)) : new JsonArray(),
                ["spirelens_snapshot"] = _hud.LastReplyClone(),
            };
            string metaPath = Path.Combine(dir, $"{baseName}.case.json");
            File.WriteAllText(metaPath, meta.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
            _hud.SetStatus(T($"已导出考题: {baseName}", $"Exported: {baseName}"));
            Log.Info($"Exported read-only Causal Referee case -> {metaPath}");
        }
        catch (Exception ex)
        {
            _hud.SetStatus(T("导出失败（见日志）", "Export failed (see log)"));
            Log.Warn($"ExportCase failed: {ex.Message}");
        }
    }

    private void OnExportRecapRequested()
    {
        string gameId = _lastReply?["game"]?.GetValue<string>() ?? (_lastEpisode >= 0 ? $"run_{_lastEpisode}" : "default");
        string lang = Labels.Chinese ? "zh" : "en";
        string host = _cfg.ServerHost;
        int port = _cfg.ServerPort;
        _hud.SetStatus(T("正在导出复盘…", "Exporting recap…"));
        System.Threading.Tasks.Task.Run(() =>
        {
            try
            {
                JsonObject req = new JsonObject
                {
                    ["op"] = "run_recap",
                    ["game"] = gameId,
                    ["lang"] = lang,
                };
                JsonObject resp = LensClient.QueryOneShot(host, port, req, timeoutMs: 2500);
                if (resp["ok"]?.GetValue<bool>() != true)
                    throw new IOException(resp["error"]?.GetValue<string>() ?? "run_recap_failed");

                string md = resp["markdown"]?.GetValue<string>() ?? "";
                string dir = Path.Combine(
                    System.Environment.GetFolderPath(System.Environment.SpecialFolder.LocalApplicationData),
                    "SpireLens",
                    "run_recaps"
                );
                Directory.CreateDirectory(dir);
                string ts = DateTime.Now.ToString("yyyyMMdd_HHmmss");
                string safeGame = string.Concat(gameId.Split(Path.GetInvalidFileNameChars()));
                string baseName = $"recap_{ts}_{safeGame}";
                string mdPath = Path.Combine(dir, $"{baseName}.md");
                string jsonPath = Path.Combine(dir, $"{baseName}.json");
                File.WriteAllText(mdPath, md);
                File.WriteAllText(jsonPath, resp.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
                Log.Info($"Exported SpireLens run recap (with Slot-3 SAE timeline) -> {mdPath}");
                Callable.From(() =>
                {
                    if (!_disposed)
                        _hud.SetStatus(T($"已导出复盘: {baseName}.md", $"Recap saved: {baseName}.md"));
                }).CallDeferred();
            }
            catch (Exception ex)
            {
                Log.Warn($"ExportRecap failed: {ex.Message}");
                Callable.From(() =>
                {
                    if (!_disposed)
                        _hud.SetStatus(T("复盘导出失败（见日志）", "Recap export failed"));
                }).CallDeferred();
            }
        });
    }

    private void InvalidateFrame(bool pending = true)
    {
        if (pending && _lastReply != null)
            _hud.SetIdle(T("正在分析当前局面…", "Analyzing this decision…"), pending: true);
        _hud.SetCombatOverlaySuppressed(false);
        _highlightsClearedForOverlay = false;
        _client.Invalidate();
        _latestInferSerial = 0;
        _quickRendered = false;
        _lastFrameHash = 0;
        _lastFrameFingerprint = "";
        _quickPolicySignature = "";
        _lastActions = null;
        _latestLocalLabels = null;
        _lastReply = null;
        _lastHoverKey = null;
        _lastHoveredRewardAction = null;
        _lastEncodedFrameBytes = null;
        _hud.SetHoveredRewardAction(null);
        _highlighter.Clear();
        _highlighter.SetHoveredKey(null);
    }

    // Only consume a reply after the visible decision has been re-encoded and its hash
    // still matches. Use live source references even if a screen rebuilt identical rows.
    private void RenderMatchingReply(Decision d)
    {
        JsonObject? reply = _client.TakeReply(out long serial);
        if (reply == null || serial == 0 || serial != _latestInferSerial || reply["op"] != null) return;
        bool synthesizedUnavailable = reply["attribution_unavailable"]?.GetValue<bool>() == true;
        if (synthesizedUnavailable)
        {
            if (!_quickRendered || _lastReply?["rationale"] is not JsonObject rationale) return;
            reply = _lastReply;
            reply["attribution_pending"] = false;
            if (rationale["policy_flips"] != null)
                rationale["policy_flips"] = new JsonObject { ["status"] = "unavailable",
                    ["summary"] = T("改选条件未通过复核", "Could not verify a switch") };
            if (rationale["advisor_view"]?["by_action"] is JsonObject views)
            {
                string unavailableSwitch = T("何时改选 · 尚未验证（本帧复核不可用）", "Switch · Not yet verified (unavailable)");
                foreach (var kv in views)
                {
                    if (kv.Value is JsonObject vo)
                    {
                        string? cur = vo["when_switch"]?.GetValue<string>();
                        if (cur != null && (cur.Contains("正在复核") || cur.Contains("checking")))
                            vo["when_switch"] = unavailableSwitch;
                    }
                }
            }
            rationale["model_attribution"] = new JsonObject
            {
                ["mode"] = "unavailable",
                ["bullets"] = new JsonArray(T("本帧归因不可用", "Attribution unavailable for this decision")),
            };
        }
        else if (reply["ok"]?.GetValue<bool>() == true && reply["binding"] is JsonObject binding)
        {
            string? fp = binding["frame_fingerprint"]?.GetValue<string>();
            int? actCount = binding["action_count"]?.GetValue<int>();
            string? bGame = binding["game"]?.GetValue<string>();
            string? sig = binding["policy_signature"]?.GetValue<string>();
            if (!string.IsNullOrEmpty(_lastFrameFingerprint) && !string.IsNullOrEmpty(fp)
                && !string.Equals(fp, _lastFrameFingerprint, StringComparison.OrdinalIgnoreCase))
            {
                Log.Warn($"SpireLens discarded reply with mismatched frame_fingerprint ({fp} != {_lastFrameFingerprint})");
                return;
            }
            if (actCount.HasValue && actCount.Value != d.Actions.Count)
            {
                Log.Warn($"SpireLens discarded reply with mismatched action_count ({actCount.Value} != {d.Actions.Count})");
                return;
            }
            if (!string.IsNullOrEmpty(bGame) && !string.Equals(bGame, $"run_{_lastEpisode}", StringComparison.Ordinal))
            {
                Log.Warn($"SpireLens discarded reply for wrong game ({bGame} != run_{_lastEpisode})");
                return;
            }
            if (_quickRendered && !string.IsNullOrEmpty(_quickPolicySignature) && !string.IsNullOrEmpty(sig)
                && !string.Equals(sig, _quickPolicySignature, StringComparison.Ordinal))
            {
                Log.Warn("SpireLens discarded deferred reply whose policy_signature drifted from quick reply");
                return;
            }
            if (!_quickRendered && !string.IsNullOrEmpty(sig))
            {
                _quickPolicySignature = sig;
            }
        }
        bool quick = reply["attribution_pending"]?.GetValue<bool>() == true;
        if (quick && _quickRendered) return;
        _quickRendered = quick;
        if (!quick) _latestInferSerial = 0;
        List<string> labels = new List<string>(d.Actions.Count);
        for (int i = 0; i < d.Actions.Count; i++) labels.Add(Labels.Of(d, i));
        _latestLocalLabels = labels;
        _lastDecisionKind = d.Kind;
        _lastActions = new List<LegalAction>(d.Actions);
        _showingIdle = false;
        _lastReply = reply;
        _hud.SetServerVersion(_client.Hello?["version"]?.GetValue<string>());
        _hud.RenderReply(reply, labels);
        _highlighter.ApplyReply(reply, d.Kind, _lastActions);
        _lastHoverKey = _hud.HasCounterfactuals && (_hud.Visible || _highlighter.Enabled)
            ? HoverDetector.DetectHoveredCandidateKey() : null;
        _hud.SetPreviewKey(_lastHoverKey);
        _highlighter.SetHoveredKey(_lastHoverKey);
        _lastHoveredRewardAction = d.Kind == DecisionKind.CardReward && _hud.Visible
            ? HoverDetector.DetectHoveredCardRewardAction(_lastActions) : null;
        _hud.SetHoveredRewardAction(_lastHoveredRewardAction);
    }

    public void OnFrame()
    {
        if (_disposed || !GodotObject.IsInstanceValid(_uiRoot) || _uiRoot.IsQueuedForDeletion()) return;
        try
        {
            long frameNowMs = _clock.ElapsedMilliseconds;
            double dt = Math.Clamp((frameNowMs - _lastFrameMs) / 1000.0, 0.0, 0.1);
            _lastFrameMs = frameNowMs;

            PollHotkeys();
            _hud.TickLayout();
            _highlighter.Update(dt);

            if (frameNowMs - _lastAdvisorCheckMs >= 250)
            {
                _lastAdvisorCheckMs = frameNowMs;
                SyncExternalAdvisorState();
            }

            bool connected = _client.Connected;
            long epoch = _client.ConnectionEpoch;
            if (connected && (!_prevConnected || epoch != _connectionEpoch))
            {
                if (_hasConnectedBefore && _prevSnap != null)
                {
                    _reconnectedSinceLastInfer = true;
                }
                _hasConnectedBefore = true;
                _connectionEpoch = epoch;
                _prevConnected = true;
                _lastDisconnectedDetail = "";
                // An unacknowledged request is already retried by LensClient after reconnect.
                if (!_client.HasOutstandingFrame) _lastFrameHash = 0;
                _hud.SetStatus(_client.Status);
                if (_showingIdle && _latestInferSerial == 0)
                {
                    _hud.SetIdle(T("本地服务已就绪，等待进入单人标准对局...", "Local server ready. Waiting for a singleplayer standard run..."));
                }
            }
            else if (!connected)
            {
                _prevConnected = false;
            }

            if (!connected)
            {
                string srvStatus = Entry.Server?.StatusText ?? "";
                _hud.SetStatus(string.IsNullOrEmpty(srvStatus) ? _client.Status : srvStatus);
                string detail = Entry.Server?.DetailText ?? "";
                if (_showingIdle && _latestInferSerial == 0 && !string.IsNullOrEmpty(detail) && detail != _lastDisconnectedDetail)
                {
                    _lastDisconnectedDetail = detail;
                    _hud.SetIdle(detail);
                }
            }

            long nowMs = _clock.ElapsedMilliseconds;
            if ((_hud.Visible || _highlighter.Enabled) && nowMs - _lastHoverMs >= 50)
            {
                _lastHoverMs = nowMs;
                if (!_hud.HasCounterfactuals)
                {
                    if (_lastHoverKey != null)
                    {
                        _lastHoverKey = null;
                        _hud.SetPreviewKey(null);
                        _highlighter.SetHoveredKey(null);
                    }
                }
                else
                {
                    string? hoverKey = HoverDetector.DetectHoveredCandidateKey();
                    if (!string.Equals(hoverKey, _lastHoverKey, StringComparison.Ordinal))
                    {
                        _lastHoverKey = hoverKey;
                        _hud.SetPreviewKey(hoverKey);
                        _highlighter.SetHoveredKey(hoverKey);
                    }
                }

                int? hoveredRewardAct = (_hud.Visible && _lastDecisionKind == DecisionKind.CardReward)
                    ? HoverDetector.DetectHoveredCardRewardAction(_lastActions)
                    : null;
                if (hoveredRewardAct != _lastHoveredRewardAction)
                {
                    _lastHoveredRewardAction = hoveredRewardAct;
                    _hud.SetHoveredRewardAction(hoveredRewardAct);
                }
            }
            else if (!_hud.Visible && !_highlighter.Enabled)
            {
                if (_lastHoverKey != null)
                {
                    _lastHoverKey = null;
                    _hud.SetPreviewKey(null);
                    _highlighter.SetHoveredKey(null);
                }
                if (_lastHoveredRewardAction != null)
                {
                    _lastHoveredRewardAction = null;
                    _hud.SetHoveredRewardAction(null);
                }
            }

            if (nowMs - _lastScanMs < Math.Max(40, _cfg.ScanIntervalMs) && (_scanBlocked || !_client.HasReply))
            {
                return;
            }
            _lastScanMs = nowMs;

            // Detect mid-session in-game language changes in Settings
            string curGameLang = LocalizationSync.CurrentGameLanguage();
            if (!string.Equals(curGameLang, _lastGameLang, StringComparison.OrdinalIgnoreCase))
            {
                _lastGameLang = curGameLang;
                if (string.Equals(_cfg.Language, "auto", StringComparison.OrdinalIgnoreCase) || string.IsNullOrWhiteSpace(_cfg.Language))
                {
                    Labels.Detect(_cfg.Language);
                    _hud.ApplyLanguage();
                }
                InvalidateFrame();
                PushLocalizationSnapshot();
            }

            ScanResult scan = _scanner.Scan();
            _scanBlocked = scan.State == ScanState.Busy || (scan.State == ScanState.Auto && scan.UiOnly);
            if (scan.State == ScanState.NoRun)
            {
                if (_latestInferSerial != 0 || !_showingIdle)
                {
                    _hud.ResetWishlistRun();
                    _prevSnap = null;
                    _reconnectedSinceLastInfer = false;
                    InvalidateFrame(pending: false);
                    _showingIdle = true;
                    string idleMsg = string.IsNullOrEmpty(scan.Note)
                        ? T("等待进入单人标准对局...", "Waiting for a singleplayer standard run...")
                        : T($"对局已结束（{scan.Note}）", $"Run ended ({scan.Note})");
                    _hud.SetIdle(idleMsg);
                }
                return;
            }
            if (scan.State == ScanState.Multiplayer)
            {
                if (_latestInferSerial != 0 || !_showingIdle)
                {
                    _hud.ResetWishlistRun();
                    _prevSnap = null;
                    _reconnectedSinceLastInfer = false;
                    InvalidateFrame(pending: false);
                    _showingIdle = true;
                    _hud.SetIdle(T("SpireLens 仅支持单人标准模式，当前多人对局已静默暂停。", "SpireLens supports singleplayer standard runs only; paused during multiplayer."));
                }
                return;
            }
            if (_scanner.Episode != _lastEpisode)
            {
                _hud.ResetWishlistRun();
                _prevSnap = null;
                _reconnectedSinceLastInfer = false;
                _lastEpisode = _scanner.Episode;
                _stepId = 0;
                InvalidateFrame();
                _client.PostReset($"run_{_lastEpisode}");
            }
            if (_scanBlocked)
            {
                bool combatInProgress = CombatManager.Instance?.IsInProgress == true;
                bool showingCombat = _lastDecisionKind == DecisionKind.Combat
                    || string.Equals(_hud.LastScreenKind, "COMBAT", StringComparison.Ordinal);

                // If combat has ended or the game is transitioning rooms, drop the stale combat card immediately.
                if ((showingCombat && !combatInProgress) || string.Equals(scan.Note, "room change", StringComparison.Ordinal))
                {
                    if (_lastReply != null || _latestInferSerial != 0)
                    {
                        InvalidateFrame(pending: true);
                    }
                    return;
                }

                // Direct live check of covering full-screen/overlay UIs + busy/UiOnly state
                bool hasCoveringUi = (scan.State == ScanState.Auto && scan.UiOnly)
                    || Scanner.IsCoveringNonCombatUiOpen();

                // When another full-screen/overlay page is open (Map preview, Deck/Piles, Pause/Settings, Inspect, CardSelect, Rewards, etc.),
                // hide combat KPI card and in-world highlights so they never bleed over the new page.
                if (PredictionDisplay.ShouldSuppressCombatOverlayForBusyNote(scan.Note, combatInProgress, hasCoveringUi))
                {
                    if (!_highlightsClearedForOverlay)
                    {
                        _highlighter.Clear();
                        _highlightsClearedForOverlay = true;
                    }
                    _hud.SetCombatOverlaySuppressed(true);
                    return;
                }

                // Brief mid-combat action/enemy animation: clear stale combat marks while keeping HUD stable.
                if (showingCombat && scan.State == ScanState.Busy && !_highlightsClearedForOverlay)
                {
                    _highlighter.Clear();
                    _highlightsClearedForOverlay = true;
                }
                return;
            }

            _hud.SetCombatOverlaySuppressed(false);

            Decision d = scan.Decision;
            byte[] frame = _frames.Encode(d, _lastEpisode, _stepId, 0);
            ulong h = FrameSource.ContentHash(frame);
            if (h == _lastFrameHash)
            {
                if (_highlightsClearedForOverlay && _lastReply != null && _lastActions != null)
                {
                    _highlightsClearedForOverlay = false;
                    _highlighter.ApplyReply(_lastReply, _lastDecisionKind, _lastActions);
                }
                if (_client.HasReply) RenderMatchingReply(d);
                return;
            }

            InvalidateFrame();
            _lastFrameHash = h;
            _lastEncodedFrameBytes = frame;
            _lastFrameFingerprint = FrameSource.CanonicalFingerprint(frame);
            _stepId++;
            DecisionSnapshot curSnap = CaptureDecisionSnapshot(d, _lastEpisode);
            bool wasReconnected = _reconnectedSinceLastInfer;
            _reconnectedSinceLastInfer = false;
            (int prevAction, string actionTracking) = InferPrevAction(_prevSnap, curSnap, wasReconnected);
            _prevSnap = curSnap;
            bool isCombat = d.Kind == DecisionKind.Combat;
            long reqSerial = ++_serial;
            _latestInferSerial = reqSerial;
            _client.Post(new LensRequest
            {
                Serial = reqSerial,
                Header = new JsonObject
                {
                    ["op"] = "infer",
                    ["id"] = reqSerial,
                    ["game"] = $"run_{_lastEpisode}",
                    ["lang"] = Labels.Chinese ? "zh" : "en",
                    ["wishlist"] = !isCombat,
                    ["wish_pool"] = (d.Kind == DecisionKind.CardReward && _hud.IsExpanded) ? WishPool.Capture() : null,
                    ["attribution"] = !isCombat,
                    ["defer_attribution"] = !isCombat,
                    ["prev_action"] = prevAction,
                    ["action_tracking"] = actionTracking,
                    ["reconnected"] = wasReconnected,
                    ["external_advisor"] = new JsonObject
                    {
                        ["active"] = _externalAdvisorActive,
                    },
                },
                Frame = frame,
            });
        }
        catch (Exception ex)
        {
            Log.Warn($"LensLoop.OnFrame warning: {ex.Message}");
        }
    }

    private static DecisionSnapshot CaptureDecisionSnapshot(Decision d, int episode)
    {
        var snap = new DecisionSnapshot
        {
            Episode = episode,
            Kind = d.Kind,
            Actions = new List<LegalAction>(d.Actions),
        };
        try
        {
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            if (run != null)
            {
                snap.RoomKey = $"{run.CurrentActIndex}:{run.TotalFloor}:{run.CurrentRoom?.GetType().Name ?? ""}";
                if (run.Players.Count > 0)
                {
                    Player me = run.Players[0];
                    IReadOnlyList<CardModel> deck = me.Deck.Cards;
                    for (int i = 0; i < deck.Count; i++)
                    {
                        string k = HoverDetector.CardKey("", deck[i]);
                        snap.DeckCounts[k] = snap.DeckCounts.TryGetValue(k, out int c) ? c + 1 : 1;
                    }
                    IReadOnlyList<PotionModel?> slots = me.PotionSlots;
                    for (int i = 0; i < slots.Count; i++)
                    {
                        snap.PotionSlots.Add(slots[i]?.Id.Entry);
                    }
                }
            }
            if (d.Context is CardRewardContext crc)
            {
                snap.ActiveCardReward = crc.Reward;
                if (crc.Options != null)
                {
                    for (int i = 0; i < crc.Options.Count; i++)
                        snap.CardRewardOptions.Add(crc.Options[i].Card);
                }
            }
            else if (d.Context is RewardContext rc && rc.Set?.Rewards != null)
            {
                foreach (Reward rw in rc.Set.Rewards)
                {
                    if (!rw.SuccessfullySelected) snap.UntakenRewards.Add(rw);
                }
            }
            else if (d.Context is ShopContext sc && sc.Inventory?.AllEntries != null)
            {
                foreach (MerchantEntry entry in sc.Inventory.AllEntries)
                {
                    snap.ShopStocked[entry] = entry.IsStocked;
                }
            }
        }
        catch
        {
            // Passive snapshot only; fall back to untracked if anything throws.
        }
        return snap;
    }

    // P0: infer the player's actual executed previous action strictly from observed state diffs.
    // Never invent or substitute pending_recommended; return -1 whenever ambiguous or untracked.
    private static (int prevAction, string tracking) InferPrevAction(DecisionSnapshot? prev, DecisionSnapshot cur, bool wasReconnected)
    {
        if (wasReconnected) return (-1, "reconnected");
        if (prev == null || prev.Episode != cur.Episode) return (-1, "first_frame");
        if (string.IsNullOrEmpty(prev.RoomKey) || prev.RoomKey != cur.RoomKey) return (-1, "new_room");

        // 1. Check single emptied potion slot (only unambiguous if that slot had a single potion verb).
        int emptiedSlot = -1, potionDiffs = 0;
        int minSlots = Math.Min(prev.PotionSlots.Count, cur.PotionSlots.Count);
        for (int i = 0; i < minSlots; i++)
        {
            if (prev.PotionSlots[i] != cur.PotionSlots[i])
            {
                potionDiffs++;
                if (prev.PotionSlots[i] != null && cur.PotionSlots[i] == null) emptiedSlot = i;
            }
        }
        if (potionDiffs == 1 && emptiedSlot >= 0 && prev.Kind == cur.Kind && DeckEqual(prev.DeckCounts, cur.DeckCounts))
        {
            int match = -1, count = 0;
            for (int i = 0; i < prev.Actions.Count; i++)
            {
                LegalAction a = prev.Actions[i];
                if ((a.Verb == Verb.DiscardPotion || a.Verb == Verb.UsePotion)
                    && a.Source.Kind == RefKind.PotionSlot && a.Source.Index == emptiedSlot)
                {
                    match = i;
                    count++;
                }
            }
            if (count == 1) return (match, prev.Actions[match].Verb == Verb.DiscardPotion ? "tracked_potion_discard" : "tracked_potion_use");
            if (count > 1) return (-1, "ambiguous_potion_action");
        }

        // 2. REWARD -> CARD_REWARD: match exact CardReward reference opened by player.
        if (prev.Kind == DecisionKind.Reward && cur.Kind == DecisionKind.CardReward && cur.ActiveCardReward != null)
        {
            int match = -1, count = 0;
            for (int i = 0; i < prev.Actions.Count; i++)
            {
                LegalAction a = prev.Actions[i];
                if (a.Verb == Verb.ChooseOption && a.Source.Kind == RefKind.Reward
                    && ReferenceEquals(a.Source.Reward, cur.ActiveCardReward))
                {
                    match = i;
                    count++;
                }
            }
            if (count == 1) return (match, "tracked_open_card_reward");
        }

        // 3. CARD_REWARD -> REWARD: exact card pick (single added card matching 1 offer) or Skip.
        if (prev.Kind == DecisionKind.CardReward && cur.Kind == DecisionKind.Reward)
        {
            (int addedTotal, int removedTotal, string? singleAddedKey) = DiffDeck(prev.DeckCounts, cur.DeckCounts);
            if (addedTotal == 0 && removedTotal == 0)
            {
                int match = -1, count = 0;
                for (int i = 0; i < prev.Actions.Count; i++)
                {
                    LegalAction a = prev.Actions[i];
                    if (a.Verb == Verb.ChooseOption && a.Source.Kind == RefKind.CardRewardAlt
                        && string.Equals(a.Source.CardRewardAlt.OptionId, "Skip", StringComparison.OrdinalIgnoreCase))
                    {
                        match = i;
                        count++;
                    }
                }
                if (count == 1) return (match, "tracked_card_skip");
            }
            else if (addedTotal == 1 && removedTotal == 0 && singleAddedKey != null)
            {
                int match = -1, count = 0;
                for (int i = 0; i < prev.Actions.Count; i++)
                {
                    LegalAction a = prev.Actions[i];
                    if (a.Verb == Verb.PickOfferCard && a.Source.Kind == RefKind.Card
                        && HoverDetector.CardKey("", a.Source.Card) == singleAddedKey)
                    {
                        match = i;
                        count++;
                    }
                }
                if (count == 1) return (match, "tracked_card_pick");
                if (count > 1) return (-1, "ambiguous_duplicate_pick");
            }
            return (-1, "untracked_card_reward_exit");
        }

        // 4. CARD_REWARD -> CARD_REWARD on same CardReward with new offers -> Reroll.
        if (prev.Kind == DecisionKind.CardReward && cur.Kind == DecisionKind.CardReward
            && prev.ActiveCardReward != null && ReferenceEquals(prev.ActiveCardReward, cur.ActiveCardReward))
        {
            bool offersChanged = prev.CardRewardOptions.Count != cur.CardRewardOptions.Count;
            if (!offersChanged)
            {
                for (int i = 0; i < prev.CardRewardOptions.Count; i++)
                {
                    if (!ReferenceEquals(prev.CardRewardOptions[i], cur.CardRewardOptions[i]))
                    {
                        offersChanged = true;
                        break;
                    }
                }
            }
            if (offersChanged)
            {
                int match = -1, count = 0;
                for (int i = 0; i < prev.Actions.Count; i++)
                {
                    LegalAction a = prev.Actions[i];
                    if (a.Verb == Verb.ChooseOption && a.Source.Kind == RefKind.CardRewardAlt
                        && a.Source.CardRewardAlt.OptionId == "REROLL")
                    {
                        match = i;
                        count++;
                    }
                }
                if (count == 1) return (match, "tracked_reroll");
            }
        }

        // 5. REWARD -> REWARD: single reward newly taken.
        if (prev.Kind == DecisionKind.Reward && cur.Kind == DecisionKind.Reward)
        {
            Reward? claimed = null;
            int claimedCount = 0;
            foreach (Reward rw in prev.UntakenRewards)
            {
                if (rw.SuccessfullySelected || !cur.UntakenRewards.Contains(rw))
                {
                    claimed = rw;
                    claimedCount++;
                }
            }
            if (claimedCount == 1 && claimed != null)
            {
                int match = -1, count = 0;
                for (int i = 0; i < prev.Actions.Count; i++)
                {
                    LegalAction a = prev.Actions[i];
                    if (a.Verb == Verb.ChooseOption && a.Source.Kind == RefKind.Reward
                        && ReferenceEquals(a.Source.Reward, claimed))
                    {
                        match = i;
                        count++;
                    }
                }
                if (count == 1) return (match, "tracked_reward_claim");
            }
        }

        // 6. SHOP -> SHOP: single shop entry flipped from stocked -> unstocked.
        if (prev.Kind == DecisionKind.Shop && cur.Kind == DecisionKind.Shop && prev.ShopStocked.Count > 0)
        {
            MerchantEntry? bought = null;
            int boughtCount = 0;
            foreach (var kv in prev.ShopStocked)
            {
                if (kv.Value && (!cur.ShopStocked.TryGetValue(kv.Key, out bool stillStocked) || !stillStocked))
                {
                    bought = kv.Key;
                    boughtCount++;
                }
            }
            if (boughtCount == 1 && bought != null)
            {
                int match = -1, count = 0;
                for (int i = 0; i < prev.Actions.Count; i++)
                {
                    LegalAction a = prev.Actions[i];
                    if (a.Verb == Verb.ChooseOption && ReferenceEquals(a.Source.Object, bought))
                    {
                        match = i;
                        count++;
                    }
                }
                if (count == 1) return (match, "tracked_shop_buy");
            }
        }

        return (-1, "untracked_transition");
    }

    private static bool DeckEqual(Dictionary<string, int> a, Dictionary<string, int> b)
    {
        if (a.Count != b.Count) return false;
        foreach (var kv in a)
        {
            if (!b.TryGetValue(kv.Key, out int v) || v != kv.Value) return false;
        }
        return true;
    }

    private static (int addedTotal, int removedTotal, string? singleAddedKey) DiffDeck(
        Dictionary<string, int> prev, Dictionary<string, int> cur)
    {
        int added = 0, removed = 0;
        string? addedKey = null;
        foreach (var kv in cur)
        {
            int p = prev.TryGetValue(kv.Key, out int v) ? v : 0;
            if (kv.Value > p)
            {
                added += kv.Value - p;
                addedKey = kv.Key;
            }
        }
        foreach (var kv in prev)
        {
            int c = cur.TryGetValue(kv.Key, out int v) ? v : 0;
            if (kv.Value > c) removed += kv.Value - c;
        }
        return (added, removed, added == 1 ? addedKey : null);
    }

    private void SuppressSiblingBindings(BoundHotkey triggered, long now)
    {
        BoundHotkey[] all = { _toggleHotkey, _toggleExpandHotkey, _wishHotkey, _toggleHighlightHotkey, _screenshotHotkey, _toggleMinimalHotkey };
        for (int i = 0; i < all.Length; i++)
        {
            if (!ReferenceEquals(all[i], triggered) && all[i].Key == triggered.Key)
            {
                all[i].LastTriggerMs = now;
                all[i].PrevKeyDown = true;
            }
        }
    }

    private bool TryArmHotkeyFromInput(BoundHotkey hk, InputEventKey key, long now)
    {
        if (hk.Key == Key.None) return false;
        if (key.Keycode != hk.Key && key.PhysicalKeycode != hk.Key) return false;
        if (!hk.ModifiersMatch(key.AltPressed, key.CtrlPressed, key.ShiftPressed)) return false;
        if (now - hk.LastTriggerMs < 120) return false;
        hk.LastTriggerMs = now;
        hk.Pending = true;
        SuppressSiblingBindings(hk, now);
        return true;
    }

    private bool ConsumePolledHotkey(BoundHotkey hk, bool alt, bool ctrl, bool shift, bool allowed, long now)
    {
        bool keyDown = hk.Key != Key.None
            && (Input.IsPhysicalKeyPressed(hk.Key) || Input.IsKeyPressed(hk.Key));
        // Only fire on the rising edge of the primary key so releasing Alt/Ctrl/Shift first never triggers a bare binding.
        if (keyDown && !hk.PrevKeyDown && allowed && hk.ModifiersMatch(alt, ctrl, shift) && now - hk.LastTriggerMs >= 120)
        {
            hk.LastTriggerMs = now;
            hk.Pending = true;
        }
        hk.PrevKeyDown = keyDown;
        if (!hk.Pending) return false;
        hk.Pending = false;
        return allowed;
    }

    // A quick press and release can fall between ProcessFrame callbacks, and automated Win32
    // SendInput/PostMessage may populate Keycode without PhysicalKeycode. Accept either with debounce.
    private void OnWindowInput(InputEvent input)
    {
        if (_disposed || input is not InputEventKey { Pressed: true, Echo: false } key) return;
        long now = _clock.ElapsedMilliseconds;
        TryArmHotkeyFromInput(_toggleHotkey, key, now);
        if (_hud.Visible) TryArmHotkeyFromInput(_toggleExpandHotkey, key, now);
        if (_hud.Visible) TryArmHotkeyFromInput(_toggleMinimalHotkey, key, now);
        if (_hud.Visible && !(_externalAdvisorActive && _wishHotkey.Key == Key.F7 && _wishHotkey.ModifiersMatch(false, false, false)))
            TryArmHotkeyFromInput(_wishHotkey, key, now);
        if (_cfg.EnableInWorldOverlays) TryArmHotkeyFromInput(_toggleHighlightHotkey, key, now);
        TryArmHotkeyFromInput(_screenshotHotkey, key, now);
    }

    private void PollHotkeys()
    {
        long now = _clock.ElapsedMilliseconds;
        bool alt = Input.IsKeyPressed(Key.Alt);
        bool ctrl = Input.IsKeyPressed(Key.Ctrl);
        bool shift = Input.IsKeyPressed(Key.Shift);

        if (ConsumePolledHotkey(_toggleHotkey, alt, ctrl, shift, allowed: true, now))
        {
            _hud.Visible = !_hud.Visible;
        }

        if (ConsumePolledHotkey(_toggleExpandHotkey, alt, ctrl, shift, allowed: _hud.Visible, now))
        {
            _hud.ToggleExpand();
        }

        if (ConsumePolledHotkey(_toggleMinimalHotkey, alt, ctrl, shift, allowed: _hud.Visible, now))
        {
            _hud.ToggleMinimalMode();
        }

        bool wishAllowed = _hud.Visible
            && !(_externalAdvisorActive && _wishHotkey.Key == Key.F7 && _wishHotkey.ModifiersMatch(false, false, false));
        if (ConsumePolledHotkey(_wishHotkey, alt, ctrl, shift, allowed: wishAllowed, now))
        {
            _hud.ToggleWishes();
        }

        if (ConsumePolledHotkey(_toggleHighlightHotkey, alt, ctrl, shift, allowed: _cfg.EnableInWorldOverlays, now))
        {
            OnHighlightToggled();
        }

        if (ConsumePolledHotkey(_screenshotHotkey, alt, ctrl, shift, allowed: true, now))
        {
            CaptureScreenshot();
        }
    }

    private void CaptureScreenshot()
    {
        try
        {
            Viewport? vp = _uiRoot.GetViewport();
            Image? img = vp?.GetTexture()?.GetImage();
            if (img == null)
            {
                _hud.SetStatus(T("截图失败", "Screenshot failed"));
                return;
            }
            string dir = Path.Combine(
                System.Environment.GetFolderPath(System.Environment.SpecialFolder.LocalApplicationData),
                "SpireLens",
                "screenshots"
            );
            Directory.CreateDirectory(dir);
            string screen = _hud.LastScreenKind ?? "SCREEN";
            string fname = $"spirelens_{DateTime.Now:yyyyMMdd_HHmmss}_{screen}.png";
            string path = Path.Combine(dir, fname);
            Error err = img.SavePng(path);
            if (err == Error.Ok)
            {
                _hud.SetStatus(T($"已截图: {fname}", $"Saved: {fname}"));
                Log.Info($"SpireLens native screenshot saved -> {path}");
            }
            else
            {
                _hud.SetStatus(T("截图保存失败", "Save failed"));
            }
        }
        catch (Exception ex)
        {
            Log.Warn($"CaptureScreenshot failed: {ex.Message}");
        }
    }

    private static BoundHotkey ParseHotkey(string? spec, string fallbackSpec)
    {
        if (string.IsNullOrWhiteSpace(spec))
            return new BoundHotkey(Key.None, false, false, false, "None");
        PredictionDisplay.HotkeySpec parsed = PredictionDisplay.HotkeySpec.Parse(spec);
        if (parsed.IsNone)
            return new BoundHotkey(Key.None, false, false, false, "None");
        if (Enum.TryParse<Key>(parsed.KeyName, ignoreCase: true, out Key k) && k != Key.None)
            return new BoundHotkey(k, parsed.Alt, parsed.Ctrl, parsed.Shift, spec.Trim());
        PredictionDisplay.HotkeySpec fb = PredictionDisplay.HotkeySpec.Parse(fallbackSpec);
        Key fbk = Enum.TryParse<Key>(fb.KeyName, ignoreCase: true, out Key parsedFb) ? parsedFb : Key.None;
        return new BoundHotkey(fbk, fb.Alt, fb.Ctrl, fb.Shift, fallbackSpec);
    }

    internal void StopNetwork() => _client.Dispose();

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (GodotObject.IsInstanceValid(_inputWindow)) _inputWindow.WindowInput -= OnWindowInput;
        _hud.LanguageToggled -= OnLanguageToggled;
        _hud.ExportCaseRequested -= OnExportCaseRequested;
        _hud.ExportRecapRequested -= OnExportRecapRequested;
        _hud.HighlightToggled -= OnHighlightToggled;
        _hud.ScaleChanged -= OnScaleChanged;
        try { _client.Dispose(); } catch { }
        try { _highlighter.Dispose(); } catch { }
        try { _hud.Dispose(); } catch { }
    }
}
