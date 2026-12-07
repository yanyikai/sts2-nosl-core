using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Text.Json.Nodes;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes.Screens.GameOverScreen;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using SpireTrace.Advisor;
using SpireTrace.Decisions;
using SpireTrace.Game;
using SpireTrace.Ui;

namespace SpireTrace.Recorder;

/// <summary>
/// Per-frame main-thread coordinator for SpireTrace:
///   - Polls F8 (toggle badge) and F9 (open local runs folder via Godot OS.ShellOpen).
///   - Scans stabilized decision points via Scanner.Scan() -> FrameSource.Encode() (strict NoSL).
///   - Captures exact expert choices synchronously via InputLog.OnInput (combat & macro) and
///     SelectionPrompt.Task completion (in-combat & out-of-combat CardSelect).
///   - Tracks combat entry/exit HP, potions, turns, and reload counters for imitation learning fine-tuning.
///   - Streams records asynchronously to RunWriter with zero main-thread disk blocking.
/// </summary>
public sealed class TraceLoop : IDisposable
{
    private sealed class PendingDecision
    {
        public int Step;
        public int Episode;
        public int CombatId;
        public bool InCombat;
        public DecisionKind Kind;
        public int Act;
        public int Floor;
        public string RoomType = "";
        public string EncounterId = "";
        public int CombatRound;
        public int NumReloads;
        public long ShownMs;
        public long OpenInputSeq;
        public int PrevAction;
        public ulong FrameHash;
        public int FrameBytes;
        public string? FrameBase64;
        public List<LegalAction> Actions = new List<LegalAction>();
        public List<string> Labels = new List<string>();
        public JsonArray LegalActionsJson = new JsonArray();
        public JsonObject? CombatSnapshot;
        public JsonObject? MacroSnapshot;
        public CardSelectBuilder? Selection;
        public int[] PickedSnapshot = Array.Empty<int>();
        public bool HadToggleBack;
    }

    private sealed class CombatTracker
    {
        public int CombatId;
        public CombatState StateRef = null!;
        public int Act;
        public int Floor;
        public string RoomType = "";
        public string EncounterId = "";
        public JsonArray MonsterIds = new JsonArray();
        public int HpBefore;
        public int MaxHpBefore;
        public JsonArray PotionsBefore = new JsonArray();
        public int LastKnownHp;
        public int LastKnownMaxHp;
        public JsonArray LastKnownPotions = new JsonArray();
        public int ReloadsAtStart;
        public int LastRound;
        public int Steps;
        public int MatchedSteps;
    }

    private readonly Config _cfg;
    private readonly string _configPath;
    private readonly FrameSource _frames;
    private readonly Scanner _scanner;
    private readonly RunWriter _writer;
    private readonly StatusBadge _badge;
    private readonly string _toggleBadgeKeyName;
    private readonly string _openFolderKeyName;
    private readonly Key _toggleBadgeKey;
    private readonly Key _openFolderKey;
    private readonly Stopwatch _clock = Stopwatch.StartNew();
    private readonly string _sessionId = Guid.NewGuid().ToString("N").Substring(0, 8);

    private long _lastScanMs;
    private long _lastResolvedMs;
    private bool _prevToggleDown;
    private bool _prevOpenDown;
    private bool _disposed;
    private bool _inScan;

    // Active run tracking
    private bool _runActive;
    private string _runId = "";
    private int _episode = -1;
    private string _runCharacter = "UNKNOWN";
    private int _runAscension;
    private string _runSeed = "";
    private long _runStartTime;
    private RunHistory? _historyAtStart;
    private int _runLastAct = 1;
    private int _runLastFloor = 0;
    private int _runLastReloads = 0;
    private int _step;
    private int _autoSteps;
    private int _totalSteps;
    private int _combatSteps;
    private int _matchedSteps;
    private int _unmatchedSteps;
    private int _combatCounter;
    private int _prevAction = -1;
    private ulong _lastHash;

    private PendingDecision? _pending;
    private CombatTracker? _combat;
    private SelectionPrompt? _toggleBackPrompt;

    public RunContext? CurrentRunContext => _scanner.EnsureRunContext();

    public TraceLoop(
        Config cfg,
        string configPath,
        FrameSource frames,
        RunWriter writer,
        Node uiRoot,
        string? effectiveToggleKey = null,
        string? effectiveOpenKey = null)
    {
        _cfg = cfg;
        _configPath = configPath;
        _frames = frames;
        _writer = writer;
        _scanner = new Scanner(frames);
        _toggleBadgeKeyName = string.IsNullOrWhiteSpace(effectiveToggleKey) ? cfg.ToggleBadgeKey : effectiveToggleKey;
        _openFolderKeyName = string.IsNullOrWhiteSpace(effectiveOpenKey) ? cfg.OpenFolderKey : effectiveOpenKey;
        _badge = new StatusBadge(uiRoot, cfg.ShowBadge, _toggleBadgeKeyName, _openFolderKeyName);
        _toggleBadgeKey = ParseKey(_toggleBadgeKeyName, Key.F8);
        _openFolderKey = ParseKey(_openFolderKeyName, Key.F9);

        _writer.OnFileSaved = fileName =>
        {
            Callable.From(() =>
            {
                if (!_disposed)
                {
                    _badge.ShowToast(Labels.Chinese
                        ? $"已本地保存：{fileName}"
                        : $"Saved locally: {fileName}");
                }
            }).CallDeferred();
        };

        InputLog.OnInput = HandleLiveInput;
        RefreshBadge();
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (InputLog.OnInput == HandleLiveInput)
        {
            InputLog.OnInput = null;
        }
        try
        {
            if (_runActive)
            {
                RunManager? rm = null;
                RunState? run = null;
                Player? player = null;
                try
                {
                    rm = RunManager.Instance;
                    run = rm?.DebugOnlyGetState();
                    player = (run != null && run.Players.Count == 1) ? run.Players[0] : null;
                }
                catch { }
                FinalizePendingOnTransition(_clock.ElapsedMilliseconds, "app_exit");
                CloseActiveCombatIfAny(rm, run, player, forcedOutcome: "interrupted");
                FinalizeCurrentRun("EXIT", rm);
            }
        }
        catch { }
    }

    public void OnFrame()
    {
        if (_disposed) return;
        try
        {
            long nowMs = _clock.ElapsedMilliseconds;
            PollHotkeys();
            _badge.Tick(nowMs);

            if (!_cfg.Enabled)
            {
                return;
            }

            // Always resolve a completed CardSelect prompt promptly, even during Busy / animation frames.
            TryResolveCompletedCardSelect(nowMs);

            // Track incremental CardSelect clicks every frame so rapid multi-card selections are never missed.
            bool fastCardSelect = _pending != null && _pending.Kind == DecisionKind.CardSelect;
            if (!fastCardSelect && nowMs - _lastScanMs < _cfg.ScanIntervalMs)
            {
                return;
            }
            _lastScanMs = nowMs;

            Step(nowMs);
        }
        catch (Exception ex)
        {
            Log.Error("TraceLoop.OnFrame error: " + ex.Message);
        }
    }

    private void PollHotkeys()
    {
        bool toggle = Input.IsKeyPressed(_toggleBadgeKey);
        bool open = Input.IsKeyPressed(_openFolderKey);

        if (toggle && !_prevToggleDown)
        {
            _cfg.ShowBadge = !_cfg.ShowBadge;
            _cfg.Save(_configPath);
            _badge.SetVisible(_cfg.ShowBadge);
            RefreshBadge();
        }
        if (open && !_prevOpenDown)
        {
            OpenRunsFolder();
        }

        _prevToggleDown = toggle;
        _prevOpenDown = open;
    }

    private void OpenRunsFolder()
    {
        try
        {
            System.IO.Directory.CreateDirectory(_writer.RunsDir);
            Error err = OS.ShellOpen(_writer.RunsDir);
            Log.Info($"OpenRunsFolder ({_writer.RunsDir}) -> {err}");
            _badge.ShowToast(Labels.Chinese
                ? $"已打开本地录谱目录（零上传）"
                : $"Opened local runs folder (offline)");
        }
        catch (Exception ex)
        {
            Log.Warn("OpenRunsFolder failed: " + ex.Message);
        }
    }

    private void HandleLiveInput(SpireTrace.Game.InputEvent ev)
    {
        if (_disposed || !_cfg.Enabled || !_runActive) return;

        bool syncCaptured = false;
        if (_pending == null && !_inScan)
        {
            syncCaptured = TryCapturePendingBeforeInput();
        }

        if (_pending != null && _pending.Kind != DecisionKind.CardSelect)
        {
            int idx = InputLog.MatchOne(_pending.Actions, ev);
            if (idx < 0 && ev.Verb == Verb.PlayCard)
            {
                // Fallback for non-targeted cards if engine passes a non-null Target on an AoE/Self card.
                for (int i = 0; i < _pending.Actions.Count; i++)
                {
                    LegalAction a = _pending.Actions[i];
                    if (a.Verb == Verb.PlayCard && a.Target.IsNone && ReferenceEquals(a.Source.Object, ev.Source))
                    {
                        idx = i;
                        break;
                    }
                }
            }
            if (idx >= 0)
            {
                long baselineMs = syncCaptured && _lastResolvedMs > 0 ? _lastResolvedMs : _pending.ShownMs;
                long thinkMs = Math.Max(0L, ev.TimestampMs - baselineMs);
                EmitResolvedPending(idx, thinkMs, syncCaptured ? "input_live_sync" : "input_live", rawEvent: null);
                _lastScanMs = 0; // trigger immediate rescan once action settles
                return;
            }
        }
        else if (_pending == null && ev.Verb is Verb.PlayCard or Verb.UsePotion or Verb.DiscardPotion or Verb.EndTurn)
        {
            // Player queued a fast combat click during animation before the next stable Ask frame.
            // Log it explicitly instead of ever misaligning it with a later state.
            JsonObject q = new JsonObject
            {
                ["type"] = "queued_during_busy",
                ["t_utc"] = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
                ["combat_id"] = _combat?.CombatId ?? 0,
                ["verb"] = ev.Verb.ToString(),
                ["card_id"] = ev.Source is CardModel cm ? (cm.Id?.Entry ?? "") : null,
                ["slot_index"] = ev.Index,
            };
            _writer.Append(q);
            _lastScanMs = 0;
        }
    }

    private bool TryCapturePendingBeforeInput()
    {
        if (_inScan || _pending != null || !_runActive) return false;
        _inScan = true;
        try
        {
            RunManager? rm = RunManager.Instance;
            RunState? run = rm?.DebugOnlyGetState();
            Player? player = (run != null && run.Players.Count == 1) ? run.Players[0] : null;
            if (run == null || player == null) return false;

            ScanResult r = _scanner.Scan();
            if (r.State != ScanState.Ask || r.Decision.Kind == DecisionKind.CardSelect)
            {
                return false;
            }
            if (_scanner.Episode != _episode)
            {
                return false;
            }

            UpdateCombatLifecycle(rm, run, player);
            _runLastAct = run.CurrentActIndex + 1;
            _runLastFloor = run.TotalFloor;
            _runLastReloads = SnapshotBuilder.GetNumReloads(rm);

            int encodedStep = _step + 1;
            byte[] frame = _frames.Encode(r.Decision, _episode, encodedStep, _autoSteps);
            ulong hash = FrameSource.ContentHash(frame);
            if (hash == _lastHash)
            {
                return false;
            }
            _lastHash = hash;
            return OpenPendingFromScan(rm, run, player, r, frame, hash);
        }
        catch (Exception ex)
        {
            Log.Warn("TryCapturePendingBeforeInput failed: " + ex.Message);
            return false;
        }
        finally
        {
            _inScan = false;
        }
    }

    private void Step(long nowMs)
    {
        if (_inScan) return;
        _inScan = true;
        try
        {
            StepCore(nowMs);
        }
        finally
        {
            _inScan = false;
        }
    }

    private void StepCore(long nowMs)
    {
        RunManager? rm = RunManager.Instance;
        RunState? run = rm?.DebugOnlyGetState();
        Player? player = (run != null && run.Players.Count == 1) ? run.Players[0] : null;

        ScanResult r = _scanner.Scan();
        if (r.State == ScanState.NoRun)
        {
            if (_runActive)
            {
                if (run != null && player != null)
                {
                    _runLastAct = run.CurrentActIndex + 1;
                    _runLastFloor = run.TotalFloor;
                    _runLastReloads = SnapshotBuilder.GetNumReloads(rm);
                }
                string runOutcome = DetermineRunOutcome(rm, run);
                FinalizePendingOnTransition(nowMs, "run_ended");
                CloseActiveCombatIfAny(rm, run, player, forcedOutcome: MapRunOutcomeToCombatOutcome(runOutcome));
                FinalizeCurrentRun(runOutcome, rm);
            }
            RefreshBadge();
            return;
        }

        if (r.State == ScanState.Multiplayer)
        {
            if (_runActive)
            {
                FinalizePendingOnTransition(nowMs, "multiplayer");
                CloseActiveCombatIfAny(rm, run, player, forcedOutcome: "interrupted");
                FinalizeCurrentRun("multiplayer_skipped", rm);
            }
            _badge.SetStatus(Labels.Chinese
                ? "○ SpireTrace 仅录单人局（多人局已静默暂停）"
                : "○ SpireTrace singleplayer only (paused)");
            return;
        }

        // Start a new run recording when episode changes or run becomes active.
        if (run != null && player != null && (!_runActive || _scanner.Episode != _episode))
        {
            if (_runActive)
            {
                FinalizePendingOnTransition(nowMs, "new_run");
                CloseActiveCombatIfAny(rm, run, player, forcedOutcome: "interrupted");
                FinalizeCurrentRun("interrupted", rm);
            }
            BeginNewRun(_scanner.Episode, rm, run, player);
        }

        // Track combat transitions right after BeginNewRun so even resumed-in-combat runs emit combat_start first.
        UpdateCombatLifecycle(rm, run, player);

        if (run != null && player != null)
        {
            _runLastAct = run.CurrentActIndex + 1;
            _runLastFloor = run.TotalFloor;
            _runLastReloads = SnapshotBuilder.GetNumReloads(rm);
        }

        if (r.State == ScanState.Busy)
        {
            if (_pending == null)
            {
                // Previous action actually entered execution/animation; allow re-capturing identical hashes afterward.
                _lastHash = 0;
            }
            return;
        }

        if (r.State == ScanState.Auto)
        {
            if (!r.UiOnly) _autoSteps++;
            return;
        }

        // r.State == ScanState.Ask
        Decision d = r.Decision;
        if (run == null || player == null) return;

        // If a CardSelect prompt is currently pending and still the same prompt, check incremental pick/toggle-back.
        if (_pending != null && _pending.Kind == DecisionKind.CardSelect && _pending.Selection != null)
        {
            if (r.Selection != null && ReferenceEquals(r.Selection.Prompt, _pending.Selection.Prompt))
            {
                int[] curPicked = r.Selection.Context.OptionPicked;
                int incIdx = -1;
                int decCount = 0;
                int incCount = 0;
                for (int i = 0; i < curPicked.Length && i < _pending.PickedSnapshot.Length; i++)
                {
                    int diff = curPicked[i] - _pending.PickedSnapshot[i];
                    if (diff > 0) { incCount += diff; incIdx = i; }
                    else if (diff < 0) { decCount += -diff; }
                }

                if (incCount == 0 && decCount == 0)
                {
                    return; // unchanged card-select state
                }

                if (incCount == 1 && decCount == 0)
                {
                    int actIdx = FindPendingAction(Verb.SelectCard, incIdx);
                    long thinkMs = Math.Max(0L, InputLog.NowMs - _pending.ShownMs);
                    EmitResolvedPending(actIdx, thinkMs, actIdx >= 0 ? "card_select_step" : "card_select_unmatched", rawEvent: null);
                }
                else
                {
                    // Player toggled/deselected a card before confirming: preserve HadToggleBack on the fresh pending decision.
                    _toggleBackPrompt = _pending.Selection.Prompt;
                    _lastHash = 0;
                    _pending = null;
                }
            }
            else
            {
                // Prompt changed or closed: try resolving via Task completion.
                TryResolveCompletedCardSelect(nowMs);
                if (_pending != null)
                {
                    FinalizePendingOnTransition(nowMs, "prompt_replaced");
                }
            }
        }

        int encodedStep = _step + 1;
        byte[] frame = _frames.Encode(d, _episode, encodedStep, _autoSteps);
        ulong hash = FrameSource.ContentHash(frame);
        if (hash == _lastHash)
        {
            return;
        }
        _lastHash = hash;

        // If a previous non-CardSelect pending decision was not matched live, attempt fallback match from InputLog buffer.
        if (_pending != null)
        {
            int fallbackIdx = InputLog.MatchSince(_pending.Actions, _pending.OpenInputSeq, out long matchedTs);
            if (fallbackIdx >= 0)
            {
                long thinkMs = Math.Max(0L, matchedTs - _pending.ShownMs);
                EmitResolvedPending(fallbackIdx, thinkMs, "input_buffered", rawEvent: null);
            }
            else
            {
                FinalizePendingOnTransition(nowMs, "state_changed_unmatched");
            }
        }

        OpenPendingFromScan(rm, run, player, r, frame, hash);
    }

    private bool OpenPendingFromScan(RunManager? rm, RunState run, Player player, ScanResult r, byte[] frame, ulong hash)
    {
        Decision d = r.Decision;
        bool inCombat = CombatManager.Instance.IsInProgress && run.CurrentRoom is CombatRoom;
        CombatState? cs = inCombat ? ((CombatRoom)run.CurrentRoom!).CombatState : null;
        if (!inCombat && !_cfg.RecordMacroSteps)
        {
            return false;
        }

        _step++;
        _autoSteps = 0;

        List<string> labels = new List<string>(d.Actions.Count);
        for (int i = 0; i < d.Actions.Count; i++)
        {
            labels.Add(Labels.Of(d, i));
        }

        bool hadToggleBack = false;
        if (d.Kind == DecisionKind.CardSelect && r.Selection != null && ReferenceEquals(r.Selection.Prompt, _toggleBackPrompt))
        {
            hadToggleBack = true;
            _toggleBackPrompt = null;
        }

        int curReloads = SnapshotBuilder.GetNumReloads(rm);
        PendingDecision pending = new PendingDecision
        {
            Step = _step,
            Episode = _episode,
            CombatId = inCombat ? (_combat?.CombatId ?? 0) : 0,
            InCombat = inCombat,
            Kind = d.Kind,
            Act = run.CurrentActIndex + 1,
            Floor = run.TotalFloor,
            RoomType = SnapshotBuilder.SafeRoomType(run),
            EncounterId = SnapshotBuilder.SafeEncounterId(cs) ?? "",
            CombatRound = cs?.RoundNumber ?? 0,
            NumReloads = curReloads,
            ShownMs = InputLog.NowMs,
            OpenInputSeq = InputLog.Seq,
            PrevAction = _prevAction,
            FrameHash = hash,
            FrameBytes = frame.Length,
            FrameBase64 = _cfg.RecordBinaryFrames ? Convert.ToBase64String(frame) : null,
            Labels = labels,
            LegalActionsJson = SnapshotBuilder.BuildLegalActions(d, labels, run),
            CombatSnapshot = (inCombat && cs != null)
                ? SnapshotBuilder.BuildCombatSnapshot(run, cs, player, d, CurrentRunContext)
                : null,
            MacroSnapshot = !inCombat
                ? SnapshotBuilder.BuildMacroSnapshot(run, player, d)
                : null,
            Selection = d.Kind == DecisionKind.CardSelect ? r.Selection : null,
            PickedSnapshot = r.Selection != null ? (int[])r.Selection.Context.OptionPicked.Clone() : Array.Empty<int>(),
            HadToggleBack = hadToggleBack,
        };
        pending.Actions.AddRange(d.Actions);
        _pending = pending;

        RefreshBadge();
        return true;
    }

    private void TryResolveCompletedCardSelect(long nowMs)
    {
        if (_pending == null || _pending.Kind != DecisionKind.CardSelect || _pending.Selection == null)
        {
            return;
        }
        CardSelectBuilder sel = _pending.Selection;
        if (sel.Prompt.Task == null || !sel.Prompt.Task.IsCompleted)
        {
            return;
        }

        int actionIdx = -1;
        string source = "card_select_unmatched";
        if (sel.Prompt.Task.IsCompletedSuccessfully)
        {
            actionIdx = MatchCompletedCardSelect(sel, _pending.PickedSnapshot);
            source = actionIdx >= 0 ? "card_select_result" : "card_select_unmatched";
        }
        else
        {
            int cancelIdx = FindPendingAction(Verb.Cancel, -1);
            if (cancelIdx >= 0)
            {
                actionIdx = cancelIdx;
                source = "card_select_canceled";
            }
        }

        long thinkMs = Math.Max(0L, InputLog.NowMs - _pending.ShownMs);
        EmitResolvedPending(actionIdx, thinkMs, source, rawEvent: null);
        _lastScanMs = 0;
        _ = nowMs;
    }

    private int MatchCompletedCardSelect(CardSelectBuilder sel, int[] pickedBefore)
    {
        try
        {
            int before = 0;
            for (int i = 0; i < pickedBefore.Length; i++) before += pickedBefore[i];

            object? result = sel.Prompt.Task!.GetType().GetProperty("Result")?.GetValue(sel.Prompt.Task);
            List<CardModel> final = result switch
            {
                CardModel one => new List<CardModel> { one },
                IEnumerable<CardModel> many => new List<CardModel>(many),
                _ => new List<CardModel>(),
            };

            if (final.Count == 0)
            {
                int skip = FindPendingAction(Verb.Skip, -1);
                return skip >= 0 ? skip : FindPendingAction(Verb.Cancel, -1);
            }
            if (final.Count == before)
            {
                return FindPendingAction(Verb.ConfirmSelection, -1);
            }
            if (final.Count == before + 1)
            {
                foreach (CardModel c in final)
                {
                    int o = sel.OrdinalOf(c);
                    if (o >= 0 && o < pickedBefore.Length && pickedBefore[o] < CountOrdinal(final, sel, o))
                    {
                        return FindPendingAction(Verb.SelectCard, o);
                    }
                }
            }
            if (before == 0 && final.Count == 1)
            {
                int o = sel.OrdinalOf(final[0]);
                if (o >= 0) return FindPendingAction(Verb.SelectCard, o);
            }
        }
        catch (Exception ex)
        {
            Log.Warn("MatchCompletedCardSelect failed: " + ex.Message);
        }
        return -1;
    }

    private static int CountOrdinal(List<CardModel> cards, CardSelectBuilder sel, int ordinal)
    {
        int n = 0;
        for (int i = 0; i < cards.Count; i++)
        {
            if (sel.OrdinalOf(cards[i]) == ordinal) n++;
        }
        return n;
    }

    private int FindPendingAction(Verb verb, int sourceIndex)
    {
        if (_pending == null) return -1;
        for (int i = 0; i < _pending.Actions.Count; i++)
        {
            LegalAction a = _pending.Actions[i];
            if (a.Verb == verb && (sourceIndex < 0 || a.Source.Index == sourceIndex))
            {
                return i;
            }
        }
        return -1;
    }

    private void FinalizePendingOnTransition(long nowMs, string reason)
    {
        if (_pending == null) return;
        int idx = InputLog.MatchSince(_pending.Actions, _pending.OpenInputSeq, out long matchedTs);
        if (idx >= 0)
        {
            long thinkMs = Math.Max(0L, matchedTs - _pending.ShownMs);
            EmitResolvedPending(idx, thinkMs, "input_transition", rawEvent: null);
            return;
        }
        long elapsed = Math.Max(0L, InputLog.NowMs - _pending.ShownMs);
        EmitResolvedPending(-1, elapsed, reason, rawEvent: null);
        _ = nowMs;
    }

    private void EmitResolvedPending(int chosenIndex, long thinkMs, string matchSource, string? rawEvent)
    {
        PendingDecision? p = _pending;
        if (p == null) return;
        _pending = null;

        _totalSteps++;
        if (p.InCombat)
        {
            _combatSteps++;
            if (_combat != null && _combat.CombatId == p.CombatId)
            {
                _combat.Steps++;
                if (chosenIndex >= 0) _combat.MatchedSteps++;
            }
        }
        if (chosenIndex >= 0) _matchedSteps++;
        else _unmatchedSteps++;

        _prevAction = chosenIndex;
        _lastResolvedMs = InputLog.NowMs;

        string? chosenVerb = (chosenIndex >= 0 && chosenIndex < p.Actions.Count) ? p.Actions[chosenIndex].Verb.ToString() : null;
        string? chosenLabel = (chosenIndex >= 0 && chosenIndex < p.Labels.Count) ? p.Labels[chosenIndex] : null;

        JsonObject rec = new JsonObject
        {
            ["type"] = "decision",
            ["t_utc"] = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
            ["run_id"] = _runId,
            ["episode"] = p.Episode,
            ["step"] = p.Step,
            ["combat_id"] = p.CombatId,
            ["in_combat"] = p.InCombat,
            ["kind"] = p.Kind.ToString(),
            ["act"] = p.Act,
            ["floor"] = p.Floor,
            ["room_type"] = p.RoomType,
            ["encounter_id"] = p.EncounterId,
            ["combat_round"] = p.CombatRound,
            ["num_reloads"] = p.NumReloads,
            ["think_ms"] = thinkMs,
            ["n_legal"] = p.Actions.Count,
            ["prev_action"] = p.PrevAction,
            ["chosen_index"] = chosenIndex,
            ["chosen_verb"] = chosenVerb,
            ["chosen_label"] = chosenLabel,
            ["match_source"] = matchSource,
            ["had_toggle_back"] = p.HadToggleBack,
            ["obs_frame_hash"] = $"0x{p.FrameHash:X16}",
            ["obs_frame_bytes"] = p.FrameBytes,
            ["obs_frame_b64"] = p.FrameBase64,
            ["legal_actions"] = p.LegalActionsJson,
        };

        if (p.CombatSnapshot != null) rec["combat_snapshot"] = p.CombatSnapshot;
        if (p.MacroSnapshot != null) rec["macro_snapshot"] = p.MacroSnapshot;
        if (!string.IsNullOrEmpty(rawEvent)) rec["raw_event"] = rawEvent;

        _writer.Append(rec);
        RefreshBadge();
    }

    private void BeginNewRun(int episode, RunManager? rm, RunState run, Player player)
    {
        _episode = episode;
        _runActive = true;
        _runCharacter = SnapshotBuilder.SafeCharacter(player);
        _runAscension = run.AscensionLevel;
        _runSeed = SnapshotBuilder.SafeSeed(run);
        _runStartTime = SnapshotBuilder.GetRunStartTime(rm);
        _historyAtStart = rm?.History;
        _runLastAct = run.CurrentActIndex + 1;
        _runLastFloor = run.TotalFloor;
        _runLastReloads = SnapshotBuilder.GetNumReloads(rm);
        _step = 0;
        _autoSteps = 0;
        _totalSteps = 0;
        _combatSteps = 0;
        _matchedSteps = 0;
        _unmatchedSteps = 0;
        _combatCounter = 0;
        _prevAction = -1;
        _lastHash = 0;
        _lastResolvedMs = InputLog.NowMs;
        _pending = null;
        _combat = null;
        _toggleBackPrompt = null;
        InputLog.Events.Clear();

        string ts = DateTime.Now.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
        _runId = $"{ts}_{_runCharacter}_A{_runAscension}_{_sessionId}_ep{episode}";

        JsonObject startRec = SnapshotBuilder.BuildRunStart(_runId, _sessionId, episode, run, player, _frames, _runLastReloads, _runStartTime);
        _writer.StartRun(_runId, startRec);
        Log.Info($"BeginNewRun: {_runId} seed={_runSeed} start_time={_runStartTime} reloads={_runLastReloads}");
        RefreshBadge();
    }

    private void UpdateCombatLifecycle(RunManager? rm, RunState? run, Player? player)
    {
        if (!_runActive || run == null || player == null) return;

        bool inCombat = CombatManager.Instance.IsInProgress && run.CurrentRoom is CombatRoom;
        CombatState? cs = inCombat ? ((CombatRoom)run.CurrentRoom!).CombatState : null;

        if (inCombat && cs != null)
        {
            if (_combat == null)
            {
                StartCombatTracker(rm, run, cs, player);
            }
            else if (!ReferenceEquals(_combat.StateRef, cs))
            {
                CloseActiveCombatIfAny(rm, run, player, forcedOutcome: null);
                StartCombatTracker(rm, run, cs, player);
            }
            else
            {
                _combat.LastRound = Math.Max(_combat.LastRound, cs.RoundNumber);
                _combat.LastKnownHp = player.Creature?.CurrentHp ?? _combat.LastKnownHp;
                _combat.LastKnownMaxHp = player.Creature?.MaxHp ?? _combat.LastKnownMaxHp;
                _combat.LastKnownPotions = SnapshotBuilder.BuildPotionList(player);
            }
        }
        else if (_combat != null)
        {
            CloseActiveCombatIfAny(rm, run, player, forcedOutcome: null);
        }
    }

    private void StartCombatTracker(RunManager? rm, RunState run, CombatState cs, Player player)
    {
        _combatCounter++;
        JsonArray monsters = new JsonArray();
        foreach (var e in cs.Enemies)
        {
            monsters.Add(e.Monster?.Id?.Entry ?? "UNKNOWN");
        }
        int reloads = SnapshotBuilder.GetNumReloads(rm);
        int startHp = player.Creature?.CurrentHp ?? 0;
        int startMaxHp = player.Creature?.MaxHp ?? 0;
        JsonArray startPotions = SnapshotBuilder.BuildPotionList(player);
        _combat = new CombatTracker
        {
            CombatId = _combatCounter,
            StateRef = cs,
            Act = run.CurrentActIndex + 1,
            Floor = run.TotalFloor,
            RoomType = SnapshotBuilder.SafeRoomType(run),
            EncounterId = SnapshotBuilder.SafeEncounterId(cs) ?? "",
            MonsterIds = monsters,
            HpBefore = startHp,
            MaxHpBefore = startMaxHp,
            PotionsBefore = startPotions,
            LastKnownHp = startHp,
            LastKnownMaxHp = startMaxHp,
            LastKnownPotions = (JsonArray)startPotions.DeepClone(),
            ReloadsAtStart = reloads,
            LastRound = cs.RoundNumber,
        };

        _writer.Append(new JsonObject
        {
            ["type"] = "combat_start",
            ["t_utc"] = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
            ["run_id"] = _runId,
            ["combat_id"] = _combat.CombatId,
            ["act"] = _combat.Act,
            ["floor"] = _combat.Floor,
            ["room_type"] = _combat.RoomType,
            ["encounter_id"] = _combat.EncounterId,
            ["monster_ids"] = _combat.MonsterIds.DeepClone(),
            ["hp_before"] = _combat.HpBefore,
            ["max_hp_before"] = _combat.MaxHpBefore,
            ["potions_before"] = _combat.PotionsBefore.DeepClone(),
            ["num_reloads"] = reloads,
        });
    }

    private void CloseActiveCombatIfAny(RunManager? rm, RunState? run, Player? player, string? forcedOutcome)
    {
        CombatTracker? ct = _combat;
        if (ct == null) return;
        _combat = null;

        int reloadsNow = SnapshotBuilder.GetNumReloads(rm);
        bool hasPlayer = player?.Creature != null;
        int? hpAfter = hasPlayer ? player!.Creature.CurrentHp : null;
        int? maxHpAfter = hasPlayer ? player!.Creature.MaxHp : null;
        JsonArray? potionsAfter = hasPlayer ? SnapshotBuilder.BuildPotionList(player!) : null;

        string outcome;
        if (!string.IsNullOrEmpty(forcedOutcome))
        {
            outcome = NormalizeCombatOutcome(forcedOutcome);
        }
        else if ((hpAfter.HasValue && hpAfter.Value <= 0) || run?.IsGameOver == true)
        {
            RunHistory? hist = TryGetCurrentRunHistory(rm);
            outcome = (hist?.Win == true) ? "victory" : "defeat";
        }
        else
        {
            outcome = "victory";
        }

        // For interrupted/abandoned combats where the player exited mid-fight, never fabricate hp_after=0 or empty potions.
        bool finalizedMetricsAvailable = hasPlayer && outcome is "victory" or "defeat";
        int potionsBeforeCount = ct.PotionsBefore.Count;
        int? potionsNetDelta = finalizedMetricsAvailable && potionsAfter != null
            ? potionsAfter.Count - potionsBeforeCount
            : null;
        bool? survived = outcome switch
        {
            "victory" => true,
            "defeat" => false,
            _ => null,
        };

        JsonObject rec = new JsonObject
        {
            ["type"] = "combat_end",
            ["t_utc"] = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
            ["run_id"] = _runId,
            ["combat_id"] = ct.CombatId,
            ["act"] = ct.Act,
            ["floor"] = ct.Floor,
            ["room_type"] = ct.RoomType,
            ["encounter_id"] = ct.EncounterId,
            ["monster_ids"] = ct.MonsterIds.DeepClone(),
            ["outcome"] = outcome,
            ["survived"] = survived,
            ["turns_taken"] = ct.LastRound,
            ["hp_before"] = ct.HpBefore,
            ["hp_after"] = finalizedMetricsAvailable ? hpAfter : null,
            ["hp_delta"] = finalizedMetricsAvailable && hpAfter.HasValue ? hpAfter.Value - ct.HpBefore : null,
            ["max_hp_after"] = finalizedMetricsAvailable ? maxHpAfter : null,
            ["potions_before"] = ct.PotionsBefore.DeepClone(),
            ["potions_after"] = finalizedMetricsAvailable ? potionsAfter : null,
            ["potions_net_delta"] = potionsNetDelta,
            ["reloads_during_combat"] = Math.Max(0, reloadsNow - ct.ReloadsAtStart),
            ["combat_steps"] = ct.Steps,
            ["combat_matched"] = ct.MatchedSteps,
        };
        if (!finalizedMetricsAvailable)
        {
            rec["hp_last_seen"] = ct.LastKnownHp;
            rec["max_hp_last_seen"] = ct.LastKnownMaxHp;
            rec["potions_last_seen"] = ct.LastKnownPotions.DeepClone();
        }
        _writer.Append(rec);
    }

    private static string MapRunOutcomeToCombatOutcome(string runOutcome) =>
        NormalizeCombatOutcome(runOutcome);

    private static string NormalizeCombatOutcome(string raw) => raw.Trim().ToUpperInvariant() switch
    {
        "WIN" or "VICTORY" => "victory",
        "LOSS" or "DEFEAT" => "defeat",
        "ABANDON" or "ABANDONED" => "abandoned",
        _ => "interrupted",
    };

    private RunHistory? TryGetCurrentRunHistory(RunManager? rm)
    {
        if (rm == null) return null;
        bool ended = false;
        try
        {
            ended = rm.HasRunEnded || NOverlayStack.Instance?.Peek() is NGameOverScreen;
        }
        catch { }
        if (!ended) return null;

        RunHistory? hist = rm.History;
        if (hist == null || ReferenceEquals(hist, _historyAtStart)) return null;
        if (!string.IsNullOrEmpty(_runSeed) && !string.IsNullOrEmpty(hist.Seed)
            && !string.Equals(hist.Seed, _runSeed, StringComparison.Ordinal))
        {
            return null;
        }
        if (_runStartTime > 0 && hist.StartTime > 0 && hist.StartTime != _runStartTime)
        {
            return null;
        }
        return hist;
    }

    private string DetermineRunOutcome(RunManager? rm, RunState? run)
    {
        try
        {
            RunHistory? hist = TryGetCurrentRunHistory(rm);
            if (hist != null)
            {
                if (hist.Win) return "WIN";
                if (hist.WasAbandoned) return "ABANDON";
                return "LOSS";
            }
            if (rm?.IsAbandoned == true && (rm.HasRunEnded || run != null)) return "ABANDON";
            if (run?.IsGameOver == true) return "LOSS";
        }
        catch { }
        return "EXIT";
    }

    private void FinalizeCurrentRun(string outcome, RunManager? rm)
    {
        if (!_runActive) return;
        _runActive = false;

        string? killedBy = null;
        try
        {
            RunHistory? hist = TryGetCurrentRunHistory(rm);
            killedBy = hist?.KilledByEncounter?.Entry ?? hist?.KilledByEvent?.Entry;
        }
        catch { }

        JsonObject endRec = new JsonObject
        {
            ["type"] = "run_end",
            ["t_utc"] = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture),
            ["run_id"] = _runId,
            ["outcome"] = outcome,
            ["act_reached"] = _runLastAct,
            ["floor_reached"] = _runLastFloor,
            ["total_reloads"] = _runLastReloads,
            ["total_steps"] = _totalSteps,
            ["combat_steps"] = _combatSteps,
            ["matched_steps"] = _matchedSteps,
            ["unmatched_steps"] = _unmatchedSteps,
            ["combats_recorded"] = _combatCounter,
            ["killed_by"] = killedBy,
        };

        string ts = DateTime.Now.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
        string seedPart = string.IsNullOrEmpty(_runSeed) ? "NOSEED" : _runSeed;
        string finalStem = $"{ts}_{_runCharacter}_A{_runAscension}_F{_runLastFloor}_{outcome}_r{_runLastReloads}_{seedPart}";

        _writer.FinishRun(_runId, endRec, finalStem);
        Log.Info($"FinalizeCurrentRun: {finalStem} steps={_totalSteps} combat={_combatSteps} matched={_matchedSteps} unmatched={_unmatchedSteps}");

        _pending = null;
        _combat = null;
        _lastHash = 0;
        RefreshBadge();
    }

    private void RefreshBadge()
    {
        if (_disposed) return;
        if (!_runActive)
        {
            _badge.SetStatus(Labels.Chinese
                ? $"○ SpireTrace 本地录谱待机 · {_openFolderKeyName} 目录 · {_toggleBadgeKeyName} 隐藏"
                : $"○ SpireTrace idle (offline) · {_openFolderKeyName} folder · {_toggleBadgeKeyName} hide");
            return;
        }
        string reloadTag = _runLastReloads > 0 ? $" · SL={_runLastReloads}" : "";
        _badge.SetStatus(Labels.Chinese
            ? $"● SpireTrace 本地录谱中 · 战斗 {_combatSteps} 步 / 总 {_totalSteps} 步{reloadTag} · {_openFolderKeyName} 目录 · {_toggleBadgeKeyName} 隐藏"
            : $"● SpireTrace REC (offline) · combat {_combatSteps} / total {_totalSteps}{reloadTag} · {_openFolderKeyName} folder · {_toggleBadgeKeyName} hide");
    }

    private static Key ParseKey(string? name, Key fallback) =>
        !string.IsNullOrWhiteSpace(name) && Enum.TryParse(name, true, out Key k) ? k : fallback;
}
