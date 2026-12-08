using System;
using System.Collections.Generic;
using System.Linq;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events.Custom.CrystalSphere;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.Capstones;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.GameOverScreen;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireLens.Game;
using SpireHost.Driver;

namespace SpireLens.Decisions;

public enum ScanState
{
    /// <summary>No run, game over, main menu.</summary>
    NoRun,

    /// <summary>A run with more than one player: not supported.</summary>
    Multiplayer,

    /// <summary>The game is busy (animation, enemy turn, room change, an action executing): no decision point.</summary>
    Busy,

    /// <summary>A decision point the host would advance without asking the policy (one action, or a gold reward).</summary>
    Auto,

    /// <summary>A decision point the policy is asked at.</summary>
    Ask,
}

public sealed class ScanResult
{
    public ScanState State;
    public string Note = "";
    public Decision Decision = null!;

    /// <summary>Auto: the index of the action the host applies.</summary>
    public int AutoIndex = -1;

    public CardSelectBuilder? Selection;

    /// <summary>Auto: a click the real UI needs and the host does not have (it is not counted as a host auto step).</summary>
    public bool UiOnly;
}

/// <summary>
/// Finds the decision point the real client is at and builds the host's Decision for it (single seat), in the host's
/// priority order (DRIVER-API.md 5.2): an open selection prompt first, then the map, the reward screen, the combat,
/// the room. The central rules of RunDriver.Ask are applied (frame extensions, abandon filter, canonical sort, auto
/// gold, auto single). Main thread only.
/// </summary>
public sealed class Scanner
{
    internal static bool IsCoveringNonCombatUiOpen()
    {
        if (NCapstoneContainer.Instance?.InUse == true) return true;
        if ((NOverlayStack.Instance?.ScreenCount ?? 0) > 0) return true;
        if (NMapScreen.Instance?.IsOpen == true) return true;
        if (NModalContainer.Instance?.OpenModal != null) return true;
        NGame? ng = NGame.Instance;
        if (ng != null && GodotObject.IsInstanceValid(ng))
        {
            if (ng.FeedbackScreen is CanvasItem fb && GodotObject.IsInstanceValid(fb) && fb.IsVisibleInTree()) return true;
            if (ng.InspectCardScreen is CanvasItem ic && GodotObject.IsInstanceValid(ic) && ic.IsVisibleInTree()) return true;
            if (ng.InspectRelicScreen is CanvasItem ir && GodotObject.IsInstanceValid(ir) && ir.IsVisibleInTree()) return true;
        }
        return false;
    }

    private readonly Decision _d = new Decision();
    private readonly MapContext _map = new MapContext();
    private readonly CombatContext _combat = new CombatContext();
    private readonly RewardContext _reward = new RewardContext();
    private readonly CardRewardContext _cardReward = new CardRewardContext();
    private readonly List<CardRewardAlternative> _exposed = new List<CardRewardAlternative>(4);
    private readonly ShopContext _shop = new ShopContext();
    private readonly RestContext _rest = new RestContext();
    private readonly TreasureContext _treasure = new TreasureContext();
    private readonly EventContext _event = new EventContext();
    private readonly CrystalContext _crystal = new CrystalContext();
    private readonly BundleContext _bundle = new BundleContext();
    private readonly ConfirmContext _confirm = new ConfirmContext();
    private readonly ScanResult _result = new ScanResult();
    private readonly SpireLens.Advisor.FrameSource _frames;

    private CardSelectBuilder? _selection;
    private RunState? _run;

    public RunContext? Context { get; private set; }

    public readonly EpisodeCounters Counters = new EpisodeCounters();

    /// <summary>Changes whenever a new run is attached (the frame header's episode id).</summary>
    public int Episode { get; private set; }

    public Scanner(SpireLens.Advisor.FrameSource frames)
    {
        _frames = frames;
        _result.Decision = _d;
    }

    public RunContext? EnsureRunContext()
    {
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        if (run == null)
        {
            return null;
        }
        if (!ReferenceEquals(run, _run))
        {
            _run = run;
            Context = new RunContext(run, Counters);
            Episode++;
            _selection = null;
            SelectionCapture.Clear();
            DrawKnowledgeTracker.ResetTransientState();
        }
        return Context;
    }

    public ScanResult Scan()
    {
        ScanResult r = _result;
        r.AutoIndex = -1;
        r.Selection = null;
        r.UiOnly = false;
        r.Note = "";
        RunManager rm = RunManager.Instance;
        RunState? run = rm.DebugOnlyGetState();
        if (run == null || NRun.Instance == null)
        {
            if (run == null)
            {
                _run = null;
                Context = null;
            }
            else
            {
                EnsureRunContext();
            }
            r.State = ScanState.NoRun;
            return r;
        }
        EnsureRunContext();
        if (run.Players.Count != 1)
        {
            r.State = ScanState.Multiplayer;
            return r;
        }
        if (rm.HasRunEnded || NOverlayStack.Instance?.Peek() is NGameOverScreen)
        {
            r.State = ScanState.NoRun;
            r.Note = "game over";
            return r;
        }
        if (run.IsGameOver)
        {
            // Guard against transient HP==0 frames during Fairy in a Bottle / Lizard Tail revivals.
            r.State = ScanState.Busy;
            r.Note = "reviving";
            return r;
        }
        Player me = run.Players[0];
        r.State = ScanState.Busy;
        if (rm.IsChangingRooms || (NMapScreen.Instance?.IsTraveling ?? false))
        {
            r.Note = "room change";
            return r;
        }
        NGame? ng = NGame.Instance;
        if (ng != null && GodotObject.IsInstanceValid(ng))
        {
            if ((ng.FeedbackScreen is CanvasItem fb && GodotObject.IsInstanceValid(fb) && fb.IsVisibleInTree())
                || (ng.InspectCardScreen is CanvasItem ic && GodotObject.IsInstanceValid(ic) && ic.IsVisibleInTree())
                || (ng.InspectRelicScreen is CanvasItem ir && GodotObject.IsInstanceValid(ir) && ir.IsVisibleInTree()))
            {
                r.Note = "overlay";
                return r;
            }
        }
        bool built;
        var openModal = NModalContainer.Instance?.OpenModal;
        if (openModal != null)
        {
            if (openModal is NAbandonRunConfirmPopup abandon
                && GodotObject.IsInstanceValid(abandon)
                && abandon._mainMenuNode == null
                && abandon._verticalPopup != null
                && GodotObject.IsInstanceValid(abandon._verticalPopup)
                && NCapstoneContainer.Instance?.InUse != true
                && !rm.IsPaused)
            {
                WinHistory.Fill(run, Counters);
                EventModel? activeEvent = run.CurrentRoom is EventRoom ? rm.EventSynchronizer.GetEventForPlayer(me) : null;
                _confirm.Key = ConfirmKeys.AbandonRun;
                _confirm.SourceModel = activeEvent;
                _d.Reset(DecisionKind.Confirm, null, actingSeat: 0, context: _confirm);
                _d.Add(Verb.ChooseOption, 0, GameRef.OfConfirm(false));
                _d.Add(Verb.ChooseOption, 0, GameRef.OfConfirm(true), flags: ActionFlags.Abandon);
                built = true;
            }
            else
            {
                r.Note = "popup";
                return r;
            }
        }
        else
        {
            if (NCapstoneContainer.Instance?.InUse == true || rm.IsPaused)
            {
                r.Note = "paused";
                return r;
            }
            WinHistory.Fill(run, Counters);
            built = BuildDecision(rm, run, me, r);
        }
        if (!built)
        {
            return r;
        }
        Decision d = _d;
        d.Episode = Context!;
        if (d.Kind is DecisionKind.Map or DecisionKind.Shop or DecisionKind.Rest or DecisionKind.Event or DecisionKind.Reward or DecisionKind.Treasure)
        {
            RoomDecisions.ExtendPotions(run, me, d);
        }
        d.Seal(allowAbandon: false);
        if (d.Actions.Count == 0)
        {
            r.Note = "no legal action";
            return r;
        }
        for (int i = 0; i < d.Actions.Count; i++)
        {
            if ((d.Actions[i].Flags & ActionFlags.AutoGold) != 0)
            {
                r.State = ScanState.Auto;
                r.AutoIndex = i;
                return r;
            }
        }
        if (d.Actions.Count == 1)
        {
            r.State = ScanState.Auto;
            r.AutoIndex = 0;
            r.UiOnly |= d.Kind == DecisionKind.CardSelect && _selection != null && _selection.UiConfirmOnly;
            r.Selection = d.Kind == DecisionKind.CardSelect ? _selection : null;
            return r;
        }
        r.State = ScanState.Ask;
        r.Selection = d.Kind == DecisionKind.CardSelect ? _selection : null;
        return r;
    }

    private static bool Quiet(RunManager rm)
    {
        return !rm.ActionExecutor.IsRunning && rm.ActionExecutor.CurrentlyRunningAction == null && rm.ActionQueueSet.IsEmpty;
    }

    private bool BuildDecision(RunManager rm, RunState run, Player me, ScanResult r)
    {
        IOverlayScreen? top = NOverlayStack.Instance?.Peek();

        // P1: a selection prompt the game is waiting for (CARD_SELECT), or a nested selection screen.
        SelectionPrompt? prompt = SelectionCapture.Top();
        if (prompt != null)
        {
            if (!ReferenceEquals(prompt.Player, me))
            {
                r.Note = "prompt of another player";
                return false;
            }
            IReadOnlyCollection<CardModel>? selected = OpenSelection(prompt, top);
            if (selected == null)
            {
                r.Note = "selection screen opening";
                return false;
            }
            if (prompt.Kind == CardSelectKind.ChooseACard && top is NChooseACardSelectionScreen choose)
            {
                ulong nowTicks = Time.GetTicksMsec();
                if (choose._screenComplete || choose._openedTicks == 0 || nowTicks < choose._openedTicks || nowTicks - choose._openedTicks <= 350)
                {
                    r.Note = "card select";
                    return false;
                }
            }
            if (_selection == null || !ReferenceEquals(_selection.Prompt, prompt))
            {
                _selection = new CardSelectBuilder(prompt, Context!, _frames.ClassProvider, 0);
            }
            _selection.Build(_d, selected, 0);
            return true;
        }
        _selection = null;
        switch (top)
        {
            case NCardRewardSelectionScreen crs:
                return CardRewardDecision(crs, top, r);
            case NChooseABundleSelectionScreen bs:
                RoomDecisions.Bundle(me, bs._bundles, bs._canSkip, _bundle, _d);
                return true;
            case NCrystalSphereScreen cs when cs._entity.DivinationCount > 0:
                if (!Quiet(rm))
                {
                    r.Note = "crystal sphere";
                    return false;
                }
                RoomDecisions.Crystal(cs._entity, _crystal, _d);
                return true;
        }

        // the map (it opens on top of a finished terminal reward screen, or read-only as a preview during combat/rooms)
        NMapScreen? map = NMapScreen.Instance;
        if (map != null && map.IsOpen)
        {
            if (!map.IsTravelEnabled)
            {
                r.Note = "map preview";
                return false;
            }
            if (!Quiet(rm))
            {
                r.Note = "busy";
                return false;
            }
            return RoomDecisions.Map(run, _map, _d);
        }

        if (top is NRewardsScreen rw)
        {
            RewardsSet set = rw._rewardsSet;
            bool completed = rm.RewardsSetSynchronizer.IsRewardsSetCompleted(set);
            if ((completed && !rw._isTerminal) || !Quiet(rm))
            {
                r.Note = "rewards";
                return false;
            }
            _reward.Set = set;
            _reward.Terminal = rw._isTerminal;
            RoomDecisions.Reward(run, set, _reward, _d);
            return true;
        }

        // Unknown overlay screen (or finished Crystal Sphere still animating before Proceed enables):
        // do NOT fall through to P2/P3 behind the overlay.
        if (top is NCrystalSphereScreen csDone)
        {
            if (csDone._proceedButton == null || !GodotObject.IsInstanceValid(csDone._proceedButton) || !csDone._proceedButton.IsEnabled)
            {
                r.Note = "crystal sphere";
                return false;
            }
        }
        else if (top != null)
        {
            r.Note = "overlay";
            return false;
        }

        // P2: combat
        CombatManager cm = CombatManager.Instance;
        if (cm.IsInProgress)
        {
            NotReady why = CombatDecision.Enumerate(cm, rm, me, _combat, _d.Reset(DecisionKind.Combat, null, actingSeat: 0, context: _combat));
            if (why != NotReady.Ready)
            {
                r.Note = why.ToString();
                return false;
            }
            NPlayerHand? hand = NPlayerHand.Instance;
            if (hand != null && hand.IsInCardSelection)
            {
                r.Note = "hand selection";
                return false;
            }
            return true;
        }

        // P3: the room
        if (!Quiet(rm))
        {
            r.Note = "busy";
            return false;
        }
        NRun nrun = NRun.Instance!;
        NEventRoom? ev = nrun.EventRoom;
        if (ev != null && run.CurrentRoom is EventRoom)
        {
            EventModel model = rm.EventSynchronizer.GetEventForPlayer(me);
            if (rm.EventSynchronizer._pendingOptionTasks.Exists(t => !t.IsCompleted))
            {
                r.Note = "event option running";
                return false;
            }
            if (model is FakeMerchant fm && !fm.StartedFight)
            {
                RoomDecisions.FakeMerchantShop(fm, _shop, _d);
                return true;
            }
            if (ev.CustomEventNode == null && ev.Layout != null && !ev.Layout.OptionButtons.Any())
            {
                r.Note = "event loading";
                return false;
            }
            return RoomDecisions.Event(model, me, _event, _d);
        }
        NRestSiteRoom? rest = nrun.RestSiteRoom;
        if (rest != null && run.CurrentRoom is RestSiteRoom)
        {
            if (rest._roomExiting)
            {
                r.Note = "rest";
                return false;
            }
            List<NRestSiteButton> restButtons = FindNodes<NRestSiteButton>(rest);
            if (restButtons.Exists(b => GodotObject.IsInstanceValid(b) && !b.IsQueuedForDeletion() && b._executingOption))
            {
                r.Note = "rest";
                return false;
            }
            if (!RoomDecisions.Rest(run, me, _rest, _d))
            {
                r.Note = "rest";
                return false;
            }
            bool anyEnabled = false;
            for (int i = 0; i < _d.Actions.Count; i++)
            {
                LegalAction act = _d.Actions[i];
                if (act.Verb == Verb.Proceed)
                {
                    if (rest.ProceedButton != null && GodotObject.IsInstanceValid(rest.ProceedButton) && rest.ProceedButton.IsEnabled)
                    {
                        anyEnabled = true;
                        break;
                    }
                }
                else if (act.Verb == Verb.ChooseOption)
                {
                    if (restButtons.Exists(b => GodotObject.IsInstanceValid(b) && !b.IsQueuedForDeletion() && b.IsEnabled && ReferenceEquals(b.Option, act.Source.RestOption)))
                    {
                        anyEnabled = true;
                        break;
                    }
                }
            }
            if (!anyEnabled)
            {
                r.Note = "rest";
                return false;
            }
            return true;
        }
        NMerchantRoom? merchant = nrun.MerchantRoom;
        if (merchant != null && run.CurrentRoom is MerchantRoom)
        {
            string? wait = RoomDecisions.Shop(me, run, rm.MerchantSynchronizer.GetInventoryFor(me), _shop, _d);
            if (wait != null)
            {
                r.Note = wait;
                return false;
            }
            return true;
        }
        NTreasureRoom? treasure = nrun.TreasureRoom;
        if (treasure != null && run.CurrentRoom is TreasureRoom troom)
        {
            return TreasureDecision(rm, treasure, troom, r);
        }
        r.Note = "no decision";
        return false;
    }

    private bool CardRewardDecision(NCardRewardSelectionScreen screen, IOverlayScreen top, ScanResult r)
    {
        if (screen._completionSource == null || screen._completionSource.Task.IsCompleted)
        {
            r.Note = "card reward";
            return false;
        }
        CardReward? reward = null;
        if (NOverlayStack.Instance!._overlays is { } overlays)
        {
            foreach (IOverlayScreen o in overlays)
            {
                if (o is NRewardsScreen rs)
                {
                    foreach (Reward x in rs._rewardsSet.Rewards)
                    {
                        if (x is CardReward cr && ReferenceEquals(cr._currentlyShownScreen, screen))
                        {
                            reward = cr;
                        }
                    }
                }
            }
        }
        if (reward == null && (screen._options == null || screen._options.Count == 0))
        {
            r.Note = "card reward without options";
            return false;
        }
        RoomDecisions.CardReward(reward, screen._options!, screen._extraOptions, _cardReward, _exposed, _d);
        return true;
    }

    private bool TreasureDecision(RunManager rm, NTreasureRoom node, TreasureRoom room, ScanResult r)
    {
        IReadOnlyList<RelicModel>? relics = rm.TreasureRoomRelicSynchronizer.CurrentRelics;
        if (node._isRelicCollectionOpen)
        {
            if (relics == null || relics.Count == 0)
            {
                r.Note = "relic picking";
                return false;
            }
            RoomDecisions.Treasure(room, TreasurePhase.Relic, relics, false, _treasure, _d);
            return true;
        }
        if (node._proceedButtonState == NTreasureRoom.ProceedButtonState.Proceed)
        {
            RoomDecisions.Treasure(room, TreasurePhase.Relic, Array.Empty<RelicModel>(), true, _treasure, _d);
            return true;
        }
        if (node._chestButton.IsEnabled)
        {
            RoomDecisions.Treasure(room, TreasurePhase.Chest, Array.Empty<RelicModel>(), false, _treasure, _d);
            return true;
        }
        r.Note = "chest opening";
        return false;
    }

    /// <summary>
    /// The current selection of the screen that shows this prompt, or null while that screen is not open yet
    /// (hand prompts: NPlayerHand in selection mode; the others: their overlay on top of the stack).
    /// </summary>
    private static IReadOnlyCollection<CardModel>? OpenSelection(SelectionPrompt p, IOverlayScreen? top)
    {
        switch (p.Kind)
        {
            case CardSelectKind.Hand:
            case CardSelectKind.HandDiscard:
            case CardSelectKind.HandUpgrade:
            {
                NPlayerHand? hand = NPlayerHand.Instance;
                return hand != null && hand.IsInCardSelection ? hand._selectedCards : null;
            }
            case CardSelectKind.ChooseACard:
                return top is NChooseACardSelectionScreen ? Array.Empty<CardModel>() : null;
            default:
                return top switch
                {
                    NSimpleCardSelectScreen s => s._selectedCards,
                    NCombatPileCardSelectScreen s => s._selectedCards,
                    NDeckUpgradeSelectScreen s => s._selectedCards,
                    NDeckTransformSelectScreen s => s._selectedCards,
                    NDeckEnchantSelectScreen s => s._selectedCards,
                    NDeckCardSelectScreen s => s._selectedCards,
                    _ => null,
                };
        }
    }

    private static List<T> FindNodes<T>(Node root) where T : Node
    {
        List<T> found = new List<T>();
        Stack<Node> stack = new Stack<Node>();
        stack.Push(root);
        while (stack.Count > 0)
        {
            Node cur = stack.Pop();
            if (cur is T match) found.Add(match);
            int n = cur.GetChildCount();
            for (int i = n - 1; i >= 0; i--)
            {
                stack.Push(cur.GetChild(i));
            }
        }
        return found;
    }
}
