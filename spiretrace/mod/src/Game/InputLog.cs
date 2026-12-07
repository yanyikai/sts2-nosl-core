using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Reflection;
using HarmonyLib;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;

namespace SpireTrace.Game;

/// <summary>One read-only input event of the local player as the game received it.</summary>
public struct InputEvent
{
    public long Seq;
    public long TimestampMs;
    public Verb Verb;
    public object? Source;
    public object? Target;
    public int Index;

    public override string ToString() => $"#{Seq} {Verb} {(Source?.GetType().Name ?? "-")} idx={Index}";
}

/// <summary>
/// Read-only Harmony prefix instrumentation capturing local player decisions across combat and macro UIs.
/// Never alters arguments, return values, RNG, or game state.
/// Fires <see cref="OnInput"/> synchronously on the main thread so TraceLoop can match actions at the exact
/// millisecond they are submitted (even for lethal plays or fast multi-card sequences).
/// </summary>
public static class InputLog
{
    private static readonly Stopwatch s_clock = Stopwatch.StartNew();

    public static readonly List<InputEvent> Events = new List<InputEvent>(16);
    public static long Seq { get; private set; }
    public static int PatchCount { get; private set; }
    public static long NowMs => s_clock.ElapsedMilliseconds;

    /// <summary>Optional synchronous callback invoked on the main thread when a local input arrives.</summary>
    public static Action<InputEvent>? OnInput;

    public static void Install(Harmony h)
    {
        PatchCount = 0;
        Patch(h, typeof(ActionQueueSynchronizer), nameof(ActionQueueSynchronizer.RequestEnqueue), nameof(PreEnqueue));
        Patch(h, typeof(MapSelectionSynchronizer), nameof(MapSelectionSynchronizer.OnLocalPlayerVotedFor), nameof(PreMapVote));
        Patch(h, typeof(EventSynchronizer), nameof(EventSynchronizer.ChooseLocalOption), nameof(PreEventOption));
        Patch(h, typeof(RestSiteSynchronizer), nameof(RestSiteSynchronizer.ChooseLocalOption), nameof(PreRestOption));
        Patch(h, typeof(MerchantSynchronizer), nameof(MerchantSynchronizer.PurchaseLocalEntry), nameof(PrePurchase));
        Patch(h, typeof(RewardsSetSynchronizer), nameof(RewardsSetSynchronizer.SelectLocalReward), nameof(PreReward));
        Patch(h, typeof(RewardsSetSynchronizer), nameof(RewardsSetSynchronizer.SkipLocalRewardsSet), nameof(PreProceed));
        Patch(h, typeof(TreasureRoomRelicSynchronizer), nameof(TreasureRoomRelicSynchronizer.PickRelicLocally), nameof(PreRelic));
        Patch(h, typeof(TreasureRoomRelicSynchronizer), nameof(TreasureRoomRelicSynchronizer.SkipRelicLocally), nameof(PreRelicSkip));
        Patch(h, typeof(RunManager), nameof(RunManager.Proceed), nameof(PreProceed));
        Patch(h, typeof(RunManager), nameof(RunManager.ProceedFromTerminalRewardsScreen), nameof(PreProceed));
        Patch(h, typeof(ActChangeSynchronizer), nameof(ActChangeSynchronizer.SetLocalPlayerReady), nameof(PreProceed));
        Patch(h, typeof(NCardRewardSelectionScreen), nameof(NCardRewardSelectionScreen.SelectCard), nameof(PreRewardCard));
        Patch(h, typeof(NCardRewardSelectionScreen), nameof(NCardRewardSelectionScreen.OnAlternateRewardSelected), nameof(PreRewardAlternative));
        Patch(h, typeof(NChooseABundleSelectionScreen), nameof(NChooseABundleSelectionScreen.ConfirmSelection), nameof(PreBundleConfirm));
        Patch(h, typeof(NChooseABundleSelectionScreen), nameof(NChooseABundleSelectionScreen.OnSkipButtonReleased), nameof(PreBundleSkip));
        Patch(h, typeof(CrystalSphereMinigame), nameof(CrystalSphereMinigame.CellClicked), nameof(PreCrystalCell));
        Patch(h, typeof(NTreasureRoom), nameof(NTreasureRoom.OnChestButtonReleased), nameof(PreOpenChest));
        Patch(h, typeof(NEventRoom), nameof(NEventRoom.OptionButtonClicked), nameof(PreEventOptionButton));
        Patch(h, typeof(NAbandonRunConfirmPopup), nameof(NAbandonRunConfirmPopup.OnNoButtonPressed), nameof(PreAbandonNo));
        Patch(h, typeof(NAbandonRunConfirmPopup), nameof(NAbandonRunConfirmPopup.OnYesButtonPressed), nameof(PreAbandonYes));
    }

    private static void Patch(Harmony h, Type type, string method, string prefix)
    {
        try
        {
            MethodInfo? target = AccessTools.Method(type, method);
            if (target == null)
            {
                Log.Warn($"InputLog skipped missing target {type.Name}.{method}");
                return;
            }
            h.Patch(target, prefix: new HarmonyMethod(typeof(InputLog).GetMethod(prefix, BindingFlags.NonPublic | BindingFlags.Static)));
            PatchCount++;
        }
        catch (Exception e)
        {
            Log.Warn($"InputLog patch {type.Name}.{method} failed: {e.Message}");
        }
    }

    private static void Add(Verb verb, object? source, object? target = null, int index = -1)
    {
        InputEvent ev = new InputEvent
        {
            Seq = ++Seq,
            TimestampMs = NowMs,
            Verb = verb,
            Source = source,
            Target = target,
            Index = index,
        };
        if (Events.Count >= 64)
        {
            Events.RemoveAt(0);
        }
        Events.Add(ev);
        try
        {
            OnInput?.Invoke(ev);
        }
        catch (Exception ex)
        {
            Log.Error("InputLog.OnInput callback failed: " + ex.Message);
        }
    }

    private static void PreEnqueue(GameAction action)
    {
        switch (action)
        {
            case PlayCardAction pc:
                Add(Verb.PlayCard, pc.NetCombatCard.ToCardModel(), pc.Target);
                break;
            case UsePotionAction up:
                Add(Verb.UsePotion, up.Player, up.Player?.Creature?.CombatState?.GetCreature(up.TargetId), (int)up.PotionIndex);
                break;
            case DiscardPotionGameAction dp:
                Add(Verb.DiscardPotion, dp._player, null, (int)dp._potionSlotIndex);
                break;
            case EndPlayerTurnAction:
                Add(Verb.EndTurn, null);
                break;
        }
    }

    private static void PreMapVote(MapCoord coord) => Add(Verb.Travel, null, null, coord.row * 64 + coord.col);
    private static void PreEventOption(int index) => Add(Verb.ChooseOption, typeof(EventOption), null, index);
    private static void PreRestOption(int index) => Add(Verb.ChooseOption, typeof(MegaCrit.Sts2.Core.Entities.RestSite.RestSiteOption), null, index);
    private static void PrePurchase(MerchantEntry entry) => Add(Verb.ChooseOption, entry);
    private static void PreReward(Reward reward) => Add(Verb.ChooseOption, reward);
    private static void PreRelic(int? index) => Add(index.HasValue ? Verb.ChooseOption : Verb.Skip, typeof(RelicModel), null, index ?? -1);
    private static void PreRelicSkip() => Add(Verb.Skip, typeof(RelicModel));
    private static void PreProceed() => Add(Verb.Proceed, null);
    private static void PreRewardCard(NCardHolder cardHolder) => Add(Verb.PickOfferCard, cardHolder?.CardNode?.Model);

    private static void PreRewardAlternative(NCardRewardSelectionScreen __instance, int index) =>
        Add(Verb.ChooseOption, index >= 0 && index < __instance._extraOptions.Count ? __instance._extraOptions[index] : null);

    private static void PreBundleConfirm(NChooseABundleSelectionScreen __instance)
    {
        if (__instance._selectedBundle?.Bundle != null)
        {
            Add(Verb.ChooseOption, __instance._selectedBundle.Bundle);
        }
    }

    private static void PreBundleSkip() => Add(Verb.Skip, null);

    private static void PreCrystalCell(CrystalSphereMinigame __instance, CrystalSphereCell clickedCell)
    {
        if (clickedCell != null)
        {
            Add(Verb.CrystalClick, clickedCell, null, (int)__instance.CrystalSphereTool);
        }
    }

    private static void PreOpenChest() => Add(Verb.OpenChest, null);

    private static void PreEventOptionButton(NEventRoom __instance, EventOption option, int index)
    {
        if (option == null || option.IsLocked || !option.IsProceed || __instance._event == null || __instance._event.IsFinished)
        {
            return;
        }
        Add(Verb.ChooseOption, option, null, index);
    }

    private static void PreAbandonNo(NAbandonRunConfirmPopup __instance)
    {
        if (__instance._mainMenuNode == null)
        {
            Add(Verb.ChooseOption, typeof(ConfirmContext), null, 0);
        }
    }

    private static void PreAbandonYes(NAbandonRunConfirmPopup __instance)
    {
        if (__instance._mainMenuNode == null)
        {
            Add(Verb.ChooseOption, typeof(ConfirmContext), null, 1);
        }
    }

    /// <summary>Matches a single input event against the canonical legal-action list.</summary>
    public static int MatchOne(IReadOnlyList<LegalAction> actions, InputEvent e)
    {
        for (int i = 0; i < actions.Count; i++)
        {
            LegalAction a = actions[i];
            if (a.Verb != e.Verb)
            {
                continue;
            }
            bool ok = e.Verb switch
            {
                Verb.PlayCard => ReferenceEquals(a.Source.Object, e.Source) && (a.Target.IsNone ? e.Target == null : ReferenceEquals(a.Target.Object, e.Target)),
                Verb.UsePotion => a.Source.Index == e.Index && (a.Target.IsNone || ReferenceEquals(a.Target.Object, e.Target)),
                Verb.DiscardPotion => a.Source.Index == e.Index,
                Verb.EndTurn or Verb.Proceed or Verb.OpenChest => true,
                Verb.Travel => a.Source.Index == e.Index,
                Verb.PickOfferCard => ReferenceEquals(a.Source.Object, e.Source),
                Verb.Skip => true,
                Verb.CrystalClick => ReferenceEquals(a.Source.Object, e.Source) && a.Aux == e.Index,
                Verb.ChooseOption => e.Source is Type t
                    ? (t == typeof(ConfirmContext)
                        ? a.Source.Kind == RefKind.ConfirmChoice && a.Source.Index == e.Index
                        : a.Source.Object != null && t.IsInstanceOfType(a.Source.Object) && a.Source.Index == e.Index)
                    : ReferenceEquals(a.Source.Object, e.Source),
                _ => false,
            };
            if (ok)
            {
                return i;
            }
        }
        return -1;
    }

    /// <summary>Matches buffered events after <paramref name="afterSeq"/> against the canonical action list.</summary>
    public static int MatchSince(IReadOnlyList<LegalAction> actions, long afterSeq, out long matchedTimestampMs)
    {
        matchedTimestampMs = 0;
        for (int i = 0; i < Events.Count; i++)
        {
            InputEvent e = Events[i];
            if (e.Seq <= afterSeq)
            {
                continue;
            }
            int k = MatchOne(actions, e);
            if (k >= 0)
            {
                matchedTimestampMs = e.TimestampMs;
                return k;
            }
        }
        return -1;
    }
}
