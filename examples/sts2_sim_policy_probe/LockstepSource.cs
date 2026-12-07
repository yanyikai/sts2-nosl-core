using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Merchant;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Entities.Potions;
using Sts2Sim.Core.Events;
using Sts2Sim.Core.Map;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Rewards;
using Sts2Sim.Core.Runs;

sealed record BeltAction(int Slot, object[] Key, Func<Task> Execute);
sealed class BeltChoice(Func<Task> execute) : Exception
{
    public Func<Task> Execute { get; } = execute;
}

sealed partial class PolicyBridge
{
    // Locked popups such as nested card selection and the card-reward picker
    // do not offer the global inventory actions on the original host.
    List<BeltAction> BeltActions(string screen, int offset)
    {
        var extra = new List<BeltAction>();
        if (!Player.CanUseOrRemovePotions || Player.Creature.IsDead || screen is not
            ("Combat" or "MapPoint" or "Event" or "LockstepEventExit" or "Shop" or "LockstepFakeMerchant" or "RestSite" or "Treasure" or "LockstepRewardList"))
            return extra;
        for (int i = 0; i < Player.PotionSlots.Count; ++i)
        {
            var potion = Player.PotionSlots[i];
            if (potion == null) continue;
            extra.Add(new(offset+extra.Count, ["discard_potion", i], () => PotionCmd.Discard(potion)));
            // The custom event already exposes its own native FoulPotion interaction.
            if (screen == "LockstepFakeMerchant" && potion is Sts2Sim.Core.Models.Potions.FoulPotion) continue;
            bool canUsePotion = potion.PassesCustomUsabilityCheck ||
                (screen == "MapPoint" && foulPotionTargetOnMap && potion is Sts2Sim.Core.Models.Potions.FoulPotion);
            // A combat room can retain its state while the post-combat reward list is open.
            if (screen == "Combat" || Player.Creature.CombatState is CombatState { Engine.IsInProgress: true }
                || potion.Usage != PotionUsage.AnyTime || !canUsePotion) continue;
            bool self = potion.TargetType == TargetType.Self;
            if (self || potion.TargetType == TargetType.AnyPlayer || potion.TargetType == TargetType.TargetedNoCreature)
            {
                var executionTarget = potion.TargetType == TargetType.TargetedNoCreature ? null : Player.Creature;
                bool deferredMapFoul = screen == "MapPoint" && !potion.PassesCustomUsabilityCheck && foulPotionTargetOnMap
                    && potion is Sts2Sim.Core.Models.Potions.FoulPotion;
                extra.Add(new(offset+extra.Count, ["potion", i, self ? "ally" : "none", self ? 0 : -1],
                    deferredMapFoul
                        ? () => throw new NotSupportedException("Throwing FoulPotion on MapPoint after room exit is not supported.")
                        : () => PotionCmd.Use(potion, Player, executionTarget)));
            }
        }
        return extra;
    }
}

// The independent potion action resolves on live engine objects before any list
// is rebuilt. A purchase that becomes affordable or a newly empty belt slot is
// therefore represented by a fresh callback, not yesterday's legal slots.
sealed partial class LockstepSource(PolicyBridge bridge) : IRunDecisionSource
{
    static async Task<T> Ask<T>(Func<Task<T>> choose)
    {
        while (true)
        {
            try { return await choose(); }
            catch (BeltChoice action) { await action.Execute(); }
        }
    }
    public Task<CombatDecision> ChooseCombatActionAsync(CombatState state) => Ask(() => bridge.ChooseCombatActionAsync(state));
    public Task<MapPoint> ChooseMapPointAsync(IReadOnlyList<MapPoint> points) => Ask(() => bridge.ChooseMapPointAsync(points));
    public Task<MapPoint> ChooseActStartMapPointAsync(MapPoint start) => Ask(() => bridge.ChooseActStartMapPointAsync(start));
    public Task<RewardDecision> ChooseRewardActionAsync(RewardsSet rewards) => Ask(() => bridge.ChooseRewardActionAsync(rewards));
    public Task<ShopDecision> ChooseShopActionAsync(MerchantInventory stock, Player player) => Ask(() => bridge.ChooseShopActionAsync(stock, player));
    public Task<EventOption> ChooseEventOptionAsync(IReadOnlyList<EventOption> options) => Ask(() => bridge.ChooseEventOptionAsync(options));
    public Task<RestSiteDecision> ChooseRestSiteActionAsync(Player player, IReadOnlyList<RestSiteDecision> options) => Ask(() => bridge.ChooseRestSiteActionAsync(player, options));
    public Task<CustomEventDecision> ChooseCustomEventActionAsync(EventModel ev) => Ask(() => bridge.ChooseCustomEventActionAsync(ev));
    public Task<int?> ChooseTreasureRelicAsync(Player player, IReadOnlyList<RelicModel> offers) => Ask(() => bridge.ChooseTreasureRelicAsync(player, offers));
    public Task<IReadOnlyList<CardModel>> ChooseCardsAsync(CardSelectionRequest req) => Ask(() => bridge.ChooseCardsAsync(req));
}
