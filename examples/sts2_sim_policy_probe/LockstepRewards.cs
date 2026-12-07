using Sts2Sim.Core.Content;
using Sts2Sim.Core.Hooks;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Rewards;
using Sts2Sim.Core.Rl;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;

sealed partial class PolicyBridge
{
    int RewardMenu(string screen, object?[] actions)
    {
        var slots = actions.Select((_, i) => new CandidateSlot(i, "lockstep")).ToArray();
        var baseObs = ObservationEncoder.EncodeMapDecision(run, []);
        return Ask(baseObs with { Candidates = slots, LegalActionMask = slots.Select(_ => true).ToArray() },
            actions, screen);
    }

    // Expose the list of rewards before exposing any card in a still-closed reward.
    // Every selected object is one of this engine's actual RewardsSet objects.
    async Task<RewardDecision> ChooseLockstepReward(RewardsSet set)
    {
        var remaining = new Reward?[] { set.Gold, set.Potion, set.Relic, set.Card }.OfType<Reward>()
            .Concat(set.ExtraRewards).Where(r => !r.IsResolved).ToList();
        // A completed nested reward sheet closes. A combat room's terminal
        // reward sheet remains until the player explicitly proceeds (also with an empty sheet).
        bool terminal = run.CurrentRoom is CombatRoom room && room.GeneratedRewards.Contains(set);
        if (remaining.Count == 0 && !terminal) return new RewardDecision.Done();
        // Both production hosts hide the AutoGold click unless a visible reward can
        // modify the gold gained. Keep the latter case explicit for the policy.
        static bool Overrides(RelicModel relic, string name)
        {
            var owner = relic.GetType().GetMethod(name)?.DeclaringType;
            return owner != null && owner != typeof(AbstractModel) && owner != typeof(RelicModel);
        }
        // SpireHost enables this exception only for models with the PublicInputsV2 reset bit (1 << 13).
        string? flags = Environment.GetEnvironmentVariable("STS2_LOCKSTEP_RESET_FLAGS");
        bool deferGoldForRelic = flags == null || (int.Parse(flags) & (1 << 13)) != 0;
        bool modifiesGold = deferGoldForRelic && remaining.OfType<RelicReward>().Any(r => r.Relic is { } relic
            && (Overrides(relic, nameof(AbstractModel.ModifyGoldGained)) || Overrides(relic, nameof(AbstractModel.AfterGoldGained))));
        if (!modifiesGold && remaining.OfType<GoldReward>().FirstOrDefault() is { } gold)
            return ReferenceEquals(gold, set.Gold) ? new RewardDecision.TakeGold() : new RewardDecision.ResolveExtra(gold);
        var offers = new List<Reward>();
        var actions = new List<object?>();
        foreach (var reward in remaining)
        {
            if (reward is PotionReward { Potion: { } potion } && !Player.PotionSlots.Contains(null)
                && Hook.ShouldProcurePotion(run, Player.Creature.CombatState, potion, Player)) continue;
            if (reward is CardRemovalReward && !Player.Deck.Cards.Any(c => c.IsRemovable)) continue;
            var (kind, item, amount) = reward switch
            {
                GoldReward g => ("Gold", (string[]?)null, g.Amount),
                CardReward => ("Card", null, -1),
                RelicReward { Relic: { } r } => ("Relic", ["relic", r.Id.Entry], -1),
                PotionReward { Potion: { } p } => ("Potion", ["potion", p.Id.Entry], -1),
                SpecialCardReward card => ("SpecialCard", ["card", card.Card.Id.Entry], -1),
                CardRemovalReward => ("RemoveCard", null, -1),
                _ => throw new NotSupportedException($"Unmapped reward type {reward.GetType().Name}")
            };
            offers.Add(reward);
            actions.Add(new object?[] { "claim", kind, item, amount });
        }
        if ((remaining.Count == 0 || !set.SkippingDisallowed) && Hook.ShouldProceedToNextMapPoint(run))
            actions.Add(new[] { "leave" });
        if (actions.Count == 0) throw new NotSupportedException("No public reward actions");
        int index;
        do
        {
            index = RewardMenu("LockstepRewardList", actions.ToArray());
            if (index == offers.Count || offers[index] is not CardReward cardReward) break;
            var decision = await PickLockstepCard(set, cardReward);
            if (decision != null) return decision;
            // The native SKIP button closes the picker and keeps the card reward available.
            // Only leaving the parent sheet abandons its unresolved rewards.
        } while (true);
        if (index == offers.Count)
        {
            foreach (var reward in remaining)
            {
                if (reward is CardReward card) await card.Skip();
                else if (reward is TakeableReward takeable) await takeable.Skip();
                else throw new NotSupportedException($"Unknown reward skip {reward.GetType().Name}");
            }
            return new RewardDecision.Done();
        }
        var selected = offers[index];
        if (ReferenceEquals(selected, set.Gold)) return new RewardDecision.TakeGold();
        if (ReferenceEquals(selected, set.Relic)) return new RewardDecision.TakeRelic();
        if (ReferenceEquals(selected, set.Potion)) return new RewardDecision.TakePotion();
        return new RewardDecision.ResolveExtra(selected);
    }

    static readonly Action<CardReward>? CloseCardRewardSelection =
        typeof(CardReward).GetMethod("CloseSelectionScreen", Type.EmptyTypes)
            ?.CreateDelegate<Action<CardReward>>();

    async Task<RewardDecision?> PickLockstepCard(RewardsSet set, CardReward reward)
    {
        while (true)
        {
            var cards = reward.Options.ToArray();
            var actions = cards.Select(c => (object?)new object[] { "pick", c.Id.Entry, c.CurrentUpgradeLevel }).ToList();
            var alternatives = reward.Alternatives.ToList();
            actions.Add(new[] { "skip" });
            actions.AddRange(alternatives.Select(a => (object?)new[] { "reward_alt", a.OptionId.ToUpperInvariant() }));
            int index = RewardMenu("LockstepCardReward", actions.ToArray());
            if (index == cards.Length)
            {
                CloseCardRewardSelection?.Invoke(reward);
                return null;
            }
            if (index > cards.Length)
            {
                var alternative = alternatives[index - cards.Length - 1];
                if (alternative.OptionId != "REROLL") return new RewardDecision.SelectCardAlternative(reward, alternative);
                await reward.SelectAlternative(alternative);
                continue;
            }
            CardModel chosen = cards[index];
            if (!ReferenceEquals(reward, set.Card)) return new RewardDecision.ResolveExtra(reward, chosen);
            return new RewardDecision.TakeCard(chosen);
        }
    }
}
