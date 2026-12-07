using System;
using System.Linq;
using System.Text.Json.Nodes;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Runs;

namespace SpireLens.Decisions;

/// <summary>Snapshot the unlocked base class pool on the game thread. Never generate a reward.</summary>
internal static class WishPool
{
    internal static JsonObject? Capture()
    {
        try
        {
            var run = RunManager.Instance?.DebugOnlyGetState();
            if (run == null || run.Players.Count != 1) return null;
            var player = run.Players[0];
            var ids = player.Character.CardPool
                .GetUnlockedCards(player.UnlockState, player.RunState.CardMultiplayerConstraint)
                .Where(c => (c.Rarity is CardRarity.Common or CardRarity.Uncommon or CardRarity.Rare)
                    && c.IsAllowedInRun(run))
                .Select(c => c.Id.Entry)
                .Distinct(StringComparer.Ordinal)
                .OrderBy(id => id, StringComparer.Ordinal);
            var cards = new JsonArray();
            foreach (string id in ids) cards.Add(id);
            return new JsonObject { ["character"] = player.Character.Id.Entry, ["cards"] = cards };
        }
        catch (Exception ex)
        {
            // Public unlock state can be absent while the run is changing. Keep the fight comparisons.
            Log.Warn($"SpireLens base card pool unavailable: {ex.GetType().Name}");
            return null;
        }
    }
}
