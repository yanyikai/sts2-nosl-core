using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using SpireHost;
using SpireHost.Driver;

sealed class OriginalParity : IPolicy
{
    public const string Seed = "PARITYDISTRACT114A";
    private readonly List<Battle> snapshots = [];
    private RunContext? context;
    private CardModel? distraction;

    public static HostSession Open(string hostDir) => HostSession.CreateOnCurrentThread(
        ProductionHost.Options(null, Args.Parse(["--combat-parity", "--vocab-dir", Path.Combine(hostDir, "vocab")])));

    public static Battle[] Play(HostSession host, bool overrideCost)
    {
        var probe = new OriginalParity();
        var result = host.RunEpisode(new EpisodeSpec {
            Seed = Seed, Characters = ["SILENT"], Ascension = 10,
            Scenario = new Scenario {
                Name = "visible-distraction-cost",
                Setup = async context => {
                    probe.context = context;
                    await ScenarioTools.JumpToEncounter(context, "FUZZY_WURM_CRAWLER_WEAK");
                    await context.Quiescence();
                    var player = context.LocalPlayer;
                    foreach (var pile in player.PlayerCombatState!.AllPiles)
                        foreach (var card in pile.Cards.ToArray())
                            await CardPileCmd.RemoveFromCombat(card);
                    ScenarioTools.SetHp(context, 50, 70);
                    var enemy = ScenarioTools.CombatState(context).Enemies.Single();
                    enemy.SetMaxHpInternal(58);
                    enemy.SetCurrentHpInternal(58);
                    await ScenarioTools.SetResources(context, 2, 0);
                    await ScenarioTools.AddCard(context, "APOTHEOSIS");
                    probe.distraction = await ScenarioTools.AddCard(context, "DISTRACTION");
                    if (overrideCost) probe.distraction.EnergyCost.SetThisTurn(1);
                },
            }
        }, probe, new EpisodeOptions { MaxPolicyDecisions = 8 });
        if (result.Abort != null || probe.snapshots.Count != 2)
            throw new InvalidOperationException($"Original game did not reach both decision frames: {result.Abort?.Message}");
        return probe.snapshots.ToArray();
    }

    public int Decide(Decision decision)
    {
        if (decision.Kind != DecisionKind.Combat || context is null || distraction is null)
            throw new InvalidOperationException("Expected a live combat frame after setup");
        var pcs = context.LocalPlayer.PlayerCombatState!;
        var player = context.LocalPlayer.Creature;
        var enemy = ScenarioTools.CombatState(context).Enemies.Single();
        var intent = (AttackIntent)enemy.Monster!.NextMove!.Intents.Single();
        var board = new Board(player.CurrentHp, player.MaxHp, player.Block, enemy.Monster.Id.Entry,
            enemy.CurrentHp, enemy.MaxHp, enemy.Block, (int)intent.GetSingleDamage([player], enemy), intent.Repeats,
            pcs.DrawPile.Cards.Count, pcs.DiscardPile.Cards.Count, string.Join(",", pcs.ExhaustPile.Cards.Select(c => c.Id.Entry)));
        var legal = decision.Actions.Select(a => a.Verb switch {
            Verb.PlayCard => a.Source.Card!.Id.Entry, Verb.EndTurn => "END_TURN", _ => a.Verb.ToString()
        });
        snapshots.Add(new Battle(board, pcs.Energy, pcs.Hand.Cards.Select(c => c.Id.Entry).ToArray(),
            distraction.IsUpgraded, distraction.EnergyCost.GetWithModifiers(CostModifiers.All),
            legal.Order(StringComparer.Ordinal).ToArray()));
        if (snapshots.Count == 2) throw new PolicyStopException("Captured the next live combat decision");
        return decision.Actions.FindIndex(a => a.Verb == Verb.PlayCard && a.Source.Card!.Id.Entry == "APOTHEOSIS");
    }
}
