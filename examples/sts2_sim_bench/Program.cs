using System.Text.Json;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Map;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Characters;
using Sts2Sim.Core.Runs;

// One process owns one environment at a time. The parent times a fixed batch
// after every worker has finished the same disjoint warm-up seeds.
ModelDb.EnsureInitialized();
for (int index = 0; index < 8; index++)
{
    await Play($"WARM{index:D6}");
}
Console.WriteLine("READY");

var input = Console.ReadLine() ?? throw new EndOfStreamException("Missing seed batch.");
foreach (int index in JsonSerializer.Deserialize<int[]>(input)!)
{
    string seed = $"BENCH{index:D6}";
    try
    {
        var (result, policy) = await Play(seed);
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            index, outcome = result.Outcome.ToString(), floors = result.FloorsVisited,
            hp = result.FinalPlayerHp, acts = result.ActsCleared, combat = policy.CombatChoices
        }));
    }
    catch (Exception error)
    {
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            index, outcome = "Exception", detail = error.GetType().Name + ": " + error.Message
        }));
    }
}

static async Task<(RunDriver.Result, FirstPlayable)> Play(string seed)
{
    var state = new RunState(seed, ascensionLevel: 0);
    state.AddPlayer(Player.CreateForNewRun(ModelDb.Character<Ironclad>(), state));
    var policy = new FirstPlayable();
    var result = await new RunDriver(state, policy).RunAsync(maxFloors: 100);
    return (result, policy);
}

sealed class FirstPlayable : IRunDecisionSource
{
    public int CombatChoices { get; private set; }

    public Task<MapPoint> ChooseMapPointAsync(IReadOnlyList<MapPoint> options) =>
        Task.FromResult(options.MinBy(point => point.coord.col)!);

    public Task<CombatDecision> ChooseCombatActionAsync(CombatState state)
    {
        CombatChoices++;
        var player = state.Players[0];
        foreach (var card in player.PlayerCombatState!.Hand.Cards)
        {
            if (!card.CanPlay(out _)) continue;
            Creature? target = null;
            if (card.TargetType is TargetType.AnyEnemy or TargetType.AnyAlly or TargetType.AnyPlayer)
            {
                target = CombatTargetCandidates.ForCard(state, player, card.TargetType).FirstOrDefault();
                if (target is null) continue;
            }
            return Task.FromResult<CombatDecision>(new CombatDecision.PlayCard(card, target));
        }
        return Task.FromResult<CombatDecision>(new CombatDecision.EndTurn());
    }
}
