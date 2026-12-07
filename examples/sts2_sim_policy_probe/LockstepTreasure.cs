#if SOLO_TREASURE_SCREENS
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Rl;
using Sts2Sim.Core.Rooms;

sealed partial class PolicyBridge
{
    public int TreasurePage(string action)
    {
        var obs = ObservationEncoder.EncodeMapDecision(run, []);
        return Ask(obs with { Candidates = [new CandidateSlot(0, action)], LegalActionMask = [true] },
            screen: "Treasure");
    }
}

sealed partial class LockstepSource : ISoloTreasureScreenSource
{
    public Task OpenTreasureAsync(Player player) =>
        Ask(() => Task.FromResult(bridge.TreasurePage("open_chest")));

    public Task ProceedFromTreasureAsync(Player player) =>
        Ask(() => Task.FromResult(bridge.TreasurePage("leave")));
}
#endif
