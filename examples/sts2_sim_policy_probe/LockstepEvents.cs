using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Events;
using Sts2Sim.Core.Map;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Reporting;
using CandidateSlot = Sts2Sim.Core.Rl.CandidateSlot;
using ObservationEncoder = Sts2Sim.Core.Rl.ObservationEncoder;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;

sealed partial class PolicyBridge
{
    EventRoom? combatOpensMap;
    RestSiteRoom? restAlreadyLeft;
    bool foulPotionTargetOnMap;

    public void ClearFoulPotionTargetOnMap() => foulPotionTargetOnMap = false;

    public void EnterCombatRoom()
    {
        // The original event conformance cases specify these three non-resuming
        // combat branches. Choice branches that never enter combat still show Proceed.
        if (run.CurrentRoom is CombatRoom && run.BaseRoom is EventRoom room && run.CurrentRoomCount > 1 &&
            room.Event.Id.Entry is "DENSE_VEGETATION" or "PUNCH_OFF" or "THE_LANTERN_KEY")
            combatOpensMap = room;
    }

    static string? EventRelicId(EventModel ev, EventOption option, RelicModel? icon)
    {
        if (icon != null || ev.Id.Entry != "DOLL_ROOM") return icon?.Id.Entry;
        var button = ev.GetVisibleState().DescribeCandidate(option);
        return button.Values.SingleOrDefault(value => value.Name == "Relic")?.Value;
    }

    public void FinishEventPage()
    {
        if (run.IsGameOver || run.CurrentRoom is not EventRoom { Event.IsFinished: true }) return;
        // The fake shop's own Proceed opens the map. Throwing Foul Potion also
        // starts a non-resuming fight, so neither branch has an event dialogue on exit.
        if (run.CurrentRoom is EventRoom { Event: Sts2Sim.Core.Models.Events.FakeMerchant fake })
        {
            foulPotionTargetOnMap = !fake.StartedFight;
            return;
        }
        if (ReferenceEquals(run.CurrentRoom, combatOpensMap))
        {
            combatOpensMap = null;
            return;
        }
        WaitForProceed("LockstepEventExit");
    }

    public void FinishRestPage()
    {
        if (run.IsGameOver || run.CurrentRoom is not RestSiteRoom rest || rest.HasRemainingDecisions(Player)) return;
        if (ReferenceEquals(restAlreadyLeft, rest))
        {
            restAlreadyLeft = null;
            return;
        }
        WaitForProceed("RestSite");
    }

    void WaitForProceed(string screen)
    {
        while (true)
        {
            // The room and native effects are still live before RunDriver pops its current room.
            var playerView = ObservationEncoder.EncodeMapDecision(run, []);
            var observation = playerView with { Candidates = [new CandidateSlot(0, "proceed")], LegalActionMask = [true] };
            try { Ask(observation, Array.Empty<object>(), screen); return; }
            catch (BeltChoice choice) { choice.Execute().GetAwaiter().GetResult(); }
        }
    }
}

// The tag exposes a synchronous callback after event settlement and before the
// room is popped for both ordinary and Ancient events. No recording data is kept.
sealed class EventExitRecorder(PolicyBridge bridge) : IRunRecorder
{
    public void RecordFloorDetail(FloorDetail detail)
    {
        if (detail is AncientFloorDetail or EventFloorDetail) bridge.FinishEventPage();
        if (detail is RestSiteFloorDetail) bridge.FinishRestPage();
    }

    public void BeginRun(RunState runState) { }
    public void EnterFloor(MapPoint point, RoomType roomType) => bridge.ClearFoulPotionTargetOnMap();
    public string BeginCombat(RunState runState, RoomType encounterType, string encounterName, CombatState combatState)
    {
        bridge.EnterCombatRoom();
        return string.Empty;
    }
    public void RecordTurnStart(CombatState combatState) { }
    public void RecordDraw(CardModel card) { }
    public void RecordCardPlay(CardPlay cardPlay, PlayerSnapshot before, PlayerSnapshot after,
        IReadOnlyList<EnemySnapshot> enemiesBefore, IReadOnlyList<EnemySnapshot> enemiesAfter) { }
    public void RecordPotionUse(PotionModel potion, Creature? target, PlayerSnapshot before, PlayerSnapshot after,
        IReadOnlyList<EnemySnapshot> enemiesBefore, IReadOnlyList<EnemySnapshot> enemiesAfter) { }
    public void RecordEnemyAction(Creature source, string moveId, IReadOnlyList<ActionSnapshotSegment> segments) { }
    public void RecordEndTurn(PlayerSnapshot finalPlayer, IReadOnlyList<EnemySnapshot> finalEnemies) { }
    public void EndCombat(bool victory, PlayerSnapshot finalPlayer, IReadOnlyList<EnemySnapshot> finalEnemies, CombatRewards rewards) { }
    public void ExitFloor() { }
    public void EndRun(bool won, int floorsVisited, int finalHp, bool reachedBoss = false, bool? survived = null,
        bool truncated = false, int actsCleared = 0) { }
    public RunManifest BuildManifest() => throw new NotSupportedException("The lockstep event callback does not record a run");
    public IReadOnlyDictionary<string, CombatLog> CombatLogs { get; } = new Dictionary<string, CombatLog>();
}
