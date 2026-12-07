using System;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;

namespace SpireHost.Driver;

/// <summary>Public win history (obs O3, GLOBAL 44-48): derived from RunState.MapPointHistory; see SpireTrace.Game.WinHistory.</summary>
public sealed class EpisodeCounters
{
    public long CombatsWon;
    public int ElitesWon;
    public int BossesWon;
    public int LastWonRoomType = -1;
    public int LastWonTotalFloor = -1;
}

public sealed class RunContext
{
    public RunContext(RunState run, EpisodeCounters counters)
    {
        Run = run;
        Counters = counters;
    }

    public RunState Run { get; }

    public RunManager RunManager => RunManager.Instance;

    public EpisodeCounters Counters { get; }

    /// <summary>Public draw-pile position knowledge maintained by read-only Harmony hooks (DrawKnowledgeTracker).</summary>
    public DrawPileKnowledge DrawKnowledge { get; } = new DrawPileKnowledge();

    public bool IntentPerformed(Creature enemy) => SpireTrace.Game.IntentTracker.IntentPerformed(enemy);

    /// <summary>Single seat: the local potion popup's view.</summary>
    public bool IsPotionQueued(PotionModel potion) => potion.IsQueued;

    public DecisionKind SeatScreen(int seat) => throw new NotSupportedException("SpireTrace encodes single-seat runs only");

    public int SeatStatusBits(int seat) => throw new NotSupportedException("SpireTrace encodes single-seat runs only");
}
