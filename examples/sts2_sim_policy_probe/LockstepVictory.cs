using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Events;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;

// SpireHost freezes one previous win per character. Page counts below belong to
// this visit of the original v0.114.0 dialogue, including Fool's repeating visit.
sealed class TheArchitect : EventModel
{
    int line, length;
    public override bool CanAppearNaturally => false;

    protected override IReadOnlyList<EventOption> GenerateInitialOptions()
    {
        length = Owner.Character.Id.Entry switch
        {
            "IRONCLAD" or "DEFECT" or "REGENT" or "FOOL" => 3,
            "NECROBINDER" => 2,
            "SILENT" => 1,
            _ => throw new NotSupportedException("Unknown character at the veteran victory room")
        };
        return Page();
    }

    EventOption[] Page() => line + 1 == length
        ? [new("PROCEED", Win)]
        : [new($"THE_ARCHITECT.dialogue.{line}", Advance)];

    Task Advance()
    {
        line++;
        SetOptions(Page());
        return Task.CompletedTask;
    }

    async Task Win()
    {
        // WinRun settles the victory before the unpreventable player death
        // shown in the terminal observation. The dialogue attacks are visual.
        await CreatureCmd.KillUnpreventably(RunState, Owner.Creature);
        Finish();
    }
}

sealed partial class PolicyBridge
{
    public async Task<int> EnterVictoryRoom(IRunDecisionSource source)
    {
        var room = new EventRoom(() => (TheArchitect)new TheArchitect().MutableClone());
        run.PushRoom(room);
        try
        {
            await room.Enter(run);
            while (!room.Event.IsFinished)
            {
                EventOption chosen = await source.ChooseEventOptionAsync(room.Event.CurrentOptions);
                await room.Event.ChooseOption(chosen);
            }
            return Player.Creature.CurrentHp;
        }
        finally
        {
            await room.Exit(run);
            run.PopCurrentRoom();
        }
    }
}
