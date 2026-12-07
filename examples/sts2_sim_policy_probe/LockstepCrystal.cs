#if CRYSTAL_VISIBLE_CELLS
using Sts2Sim.Core.Events;
using Sts2Sim.Core.Rl;
using Sts2Sim.Core.Runs;

sealed partial class PolicyBridge
{
    CrystalSphereMinigame? lastSphere;
    bool crystalToolIsBig;

    CustomEventDecision ChooseCrystal(CrystalSphereMinigame game)
    {
        if (!ReferenceEquals(lastSphere, game))
        {
            lastSphere = game;
            crystalToolIsBig = true;
        }
        var cells = game.ReadVisibleCells();
        var choices = new List<CustomEventDecision.RevealSphere>();
        foreach (var cell in cells.Where(c => c.Hidden))
        {
            choices.Add(new(cell.X, cell.Y, Big: false));
            choices.Add(new(cell.X, cell.Y, Big: true));
        }
        var slots = choices.Select((choice, i) => new CandidateSlot(i, "reveal")).ToArray();
        var obs = ObservationEncoder.EncodeMapDecision(run, []);
        int selected = Ask(obs with { Candidates = slots, LegalActionMask = slots.Select(_ => true).ToArray() },
            new { divinations = game.DivinationCount, tool = crystalToolIsBig ? "Big" : "Small",
                cells = cells.Select(c => new { c.X, c.Y, c.Hidden, kind = c.Kind?.ToString(), index = c.ExposedItemIndex }),
                choices }, "LockstepCrystal");
        crystalToolIsBig = choices[selected].Big;
        return choices[selected];
    }
}
#endif
