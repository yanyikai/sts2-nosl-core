using Sts2Sim.Core.Models.Events;
using Sts2Sim.Core.Rl;
using Sts2Sim.Core.Runs;

sealed partial class PolicyBridge
{
    CustomEventDecision ChooseFakeMerchant(FakeMerchant merchant)
    {
        var choices = ObservationEncoder.BuildCustomEventCandidates(merchant);
        object[] Identity(CustomEventDecision decision) => decision switch
        {
            CustomEventDecision.BuyRelic buy => ["buy", "relic", buy.Entry.Relic.Id.Entry, buy.Entry.Price],
            CustomEventDecision.UsePotion use => ["potion", Player.PotionSlots.ToList().IndexOf(use.Potion), "none", -1],
            CustomEventDecision.Leave => ["leave"],
            _ => throw new NotSupportedException("Unknown fake merchant decision.")
        };
        var slots = choices.Select((c, i) => new CandidateSlot(i, c.Label)).ToArray();
        var obs = ObservationEncoder.EncodeMapDecision(run, []);
        int selected = Ask(obs with { Candidates = slots, LegalActionMask = slots.Select(_ => true).ToArray() },
            new { actions = choices.Select(c => Identity(c.Decision)) }, "LockstepFakeMerchant");
        return choices[selected].Decision;
    }
}
