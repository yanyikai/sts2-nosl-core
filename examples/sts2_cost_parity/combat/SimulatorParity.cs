using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Cards;
using Sts2Sim.Core.Models.Characters;
using Sts2Sim.Core.Models.Monsters;
using Sts2Sim.Core.MonsterMoves.Intents;
using Sts2Sim.Core.Rl;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;

static class SimulatorParity
{
    public static async Task<Battle[]> Play(bool overrideCost)
    {
        ModelDb.EnsureInitialized();
        var run = new RunState(OriginalParity.Seed, ascensionLevel: 10);
        var player = Player.CreateForNewRun(ModelDb.Character<Silent>(), run, PlayerUnlockState.AllUnlocked());
        run.AddPlayer(player);
        var room = new CombatRoom(() => (FuzzyWurmCrawler)ModelDb.Monster<FuzzyWurmCrawler>().MutableClone());
        await room.Enter(run);
        var state = room.Engine.State;
        var pcs = player.PlayerCombatState!;
        foreach (var pile in pcs.AllPiles)
            foreach (var card in pile.Cards.ToArray()) pile.RemoveInternal(card);
        player.Creature.SetMaxHpInternal(70);
        player.Creature.SetCurrentHpInternal(50);
        var enemy = state.Enemies.Single();
        enemy.SetMaxHpInternal(58);
        enemy.SetCurrentHpInternal(58);
        pcs.Energy = 2;
        var apotheosis = (Apotheosis)ModelDb.Card<Apotheosis>().MutableClone();
        var distraction = (Distraction)ModelDb.Card<Distraction>().MutableClone();
        foreach (CardModel card in new CardModel[] { apotheosis, distraction })
        {
            card.AssignOwner(player);
            CardPileCmd.Add(card, PileType.Hand);
        }
        if (overrideCost) distraction.SetTemporaryCostOverrideThisTurn(1);
        CombatDecision[] Legal() => ObservationEncoder.EncodeCombatDecision(run, state).Candidates
            .Select(c => ActionDecoder.DecodeCombatChoice(c.SlotIndex, state)).ToArray();
        Battle Read()
        {
            var hero = player.Creature;
            var intent = (AttackIntent)enemy.Monster!.NextMove!.Intents.Single();
            var board = new Board(hero.CurrentHp, hero.MaxHp, hero.Block, enemy.Monster.Id.Entry,
                enemy.CurrentHp, enemy.MaxHp, enemy.Block, intent.GetSingleDamage([hero], enemy), intent.Repeats,
                pcs.DrawPile.Cards.Count, pcs.DiscardPile.Cards.Count, string.Join(",", pcs.ExhaustPile.Cards.Select(c => c.Id.Entry)));
            var legal = Legal().Select(a => a switch {
                CombatDecision.PlayCard p => p.Card.Id.Entry, CombatDecision.EndTurn => "END_TURN", _ => a.GetType().Name
            });
            return new Battle(board, pcs.Energy, pcs.Hand.Cards.Select(c => c.Id.Entry).ToArray(),
                distraction.CurrentUpgradeLevel > 0, distraction.EnergyCost, legal.Order(StringComparer.Ordinal).ToArray());
        }
        var before = Read();
        var chosen = Legal().OfType<CombatDecision.PlayCard>().Single(a => a.Card == apotheosis);
        await room.Engine.PlayCardAsync(player, chosen.Card, chosen.Target);
        return [before, Read()];
    }
}
