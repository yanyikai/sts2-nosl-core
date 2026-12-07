using System.Text.Json;
using Sts2Sim.Core.Combat;
using Sts2Sim.Core.Commands;
using Sts2Sim.Core.Entities.Cards;
using Sts2Sim.Core.Entities.Creatures;
using Sts2Sim.Core.Entities.Merchant;
using Sts2Sim.Core.Entities.Players;
using Sts2Sim.Core.Events;
using Sts2Sim.Core.Events.Display;
using Sts2Sim.Core.Map;
using Sts2Sim.Core.Models;
using Sts2Sim.Core.Models.Characters;
using Sts2Sim.Core.MonsterMoves.Intents;
using Sts2Sim.Core.Rewards;
using Sts2Sim.Core.Rl;
using Sts2Sim.Core.Rooms;
using Sts2Sim.Core.Runs;

if (args.Length is < 1 or > 3 || (args.Length == 3 && args[2] != "--lockstep"))
    throw new ArgumentException("Supply a seed, optional character, and optionally --lockstep.");
ModelDb.EnsureInitialized();
// Match the frozen SpireNet host's DebugWongoPoints=0 and full-unlock profile.
HeadlessProgress? progress = args.Length == 3 ? new HeadlessProgress(0) : null;
var run = new RunState(args[0], ascensionLevel: 10, progress: progress);
CharacterModel character = (args.Length == 1 ? "IRONCLAD" : args[1].ToUpperInvariant()) switch
{
    "IRONCLAD" => ModelDb.Character<Ironclad>(), "SILENT" => ModelDb.Character<Silent>(),
    "DEFECT" => ModelDb.Character<Defect>(), "REGENT" => ModelDb.Character<Regent>(),
    "NECROBINDER" => ModelDb.Character<Necrobinder>(), "FOOL" => ModelDb.Character<Fool>(),
    _ => throw new ArgumentException($"Unknown character: {args[1]}")
};
run.AddPlayer(Player.CreateForNewRun(character, run, PlayerUnlockState.AllUnlocked()));
var bridge = new PolicyBridge(run, args.Length == 3);
IRunDecisionSource source = args.Length == 3 ? new LockstepSource(bridge) : bridge;
RunDriver.Result result;
var eventPage = args.Length == 3 ? new EventExitRecorder(bridge) : null;
try
{
    result = await new RunDriver(run, source, recorder: eventPage).RunAsync(maxFloors: 100);
    if (args.Length == 3 && result.Won)
        result = result with { FinalPlayerHp = await bridge.EnterVictoryRoom(source) };
}
catch (PolicyClosedException)
{
    return;
}
catch (NotSupportedException error) when (args.Length == 3)
{
    Console.WriteLine(JsonSerializer.Serialize(new { type = "unsupported", reason = error.Message }));
    return;
}
Console.WriteLine(JsonSerializer.Serialize(new { type = "terminal", outcome = result.Outcome.ToString(),
    floor = run.TotalFloor, floorsVisited = result.FloorsVisited, hp = result.FinalPlayerHp, actsCleared = result.ActsCleared }));

sealed partial class PolicyBridge(RunState run, bool lockstep) : IRunDecisionSource
{
    static readonly JsonSerializerOptions Json = new() { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };
    // The original tag lacks the display flag. Bind once so both cores can use this probe.
    static readonly Func<CardModel, bool>? EmberHighlight = typeof(CardModel).GetProperty("ShowsEmberCostUpgrade")
        ?.GetMethod?.CreateDelegate<Func<CardModel, bool>>();
    int sequence;
    Player Player => run.Players[0];

    static object Card(CardModel card) => new { id = card.Id.Entry, type = card.Type.ToString(), cost = card.EnergyCost,
        emberCostHighlight = EmberHighlight?.Invoke(card), baseCost = card.CanonicalEnergyCostValue, rarity = card.Rarity.ToString(), target = card.TargetType.ToString(),
        upgrades = card.CurrentUpgradeLevel, xCost = card.CostsXEnergy, starCost = card.HasStarCost ? card.StarCost : -1,
        keywords = card.Keywords.Select(k => k.ToString()).Order().ToArray(),
        enchantments = card.Enchantments.Select(e => e.Id.Entry).ToArray(),
        enchantmentDetails = card.Enchantments.Select(e => new { id = e.Id.Entry, e.Magnitude,
            status = e.Status.ToString() }).ToArray(),
        forgedBaseDamage = card is Sts2Sim.Core.Models.Cards.SovereignBlade blade
            ? blade.GetComparisonBaseValue("Damage") : (decimal?)null,
        affliction = card.Affliction is { } af ? new { id = af.Id.Entry, amount = af.Amount } : null,
        replayCount = EnchantedReplayCount(card),
        visibleStarCost = card.CostsXStar ? 0 : (card.HasStarCost ? card.StarCost : -1),
        comparisonVars = ComparisonVars(card) };

    static int EnchantedReplayCount(CardModel card)
    {
        int count = card.BaseReplayCount;
        foreach (var enchantment in card.Enchantments)
            count = enchantment.EnchantPlayCount(count);
        return count;
    }

    static Dictionary<string, int>? ComparisonVars(CardModel card)
    {
        if (card is Sts2Sim.Core.Models.Cards.MadScience mad)
        {
            var madVars = new Dictionary<string, int>(StringComparer.Ordinal);
            if (mad.Type == CardType.Attack) madVars["Damage"] = 12;
            if (mad.Type == CardType.Skill) madVars["Block"] = 8;
            switch (mad.Rider)
            {
                case Sts2Sim.Core.Models.Cards.MadScienceRider.Sapping:
                    madVars["SappingWeak"] = 2;
                    madVars["SappingVulnerable"] = 2;
                    break;
                case Sts2Sim.Core.Models.Cards.MadScienceRider.Violence: madVars["ViolenceHits"] = 3; break;
                case Sts2Sim.Core.Models.Cards.MadScienceRider.Choking: madVars["ChokingDamage"] = 6; break;
                case Sts2Sim.Core.Models.Cards.MadScienceRider.Energized: madVars["EnergizedEnergy"] = 2; break;
                case Sts2Sim.Core.Models.Cards.MadScienceRider.Wisdom: madVars["WisdomCards"] = 3; break;
                case Sts2Sim.Core.Models.Cards.MadScienceRider.Expertise:
                    madVars["ExpertiseStrength"] = 2;
                    madVars["ExpertiseDexterity"] = 2;
                    break;
                case Sts2Sim.Core.Models.Cards.MadScienceRider.Curious: madVars["CuriousReduction"] = 1; break;
            }
            return madVars;
        }
        if (!Sts2Sim.Core.Models.Cards.CardComparisonBaseValues.MutableKeysByCardClass.TryGetValue(card.GetType().Name, out var keys)
            || card is not Sts2Sim.Core.Models.Cards.ICardComparisonBaseValueSource source)
            return null;
        var result = new Dictionary<string, int>(keys.Count, StringComparer.Ordinal);
        foreach (var key in keys)
            result[key] = (int)Math.Min(source.GetComparisonBaseValue(key), Sts2Sim.Core.Models.Cards.CardComparisonBaseValues.MaxBaseValue);
        return result;
    }

    static bool HasResetFlag(int bit) =>
        Environment.GetEnvironmentVariable("STS2_LOCKSTEP_RESET_FLAGS") is not { } flags
        || (int.Parse(flags) & (1 << bit)) != 0;

    static readonly Func<CardSelectionRequest, bool>? RequireManualConfirmationGetter =
        typeof(CardSelectionRequest).GetProperty("RequireManualConfirmation")?.GetMethod
            ?.CreateDelegate<Func<CardSelectionRequest, bool>>();

    static object[] Powers(Creature c) => c.Powers.Select(p => (object)new { id = p.Id.Entry, amount = p.DisplayAmount,
        renderedAmount = p.StackType == Sts2Sim.Core.Entities.Powers.PowerStackType.Counter ? p.DisplayAmount : 0 }).ToArray();

    // Bind optional patched-core properties once so prebuilt DLL references also activate them.
    static readonly Func<MonsterModel, IReadOnlyList<AbstractIntent>?>? VisibleIntentsGetter =
        typeof(MonsterModel).GetProperty("PlayerVisibleIntents")?.GetMethod
            ?.CreateDelegate<Func<MonsterModel, IReadOnlyList<AbstractIntent>?>>();

    static IReadOnlyList<AbstractIntent>? VisibleIntents(Creature creature) =>
        creature.Monster is not { } monster ? null
        : VisibleIntentsGetter is not null ? VisibleIntentsGetter(monster)
        : monster.NextMove?.Intents;

    static object Enemy(Creature c) => new { id = c.Monster?.Id.Entry, hp = c.CurrentHp, maxHp = c.MaxHp,
        block = c.Block, hittable = c.IsHittable, powers = Powers(c),
        intents = VisibleIntents(c)?.Select(i => new { type = i.IntentType.ToString(),
            damage = i is AttackIntent damage ? damage.GetTotalDamage(c.CombatState!.Allies, c) : (int?)null,
            singleDamage = i is AttackIntent single ? single.GetSingleDamage(c.CombatState!.Allies, c) : (int?)null,
            hits = i is AttackIntent attack ? attack.Repeats : (int?)null, statusCount = (i as StatusIntent)?.Count }).ToArray() };

    static string PublicCardKey(CardModel card) => JsonSerializer.Serialize(Card(card), Json);

    int Ask(ObservationSnapshot obs, object? context = null, string? screen = null)
    {
        var pcs = Player.PlayerCombatState;
        var combat = Player.Creature.CombatState;
        string surface = screen ?? obs.DecisionType.ToString();
        var extras = lockstep ? BeltActions(surface, obs.LegalActionMask.Count) : [];
        if (extras.Count != 0)
        {
            obs = obs with { Candidates = obs.Candidates.Concat(extras.Select(e => new CandidateSlot(e.Slot, "belt"))).ToArray(),
                LegalActionMask = obs.LegalActionMask.Concat(extras.Select(_ => true)).ToArray() };
        }
        object obsPayload = lockstep
            ? new { obs.AscensionLevel, obs.Player, obs.Relics, obs.Candidates }
            : obs;
        object detail;
        if (lockstep)
        {
            bool inCombat = surface == "Combat" || (surface == "CardSelection" && combat is CombatState
                { IsProjection: false, Engine: { IsInProgress: true } or { IsStarting: true } });
            detail = new {
                character = Player.Character.Id.Entry, floor = run.TotalFloor, act = run.CurrentActIndex + 1,
                potionSlots = Player.PotionSlots.Select(p => p?.Id.Entry),
                eventId = surface is ("Event" or "LockstepEventExit") ? (run.CurrentRoom as EventRoom)?.Event?.Id.Entry : null,
                stars = inCombat ? pcs?.Stars ?? 0 : 0,
                turn = inCombat ? pcs?.TurnNumber : null,
                orbs = inCombat ? pcs?.OrbQueue.Orbs.Select(o => new { id = o.Id.Entry, passive = o.PassiveVal, evoke = o.EvokeVal }) : null,
                orbCapacity = inCombat ? pcs?.OrbQueue.Capacity : null,
                arrows = inCombat ? pcs?.Arrows.Select(a => a.Status.ToString()) : null,
                allies = inCombat ? combat?.Allies.Select((c, index) => new { index, id = c.Monster?.Id.Entry ?? c.Player?.Character.Id.Entry,
                    c.IsPlayer, c.IsPet, c.IsAlive, c.IsHittable, hp = c.CurrentHp, maxHp = c.MaxHp, block = c.Block }) : null,
                playerPowers = inCombat ? Powers(Player.Creature) : null,
                hand = inCombat ? pcs?.Hand.Cards.Select(c => new { id = c.Id.Entry, upgrades = c.CurrentUpgradeLevel, xCost = c.CostsXEnergy, cost = c.EnergyCost }) : null,
                draw = inCombat ? pcs?.DrawPile.Cards.Select(c => new { id = c.Id.Entry, upgrades = c.CurrentUpgradeLevel }) : null,
                discard = inCombat ? pcs?.DiscardPile.Cards.Select(c => new { id = c.Id.Entry, upgrades = c.CurrentUpgradeLevel }) : null,
                exhaust = inCombat ? pcs?.ExhaustPile.Cards.Select(c => new { id = c.Id.Entry, upgrades = c.CurrentUpgradeLevel }) : null,
                enemies = inCombat ? combat?.Enemies.Select(Enemy) : null,
                deck = !inCombat ? (surface is ("Shop" or "RestSite")
                    ? Player.Deck.Cards.Select(Card)
                    : Player.Deck.Cards.Select(c => (object)new { id = c.Id.Entry, upgrades = c.CurrentUpgradeLevel })) : null,
                map = surface == "MapPoint" ? run.Map.GetAllMapPoints().Append(run.Map.StartingMapPoint).Append(run.Map.BossMapPoint)
                    .Concat(run.Map.SecondBossMapPoint is { } second ? [second] : []).DistinctBy(n => n.coord)
                    .OrderBy(n => n.coord.row).ThenBy(n => n.coord.col)
                    .Select(n => new { col = n.coord.col, row = n.coord.row, type = n.PointType.ToString(),
                        children = n.Children.OrderBy(c => c.coord.col).Select(c => new { col = c.coord.col, row = c.coord.row }) }) : null,
                beltActions = extras.Select(e => new { e.Slot, e.Key }), context };
        }
        else
        {
            detail = new { character = Player.Character.Id.Entry, floor = run.TotalFloor, room = run.CurrentRoom?.RoomType.ToString(),
                actName = run.Act.GetType().Name, boss = run.CurrentActBossEncounter?.Name,
                secondBoss = run.CurrentActSecondBossEncounter?.Name, maxEnergy = pcs?.MaxEnergy ?? Player.MaxEnergy,
                stars = pcs?.Stars ?? 0, starsGainedThisTurn = pcs?.StarsGainedThisTurn,
                orbs = pcs?.OrbQueue.Orbs.Select(o => new { id = o.Id.Entry, passive = o.PassiveVal, evoke = o.EvokeVal }),
                orbCapacity = pcs?.OrbQueue.Capacity, arrows = pcs?.Arrows.Select(a => a.Status.ToString()),
                cardsDiscardedThisTurn = pcs?.CardsDiscardedThisTurn, cardsDrawnThisCombat = pcs?.CardsDrawnThisCombat,
                allies = combat?.Allies.Select((c, index) => new { index, id = c.Monster?.Id.Entry ?? c.Player?.Character.Id.Entry,
                    c.IsPlayer, c.IsPet, c.IsAlive, c.IsHittable, hp = c.CurrentHp, maxHp = c.MaxHp,
                    block = c.Block, powers = Powers(c) }),
                act = run.CurrentActIndex + 1, turn = pcs?.TurnNumber, eventId = (run.CurrentRoom as EventRoom)?.Event?.Id.Entry,
                playerPowers = Powers(Player.Creature), deck = Player.Deck.Cards.Select(Card),
                hand = pcs?.Hand.Cards.Select(Card), draw = pcs?.DrawPile.Cards.OrderBy(PublicCardKey, StringComparer.Ordinal).Select(Card),
                discard = pcs?.DiscardPile.Cards.Select(Card), exhaust = pcs?.ExhaustPile.Cards.Select(Card),
                enemies = combat?.Enemies.Select(Enemy), potionSlots = Player.PotionSlots.Select(p => p?.Id.Entry),
                map = run.Map.GetAllMapPoints().Append(run.Map.StartingMapPoint).Append(run.Map.BossMapPoint)
                    .Concat(run.Map.SecondBossMapPoint is { } second ? [second] : []).DistinctBy(n => n.coord)
                    .OrderBy(n => n.coord.row).ThenBy(n => n.coord.col)
                    .Select(n => new { col = n.coord.col, row = n.coord.row, type = n.PointType.ToString(),
                        children = n.Children.OrderBy(c => c.coord.col).Select(c => new { col = c.coord.col, row = c.coord.row }) }),
                beltActions = extras.Select(e => new { e.Slot, e.Key }), context };
        }
        var seq = sequence++;
        Console.WriteLine(JsonSerializer.Serialize(new { type = "decision", seq, screen = surface, obs = obsPayload, detail }, Json));
        var line = Console.ReadLine();
        if (line is null) throw new PolicyClosedException();
        using var answer = JsonDocument.Parse(line);
        if (answer.RootElement.GetProperty("seq").GetInt32() != seq) throw new InvalidOperationException("Out-of-order reply.");
        var slot = answer.RootElement.GetProperty("slot").GetInt32();
        if (!obs.Candidates.Any(c => c.SlotIndex == slot)) throw new InvalidOperationException($"Illegal action slot {slot}.");
        if (extras.FirstOrDefault(e => e.Slot == slot) is { } standalone)
            throw new BeltChoice(standalone.Execute);
        return slot;
    }

    public Task<MapPoint> ChooseMapPointAsync(IReadOnlyList<MapPoint> options)
    {
        var chosen = ActionDecoder.DecodeMapChoice(Ask(ObservationEncoder.EncodeMapDecision(run, options)), options);
        foulPotionTargetOnMap = false;
        return Task.FromResult(chosen);
    }
    public Task<MapPoint> ChooseActStartMapPointAsync(MapPoint start) => ChooseMapPointAsync([start]);

    public Task<EventOption> ChooseEventOptionAsync(IReadOnlyList<EventOption> options)
    {
        var ev = (run.CurrentRoom as EventRoom)?.Event;
        var potionPage = lockstep && ev?.Id.Entry == "THE_FUTURE_OF_POTIONS" ? ev.GetVisibleState() : null;
        var display = ev is null ? null : options.Select((o, position) => {
            var item = EventDisplay.DescribeOption(ev, o);
            var button = potionPage?.DescribeCandidate(o);
            string? Visible(string name) => button?.Values.SingleOrDefault(v => v.Name == name)?.Value;
            return new { key = o.Key, item.TextKey, item.IsProceed, relic = lockstep ? EventRelicId(ev, o, item.Relic) : item.Relic?.Id.Entry, enabled = o.IsEnabled,
                position, slot = lockstep ? position : ActionSpaceLayout.EventIndex(position), tradePotion = Visible("PotionId"),
                tradeCardType = HasResetFlag(12) ? Visible("TargetCardType") : null, hasStructRefs = HasResetFlag(12) };
        }).ToArray();
        if (lockstep)
        {
            if (ev is null) throw new NotSupportedException("Event options have no visible event model.");
            // The RL model's three fixed slots are narrower than real event pages.
            // Use the live menu's positions, including gaps left by disabled buttons.
            var mask = options.Select(o => o.IsEnabled).ToArray();
            var legal = options.Select((o, i) => new CandidateSlot(i, o.Key)).Where(c => mask[c.SlotIndex]).ToArray();
            if (legal.Length == 0) throw new NotSupportedException("Event has no enabled option.");
            var state = ObservationEncoder.EncodeEventDecision(run, [options[legal[0].SlotIndex]]) with
                { Candidates = legal, LegalActionMask = mask };
            return Task.FromResult(options[Ask(state, display)]);
        }
        return Task.FromResult(ActionDecoder.DecodeEventChoice(Ask(ObservationEncoder.EncodeEventDecision(run, options), display), options));
    }

    public Task<CombatDecision> ChooseCombatActionAsync(CombatState state)
    {
        var obs = ObservationEncoder.EncodeCombatDecision(run, state);
        var candidates = obs.Candidates.ToList();
        var mask = obs.LegalActionMask.ToList();
        var potions = new Dictionary<int, CombatDecision>();
        for (int index = 0; index < Player.PotionSlots.Count; index++)
        {
            if (Player.PotionSlots[index] is not { } potion) continue;
            // A Self potion needs the player object, while a targetless or random
            // potion needs null. Let the same gate as PotionCmd.Use validate both.
            IEnumerable<Creature?> targets = state.Allies.Concat(state.Enemies).Cast<Creature?>().Prepend(null);
            foreach (var target in targets)
            {
                if (!PotionCmd.CanUseManually(state, Player, potion, target)) continue;
                int slot = mask.Count;
                int targetIndex = target is null ? -1 : state.Enemies.ToList().IndexOf(target);
                candidates.Add(new(slot, $"potion:{index}:{potion.Id.Entry}:{targetIndex}"));
                mask.Add(true);
                potions[slot] = new CombatDecision.UsePotion(potion, target);
            }
        }
        var actions = candidates.Select(c => {
            var move = potions.TryGetValue(c.SlotIndex, out var use) ? use : ActionDecoder.DecodeCombatChoice(c.SlotIndex, state);
            CardModel? card = (move as CombatDecision.PlayCard)?.Card;
            Creature? target = move switch { CombatDecision.PlayCard p => p.Target, CombatDecision.UsePotion p => p.Target, _ => null };
            var potion = (move as CombatDecision.UsePotion)?.Potion;
            return new { slot = c.SlotIndex, kind = move.GetType().Name, handIndex = card is null ? -1 : Player.PlayerCombatState!.Hand.Cards.ToList().IndexOf(card),
                potionIndex = potion is null ? -1 : Player.PotionSlots.ToList().IndexOf(potion),
                enemyIndex = target is null ? -1 : state.Enemies.ToList().IndexOf(target),
                allyIndex = target is null ? -1 : state.Allies.ToList().IndexOf(target) };
        }).ToArray();
        int selected = Ask(obs with { Candidates = candidates, LegalActionMask = mask }, actions);
        return Task.FromResult(potions.TryGetValue(selected, out var choice) ? choice : ActionDecoder.DecodeCombatChoice(selected, state));
    }

    public Task<RewardDecision> ChooseRewardActionAsync(RewardsSet rewards)
    {
        if (lockstep) return ChooseLockstepReward(rewards);
        if (RewardDecisionClassifier.Classify(rewards) is RewardDecisionClassification.Automatic automatic)
            return Task.FromResult(automatic.Decision);
        var obs = ObservationEncoder.EncodeRewardDecision(run, rewards);
        var options = obs.Candidates.Select(c => {
            var choice = ActionDecoder.DecodeRewardChoice(c.SlotIndex, rewards);
            var card = choice switch {
                RewardDecision.TakeCard take => take.Card,
                RewardDecision.ResolveExtra resolve => resolve.SelectedCard,
                _ => null };
            return new { slot = c.SlotIndex, kind = choice.GetType().Name, card = card is null ? null : Card(card) };
        }).ToArray();
        return Task.FromResult(ActionDecoder.DecodeRewardChoice(Ask(obs, options), rewards));
    }
    public Task<ShopDecision> ChooseShopActionAsync(MerchantInventory inventory, Player player)
    {
        var obs = ObservationEncoder.EncodeShopDecision(run, inventory, player);
        var choices = obs.Candidates.Select(c => (slot:c.SlotIndex,
            action:ActionDecoder.DecodeShopChoice(c.SlotIndex, inventory, player))).ToList();
        var stock = new {
            cards = inventory.Cards.Select((entry,index) => new { index, entry.Purchased, entry.Price,
                canBuy = choices.Any(c => c.action is ShopDecision.BuyCard buy && buy.Entry == entry), card = Card(entry.Card) })
                .Where(row => !row.Purchased),
            relics = inventory.Relics.Select((entry,index) => new { index, entry.Purchased, entry.Price,
                canBuy = choices.Any(c => c.action is ShopDecision.BuyRelic buy && buy.Entry == entry), id = entry.Relic.Id.Entry })
                .Where(row => !row.Purchased),
            potions = inventory.Potions.Select((entry,index) => new { index, entry.Purchased, entry.Price,
                canBuy = choices.Any(c => c.action is ShopDecision.BuyPotion buy && buy.Entry == entry), id = entry.Potion.Id.Entry })
                .Where(row => !row.Purchased),
            removal = new { inventory.CardRemoval.Price, inventory.CardRemoval.Purchased,
                canBuy = choices.Any(c => c.action is ShopDecision.BuyCardRemoval) }
        };
        var actions = choices.Select(c => {
            var (slot,action) = c;
            MerchantEntry? entry = action switch {
                ShopDecision.BuyCard b => b.Entry, ShopDecision.BuyRelic b => b.Entry,
                ShopDecision.BuyPotion b => b.Entry, ShopDecision.BuyCardRemoval => inventory.CardRemoval, _ => null };
            int index = action switch {
                ShopDecision.BuyCard b => inventory.Cards.ToList().IndexOf(b.Entry),
                ShopDecision.BuyRelic b => inventory.Relics.ToList().IndexOf(b.Entry),
                ShopDecision.BuyPotion b => inventory.Potions.ToList().IndexOf(b.Entry), _ => -1 };
            CardModel? card = action switch {
                ShopDecision.BuyCard b => b.Entry.Card, ShopDecision.BuyCardRemoval b => b.CardToRemove, _ => null };
            string? id = action switch { ShopDecision.BuyRelic b => b.Entry.Relic.Id.Entry,
                ShopDecision.BuyPotion b => b.Entry.Potion.Id.Entry, _ => card?.Id.Entry };
            return new { slot, kind = action.GetType().Name, index, id, price = entry?.Price,
                card = card is null ? null : Card(card),
                deckIndex = action is ShopDecision.BuyCardRemoval r ? player.Deck.Cards.ToList().IndexOf(r.CardToRemove) : -1 };
        });
        var decision = ActionDecoder.DecodeShopChoice(Ask(obs, new { stock, actions }), inventory, player);
        return Task.FromResult(decision);
    }
    public Task<RestSiteDecision> ChooseRestSiteActionAsync(Player player, IReadOnlyList<RestSiteDecision> options)
    {
        var observation = ObservationEncoder.EncodeRestSiteDecision(run, player, options);
        var selected = ActionDecoder.DecodeRestSiteChoice(Ask(observation), player, options);
        if (lockstep && selected.OptionId == "proceed") restAlreadyLeft = run.CurrentRoom as RestSiteRoom;
        return Task.FromResult(selected);
    }
    public Task<CustomEventDecision> ChooseCustomEventActionAsync(EventModel ev)
    {
        if (lockstep && ev is Sts2Sim.Core.Models.Events.FakeMerchant merchant)
            return Task.FromResult(ChooseFakeMerchant(merchant));
#if CRYSTAL_VISIBLE_CELLS
        if (lockstep && ev is Sts2Sim.Core.Models.Events.CrystalSphere { Game: { } game })
            return Task.FromResult(ChooseCrystal(game));
#endif
        var options = ObservationEncoder.BuildCustomEventCandidates(ev);
        var obs = ObservationEncoder.EncodeCustomEventDecision(run, ev);
        var slot = Ask(obs);
        return Task.FromResult(options[obs.Candidates.ToList().FindIndex(c => c.SlotIndex == slot)].Decision);
    }
    public Task<int?> ChooseTreasureRelicAsync(Player player, IReadOnlyList<RelicModel> relics)
    {
        var candidates = relics.Select((r, i) => new CandidateSlot(i, $"relic:{r.Id.Entry}"))
            .Append(new CandidateSlot(relics.Count, "skip_relic")).ToArray();
        var baseObs = ObservationEncoder.EncodeMapDecision(run, []);
        var selected = Ask(baseObs with { Candidates = candidates, LegalActionMask = candidates.Select(_ => true).ToArray() }, screen: "Treasure");
        return Task.FromResult<int?>(selected == relics.Count ? null : selected);
    }
    public Task<IReadOnlyList<CardModel>> ChooseCardsAsync(CardSelectionRequest request)
    {
        if (lockstep && request.Bundles is { } bundles)
        {
            var obs = ObservationEncoder.EncodeCardSelectionDecision(run, request, request.Candidates, 0);
            int slot = Ask(obs, new { bundles = bundles.Select(b => b.Select(Card)) }, "LockstepBundle");
            var representative = ActionDecoder.DecodeCardSelectionChoice(slot, request.Candidates);
            return Task.FromResult<IReadOnlyList<CardModel>>([representative]);
        }
        var remaining = request.Candidates.ToList();
        var chosen = new List<CardModel>();
        // These three original v0.114.0 relic pickup paths use CardSelectorPrefs
        // with these exact prompts. Other callbacks keep the source attribution
        // from the simulator and leave the missing original prompt unspecified.
        (string? promptKey, string? nativeSource) = (request.Source is RelicModel && !request.IsLiveCombatSelection && request.MinCount == 1 && request.MaxCount == 1
            ? request.Source?.Id.Entry : null) switch {
            "NEW_LEAF" => ("TO_TRANSFORM","FromDeckForTransformation"),
            "POMANDER" => ("TO_UPGRADE","FromDeckForUpgrade"),
            "PRECISE_SCISSORS" => ("TO_REMOVE","FromDeckForRemoval"),
            _ => ((string?)null,(string?)null) };
        if (!request.IsBundleSelection && Player.PlayerCombatState is { } pcs && remaining.Any(c => pcs.DrawPile.Cards.Contains(c)))
            remaining = remaining.OrderBy(PublicCardKey, StringComparer.Ordinal).ToList();
        bool confirmAtLimit = RequireManualConfirmationGetter?.Invoke(request)
            ?? (request.Source is Sts2Sim.Core.Models.Relics.Kifuda && request.MinCount >= 1);
        while ((chosen.Count < request.MaxCount && remaining.Count > 0) || (confirmAtLimit && chosen.Count > 0))
        {
            var obs = ObservationEncoder.EncodeCardSelectionDecision(run, request, remaining, chosen.Count);
            bool equivalentHeadbuttChoices = request.Source is Sts2Sim.Core.Models.Cards.Headbutt &&
                request.IsLiveCombatSelection && request.MinCount == 1 && request.MaxCount == 1 &&
                !request.Cancelable && !request.IsBundleSelection && chosen.Count == 0 && remaining.Count > 1 &&
                remaining[0] is (Sts2Sim.Core.Models.Cards.StrikeIronclad or Sts2Sim.Core.Models.Cards.DefendIronclad) &&
                remaining.All(c => c.Affliction is null && c.Enchantments.Count == 0 &&
                    c.CompareTo(remaining[0]) == 0 && PublicCardKey(c) == PublicCardKey(remaining[0]));
            // SpireHost merges pile candidates into canonical classes before its AutoSingle step.
            bool equivalentCombatPileChoices = request.IsLiveCombatSelection && !request.Cancelable &&
                !confirmAtLimit && !request.IsBundleSelection &&
                request.MinCount == request.MaxCount && chosen.Count < request.MinCount && remaining.Count > 1 &&
                remaining[0].Pile?.Type is (PileType.Discard or PileType.Draw or PileType.Exhaust) &&
                remaining.All(c => ReferenceEquals(c.Pile, remaining[0].Pile) &&
                    c.CompareTo(remaining[0]) == 0 && PublicCardKey(c) == PublicCardKey(remaining[0]));
            bool equivalentEventChoices = !request.IsLiveCombatSelection && !request.Cancelable &&
                !confirmAtLimit && !request.IsBundleSelection &&
                request.MinCount == request.MaxCount && chosen.Count < request.MinCount && remaining.Count > 1 &&
                remaining[0].Pile?.Type == PileType.Deck &&
                remaining.All(c => c.Pile?.Type == PileType.Deck &&
                    c.CompareTo(remaining[0]) == 0 && PublicCardKey(c) == PublicCardKey(remaining[0]));
            int slot = Ask(obs, new { source = request.Source?.Id.Entry, promptKey, nativeSource, request.IsLiveCombatSelection,
                choices = remaining.Select(Card), selected = chosen.Select(Card), equivalentHeadbuttChoices,
                equivalentEventChoices, equivalentCombatPileChoices });
            if (slot == ActionSpaceLayout.CardSelectionConfirmIndex) break;
            if (slot == ActionSpaceLayout.CardSelectionCancelIndex) { chosen.Clear(); break; }
            var card = ActionDecoder.DecodeCardSelectionChoice(slot, remaining);
            chosen.Add(card);
            remaining.Remove(card);
        }
        return Task.FromResult<IReadOnlyList<CardModel>>(chosen);
    }
}

sealed class PolicyClosedException : Exception;
