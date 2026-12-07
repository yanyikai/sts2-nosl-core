"""Apply the multi-character observation restrictions to a private AlphaDefect v0.114.0 build."""


def apply_observation_guards(host):
    obs = host / "Engine" / "Obs"

    def edit(path, before, after, count=1):
        code = path.read_text(encoding="utf-8-sig")
        if code.count(before) != count:
            raise ValueError(f"Unexpected AlphaDefect source at {path.name}: {before[:65]}")
        path.write_text(code.replace(before, after), encoding="utf-8")

    regent = obs / "Characters" / "Regent.cs"
    run = host / "Engine" / "RunSession.cs"
    edit(run, "    public void Choose(Decision d, int index)\n    {\n        Steps++;",
         "    public void Choose(Decision d, int index)\n    {\n        Observation.DrawTop.LastSelection = null;\n        Steps++;")
    edit(run, "        bool upgradeAny = pc.Info?", """        void ResolveChosen()
        {
            Observation.DrawTop.LastSelection = _selected.Count == 1 ? pc.Options[_selected[0]] : null;
            pc.Resolve(_selected.ToList());
        }
        bool upgradeAny = pc.Info?""")
    edit(run, "if (_selected.Count >= max) pc.Resolve(_selected.ToList());",
         "if (_selected.Count >= max) ResolveChosen();")
    edit(run, '() => pc.Resolve(_selected.ToList())', '() => ResolveChosen()')
    edit(regent, "sealed class Pending { public CardPilePosition Pos; public CardPile? Pile; }",
         """public static CardModel? LastSelection;
        sealed class Pending { public CardPilePosition Pos; public CardPile? Pile; public bool SelectedAlone; }""")
    edit(regent, "new Pending { Pos = position, Pile = newPile }",
         """new Pending { Pos = position, Pile = newPile,
                        SelectedAlone = ReferenceEquals(c, LastSelection) &&
                            (cards is ICollection<CardModel> { Count: 1 } or IReadOnlyCollection<CardModel> { Count: 1 }) }""")
    original = regent.read_text(encoding="utf-8")
    start = original.index("        static void AfterAdd(")
    end = original.index("        static void AfterReset(", start)
    edit(regent, original[start:end], """        static void AfterAdd(CardPile __instance, CardModel card, int index)
        {
            if (!IsDraw(__instance)) return;
            var known = Of(__instance);
            if (PendingAdd.TryGetValue(card, out var add) && ReferenceEquals(add.Pile, __instance))
            {
                PendingAdd.Remove(card);
                if (add.Pos == CardPilePosition.Bottom) return;
                known.Clear();
                if (add.Pos == CardPilePosition.Top && add.SelectedAlone) known.Add(card);
                return;
            }
            known.Clear();
        }

        static void BeforeRemove(CardPile __instance, CardModel card) => AfterReset(__instance);
        static void AfterMoveTop(CardPile __instance, CardModel card) => AfterReset(__instance);
        static void AfterMoveBottom(CardPile __instance, CardModel card) => AfterReset(__instance);

""")
    original = regent.read_text(encoding="utf-8")
    start = original.index("        public static int Known(CardPile draw)")
    end = original.index("            return n;\n        }", start) + len("            return n;\n        }")
    edit(regent, original[start:end], """        public static int Known(CardPile draw)
        {
            if (draw.Cards.Count == 1) return 1;
            return KnownTop.TryGetValue(draw, out var known) ? known.Count : 0;
        }""")

    # Equal card IDs and upgrades do not imply identical temporary costs,
    # powers or instance values. Never take a physical top card on that basis.
    gains = obs / "Gains26.cs"
    edit(gains, "if (pile.Count > 0 && pile.All(c => SameCard(c, pile[0]))) known = pile.Count;", "")
    # Stock power amount, displayed counter and player's visible arrow slots
    # are retained. The extra exact per-target retrieval forecast is omitted.
    edit(obs / "Creatures.cs", "(_f[12], _f[13]) = ImpaledInfo(imp);", "(_f[12], _f[13]) = (0, 0);")
    edit(gains, "int n = imp?.Arrows.Count ?? 0, ctr = imp?.HitCounter ?? ImpaleHits, d = 0;",
         "int n = 0, ctr = ImpaleHits, d = 0;")
    edit(gains, "bool mine = tgt != null && tgt.GetPowerInstances<ImpaledPower>().Any(p => p.Applier == me.Creature && p.Arrows.Count > 0);",
         "bool mine = false;")
    endturn = obs / "EndTurn.cs"
    original = endturn.read_text(encoding="utf-8")
    start = original.index("int rc = card is MegaCrit.Sts2.Core.Models.Cards.Recall")
    end = original.index("DefaultIfEmpty(0).Max() : 0;", start) + len("DefaultIfEmpty(0).Max() : 0;")
    edit(endturn, original[start:end], "int rc = 0;")

    # Disable reflected power and relic state unless another field computes
    # the same fact explicitly from visible combat history. Model f[2] still
    # carries the displayed power counter.
    creatures = obs / "Creatures.cs"
    edit(creatures, "Begin(); _f[0] = pw.Amount;", "if (!pw.IsVisible) continue;\n            Begin(); _f[0] = pw.DisplayAmount;")
    edit(creatures, "_f[6] = PowerUsed(pw) ? 1 : 0;", "_f[6] = 0;")
    edit(creatures, "if (V20) PowerInternal(pw);", "")
    relics = obs / "Relics.cs"
    edit(relics, "_f[0] = r.DisplayAmount;", "_f[0] = r.ShowCounter ? r.DisplayAmount : 0;")
    edit(relics, "_f[6] = UsedThisCombat(r) ? 1 : 0;", "_f[6] = 0;")
    edit(relics, "if (V20) _f[8] = UsedThisTurn(r) ? 1 : 0;", "")
    for name in ("UsedThisCombat", "UsedThisTurn"):
        original = relics.read_text(encoding="utf-8")
        start = original.index(f"    static bool {name}(RelicModel r)")
        end = original.index("\n    }", start) + len("\n    }")
        # Derived previews which require an unverified armed flag omit its bonus.
        edit(relics, original[start:end], f"    static bool {name}(RelicModel r) => true;")
    edit(gains, 'if (rh + rd > 0 && me.Creature.GetPower<YahPower>() is { } yah && !InternalFlag(yah, "triggeredThisTurn")) en += yah.Amount;', "")
    edit(obs / "Characters" / "Fool.cs", "MegaCrit.Sts2.Core.Commands.ArrowCmd.CreatureIsImpaledByArrow(target)",
         "target.HasPower<MegaCrit.Sts2.Core.Models.Powers.ImpaledPower>()")
