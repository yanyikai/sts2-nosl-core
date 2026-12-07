using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;

if (args.Length is < 2 or > 3 || (args.Length == 3 && args[2] != "--expect-fixed"))
    throw new ArgumentException("Provide the SpireHost game and executable directories and optionally --expect-fixed.");
string gameBin = Path.GetFullPath(args[0]), hostBin = Path.GetFullPath(args[1]);
AssemblyLoadContext.Default.Resolving += (context, reference) =>
{
    var path = Path.Combine(hostBin, reference.Name + ".dll");
    return File.Exists(path) ? context.LoadFromAssemblyPath(path) : null;
};
Run(gameBin, hostBin, args.Length == 3);

[MethodImpl(MethodImplOptions.NoInlining)]
static void Run(string game, string host, bool fixedBuild)
{
    SpireHost.Boot.GameAssemblies.Install(game); // Checks the original v0.114.0 DLL hash.
    RunCases(host, fixedBuild);
}

[MethodImpl(MethodImplOptions.NoInlining)]
static void RunCases(string host, bool fixedBuild)
{
    var original = OriginalParity.Open(host);
    foreach (bool overrideCost in new[] { false, true })
    {
        var game = OriginalParity.Play(original, overrideCost);
        var sim = SimulatorParity.Play(overrideCost).GetAwaiter().GetResult();
        Console.WriteLine(JsonSerializer.Serialize(new { overrideCost, game, sim }));
        var board = new Board(50, 70, 0, "FUZZY_WURM_CRAWLER", 58, 58, 0, 6, 1, 0, 0, "");
        var expected = new Battle(board, 2, ["APOTHEOSIS", "DISTRACTION"], false, 1,
            ["APOTHEOSIS", "DISTRACTION", "END_TURN"]);
        var target = new Battle(board with { Exhaust = "APOTHEOSIS" }, 0, ["DISTRACTION"], true, 0,
            ["DISTRACTION", "END_TURN"]);
        if (!game[0].Matches(expected) || !sim[0].Matches(expected) || !game[1].Matches(target)
            || !sim[1].Matches(overrideCost && !fixedBuild ? target with { DistractionCost = 1, Legal = ["END_TURN"] } : target))
            throw new InvalidOperationException("Unexpected hand, energy, upgrade or legal action.");
    }
}

record Board(int Hp, int MaxHp, int Block, string Enemy, int EnemyHp, int EnemyMaxHp, int EnemyBlock,
             int AttackDamage, int AttackHits, int DrawCount, int DiscardCount, string Exhaust);

record Battle(Board Board, int Energy, string[] Hand, bool Upgraded, int DistractionCost, string[] Legal)
{
    public bool Matches(Battle other) => Board == other.Board && Energy == other.Energy
        && Hand.SequenceEqual(other.Hand) && Upgraded == other.Upgraded
        && DistractionCost == other.DistractionCost && Legal.SequenceEqual(other.Legal);
}
