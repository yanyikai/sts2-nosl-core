using System.Runtime.Loader;
using System.Security.Cryptography;
using System.Text.Json;
using GameCard = MegaCrit.Sts2.Core.Models.Cards.Distraction;
using GameCost = MegaCrit.Sts2.Core.Entities.Cards.CostModifiers;
using SimCard = Sts2Sim.Core.Models.Cards.Distraction;

if (args.Length is < 1 or > 2 || (args.Length == 2 && args[1] != "--expect-fixed"))
    throw new ArgumentException("Pass the game assembly directory and optionally --expect-fixed.");
var gameBin = Path.GetFullPath(args[0]);
using (var input = File.OpenRead(Path.Combine(gameBin, "sts2.dll")))
{
    if (Convert.ToHexString(SHA256.HashData(input)) != "DDCEB87905B6096DEB7BE975922E24A53992453675DF26DF545B1C46B1826C5D")
        throw new InvalidDataException("This comparison requires the pinned v0.114.0 game DLL.");
}
AssemblyLoadContext.Default.Resolving += (context, name) =>
{
    var file = Path.Combine(gameBin, name.Name + ".dll");
    return File.Exists(file) ? context.LoadFromAssemblyPath(file) : null;
};
return CompareCosts.Run(args.Length == 2);

static class CompareCosts
{
    public static int Run(bool fixedBuild)
    {
        MegaCrit.Sts2.Core.Models.ModelDb.Init([typeof(GameCard)]);
        foreach (var absolute in new int?[] { null, 0, 1, 2 })
        {
            var original = MegaCrit.Sts2.Core.Models.ModelDb.Card<GameCard>().ToMutable();
            var simulation = (SimCard)new SimCard().MutableClone();
            if (absolute.HasValue)
            {
                original.EnergyCost.SetThisTurn(absolute.Value);
                simulation.SetTemporaryCostOverrideThisTurn(absolute.Value);
            }
            var beforeGame = original.EnergyCost.GetWithModifiers(GameCost.Local);
            var beforeSim = simulation.LocalEnergyCost;
            original.UpgradeInternal(silent: true);
            simulation.Upgrade();
            var afterGame = original.EnergyCost.GetWithModifiers(GameCost.Local);
            var afterSim = simulation.LocalEnergyCost;
            Console.WriteLine(JsonSerializer.Serialize(new { absolute, beforeGame, beforeSim, afterGame, afterSim }));
            if (beforeGame != (absolute ?? 1) || beforeGame != beforeSim || afterGame != 0 || afterSim != (fixedBuild ? afterGame : absolute ?? 0))
                return 1;
        }
        return 0;
    }
}
