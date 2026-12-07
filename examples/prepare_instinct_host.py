"""Build a player-view Instinct host for the frozen v0.114.0 Ironclad panel."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

from instinct_visibility import patch_instinct_visibility


GAME_SHA = "ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d"
PROFILE_SHA = "8ac1e0529f6c2ab22ae9e3c0a5e043e40206e9dac0044d6284be042231f53430"
ENGLISH_TEXT_SHA = "4133bc7b5a72d5eb4a6f14ae5630e1202c2ff8a50fc12edce88313f4fc9e50b0"


def replace_once(path, before, after):
    content = path.read_text(encoding="utf-8-sig")
    if content.count(before) != 1:
        raise ValueError(f"Source differs from the pinned host at {path.name}: {before[:80]}")
    path.write_text(content.replace(before, after), encoding="utf-8")


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {path}")


def verify_english_text(folder):
    # Missing event labels can stop a real run when the host renders a button.
    digest = hashlib.sha256()
    for path in sorted(folder.glob("*.json"), key=lambda entry: entry.name):
        digest.update(path.name.encode("utf-8") + b"\0")
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    if digest.hexdigest() != ENGLISH_TEXT_SHA:
        raise ValueError("Use the English localization extracted from your v0.114.0 game")


def configure_windows_timer(program):
    replace_once(program, "    static void Main(string[] args)\n    {", '''    [System.Runtime.InteropServices.DllImport("winmm.dll", ExactSpelling = true)]
    private static extern uint timeBeginPeriod(uint milliseconds);

    [System.Runtime.InteropServices.DllImport("winmm.dll", ExactSpelling = true)]
    private static extern uint timeEndPeriod(uint milliseconds);

    static void Main(string[] args)
    {
        // The existing quiescence loop requests 1 ms sleeps. Windows can
        // otherwise round each request up to a system timer tick.
        if (OperatingSystem.IsWindows() && timeBeginPeriod(1) == 0)
            AppDomain.CurrentDomain.ProcessExit += (_, _) => timeEndPeriod(1);''')


def prepare(args):
    work = args.dest.resolve()
    sdk = args.dotnet.resolve(strict=True)
    source = args.source.resolve(strict=True) / "sts2-pycli"
    game = args.game_lib.resolve(strict=True)
    verify(game / "sts2.dll", GAME_SHA)
    verify(args.profile, PROFILE_SHA)
    verify_english_text(args.locale)
    if work.exists():
        raise ValueError(f"Use a new output directory: {work}")
    work.mkdir(parents=True)
    for folder in ("src", "tools/IlPatcher"):
        shutil.copytree(source / folder, work / folder, ignore=shutil.ignore_patterns("bin", "obj"))
    host = work / "src/Sts2Headless"
    libraries = work / "lib/v0.114.0"
    libraries.mkdir(parents=True)
    for file in game.glob("*.dll"):
        if file.name != "GodotSharp.dll":
            shutil.copy2(file, libraries / file.name)
    shutil.copytree(args.locale, libraries / "localization_eng")
    # This is the same Restore() implementation used to prepare the reference
    # panel. It resets the entire progress singleton and round-trips unlocks.
    shutil.copy2(args.profile_helper, host / "BaselineProfile.cs")
    referee = host / "RefereeRng.cs"
    replace_once(referee, 'Environment.GetEnvironmentVariable("STS2_REFEREE") == "1";', 'true;')
    replace_once(referee, 'Mode || Environment.GetEnvironmentVariable("STS2_KEYED_RNG") == "1";', 'false;')
    for name in ("CRYSTAL_SPHERE_INTERACTIVE", "TRIAL_DOUBLE_DOWN_ABANDONS", "INTERACTIVE_REWARDS", "INTERACTIVE_TURN_START_PICKS"):
        replace_once(referee, f'Keyed || Environment.GetEnvironmentVariable("STS2_{name}")', f'Mode || Environment.GetEnvironmentVariable("STS2_{name}")')
    program = host / "Program.cs"
    configure_windows_timer(program)
    replace_once(program, 'if (cmdType is "start_run" or "referee_selftest")', 'if (Referee.Keyed && (cmdType is "start_run" or "referee_selftest"))')
    replace_once(program, 'Referee.Keyed || (cmd.TryGetProperty("interactive_potion_swap"', 'Referee.Mode || (cmd.TryGetProperty("interactive_potion_swap"')
    simulator = host / "RunSimulator.cs"
    replace_once(simulator, "var player = CreatePlayer(character, playedSave, profile);", '''var unlock = BaselineProfile.Restore();
            var model = ModelDb.AllCharacters.First(c => c.Id.Entry.Equals(character, StringComparison.OrdinalIgnoreCase));
            var player = Player.CreateForNewRun(model, unlock, 1uL);''')
    # These gates select the referee's game mechanics, diagnostics and public
    # inputs. They previously used Keyed as shorthand for both features.
    for condition in ('Referee.Keyed && card.IsMutable', 'profile != null && Referee.Keyed',
                      'profile != null && !Referee.Keyed', '!playedSave && !Referee.Keyed',
                      '!Referee.Keyed && Environment.GetEnvironmentVariable("STS2_REVEAL_DRAW_ORDER")',
                      '!Referee.Keyed && Environment.GetEnvironmentVariable("STS2_CRYSTAL_SPHERE_REVEAL")',
                      'if (Referee.Keyed)'):
        replace_once(simulator, condition, condition.replace('Referee.Keyed', 'Referee.Mode'))
    replace_once(simulator, "RunManager.Instance.ForceDiscoveryOrderModifications = profile != null;", "RunManager.Instance.ForceDiscoveryOrderModifications = true;")
    replace_once(simulator, 'Log("Entered Act 0");', '''Log("Entered Act 0");
            if (Environment.GetEnvironmentVariable("STS2_AUDIT_OPENER") is string auditPath)
            {
                var initial = System.Text.Json.JsonSerializer.Serialize(RunManager.Instance.ToSave(null),
                    JsonSerializationUtility.GetTypeInfo<SerializableRun>());
                File.WriteAllText(auditPath, initial);
            }''')
    patch_instinct_visibility(host)
    environment = dict(os.environ, DOTNET_CLI_HOME=str(work / "dotnet-home"),
                       DOTNET_CLI_TELEMETRY_OPTOUT="1", NUGET_PACKAGES=str(work / "packages"))
    source_option = ["--source", str(args.packages.resolve(strict=True)), "-p:NuGetAudit=false"]
    def dotnet(*argv):
        subprocess.run([str(sdk), *argv], env=environment, cwd=work, check=True)
    patcher = work / "tools/IlPatcher/IlPatcher.csproj"
    project = host / "Sts2Headless.csproj"
    dotnet("build", str(patcher), "-c", "Release", *source_option)
    dotnet(str(patcher.parent / "bin/Release/net9.0/IlPatcher.dll"), str(libraries / "sts2.dll"))
    dotnet("build", str(project), "-c", "Release", "-p:GameVersion=v0.114.0", *source_option)
    output = host / "bin/v0.114.0/Release/net9.0"
    shutil.copy2(args.profile, output / "veteran-profile.json")
    print(output / "Sts2Headless.dll")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "dest", "game-lib", "locale", "profile", "profile-helper", "packages", "dotnet"):
        parser.add_argument("--" + flag, required=True, type=Path)
    prepare(parser.parse_args())
