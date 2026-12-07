"""Stage a private AlphaDefect headless host from an owned game installation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


SOURCE_LINES = {
    "v0.111.0": ("game-v0.111.0", "v0.111.0"),
    "v0.111.1": ("game-v0.111.0", "v0.111.0"),
    "v0.113.1": (".", "v0.113.1"),
    "v0.114.0": ("game-v0.114.0", "v0.114.0"),
}


def stage_veteran_profile(host, output, profile):
    """Use one synthetic SpireHost veteran profile as the starting state of every episode."""
    json.loads(profile.read_text(encoding="utf-8-sig"))
    # Keeping the immutable input beside the host makes worker processes independent
    # of their current working directory and of the real player's Steam profile.
    output.mkdir(exist_ok=True)
    shutil.copy2(profile, output / "veteran-profile.json")
    entry = host / "HeadlessRun.cs"
    code = entry.read_text(encoding="utf-8-sig")
    replacements = {
        'var actRng = new Rng(': 'var unlock = BaselineProfile.Restore();\n        var actRng = new Rng(',
        'GetRandomList(actRng, UnlockState.all,': 'GetRandomList(actRng, new UnlockState(new[] { unlock }),',
        'CreateForNewRun(character, UnlockState.all,': 'CreateForNewRun(character, unlock,',
        'RunManager.Instance.SetUpNewSingleplayer(state,': (
            'RunManager.Instance.ForceDiscoveryOrderModifications = state.GameMode == GameMode.Standard && !state.IsCustomGame;\n'
            '        RunManager.Instance.SetUpNewSingleplayer(state,'),
    }
    for before, after in replacements.items():
        if code.count(before) != 1:
            raise ValueError(f"Unexpected AlphaDefect run setup at {before}")
        code = code.replace(before, after)
    entry.write_text(code, encoding="utf-8")
    (host / "BaselineProfile.cs").write_text("""using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Saves.Validation;
using MegaCrit.Sts2.Core.Unlocks;

namespace Sts2Headless;

internal static class BaselineProfile
{
    static readonly string Snapshot = File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "veteran-profile.json"));

    internal static UnlockState Restore()
    {
        var parsed = JsonSerializationUtility.FromJson<SerializableProgress>(Snapshot);
        if (!parsed.Success || parsed.SaveData == null)
            throw new InvalidDataException("Cannot parse the synthetic veteran profile: " + parsed.ErrorMessage);
        var context = new DeserializationContext();
        var progress = ProgressState.FromSerializable(parsed.SaveData, context);
        if (context.Errors.Count != 0 || progress.NumberOfRuns <= 0 || progress.EnableFtues || progress.WongoPoints != 0)
            throw new InvalidDataException("Invalid synthetic veteran profile");
        SaveManager.Instance.Progress = progress;
        var unlock = SaveManager.Instance.GenerateUnlockStateFromProgress();
        return UnlockState.FromSerializable(unlock.ToSerializable());
    }
}
""", encoding="utf-8")


def prepare(args):
    source = args.source.resolve(strict=True)
    game = args.game.resolve(strict=True)
    dotnet = shutil.which(str(args.dotnet))
    if not dotnet:
        raise ValueError(f"dotnet executable not found: {args.dotnet}")
    dotnet = str(Path(dotnet).resolve())

    release = json.loads((game / "release_info.json").read_text(encoding="utf-8-sig"))
    version = release["version"]
    if version not in SOURCE_LINES:
        raise ValueError(f"Unsupported game {version!r}. Known source lines: {', '.join(SOURCE_LINES)}")
    subdir, source_version = SOURCE_LINES[version]
    engine = source / subdir / "engine"
    if (engine / "game_version.txt").read_text(encoding="utf-8-sig").strip() != source_version:
        raise ValueError(f"Unexpected host source version in {engine}")
    extractor = (source / subdir / "tools" / "extract_pck.py").resolve(strict=True)
    pck = (game / "SlayTheSpire2.pck").resolve(strict=True)
    library_dirs = [p for p in (game, *game.glob("data_*")) if (p / "sts2.dll").is_file()]
    if len(library_dirs) != 1:
        raise ValueError(f"Expected one game assembly directory under {game}, found {library_dirs}")
    libraries = library_dirs[0]

    version_dir = (args.dest / version).resolve()
    for original in (source, game):
        if version_dir.is_relative_to(original) or original.is_relative_to(version_dir):
            raise ValueError(f"Choose a staging directory separate from {original}")
    version_dir.mkdir(parents=True, exist_ok=True)
    # The compiled host embeds absolute paths. Keep each attempt at its final path,
    # so even a failed or simultaneous build cannot replace a working deployment.
    stage = Path(tempfile.mkdtemp(prefix="build-", dir=version_dir))
    print(f"Private deployment: {stage}", flush=True)
    assets = stage / "game"
    assets.mkdir()
    for library in sorted(libraries.glob("*.dll")):
        shutil.copy2(library, assets / library.name)
    shutil.copy2(game / "release_info.json", assets)
    digest = hashlib.sha256((assets / "sts2.dll").read_bytes()).hexdigest()
    print(f"Game {version} ({release.get('commit', 'unknown')}), sts2.dll SHA-256 {digest}")
    print(f"Host source: {subdir} ({source_version})", flush=True)
    resources = assets / "res"
    subprocess.run([sys.executable, "-I", "-X", "utf8", extractor, pck, resources,
                    "localization/eng/", "localization/zhs/", "localization/completion.json"], check=True)
    for language in ("eng", "zhs"):
        if not any((resources / "localization" / language).glob("*.json")):
            raise ValueError(f"No {language} localization found in {pck}")
    if not (resources / "localization" / "completion.json").is_file():
        raise ValueError(f"Missing localization/completion.json in {pck}")

    work = stage / "engine"
    host = work / "Sts2Headless"
    shutil.copytree(engine / "Sts2Headless", host, ignore=shutil.ignore_patterns("bin", "obj"))
    (work / "catalog").mkdir()
    for name in ("vocab.txt", "no_downside_relics.txt"):
        shutil.copy2(engine / "catalog" / name, work / "catalog")
    for name in ("Directory.Build.props", "Directory.Build.targets", "game_version.txt"):
        shutil.copy2(engine / name, work)
    env = dict(os.environ, STS2_GAME_DIR=str(assets), DOTNET_CLI_HOME=str(stage / "cli"),
               DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_GENERATE_ASPNET_CERTIFICATE="false")
    output = stage / "host"
    if args.public_multiclass:
        if version != "v0.114.0":
            raise ValueError("The public multi-character observation adapter targets v0.114.0")
        from alpha_baseline_observation import apply_observation_guards
        apply_observation_guards(host)
        output.mkdir(exist_ok=True)
        (output / "multiclass-observation.txt").write_text("public-draw-and-arrows-v1\n", encoding="ascii")
    if args.veteran_profile:
        if version != "v0.114.0":
            raise ValueError("The shared veteran-profile adapter targets game v0.114.0")
        stage_veteran_profile(host, output, args.veteran_profile.resolve(strict=True))
    subprocess.run([dotnet, "build", host / "Sts2Headless.csproj", "-c", "Release", "-o", output,
                    f"-p:Sts2GameDir={assets}", f"-p:Sts2GameVersion={version}",
                    "-p:UseSharedCompilation=false", "--nologo"], cwd=stage, env=env, check=True)

    dll = output / "Sts2Headless.dll"
    log = stage / "selfcheck.log"
    print(f"Selfcheck log: {log}", flush=True)
    with log.open("wb") as stream:
        result = subprocess.run([dotnet, dll, "selfcheck", "2"], cwd=stage, env=env,
                                stdout=stream, stderr=subprocess.STDOUT)
    sys.stdout.flush()
    sys.stdout.buffer.write(log.read_bytes())
    sys.stdout.buffer.flush()
    result.check_returncode()
    print(f"Verified host: {dll}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="AlphaDefect-Public repository root")
    parser.add_argument("--game", required=True, type=Path, help="Game directory containing release_info.json")
    parser.add_argument("--dest", required=True, type=Path, help="Private output parent, outside the game and source")
    parser.add_argument("--dotnet", default="dotnet", help=".NET 9 SDK executable or command on PATH")
    parser.add_argument("--veteran-profile", type=Path, help="Synthetic SpireHost veteran JSON with zero Wongo points")
    parser.add_argument("--public-multiclass", action="store_true", help="Restrict draw-pile and arrow forecasts for the multi-character evaluation")
    try:
        prepare(parser.parse_args())
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except (OSError, ValueError, KeyError) as error:
        sys.exit(str(error))
