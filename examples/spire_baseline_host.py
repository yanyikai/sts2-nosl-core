"""Prepare a disposable copy of the SpireNet v2.1 host source for the strict NoSL panel."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


MARKER = "STS2-NOSL-V21-PUBLIC-OBS-V2"
FORECAST_FILE = Path("host/SpireHost.Obs/Encoding/ObsEncoder.Forecast.cs")
LEAK_TEST_FILE = Path("host/SpireHost.Obs/Tests/LeakTests.cs")
PROTOCOL_FILE = Path("host/SpireHost.Obs/Protocol/ProtocolServer.cs")
PROFILE_FILE = Path("host/SpireHost.Core/Boot/VeteranProfile.cs")
FORECAST_INPUT_SHA = "091fcca31710be86587f1c0b9b1f7b918dd54334a7e588fcb634bbfb15c515a8"
LEAK_TEST_INPUT_SHA = "084fc1cfd0f0968d9df51bbcf54fdd0b18c7641eeea91868280ba7e4d732c28a"
GAME_SHA256 = "ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d"
PROTOCOL_INPUT_SHA = "f688450551837c84f76e1f6b95044b2f03a60f57dc20965fd74022fb686a0aba"
PROFILE_INPUT_SHA = "2cf089206cc2159521377bcf0c36833a072707cdefb87ce34678c0800f6bfb0e"
BUNDLE_SHA256 = "930ad636b677c4088f68aa3490191884b474cc43877fa27d872951e9524fd6eb"

# Preserve the checkpoint's two future horizons and published UNKNOWN encoding.
# The function has no dependency on the enemy's move state, history or random choices.
PUBLIC_FORECAST = """using System;
using MegaCrit.Sts2.Core.Entities.Creatures;
using SpireHost.Obs.Schema;

[assembly: System.Reflection.AssemblyMetadata("NoSLForecast", "STS2-NOSL-V21-PUBLIC-OBS-V2")]

namespace SpireHost.Obs.Encoding;

public sealed partial class ObsEncoder
{
    private void EncodeForecast(Creature _, int ownerRow)
    {
        Stats.ForecastBlocks++;
        for (int ahead = 1; ahead <= 2; ahead++)
        {
            Span<int> row = _w.AddForecastRow();
            row[ForecastC.OwnerRow] = ownerRow;
            for (int seat = 0; seat < 4; seat++)
            {
                row[ForecastC.DmgSeat0 + seat] = -1;
            }
            row[ForecastC.Flags] = ForecastFlag.NoIntents;
            row[ForecastC.Ahead] = ahead;
            row[ForecastC.Class] = ForecastClass.Unknown;
            row[ForecastC.MoveOrd] = -1;
            row[ForecastC.ShownOrd] = -1;
        }
    }
}
"""


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def strict_auxiliary_fields(source):
    # P08/P09 change only hidden fields while preserving everything rendered on screen.
    # NoSL drops synthetic summaries that report different answers for those public-equivalent states.
    patches = {
        "ObsEncoder.Items.cs": ("b3a23d4a18702978aaacecfa5c90a1364c652a0856da2923e7f64dfcf68447c7", [
            ('''        if (Options.PublicInputsV2 && zone == ItemZone.Owned && IsRelicTriggerArmed(relic))
        {
            f |= RelicFlag.TriggerArmed;
        }''', '        // NoSL: keep displayed counters/status, omit the synthetic private latch bit.'),
        ]),
        "ObsEncoder.Calc.cs": ("eebd2efd22e5b19c81deafd39e317b454c6c5239c022630ea7bab750583c5c11", [
            ('''                int ei = owner - allyCount;
                SkittishPower? sk = ei >= 0 && ei < _cs._enemies.Count ? _cs._enemies[ei].GetPower<SkittishPower>() : null;
                if (sk == null || !sk.HasGainedBlockThisTurn)
                {
                    guarded[f] = true;
                }''', '                guarded[f] = true; // NoSL: publicly displayed Skittish may still grant block.'),
        ]),
        "ObsEncoder.PublicV2.cs": ("67080a00a4636c2c5d6224a2c413999d11d7761ef06aa57b8144b3c36d3abbf5", [
            ('''            if (enemy != null)
            {
                IReadOnlyList<PowerModel> epowers = enemy.Powers;
                for (int pi = 0; pi < epowers.Count; pi++)
                {
                    if (epowers[pi] is ImpaledPower imp && ReferenceEquals(imp.Applier, player.Creature))
                    {
                        stuckArrows += imp.Arrows.Count;
                    }
                }
            }''', '            // NoSL: the per-foe arrow attribution reads hidden Impaled instance data.'),
            ('if (pw is SkittishPower sk && !sk.HasGainedBlockThisTurn)', 'if (pw is SkittishPower) // NoSL: use only the public power'),
        ]),
    }
    for filename, (digest, edits) in patches.items():
        path = source / "host/SpireHost.Obs/Encoding" / filename
        current = path.read_text(encoding="utf-8-sig")
        original = current
        for old, new in edits:
            original = original.replace(new, old)
        if sha(original) != digest or any(original.count(old) != 1 for old, new in edits):
            raise ValueError(f"Unknown upstream version or local edits at {path}")
        updated = original
        for old, new in edits:
            updated = updated.replace(old, new)
        if current != updated:
            path.write_text(updated, encoding="utf-8", newline="\n")


def prepare_source(source):
    strict_auxiliary_fields(source)
    forecast = source / FORECAST_FILE
    audit = source / LEAK_TEST_FILE
    before_forecast = forecast.read_text(encoding="utf-8-sig")
    before_audit = audit.read_text(encoding="utf-8-sig")
    protocol = source / PROTOCOL_FILE
    before_protocol = protocol.read_text(encoding="utf-8-sig")
    profile_anchor = "            DebugForcedHp = forcedHp,"
    fixed_profile = profile_anchor + "\n            DebugWongoPoints = 0,"
    original_protocol = before_protocol.replace(fixed_profile, profile_anchor)
    if sha(original_protocol) != PROTOCOL_INPUT_SHA or original_protocol.count(profile_anchor) != 1:
        raise ValueError(f"Unknown upstream version or local edits at {protocol}")
    profile = source / PROFILE_FILE
    before_profile = profile.read_text(encoding="utf-8-sig")
    snapshot_anchor = "        _snapshotJson = JsonSerializationUtility.ToJson(ser);"
    pinned_snapshot = snapshot_anchor + '''
        string? profilePath = Environment.GetEnvironmentVariable("STS2_NOSL_VETERAN_PROFILE");
        if (!string.IsNullOrEmpty(profilePath))
        {
            if (System.IO.File.Exists(profilePath))
                _snapshotJson = System.IO.File.ReadAllText(profilePath, Encoding.UTF8);
            else if (Environment.GetEnvironmentVariable("STS2_NOSL_EXPORT_PROFILE") == "1")
                System.IO.File.WriteAllText(profilePath, _snapshotJson, new UTF8Encoding(false));
            else
                throw new System.IO.FileNotFoundException("Expected the frozen synthetic veteran profile", profilePath);
        }'''
    original_profile = before_profile.replace(pinned_snapshot, snapshot_anchor)
    if sha(original_profile) != PROFILE_INPUT_SHA or original_profile.count(snapshot_anchor) != 1:
        raise ValueError(f"Unknown upstream version or local edits at {profile}")
    # Exercise the same additional channels as the release model, including the
    # P04 test that swaps the internal enemy move while preserving its displayed intents.
    options = "MapInCombat = true, DeckInCombat = true, UpgradePreviews = true, TargetPreviews = true"
    active = options + ", Forecast = true, Calc = true, KnownDrawPositions = true, PublicInputsV2 = true"
    # When requested, exercise the exact production reset mask at all three probe allocation sites.
    audit_hook = '\n        if (int.TryParse(Environment.GetEnvironmentVariable("STS2_NOSL_AUDIT_FLAGS"), out int frozenFlags)) enc.Options = EncoderOptions.FromResetFlags(frozenFlags, 0, -1);'
    report_anchor = 'kind = "obs-leak-test",'
    report_flags = report_anchor + '\n            nosl_reset_flags = int.TryParse(Environment.GetEnvironmentVariable("STS2_NOSL_AUDIT_FLAGS"), out int reportFlags) ? reportFlags : -1,'
    original_audit = before_audit.replace(audit_hook, "").replace(report_flags, report_anchor).replace(active, options)
    if before_forecast != PUBLIC_FORECAST and sha(before_forecast) != FORECAST_INPUT_SHA:
        raise ValueError(f"Unknown upstream version or local edits at {forecast}")
    if sha(original_audit) != LEAK_TEST_INPUT_SHA or original_audit.count(options) != 3:
        raise ValueError(f"Unknown upstream version or local edits at {audit}")
    updated_audit = original_audit.replace(options, active).replace(report_anchor, report_flags)
    updated_audit = '\n'.join(line + audit_hook if 'enc.Options = new EncoderOptions {' in line else line for line in updated_audit.split('\n'))
    for path, old, new in ((forecast, before_forecast, PUBLIC_FORECAST),
                           (protocol, before_protocol, original_protocol.replace(profile_anchor, fixed_profile)),
                           (profile, before_profile, original_profile.replace(snapshot_anchor, pinned_snapshot)),
                           (audit, before_audit, updated_audit)):
        if old != new:
            path.write_text(new, encoding="utf-8", newline="\n")
    print(f"Prepared the strict observation encoder in {source}.", flush=True)


def build_and_check(source, game, dotnet, observation_flags=(795, 6939, 15131)):
    # Generated and game-derived files stay in the disposable private checkout.
    host = source / "host"
    audit = host / "out/nosl-audit"
    audit.mkdir(parents=True, exist_ok=True)
    sdk = dotnet.parent
    env = os.environ.copy()
    env.update(DOTNET_ROOT=str(sdk), DOTNET_ROOT_X64=str(sdk), DOTNET_CLI_HOME=str(audit / "dotnet-home"),
               DOTNET_GENERATE_ASPNET_CERTIFICATE="false", DOTNET_CLI_TELEMETRY_OPTOUT="1",
               NUGET_PACKAGES=str(audit / "nuget"), SPIREHOST_GAME_DIR=str(host / "game"))
    env["PATH"] = str(sdk) + os.pathsep + env["PATH"]
    profile_path = source.parent / "veteran-profile.json"
    env["STS2_NOSL_VETERAN_PROFILE"] = str(profile_path)

    def run(*args):
        subprocess.run([str(arg) for arg in args], cwd=source, env=env, check=True)

    def build(project):
        run(dotnet, "build", project, "-c", "Release", "-nodeReuse:false", "-p:UseSharedCompilation=false",
            "-p:NuGetAudit=false", "-maxcpucount:1", "--verbosity", "minimal")

    # Upstream's preparer checks both the game DLL and the English resource bundle before copying.
    # Also accept a pre-prepared 19-file game directory (e.g. Inspire private $base/game) and verify pins below.
    if not (host / "game/sts2.dll").exists():
        if (game / "sts2.dll").exists() and (game / "fair-localization-eng.json").exists():
            shutil.copytree(game, host / "game")
        else:
            run(sys.executable, "-B", host / "tools/prepare_game_dir.py", game)
    for name, digest in (("sts2.dll", GAME_SHA256), ("fair-localization-eng.json", BUNDLE_SHA256)):
        with (host / "game" / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                raise ValueError(f"Expected the original v0.114.0 {name}")
    build(host / "tools/Publicizer/Publicizer.csproj")
    run(dotnet, host / "out/bin/Publicizer/release/Publicizer.dll", host / "game/sts2.dll",
        host / "publicized/sts2.dll", "--expect-sha256", GAME_SHA256)
    project = host / "SpireHost/SpireHost.csproj"
    binary = host / "out/bin/SpireHost/release/SpireHost.dll"
    build(project)
    export = host / "out/vocab-export"
    report = audit / "vocab-export.json"
    env["STS2_NOSL_EXPORT_PROFILE"] = "1"
    run(dotnet, binary, "--export-vocab", export, "--merge", host / "vocab/vocab.json", "--out", report)
    env.pop("STS2_NOSL_EXPORT_PROFILE")
    (audit / "veteran-profile.sha256").write_text(hashlib.sha256(profile_path.read_bytes()).hexdigest() + "\n")
    meta = json.loads(report.read_text(encoding="utf-8-sig"))
    if (meta["vocab_hash_hex"], meta["catalog_hash_hex"], meta["merge_report"]) != ("0x82D83FD5", "0x94BE17D6", []):
        raise ValueError(f"Unexpected export from v0.114.0. Inspect {report}")
    shutil.copyfile(export / "catalog.json", host / "vocab/catalog.json")
    build(project)
    run(dotnet, binary, "obs", "--selftest", "--cases", "audit", "--out", audit / "encoder-audit.json")
    # The upstream default probes 12 unrelated game seeds, scenario-specific screens, and hidden-state perturbations.
    run(dotnet, binary, "obs", "--leak-test", "--structured-refs", "--out", audit / "observation-leak-test.json")
    for flags in observation_flags:
        env["STS2_NOSL_AUDIT_FLAGS"] = str(flags)
        run(dotnet, binary, "obs", "--leak-test", "--reset-flags", flags, "--out", audit / f"observation-flags-{flags}.json")
    print(f"Build, export checks, and observation audit passed. Reports are in {audit}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Disposable SpireNet v2.1 source tree")
    parser.add_argument("--game", type=Path, help="With your v0.114.0 install, also build and check the real host")
    parser.add_argument("--dotnet", type=Path, help=".NET 9 SDK executable (default: dotnet on PATH)")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    prepare_source(source)
    if args.game:
        dotnet = args.dotnet or shutil.which("dotnet")
        if not dotnet:
            parser.error("--game requires a .NET 9 SDK. Supply its path with --dotnet.")
        build_and_check(source, args.game.resolve(strict=True), Path(dotnet).resolve(strict=True))
