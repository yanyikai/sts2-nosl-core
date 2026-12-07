"""Prepare a fresh SpireHost tree with single-pass CardCmd.Transform observation."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys


HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parents[1]
OBSERVER = Path("host/SpireHost.Driver/DrawPileKnowledgePatches.cs")
ORIGINAL = "e2113de7dabf0791e8c4fc864d01765e1da9b5258d15ebbeb83567d75f5328e0"
CORRECTED = "25672b3122d2a01fac64c5a733e49a6f7d8ce34d213d0fea6f2a9df0f0630d64"


def source_hash(path):
    # Git checkouts can have CRLF on Windows. The audit hashes the released LF source.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main(args):
    template = args.template.resolve(strict=True)
    output = args.out.resolve()
    if output.exists() or output.is_relative_to(template) or template.is_relative_to(output):
        raise ValueError("Use a new output directory outside the public source tree")
    if any((template / "host" / name).exists() for name in ("out", "game", "publicized")):
        raise ValueError("Supply the untouched public SpireNet release as template")
    if source_hash(template / OBSERVER) != ORIGINAL:
        raise ValueError("Unexpected upstream observer source")
    if source_hash(template / "host/SpireHost.Obs/Encoding/ObsEncoder.Calc.cs") != "eebd2efd22e5b19c81deafd39e317b454c6c5239c022630ea7bab750583c5c11":
        raise ValueError("Supply the SpireNet v2.1 release, whose encoder differs from later commits")
    if args.advisor and (output.is_relative_to(args.advisor.resolve()) or args.advisor.resolve().is_relative_to(output)):
        raise ValueError("Use a new output outside the Advisor checkout")
    if args.game and (output.is_relative_to(args.game.resolve()) or args.game.resolve().is_relative_to(output)):
        raise ValueError("Use a new output outside the game install")
    shutil.copytree(template, output, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    patch = HERE / "spirenet-materialize-transform-input.patch"
    for options in (["--check"], []):
        subprocess.run(["git", "apply", "--no-index", *options, str(patch)], cwd=output, check=True)
    if source_hash(output / OBSERVER) != CORRECTED:
        raise ValueError("Patched observer source does not match the tested version")
    if args.advisor:
        prepare = [EXAMPLES / "prepare_spire_advisor_fool.py", "--source", output, "--advisor", args.advisor.resolve(strict=True)]
    else:
        prepare = [EXAMPLES / "spire_baseline_host.py", output]
    if args.game:
        prepare.extend(["--game", args.game.resolve(strict=True)])
    if args.dotnet:
        prepare.extend(["--dotnet", args.dotnet.resolve(strict=True)])
    subprocess.run([sys.executable, *map(str, prepare)], check=True)
    if source_hash(output / OBSERVER) != CORRECTED:
        raise ValueError("The host preparer replaced the validated observer")
    print(f"Observer source SHA-256 (LF): {CORRECTED}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True, help="Untouched public SpireNet v2.1 release")
    parser.add_argument("--out", type=Path, required=True, help="New, previously nonexistent directory")
    parser.add_argument("--advisor", type=Path, help="SpireAdvisor v1.7.2 for the alternate Fool host")
    parser.add_argument("--game", type=Path, help="Also build and run the original host's standard observation audits")
    parser.add_argument("--dotnet", type=Path, help="Path to the .NET 9 SDK executable for --game")
    main(parser.parse_args())
