"""Prepare a separate original-v0.114.0 SpireHost for the released SpireAdvisor Fool."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from spire_baseline_host import PUBLIC_FORECAST, build_and_check, prepare_source, sha


FLAGS = 134216475
WEIGHTS = "579f2cad5bc2076ba39a35d7050fe924ad33d67e2e74370f56037322ac9d52c0"
HOST_MANIFEST = "bf63ee709434bc647fde530899a9d1ea43dd178b6405750690deb6f0a66d0b31"
READER = "7517b0acd61c57140b3d66823bdcbf6ed444501575f0e6d75efac4f05e41bcc8"
RECORD = Path("host/out/nosl-audit/advisor-host-sources.json")


def reader_hash(advisor):
    server = advisor / "server"
    files = [*(server / "spire").glob("*.py"), server / "infer.py", server / "ux_guard.py"]
    lines = [f"{p.relative_to(server).as_posix()}:{sha(p.read_text(encoding='utf-8-sig'))}\n"
             for p in sorted(files, key=lambda p: p.as_posix())]
    return sha("".join(lines))


def substitute(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f"Expected {count} source matches for {old!r}")
    return text.replace(old, new)


def prepare_advisor(source, advisor):
    author = advisor / "mod/HostSrc"
    inventory = (author / "SOURCES.sha256").read_text(encoding="utf-8")
    if sha(inventory) != HOST_MANIFEST or reader_hash(advisor) != READER:
        raise ValueError("Expected unmodified author SpireAdvisor v1.7.2 sources")
    record = source / RECORD
    if record.exists():
        for path, digest in json.loads(record.read_text()).items():
            if sha((source / path).read_text(encoding="utf-8-sig")) != digest:
                raise ValueError(f"Modified prepared source: {path}")
        return
    prepare_source(source)  # The frozen original host, profile, leak tests, and strict encoder patches.
    enc = "SpireHost.Obs/Encoding/"
    wanted = {"SpireHost.Obs/Schema/SchemaV1.cs"} | {enc + x for x in (
        "EncoderOptions.cs", "FrameWriter.cs", "ObsEncoder.cs", "ObsEncoder.Options.cs",
        "ObsEncoder.Calc.cs", "ObsEncoder.Calc5.cs", "ObsEncoder.Calc6.cs", "ObsEncoder.PublicV2.cs")}
    host = source / "host"
    patched = {}
    for line in inventory.splitlines():
        if not line or line.startswith("#"):
            continue
        digest, rel = line.split(maxsplit=1)
        if rel not in wanted:
            continue
        code = (author / rel).read_text(encoding="utf-8-sig")
        if sha(code) != digest:
            raise ValueError(f"Author's manifest check failed: {rel}")
        if rel.endswith("ObsEncoder.Calc.cs"):
            old = """int ei = owner - allyCount;
                SkittishPower? sk = ei >= 0 && ei < _cs._enemies.Count ? _cs._enemies[ei].GetPower<SkittishPower>() : null;
                if (sk == null || !sk.HasGainedBlockThisTurn)
                {
                    guarded[f] = true;
                    nonSlipperyGuarded[f] = true;
                    nonDeathDmgGuarded[f] = true;
                }"""
            code = substitute(code, old, "guarded[f] = nonSlipperyGuarded[f] = nonDeathDmgGuarded[f] = true;")
        if rel.endswith(("ObsEncoder.Calc.cs", "ObsEncoder.Calc5.cs")):
            # A public Impaled icon is sufficient to support the corresponding Nail estimate.
            code = substitute(code, "!ArrowCmd.CreatureIsImpaledByArrow(enemy)", "enemy.GetPower<ImpaledPower>() == null")
        if rel.endswith(("ObsEncoder.PublicV2.cs", "ObsEncoder.Calc5.cs")):
            code = substitute(code, "pw is SkittishPower sk && !sk.HasGainedBlockThisTurn", "pw is SkittishPower",
                              2 if rel.endswith("PublicV2.cs") else 1)
        if rel.endswith("ObsEncoder.Calc6.cs"):
            code = substitute(code, "skPw != null && !skPw.HasGainedBlockThisTurn", "skPw != null")
        if rel.endswith("ObsEncoder.PublicV2.cs"):
            private = """if (epowers[pi] is ImpaledPower imp && ReferenceEquals(imp.Applier, player.Creature))
                    {
                        stuckArrows += imp.Arrows.Count;
                    }
                    else if"""
            code = substitute(code, private, "if")
        patched[host / rel] = code
    if {p.relative_to(host).as_posix() for p in patched} != wanted:
        raise ValueError("Incomplete author encoder source set")
    protocol = host / "SpireHost.Obs/Protocol/ProtocolServer.cs"
    patched[protocol] = substitute(protocol.read_text(encoding="utf-8-sig"), "| ResetFlag.Calc4Truth;",
                                   "| ResetFlag.Calc4Truth | ResetFlag.Calc5Truth | ResetFlag.Calc6Truth;")
    for path, content in patched.items():
        path.write_text(content, encoding="utf-8", newline="\n")
    if (host / (enc + "ObsEncoder.Forecast.cs")).read_text(encoding="utf-8-sig") != PUBLIC_FORECAST:
        raise ValueError("Strict public forecast was not preserved")
    protected = [host / (enc + x) for x in ("ObsEncoder.Forecast.cs", "ObsEncoder.Items.cs")]
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({p.relative_to(source).as_posix(): sha(p.read_text(encoding="utf-8-sig"))
                                  for p in sorted([*patched, *protected])}, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Dedicated writable clean SpireNet v2.1 source")
    parser.add_argument("--advisor", required=True, type=Path, help="Author's SpireAdvisor v1.7.2 checkout")
    parser.add_argument("--game", type=Path)
    parser.add_argument("--dotnet", type=Path)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    prepare_advisor(source, args.advisor.resolve(strict=True))
    if args.game:
        sdk = args.dotnet or shutil.which("dotnet")
        if not sdk:
            parser.error("Provide a .NET 9 SDK using --dotnet")
        build_and_check(source, args.game.resolve(strict=True), Path(sdk).resolve(strict=True), (FLAGS,))
        audited = source / RECORD.parent / "advisor-audited-binaries.json"
        binaries = [source / f"host/out/bin/SpireHost/release/{name}.dll" for name in ("SpireHost", "SpireHost.Obs")]
        audited.write_text(json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in binaries}, indent=2)+"\n")
