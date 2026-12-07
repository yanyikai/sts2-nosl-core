"""Instrument a private copy of the frozen decision bridge and reference the exact, supplied core DLL."""
import argparse
from hashlib import file_digest
from pathlib import Path
import shutil
import subprocess


def change(path, old, new):
    text = path.read_text(encoding="utf-8")
    if text.count(old) != 1:
        raise ValueError(f"Expected exactly one timing anchor in {path.name}: {old[:60]}")
    path.write_text(text.replace(old,new), encoding="utf-8")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def build(a):
    out=a.output.resolve()
    original=a.host.resolve()
    core=original/"Sts2Sim.Core.dll"
    if sha(core)!="7a1c48a28dfd463062c1d5f835fc60b415a407fcb5a9939d4ac2015bc396ca59":
        raise ValueError("Expected the signed-off 29+2 core")
    out.mkdir()
    src=out/"src"
    shutil.copytree(a.probe_source,src,ignore=shutil.ignore_patterns("bin","obj"))
    cs=src/"PolicyProbe.csproj"
    change(cs,'<ProjectReference Include="$(Sts2SimSource)/src/Sts2Sim.Core/Sts2Sim.Core.csproj" />',
           '<Reference Include="Sts2Sim.Core"><HintPath>$(TimingCore)</HintPath></Reference>')
    clock = Path(__file__).with_name("MechClock.cs")
    shutil.copy2(clock,src/clock.name)
    program=src/"Program.cs"
    change(program,"RunDriver.Result result;", "RunDriver.Result result;\nMechClock.Advance();")
    change(program,'Console.WriteLine(JsonSerializer.Serialize(new { type = "terminal",',
           'Console.WriteLine(JsonSerializer.Serialize(new { type = "terminal", mech = MechClock.Snapshot(),')
    change(program,'        var pcs = Player.PlayerCombatState;\n        var combat',
           '        MechClock.InSource();\n        var pcs = Player.PlayerCombatState;\n        var combat')
    change(program,'new { type = "decision", seq, screen = screen',
           'new { type = "decision", seq, mech = MechClock.Snapshot(), screen = screen')
    change(program,'        if (extras.FirstOrDefault(e => e.Slot == slot)',
           '        MechClock.Answered();\n        if (extras.FirstOrDefault(e => e.Slot == slot)')
    bridge=src/"LockstepSource.cs"
    change(bridge, '            try { return await choose(); }\n            catch (BeltChoice action) { await action.Execute(); }',
           '''            MechClock.EnterSource();
            try
            {
                return await choose();
            }
            catch (BeltChoice action)
            {
                MechClock.Advance();
                await action.Execute();
            }
            finally { MechClock.LeaveSource(); }''')
    subprocess.run([a.dotnet,"build",str(cs),"-c","Release","--source",str(a.feed),
                    "-p:TimingCore="+str(core),"-p:Sts2SimSource="+str(a.sim.resolve()),
                    "-p:ArtifactsPath="+str(out/"artifacts"),"-o",str(out/"host")],check=True)
    target=out/"host"
    for file in original.glob("*.dll"):
        if file.name!="PolicyProbe.dll":
            shutil.copy2(file,target/file.name)
    if sha(target/core.name)!=sha(core):
        raise ValueError("Instrumented host references another simulator core")
    print(sha(target/"PolicyProbe.dll"),sha(target/core.name))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("host","sim","probe-source","feed","output","dotnet"):
        p.add_argument("--"+field,type=Path,required=True)
    build(p.parse_args())
