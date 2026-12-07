"""Build a private copy of PolicyProbe sources with support for wider event menus."""

import argparse
import hashlib
from pathlib import Path
import tarfile


EVENT = "    public Task<EventOption> ChooseEventOptionAsync(IReadOnlyList<EventOption> options)\n    {\n"
WIDE = """        if (options.Count > ActionSpaceLayout.MaxEventChoices)
        {
            // The released flat layout has three event positions. This JSON bridge can
            // append more positions without reusing IDs of actions from other screens.
            int Slot(int index) => index < ActionSpaceLayout.MaxEventChoices
                ? ActionSpaceLayout.EventIndex(index)
                : ActionSpaceLayout.TotalActions + index - ActionSpaceLayout.MaxEventChoices;
            var liveEvent = (run.CurrentRoom as EventRoom)?.Event
                ?? throw new InvalidOperationException("Event options outside a live event");
            var enabled = options.FirstOrDefault(o => o.IsEnabled)
                ?? throw new InvalidOperationException("Every event option is locked");
            var observation = ObservationEncoder.EncodeEventDecision(run, [enabled]);
            var mask = new bool[Slot(options.Count - 1) + 1];
            var candidates = options.Select((o, i) => {
                mask[Slot(i)] = o.IsEnabled;
                return new CandidateSlot(Slot(i), o.Key);
            }).ToArray();
            var visible = options.Select((o, i) => {
                var item = EventDisplay.DescribeOption(liveEvent, o);
                return new { key = o.Key, item.TextKey, item.IsProceed, relic = item.Relic?.Id.Entry,
                    enabled = o.IsEnabled, position = i, slot = Slot(i) };
            }).ToArray();
            int slot = Ask(observation with { Candidates = candidates, LegalActionMask = mask }, visible);
            int selected = Array.FindIndex(candidates, c => c.SlotIndex == slot);
            if (selected < 0 || !options[selected].IsEnabled)
                throw new InvalidOperationException("Invalid event action");
            return Task.FromResult(options[selected]);
        }
"""

PROJECT = '<ProjectReference Include="$(Sts2SimSource)/src/Sts2Sim.Core/Sts2Sim.Core.csproj" />'
FROZEN_CORE = """<Reference Include="Sts2Sim.Core">
      <HintPath>$(TimingCore)</HintPath>
      <Private>true</Private>
    </Reference>
    <PackageReference Include="System.IO.Hashing" Version="9.0.0" />"""


def prepare(source: Path, destination: Path):
    if source.is_file():
        with tarfile.open(source) as archive:
            files = {Path(m.name).name: archive.extractfile(m).read() for m in archive.getmembers()
                     if m.isfile() and Path(m.name).parent.name == "sts2_sim_policy_probe"
                     and Path(m.name).suffix in (".cs", ".csproj")}
    else:
        def read_inputs():
            return {p.name: p.read_bytes() for p in sorted(source.iterdir()) if p.suffix in (".cs", ".csproj")}
        files = read_inputs()
        if files != read_inputs():
            raise ValueError("Changing PolicyProbe sources")
    program = files["Program.cs"].decode("utf-8-sig").replace("\r\n", "\n")
    if program.count(EVENT) != 1 or WIDE in program:
        raise ValueError("Unexpected PolicyProbe event source")
    print("Unpatched Program.cs SHA256:", hashlib.sha256(files["Program.cs"]).hexdigest())
    files["Program.cs"] = program.replace(EVENT, EVENT + WIDE).encode()
    project = files["PolicyProbe.csproj"].decode("utf-8-sig")
    if project.count(PROJECT) != 1:
        raise ValueError("Unexpected Core project reference")
    files["PolicyProbe.csproj"] = project.replace(PROJECT, FROZEN_CORE).encode()
    destination.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        (destination / name).write_bytes(data)
        print(hashlib.sha256(data).hexdigest(), name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
