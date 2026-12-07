#!/usr/bin/env bash
# Build the simulator side using a selected source tree and local NuGet feed.
set -euo pipefail
if [ "$#" -ne 4 ]; then
    echo "Usage: bash build_probe.sh DOTNET SIM_SOURCE NUGET_FEED BUILD_DIR" >&2
    exit 2
fi
dotnet=$(realpath "$1")
source_dir=$(realpath "$2")
feed=$(realpath "$3")
build=$(realpath -m "$4")
examples=$(cd "$(dirname "$0")/.." && pwd)
test -f "$source_dir/src/Sts2Sim.Core/Sts2Sim.Core.csproj"
test -x "$dotnet"
mkdir -p "$build"
export DOTNET_ROOT="$(dirname "$dotnet")"
export DOTNET_CLI_HOME="$build/dotnet-home"
export NUGET_PACKAGES="$build/packages"
export DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1
export DOTNET_CLI_TELEMETRY_OPTOUT=1
PYTHONPATH="$examples" python3 -m unittest sts2_lockstep.test_protocol -q
"$dotnet" publish "$examples/sts2_sim_policy_probe/PolicyProbe.csproj" \
    -c Release -m:1 --artifacts-path "$build/obj" \
    -p:Sts2SimSource="$source_dir" -p:NuGetAudit=false \
    --source "$feed" -o "$build"
sha256sum "$build/PolicyProbe.dll" "$build/Sts2Sim.Core.dll"
