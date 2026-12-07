#!/usr/bin/env bash
# Extend an existing prepared simulator core, keeping the original probe executable.
set -euo pipefail
if [[ $# -ne 5 ]]; then
    echo "Usage: build_mad_science.sh DOTNET INPUT_SIM INPUT_PROBE_DIR NUGET_FEED NEW_OUTPUT_DIR" >&2
    exit 2
fi
sdk=$(realpath "$1")
sim=$(realpath "$2")
probe=$(realpath "$3")
feed=$(realpath "$4")
out=$(realpath -m "$5")
here=$(cd "$(dirname "$0")" && pwd)
case "$out/" in "$sim/"*|"$probe/"*) echo "Choose a new directory outside both inputs" >&2; exit 2;; esac
umask 077
mkdir "$out"
mkdir "$out/sim" "$out/host"
tar -C "$sim" --exclude-vcs --exclude='*/bin' --exclude='*/obj' -cf - . | tar -C "$out/sim" -xf -
git -C "$out/sim" apply --check "$here/mad-science-multihit.patch"
git -C "$out/sim" apply "$here/mad-science-multihit.patch"
cp -a "$probe"/. "$out/host/"
"$sdk" build "$out/sim/src/Sts2Sim.Core/Sts2Sim.Core.csproj" -c Release --source "$feed" \
    -p:ArtifactsPath="$out/artifacts" -o "$out/host"
cmp "$probe/PolicyProbe.dll" "$out/host/PolicyProbe.dll"
(cd "$out/host" && sha256sum PolicyProbe.dll Sts2Sim.Core.dll) > "$out/build.sha256"
