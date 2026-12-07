#!/usr/bin/env bash
# Build an extended core while retaining the exact PolicyProbe binary used in the 6,000-pair report.
set -euo pipefail
if (( $# < 6 )); then
    echo "Usage: build_comparison_core.sh DOTNET SOURCE PROBE_DIR FEED NEW_OUTPUT PATCH [PATCH ...]" >&2
    exit 2
fi
sdk=$(realpath "$1")
source=$(realpath "$2")
probe=$(realpath "$3")
feed=$(realpath "$4")
out=$(realpath -m "$5")
shift 5
case "$out/" in "$source/"*|"$probe/"*) echo "Create output outside the inputs" >&2; exit 2;; esac
umask 077
mkdir "$out"
mkdir "$out/sim" "$out/host"
tar -C "$source" --exclude-vcs --exclude='*/bin' --exclude='*/obj' -cf - . | tar -C "$out/sim" -xf -
for patch in "$@"; do
    patch=$(realpath "$patch")
    git -C "$out/sim" apply --check "$patch"
    git -C "$out/sim" apply "$patch"
    sha256sum "$patch" >> "$out/patches.sha256"
done
cp -a "$probe"/. "$out/host/"
"$sdk" build "$out/sim/src/Sts2Sim.Core/Sts2Sim.Core.csproj" -c Release --source "$feed" \
    -p:ArtifactsPath="$out/artifacts" -o "$out/host"
cmp "$probe/PolicyProbe.dll" "$out/host/PolicyProbe.dll"
(cd "$out/host" && sha256sum PolicyProbe.dll Sts2Sim.Core.dll) > "$out/build.sha256"
