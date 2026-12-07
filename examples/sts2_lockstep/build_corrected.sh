#!/usr/bin/env bash
# Apply the local parity fixes to a fresh copy of the v0.114.0.3 public source tree.
set -euo pipefail
if [[ $# -ne 4 ]]; then
    echo "Usage: bash build_corrected.sh DOTNET CLEAN_TAG_SOURCE NUGET_FEED NEW_OUTPUT_DIR" >&2
    exit 2
fi
sdk=$(realpath "$1")
tag=$(realpath "$2")
feed=$(realpath "$3")
out=$(realpath -m "$4")
here=$(cd "$(dirname "$0")" && pwd)
export LC_ALL=C
umask 077
test -f "$tag/src/Sts2Sim.Core/Sts2Sim.Core.csproj"
case "$out/" in "$tag/"*) echo "Output must be outside the input source tree" >&2; exit 2;; esac
mkdir "$out"
mkdir "$out/sim"
tar -C "$tag" --exclude-vcs --exclude='*/bin' --exclude='*/obj' -cf - . | tar -C "$out/sim" -xf -
fixes=()
# CardModel's signed local modifiers build on the negative/X base-cost rule.
# Apply that dependent edit last so filenames can remain descriptive.
ordered_cost="$here/patches/energy-cost-modifier-order.patch"
for fix in "$here"/patches/*.patch; do
    if [[ "$fix" != "$ordered_cost" ]]; then fixes+=("$fix"); fi
done
if [[ -f "$ordered_cost" ]]; then fixes+=("$ordered_cost"); fi
for fix in "${fixes[@]}"; do
    git -C "$out/sim" apply --check "$fix"
    git -C "$out/sim" apply "$fix"
    (cd "$here/patches" && sha256sum "$(basename "$fix")")
done > "$out/patches.sha256"
bash "$here/build_probe.sh" "$sdk" "$out/sim" "$feed" "$out/build"
(cd "$out/build" && sha256sum PolicyProbe.dll Sts2Sim.Core.dll) > "$out/build.sha256"
