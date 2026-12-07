#!/usr/bin/env bash
set -euo pipefail
base=$(realpath "${1:?Pass the Inspire experiment directory}")
dotnet="$base/dotnet/dotnet"
export DOTNET_ROOT="$(dirname "$dotnet")"
export LD_LIBRARY_PATH="$base/runtime-libs/icu73${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1 DOTNET_GENERATE_ASPNET_CERTIFICATE=false
export DOTNET_CLI_HOME="$base/build/cost/home" NUGET_PACKAGES="$base/build/cost/packages"
export SPIREHOST_GAME_DIR="$base/game"
host="$base/original/spirenet-2.1/host/out/bin/SpireHost/release"
here=$(cd "$(dirname "$0")" && pwd)
for version in tag fixed; do
    sim="$base/src/sts2-sim-0.114.0.3"
    expected=()
    if [[ $version == fixed ]]; then
        sim="$base/src/sim-fixed"
        expected=(--expect-fixed)
    fi
    out="$base/build/cost/$version"
    common=(-c Release -m:1 --artifacts-path "$out" -p:GameBin="$base/game"
            -p:Sts2SimSource="$sim" -p:NuGetAudit=false --source "$base/feed")
    "$dotnet" build "$here/CostParity.csproj" "${common[@]}"
    "$dotnet" "$out/bin/CostParity/release/CostParity.dll" "$base/game" "${expected[@]}" > "$out/card.jsonl"
    "$dotnet" build "$here/combat/CombatParity.csproj" "${common[@]}" -p:SpireHostBin="$host"
    "$dotnet" "$out/bin/CombatParity/release/CombatParity.dll" "$base/game" "$host" "${expected[@]}" > "$out/combat.jsonl"
    echo "$version passed fixed-sequence card and combat checks"
done
