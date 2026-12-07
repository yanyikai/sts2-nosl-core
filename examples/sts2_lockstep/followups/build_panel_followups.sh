#!/usr/bin/env bash
# Build the complete six-character replay configuration from a clean public tag.
set -euo pipefail
if (( $# != 4 )); then
    echo "Usage: build_panel_followups.sh DOTNET CLEAN_TAG_SOURCE NUGET_FEED NEW_OUTPUT" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
examples=$(realpath "$here/../..")
source=$(realpath "$2")
out=$(realpath -m "$4")
case "$out/" in "$examples/"*|"$source/"*) echo "Output must be outside the input trees" >&2; exit 2;; esac
umask 077
mkdir "$out"
mkdir "$out/examples"
for part in sts2_lockstep sts2_sim_policy_probe; do
    tar -C "$examples" --exclude='__pycache__' --exclude='bin' --exclude='obj' -cf - "$part" |
        tar -C "$out/examples" -xf -
done
# The cross-version policy benchmark supports the clean tag through an optional getter.
# Use the direct getter from the frozen lockstep host when building the corrected core.
git -C "$out/examples" apply --check "$here/lockstep-ember-accessor.patch"
git -C "$out/examples" apply "$here/lockstep-ember-accessor.patch"
for patch in guards-hand-transform.patch mad-science-multihit.patch postcombat-potion-recording.patch \
    mimic-gains-block.patch remaining-power-display.patch relic-display-counters.patch \
    max-enemies-capacity.patch transform-exclude-quest.patch reward-custom-empty-gold.patch \
    card-reward-skip-unsubscribe.patch turn-setup-live-hand-candidates.patch \
    unified-selection-confirmation.patch \
    local-star-cost-negative.patch catastrophe-null-target-result-pile.patch \
    w2-lords-parasol-deferred-entry.patch shuffle-order-hook-listeners.patch \
    autoplay-keep-source-pile.patch power-apply-can-receive-check.patch \
    royalties-after-combat-end.patch w2-pen-nib-card-model-matching.patch \
    hidden-gem-enchanted-replay.patch card-reward-late-hook-order.patch \
    history-course-finished-order.patch grand-finale-autoplay.patch \
    swift-disable-after-played.patch fake-snecko-live-combat-check.patch \
    panache-reset-after-side-turn-end.patch \
    w3-card-equivalence-key-full.patch w3-after-death-choice-pause.patch \
    w3-turn-end-cards-pause-move.patch; do
    cp "$here/$patch" "$out/examples/sts2_lockstep/patches/$patch"
done
bash "$out/examples/sts2_lockstep/build_corrected.sh" "$1" "$source" "$3" "$out/release"
