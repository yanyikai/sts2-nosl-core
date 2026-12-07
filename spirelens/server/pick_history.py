"""Observed Silent reward choices. No policy or outcome inference.

Rebuild with research/audit_silent_picks.py --split formal --root PANEL --out REPORT.
Use only a complete report. Select groups with shiv_in_deck, accuracy_offered,
and NOT accuracy_in_deck. Index by direct_poison_offered. The 24-run holdout
is never pooled. tests/test_silent_picks.py can recheck both reports offline.
"""

# Match the offline audit's main definition, independent of research/ at runtime.
SHIV = frozenset({
    "BLADE_DANCE", "BLADE_OF_INK", "CLOAK_AND_DAGGER", "FAN_OF_KNIVES",
    "HIDDEN_DAGGERS", "LEADING_STRIKE", "UP_MY_SLEEVE", "INFINITE_BLADES",
})
POISON = frozenset({
    "BOUNCING_FLASK", "DEADLY_POISON", "HAZE", "OUTBREAK", "POISONED_STAB", "SNAKEBITE",
})

# v0.114.0, solo Standard A10, 1,000 formal runs. Distinct runs per cell,
# then actual Accuracy, direct Poison, other picks and skips. Runs can overlap.
FORMAL = {False: (141, 1, 0, 120, 114), True: (56, 0, 21, 19, 39)}

# Frozen v2.2 rescoring of clean formal Silent frames (excluding PANDORAS_BOX runs and
# host-version prefix divergences), rebuilt with fixed-hosts-1204/spirenet-fool
# (reset_flags=134216475, rules_mode="free", float32, UXGuard OFF).
# Bound strictly to SILENT-s59r4-h18-v244774-ema.pt SHA-256.
V22_SILENT_SHA256 = "a9637cc156e593df3516bb838cb0419f587d638efc31b201f68efeeb9175c96c"
V22_SILENT_RESCORE = {
    True: {
        "n_rescored": 69,
        "n_source_clean": 76,
        "runs": 49,
        "acc_top1": 0,
        "acc_beats_skip": 0,
        "direct_poison_top1": 18,
        "skip_top1": 36,
        "median_d_acc_skip": -4.602,
    },
    False: {
        # Overall clean Shiv+first-Accuracy pool (distinct runs directly measured: 171)
        "n_rescored": 292,
        "n_source_clean": 308,
        "runs": 171,
        "acc_top1": 2,
        "acc_beats_skip": 3,
        "skip_top1": 150,
        "median_d_acc_skip": -3.939,
    },
}


def accuracy_history(state, choices, lang):
    """Called only for a reward. Compare the pre-pick deck to eligible historical screens."""
    if state.get("character") != "SILENT" or state.get("ascension") != 10 or state.get("in_combat"):
        return None
    deck = {cid for cid, _, _, copies in state.get("deck", ()) if copies > 0}
    if not deck & SHIV or "ACCURACY" in deck:
        return None
    cards = [r.get("card_id") for r in choices if r.get("kind") == "take"]
    if ("ACCURACY" not in cards or not all(cards)
            or (len(cards) < 2 and not any(r.get("kind") == "skip" for r in choices))):
        return None
    poison = bool(POISON.intersection(cards))
    games, acc, direct, other, skipped = FORMAL[poison]
    n = acc + direct + other + skipped
    v22 = V22_SILENT_RESCORE[poison]
    if (lang or "zh").lower().startswith("en"):
        label = "with direct Poison" if poison else "without direct Poison"
        picks = f"Accuracy {acc}" + (f" / Poison {direct}" if poison else "")
        v22_note = (
            f"v2.2 SILENT rescore ({v22['n_rescored']}/{v22['n_source_clean']} clean formal frames, {v22['runs']} runs, with direct Poison): "
            f"Accuracy #1 {v22['acc_top1']}/{v22['n_rescored']}, beats Skip {v22['acc_beats_skip']}/{v22['n_rescored']}, "
            f"direct Poison #1 {v22['direct_poison_top1']}/{v22['n_rescored']}, Skip #1 {v22['skip_top1']}/{v22['n_rescored']}, "
            f"median D(Acc,Skip)={v22['median_d_acc_skip']:+.3f}."
            if poison else
            f"v2.2 SILENT rescore ({v22['n_rescored']}/{v22['n_source_clean']} clean formal Shiv+Accuracy frames, {v22['runs']} runs): "
            f"Accuracy #1 {v22['acc_top1']}/{v22['n_rescored']}, beats Skip {v22['acc_beats_skip']}/{v22['n_rescored']}, "
            f"Skip #1 {v22['skip_top1']}/{v22['n_rescored']}, median D(Acc,Skip)={v22['median_d_acc_skip']:+.3f}."
        )
        return {
            "summary": f"{n} past offers · {picks} / other {other} / skip {skipped}",
            "details": (f"Silent A10 · {n} picks or skips in {games} runs. A Shiv source in the deck, "
                        f"no Accuracy yet, Accuracy offered {label}. Decks and other offers varied. "
                        "These counts cannot explain this pick or show which choice wins more."),
            "v22_rescore": {
                "weight_sha256": V22_SILENT_SHA256,
                "scope": "formal_clean_v0.114.0_A10",
                "summary": v22_note,
            },
        }
    label = "同时有直接施毒牌可选" if poison else "没有直接施毒牌可选"
    picks = f"精准 {acc}" + (f" / 毒 {direct}" if poison else "")
    v22_note = (
        f"v2.2 静默猎手重打分（正式净局重建 {v22['n_rescored']}/{v22['n_source_clean']} 帧，{v22['runs']} 局，同场含直接施毒）："
        f"精准首位 {v22['acc_top1']}/{v22['n_rescored']}，高于跳过 {v22['acc_beats_skip']}/{v22['n_rescored']}，"
        f"直接施毒首位 {v22['direct_poison_top1']}/{v22['n_rescored']}，跳过首位 {v22['skip_top1']}/{v22['n_rescored']}，"
        f"D(精准,跳过) 中位数 {v22['median_d_acc_skip']:+.3f}。"
        if poison else
        f"v2.2 静默猎手重打分（正式净局小刀+首张精准总池 {v22['n_rescored']}/{v22['n_source_clean']} 帧，{v22['runs']} 局）："
        f"精准首位 {v22['acc_top1']}/{v22['n_rescored']}，高于跳过 {v22['acc_beats_skip']}/{v22['n_rescored']}，"
        f"跳过首位 {v22['skip_top1']}/{v22['n_rescored']}，D(精准,跳过) 中位数 {v22['median_d_acc_skip']:+.3f}。"
    )
    return {
        "summary": f"历史同场 {n} 次 · {picks} / 其他 {other} / 跳过 {skipped}",
        "details": (f"猎人 A10 · {games} 局共 {n} 次拿牌或跳过。牌组有产刀牌、尚无精准，本次可选精准，"
                    f"{label}。各局牌组和其他候选不同，频数无法说明本次改选原因或哪种选法更容易赢。"),
        "v22_rescore": {
            "weight_sha256": V22_SILENT_SHA256,
            "scope": "formal_clean_v0.114.0_A10",
            "summary": v22_note,
        },
    }
