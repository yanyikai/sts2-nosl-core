"""Local unit tests for Route B P0 transforms (zero credits)."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from p0_learner import P0Config, compute_p0_transforms


def test_p0_invariants() -> None:
    rng = np.random.default_rng(42)
    n = 450
    # 250 combat steps (5 combats x 50 steps) + 200 non-combat steps
    # Combat 0: Monster (rt=1), P=0.98, survived, hp_post=0.95, hp_pred=0.80, pots=0 -> raw net_tie = +0.15
    # Combat 1: Monster (rt=1), P=0.98, survived, hp_post=0.95, hp_pred=0.80, pots=1 -> raw net_tie = -0.15
    # Combat 2: P=0.82 (<0.90), survived, hp_post=0.95, hp_pred=0.50 -> STRICTLY ZERO r_tie!
    # Combat 3: P=0.98, died (hp_mask=False, hp_post=0.0) -> STRICTLY ZERO r_tie!
    # Combat 4: P=0.98, died with RolloutStore semantics (hp_mask=True, hp_post=0.0!) -> STRICTLY ZERO r_tie!
    combat = np.zeros(n, dtype=bool)
    combat[:250] = True
    pol = np.ones(n, dtype=bool)
    raw_adv = np.zeros(n, dtype=np.float32)
    raw_adv[:250] = rng.normal(0.0, 0.01, size=250)
    raw_adv[250:] = rng.normal(0.0, 0.25, size=200)
    base_ent = np.where(combat, 0.0028, 0.03).astype(np.float32)

    env_id = np.zeros(n, dtype=np.int32)
    ep_uid = np.zeros(n, dtype=np.int64)
    cid = np.full(n, -1, dtype=np.int32)
    hp_post = np.zeros(n, dtype=np.float32)
    hp_mask = np.zeros(n, dtype=bool)
    used_pot = np.zeros(n, dtype=bool)
    pwin = np.zeros(n, dtype=np.float32)
    hp_pred = np.zeros(n, dtype=np.float32)
    room_type = np.ones(n, dtype=np.int32)

    idx0 = np.concatenate([np.arange(0, 25), np.arange(100, 125)])
    cid[idx0] = 0; hp_post[idx0] = 0.95; hp_mask[idx0] = True; pwin[idx0] = 0.98; hp_pred[idx0] = 0.80
    idx1 = np.arange(25, 75)
    cid[idx1] = 1; hp_post[idx1] = 0.95; hp_mask[idx1] = True; pwin[idx1] = 0.98; hp_pred[idx1] = 0.80; used_pot[40] = True
    idx2 = np.concatenate([np.arange(75, 100), np.arange(125, 150)])
    cid[idx2] = 2; hp_post[idx2] = 0.95; hp_mask[idx2] = True; pwin[idx2] = 0.82; hp_pred[idx2] = 0.50
    idx3 = np.arange(150, 200)
    cid[idx3] = 3; hp_post[idx3] = 0.0; hp_mask[idx3] = False; pwin[idx3] = 0.98; hp_pred[idx3] = 0.80
    idx4 = np.arange(200, 250)
    cid[idx4] = 4; hp_post[idx4] = 0.0; hp_mask[idx4] = True; pwin[idx4] = 0.98; hp_pred[idx4] = 0.80

    p0 = P0Config(enabled=True, split_adv_norm=True, ent_decay_enabled=True, tie_enabled=True, tie_center=True, tie_center_min_group=2, strict_asserts=True)
    adv_no_norm, ent, diag = compute_p0_transforms(
        raw_adv, base_ent, pol, combat, hp_post, hp_mask, env_id, ep_uid, cid, used_pot, pwin, hp_pred, p0, adv_norm=False, room_type=room_type
    )
    delta = adv_no_norm - raw_adv
    assert np.all(delta[250:] == 0.0), "Non-combat must have zero r_tie"
    assert np.all(delta[idx2] == 0.0), "P=0.82 < 0.90 combat must have zero r_tie"
    assert np.all(delta[idx3] == 0.0), "Failed combat (hp_mask=False) must have zero r_tie"
    assert np.all(delta[idx4] == 0.0), "Dead combat (hp_mask=True, hp_post=0.0) must have zero r_tie!"
    assert delta[idx0[-1]] > 0.012, f"Combat 0 (saved HP, 0 pots) must have positive r_tie, got {delta[idx0[-1]]}"
    assert delta[idx1[-1]] < -0.012, f"Combat 1 (burned 1 pot -> net -0.15) must have negative r_tie, got {delta[idx1[-1]]}"
    assert abs(delta[idx0[0]] / delta[idx0[-1]] - (0.95 ** 49)) < 1e-4, "Discount across non-contiguous segments must be exact"
    assert abs(diag["p0_gated_centered_tie_mean"]) < 1e-5, f"Centered tie mean must be ~0, got {diag}"

    # Entropy decay checks
    assert np.allclose(ent[250:], 0.03), "Non-combat ent_coef must stay untouched"
    assert abs(float(ent[idx0[0]]) - 0.0028 * 0.15) < 1e-6, f"P=0.98 combat ent must decay to 15%, got {ent[idx0[0]]}"
    assert abs(float(ent[idx2[0]]) - 0.0028 * 0.49) < 1e-6, f"P=0.82 combat ent mismatch: {ent[idx2[0]]}"

    # Split adv_norm checks
    adv_normed, _, diag2 = compute_p0_transforms(
        raw_adv, base_ent, pol, combat, hp_post, hp_mask, env_id, ep_uid, cid, used_pot, pwin, hp_pred, p0, adv_norm=True, room_type=room_type
    )
    assert abs(float(adv_normed[:250].std()) - 1.0) < 1e-3, f"Combat adv std should be ~1.0, got {adv_normed[:250].std()}"
    assert abs(float(adv_normed[250:].std()) - 1.0) < 1e-3, f"Macro adv std should be ~1.0, got {adv_normed[250:].std()}"
    assert diag2["p0_combats_total"] == 5.0
    assert diag2["p0_combats_survived"] == 3.0  # combats 0, 1, 2 (both 3 and 4 excluded!)
    assert diag2["p0_combats_gated"] == 2.0

    # Test per-room-type centering: Boss fights that legitimately drink 1 potion should NOT be penalized relative to Monster fights
    n2 = 40
    c2 = np.ones(n2, dtype=bool)
    p2 = np.ones(n2, dtype=bool)
    ra2 = np.zeros(n2, dtype=np.float32)
    be2 = np.full(n2, 0.0028, dtype=np.float32)
    ev2 = np.zeros(n2, dtype=np.int32)
    ep2 = np.zeros(n2, dtype=np.int64)
    cid2 = np.repeat(np.arange(4, dtype=np.int32), 10)
    # 2 Monster (rt=1): raw net_tie = +0.10, -0.30 (mean -0.10 -> centered +0.20, -0.20)
    # 2 Boss (rt=3): raw net_tie = -0.20 (1 pot, +0.10 hp), -0.60 (2 pots, 0.0 hp) (mean -0.40 -> centered +0.20, -0.20)
    rt2 = np.array([1]*20 + [3]*20, dtype=np.int32)
    hpp2 = np.array([0.90]*10 + [0.80]*10 + [0.90]*10 + [0.80]*10, dtype=np.float32)
    hpe2 = np.full(n2, 0.80, dtype=np.float32)
    hpm2 = np.ones(n2, dtype=bool)
    pw2 = np.full(n2, 0.98, dtype=np.float32)
    pot2 = np.zeros(n2, dtype=bool)
    pot2[15] = True  # Monster #1: 1 pot -> dhp=0.0 - 0.30 = -0.30
    pot2[25] = True  # Boss #0: 1 pot -> dhp=+0.10 - 0.30 = -0.20
    pot2[32] = True; pot2[36] = True  # Boss #1: 2 pots -> dhp=0.0 - 0.60 = -0.60
    adv_rt, _, diag_rt = compute_p0_transforms(
        ra2, be2, p2, c2, hpp2, hpm2, ev2, ep2, cid2, pot2, pw2, hpe2, p0, adv_norm=False, room_type=rt2
    )
    # Boss #0 (raw -0.20, better than Boss mean -0.40) MUST get POSITIVE delta (+0.20 * 0.10 = +0.02)!
    assert abs(adv_rt[29] - 0.02) < 1e-5, f"Centered Boss #0 last step should be +0.02, got {adv_rt[29]}"
    assert abs(adv_rt[39] - (-0.02)) < 1e-5, f"Centered Boss #1 last step should be -0.02, got {adv_rt[39]}"
    assert abs(diag_rt["p0_gated_centered_tie_mean"]) < 1e-5

    # Differential KL weighting algebra check (exact formula used inside CUDA-graphed _diff_kick_loss)
    cf = torch.tensor([0.0, 1.0, 0.0, 1.0])
    combat_ratio = 0.003 / 0.05
    w = 1.0 + cf * (combat_ratio - 1.0)
    eff = 0.05 * w
    assert torch.allclose(eff, torch.tensor([0.05, 0.003, 0.05, 0.003]), atol=1e-7), f"Diff KL weights wrong: {eff}"

    print("ALL P0 UNIT TESTS PASSED!", diag2, diag_rt)


if __name__ == "__main__":
    test_p0_invariants()
