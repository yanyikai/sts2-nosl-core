#!/usr/bin/env python3
"""Reproducible P2 v2.2 rescoring for historical A10 CARD_REWARD decisions on Inspire Linux.

Scope & boundaries:
  - Uses ONLY frozen audited v2.2 EMA weights (6 classes, SHA-256 verified) and
    the Pandora-fixed v0.114.0 host (fixed-hosts-1204/spirenet-fool, reset_flags=134216475).
  - Never zero-pads incompatible legacy binary wire frames (reset_flags 795 / 6939 / 15131).
    Instead, replays the exact recorded (seed, wire action prefix) through the v2.2 host,
    maintaining exact room-scoped PublicHistory and CycleBan, and verifies that the rebuilt
    frame matches the trace on screen, act, floor, offers, skip legality, and deck multiset.
  - Never pools formal, holdout-1204, or divergence-filtered rebuilt01 splits.
  - Never touches blind1000.
  - Isolates runs with PANDORAS_BOX separately from clean runs.
  - Reports run-clustered uncertainty (grouped by panel_index / run).
  - Emits ONLY aggregate summaries; raw seeds and rebuilt frames stay in the private 0700 dir.

Example usage on Inspire CPU notebook (sts2-v24-cpu):
  python3 rescore_v22_rewards.py \
      --root $STS2_RUNTIME \
      --server-dir $STS2_RUNTIME/spirelens-v34-p2 \
      --split formal --roles SILENT --bucket silent_accuracy \
      --workers 24 --run-silent-probes \
      --save-sample-frames $STS2_RUNTIME/spirelens-v34-p2/real_frames \
      --out $STS2_RUNTIME/spirelens-v34-p2/formal_silent_v22.json
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import concurrent.futures as cf
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any

import numpy as np

FORMAL_SUBDIR = "formal/b207a39e99c4f7e964ea1727ee0eae098916d15dccd1e4a673cf5a9d2904dba6"
HOLDOUT_SUBDIR = "holdout-1204"

WEIGHT_FILES = {
    "IRONCLAD": ("IRONCLAD-s49r4-h18-v97070-ema.pt", "c79ee4cafc1fa5939378eabb4855670184c4fb885fea640bbd6e367475a60222"),
    "SILENT": ("SILENT-s59r4-h18-v244774-ema.pt", "a9637cc156e593df3516bb838cb0419f587d638efc31b201f68efeeb9175c96c"),
    "DEFECT": ("DEFECT-s48d12-h15-v104813-ema.pt", "7ccd0b179b1835032d69410c169a5781e6501cc06481e1cb747172b28cf1225f"),
    "REGENT": ("REGENT-s58r4-h15-v64618-ema.pt", "d8a02d6ed8370731739ac248924414367459fa8af1c27417aafcd4839eafd2b7"),
    "NECROBINDER": ("NECROBINDER-s50r4-h12-v107696-ema.pt", "db5b4ef330d0ef63f8ec53ec2eb7ad482ee8f5698b85a9b84c4bf5827fd02b6b"),
    "FOOL": ("FOOL-s44fr4-h15-v255133-ema.pt", "579f2cad5bc2076ba39a35d7050fe924ad33d67e2e74370f56037322ac9d52c0"),
}

# Exact definitions matching silent-formal-01.json (audit_silent_picks.py)
SHIV_SOURCES = frozenset({
    "BLADE_DANCE",
    "BLADE_OF_INK",
    "CLOAK_AND_DAGGER",
    "FAN_OF_KNIVES",
    "HIDDEN_DAGGERS",
    "INFINITE_BLADES",
    "LEADING_STRIKE",
    "UP_MY_SLEEVE",
})
DIRECT_POISON = frozenset({
    "BOUNCING_FLASK",
    "DEADLY_POISON",
    "HAZE",
    "OUTBREAK",
    "POISONED_STAB",
    "SNAKEBITE",
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_seed_map(split_dir: Path, role: str) -> dict[int, str]:
    seeds: dict[int, str] = {}
    sroot = split_dir / "shards" / role
    for chunk in sorted(sroot.iterdir()):
        dp = chunk / "result" / "dispatched.jsonl"
        if not dp.is_file():
            continue
        with dp.open("r", encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                seeds[int(o["panel_index"])] = str(o["seed"])
    return seeds


def read_wire_actions(wire_path: Path) -> tuple[dict[str, Any], dict[int, int]]:
    actions: dict[int, int] = {}
    with gzip.open(wire_path, "rb") as f:
        _magic = f.readline()
        hdr = json.loads(f.readline().decode("utf-8"))
        while True:
            tag = f.read(1)
            if not tag:
                break
            kind = tag[0]
            if kind == 1:
                seq, chosen_idx, length = struct.unpack("<III", f.read(12))
                f.read(length)
                actions[int(seq)] = int(chosen_idx)
            else:
                break
    return hdr, actions


def scan_trace_targets(args: tuple[str, str, int, str]) -> dict[str, Any]:
    split_dir_s, role, pidx, bucket = args
    tp = Path(split_dir_s) / "traces" / role / f"{pidx:06d}.jsonl.gz"
    has_pandora = False
    targets: list[dict[str, Any]] = []
    total_rewards = 0
    with gzip.open(tp, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("type") != "step":
                continue
            fr = rec["frame"]
            pub = fr.get("public") or {}
            relics = pub.get("relics") or []
            if any((r[0] if isinstance(r, list) else r) == "PANDORAS_BOX" for r in relics):
                has_pandora = True
            if fr.get("screen") != "reward":
                continue
            acts = fr.get("actions") or []
            chosen = rec.get("chosen")
            pick_skip = [a for a in acts if isinstance(a, list) and a and a[0] in ("pick", "skip")]
            if len(pick_skip) < 2:
                continue
            if not (isinstance(chosen, list) and chosen and chosen[0] in ("pick", "skip")):
                continue
            total_rewards += 1
            deck = pub.get("deck") or []
            deck_pairs = [(c[0], int(c[1]) if len(c) > 1 else 0) if isinstance(c, list) else (str(c), 0) for c in deck]
            deck_ids = [c[0] for c in deck_pairs]
            offers = [
                (str(a[1]), int(a[2]) if len(a) > 2 else 0)
                for a in acts
                if isinstance(a, list) and len(a) >= 2 and a[0] == "pick"
            ]
            has_skip = any(isinstance(a, list) and a and a[0] == "skip" for a in acts)
            offer_ids = [o[0] for o in offers]

            keep = False
            tags: list[str] = []
            if bucket == "all_rewards":
                keep = True
                tags.append("all_rewards")
            if role == "SILENT":
                has_shiv = any(cid in SHIV_SOURCES for cid in deck_ids)
                has_acc = "ACCURACY" in deck_ids
                if has_shiv and not has_acc and "ACCURACY" in offer_ids:
                    tags.append("shiv_first_accuracy")
                    if any(cid in DIRECT_POISON for cid in offer_ids):
                        tags.append("shiv_first_accuracy_vs_direct_poison")
                    if bucket == "silent_accuracy":
                        keep = True
            if keep:
                targets.append({
                    "pidx": pidx,
                    "seq": int(rec["seq"]),
                    "act": int(pub["act"]) if pub.get("act") is not None else None,
                    "floor": int(pub["floor"]) if pub.get("floor") is not None else None,
                    "hp": pub.get("hp"),
                    "offers": offers,
                    "has_skip": has_skip,
                    "deck_counts": dict(Counter(f"{cid}+{upg}" for cid, upg in deck_pairs)),
                    "deck_len": len(deck_pairs),
                    "chosen": chosen,
                    "tags": tags,
                })
    return {
        "pidx": pidx,
        "has_pandora": has_pandora,
        "total_rewards": total_rewards,
        "targets": targets,
    }


def _describe_actions(fr, vocab, S) -> list[dict[str, Any]]:
    ActionCol, CardCol, OptionCol, OptionKind, Table, Verb = (
        S["ActionCol"], S["CardCol"], S["OptionCol"], S["OptionKind"], S["Table"], S["Verb"]
    )
    cards = fr.table(Table.CARDS)
    opts = fr.table(Table.OPTIONS)
    out = []
    for ai, row in enumerate(fr.actions):
        v = int(row[ActionCol.VERB])
        sr = int(row[ActionCol.SRC_ROW])
        if v == int(Verb.PICK_OFFER_CARD):
            cid = vocab.name("card", int(cards[sr, CardCol.CARD_ID]))
            upg = int(cards[sr, CardCol.UPGRADE_LEVEL])
            out.append({
                "action_idx": ai,
                "kind": "pick",
                "card_id": cid,
                "upgrade": upg,
                "offer_pos": int(cards[sr, CardCol.POS]),
                "label": f"PICK:{cid}+{upg}",
            })
        elif v == int(Verb.CHOOSE_OPTION):
            okind = int(opts[sr, OptionCol.KIND])
            kid = int(opts[sr, OptionCol.KEY_ID])
            alt = vocab.name("card_reward_alt", kid) if (okind == int(OptionKind.CARD_REWARD_ALT) and kid > 1) else str(kid)
            kind = "skip" if alt.upper() == "SKIP" else alt.lower()
            out.append({
                "action_idx": ai,
                "kind": kind,
                "card_id": None,
                "upgrade": None,
                "offer_pos": None,
                "label": f"ALT:{alt.upper()}",
            })
        else:
            out.append({
                "action_idx": ai,
                "kind": f"verb_{v}",
                "card_id": None,
                "upgrade": None,
                "offer_pos": None,
                "label": f"V{v}",
            })
    return out


def _score_frame(m, fr, hist, cyc, torch_mod) -> tuple[np.ndarray, np.ndarray, set[int], np.ndarray | None, Any]:
    smp = m.tok.encode(fr)
    if hist is not None:
        smp.history = hist.observe(fr)
    status = cyc.observe(fr, smp) if cyc is not None else None
    hist_vec = smp.history.copy() if getattr(smp, "history", None) is not None else None
    batch = m.tok.collate([smp])
    with torch_mod.inference_mode():
        out = m.net(batch)
    raw_logits = out["logits"][0, : fr.n_actions].float().cpu().numpy()
    bans = set(status.masked) if (status is not None and hasattr(status, "masked")) else set()
    masked = raw_logits.copy()
    for b in bans:
        if 0 <= b < len(masked):
            masked[b] = -1e9
    probs = torch_mod.softmax(torch_mod.from_numpy(masked), dim=0).numpy()
    return raw_logits, probs, bans, hist_vec, smp


def _match_legacy_choice(chosen: list[Any], acts: list[dict[str, Any]]) -> int | None:
    if not chosen:
        return None
    if chosen[0] == "skip":
        matches = [a["action_idx"] for a in acts if a["kind"] == "skip"]
        return matches[0] if len(matches) == 1 else None
    if chosen[0] == "pick" and len(chosen) >= 2:
        cid = str(chosen[1])
        upg = int(chosen[2]) if len(chosen) > 2 else 0
        matches = [a["action_idx"] for a in acts if a["kind"] == "pick" and a["card_id"] == cid and a["upgrade"] == upg]
        return matches[0] if matches else None
    return None


def _run_silent_real_probes(
    m,
    fr,
    base_history: np.ndarray | None,
    base_logits: np.ndarray,
    acts: list[dict[str, Any]],
    bans: set[int],
    catalog: dict[str, Any],
    fm_mod,
    ae_mod,
    torch_mod,
) -> dict[str, Any]:
    """Run controlled schema-validated counterfactual probes on a real rebuilt Silent Accuracy frame."""
    acc_rows = [a["action_idx"] for a in acts if a["kind"] == "pick" and a["card_id"] == "ACCURACY" and a["action_idx"] not in bans]
    skip_rows = [a["action_idx"] for a in acts if a["kind"] == "skip" and a["action_idx"] not in bans]
    if not acc_rows:
        return {}
    b_idx = acc_rows[0]
    s_idx = skip_rows[0] if skip_rows else None
    masked0 = base_logits.copy()
    for b in bans:
        if 0 <= b < len(masked0):
            masked0[b] = -1e9
    a_idx = int(masked0.argmax())
    if a_idx == b_idx:
        return {"already_top": True}

    base_d_ab = float(base_logits[a_idx] - base_logits[b_idx])
    base_d_bs = float(base_logits[b_idx] - base_logits[s_idx]) if s_idx is not None else None
    raw_bytes = bytes(fr.payload)

    from spire.schema import ActionCol, CardCol, SeatCol, Table, Zone
    cards = fr.table(Table.CARDS)
    seats = fr.table(Table.SEATS)
    cur_max_energy = int(seats[0, SeatCol.MAX_ENERGY]) if len(seats) else 3
    strike_id = m.vocab.id("card", "STRIKE_SILENT")
    defend_id = m.vocab.id("card", "DEFEND_SILENT")
    repl_row = -1
    for pref_cid in (strike_id, defend_id):
        for r_i, crow in enumerate(cards):
            if (
                int(crow[CardCol.ZONE]) == int(Zone.DECK)
                and int(crow[CardCol.SEAT]) == 0
                and int(crow[CardCol.POS]) == -1
                and int(crow[CardCol.CARD_ID]) == pref_cid
                and int(crow[CardCol.UPGRADE_LEVEL]) == 0
                and int(crow[CardCol.COUNT]) >= 2
                and not fm_mod._card_has_unsafe_metadata(fr, r_i)
            ):
                repl_row = r_i
                break
        if repl_row >= 0:
            break

    probes_spec: list[tuple[str, Any]] = [
        ("add_2_cloak_and_dagger", lambda: fm_mod.add_deck_cards(raw_bytes, m.vocab, catalog, [("CLOAK_AND_DAGGER", 0, 2)])),
        ("add_2_blade_dance", lambda: fm_mod.add_deck_cards(raw_bytes, m.vocab, catalog, [("BLADE_DANCE", 0, 2)])),
        ("add_2_strike_ctrl", lambda: fm_mod.add_deck_cards(raw_bytes, m.vocab, catalog, [("STRIKE_SILENT", 0, 2)])),
        ("max_energy_plus_1", lambda: fm_mod.mutate_max_energy(raw_bytes, cur_max_energy + 1)),
    ]
    if repl_row >= 0:
        probes_spec.extend([
            ("replace_2_basic_with_cloak", lambda r=repl_row: fm_mod.replace_deck_cards(raw_bytes, m.vocab, catalog, r, "CLOAK_AND_DAGGER", count=2)),
            ("replace_2_basic_with_infinite_blades", lambda r=repl_row: fm_mod.replace_deck_cards(raw_bytes, m.vocab, catalog, r, "INFINITE_BLADES", count=2)),
            ("replace_2_basic_with_blade_dance", lambda r=repl_row: fm_mod.replace_deck_cards(raw_bytes, m.vocab, catalog, r, "BLADE_DANCE", count=2)),
        ])
    # Upgrade Accuracy offer if currently unupgraded
    acc_meta = next((a for a in acts if a["action_idx"] == b_idx), None)
    if acc_meta and acc_meta.get("upgrade") == 0:
        acc_card_row = int(fr.actions[b_idx, ActionCol.SRC_ROW])
        probes_spec.append(
            ("upgrade_accuracy_offer", lambda r=acc_card_row: fm_mod.upgrade_card_row(raw_bytes, m.vocab, catalog, r))
        )

    from spire.proto import parse_frame
    results: dict[str, Any] = {}
    for pname, builder in probes_spec:
        try:
            mut_raw = builder()
        except Exception as exc:
            results[pname] = {"status": "skipped", "reason": type(exc).__name__}
            continue
        mut_fr = parse_frame(mut_raw, verify_hashes=True)
        smp = m.tok.encode(mut_fr)
        if base_history is not None:
            smp.history = base_history.copy()
        batch = m.tok.collate([smp])
        with torch_mod.inference_mode():
            out = m.net(batch)
        mlogits = out["logits"][0, : mut_fr.n_actions].float().cpu().numpy()
        # Match action indices (all these mutations preserve offer order / action rows)
        if mut_fr.n_actions != fr.n_actions:
            results[pname] = {"status": "skipped", "reason": "action_count_changed"}
            continue
        m_masked = mlogits.copy()
        for b in bans:
            if 0 <= b < len(m_masked):
                m_masked[b] = -1e9
        m_probs = torch_mod.softmax(torch_mod.from_numpy(m_masked), dim=0).numpy()
        m_order = list(np.argsort(-m_masked))
        new_top = int(m_masked.argmax())
        new_d_ab = float(mlogits[a_idx] - mlogits[b_idx])
        new_d_bs = float(mlogits[b_idx] - mlogits[s_idx]) if s_idx is not None else None
        cls = ae_mod.classify_probe_outcome(
            a_base=a_idx,
            b_base=b_idx,
            s_base=s_idx,
            top_after_base=new_top,
            z_a_base=float(base_logits[a_idx]),
            z_b_base=float(base_logits[b_idx]),
            z_s_base=float(base_logits[s_idx]) if s_idx is not None else None,
            z_a_after=float(mlogits[a_idx]),
            z_b_after=float(mlogits[b_idx]),
            z_s_after=float(mlogits[s_idx]) if s_idx is not None else None,
            rank_b_after=m_order.index(b_idx) + 1,
            share_b_after=float(m_probs[b_idx]),
        )
        results[pname] = {
            "status": "ok",
            "outcome": cls["outcome"],
            "delta_d_ab": round(new_d_ab - base_d_ab, 4),
            "new_d_ab": round(new_d_ab, 4),
            "delta_d_bs": round(new_d_bs - base_d_bs, 4) if (new_d_bs is not None and base_d_bs is not None) else None,
            "new_d_bs": round(new_d_bs, 4) if new_d_bs is not None else None,
            "new_top_is_acc": bool(new_top == b_idx),
            "acc_beats_skip": bool(new_d_bs is not None and new_d_bs > 0.0),
        }
    return results


def _worker_replay(args_tuple: tuple[Any, ...]) -> list[dict[str, Any]]:
    (
        root_s,
        server_dir_s,
        split_dir_s,
        role,
        run_jobs,
        run_silent_probes,
        save_frames_dir_s,
        max_saved_per_worker,
    ) = args_tuple

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["DOTNET_ROOT"] = f"{root_s}/dotnet"
    os.environ["DOTNET_EnableCrashReport"] = "0"
    os.environ["DOTNET_PROCESSOR_COUNT"] = "1"
    os.environ["LD_LIBRARY_PATH"] = f"{root_s}/runtime-libs/icu73:" + os.environ.get("LD_LIBRARY_PATH", "")

    adv_dir = f"{root_s}/v22-eval-20261205/spire-advisor-v1.7.4"
    host_root = f"{root_s}/fixed-hosts-1204/spirenet-fool"
    if f"{adv_dir}/server" not in sys.path:
        sys.path.insert(0, f"{adv_dir}/server")
    if server_dir_s and server_dir_s not in sys.path:
        sys.path.insert(0, server_dir_s)
    import spire
    if f"{host_root}/py/spire" not in spire.__path__:
        spire.__path__.append(f"{host_root}/py/spire")

    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    import infer
    from spire.cycle import CycleBan
    from spire.history import PublicHistory
    from spire.host import HostConfig, HostProcess
    from spire.actor import EpisodeJob, parse_lineup
    from spire.schema import ActionCol, CardCol, G, Kind, OptionCol, OptionKind, SeatCol, Table, Verb, Zone

    S = {
        "ActionCol": ActionCol,
        "CardCol": CardCol,
        "OptionCol": OptionCol,
        "OptionKind": OptionKind,
        "Table": Table,
        "Verb": Verb,
    }

    fm_mod = None
    ae_mod = None
    catalog = None
    if run_silent_probes and role == "SILENT":
        import frame_mutator as fm_mod
        import advisor_explain as ae_mod
        catalog = fm_mod.load_card_catalog(Path(adv_dir) / "vocab")

    wfile, _exp_sha = WEIGHT_FILES[role]
    wpath = f"{root_s}/v22-eval-20261205/weights/{wfile}"
    m = infer.load_model(wpath, device=torch.device("cpu"), weights="ema", rules_mode="free", vocab_dir=f"{adv_dir}/vocab")
    reset_flags = int(m.reset_flags)

    profile = Path(root_s) / "original/veteran-profile.json"
    if not profile.exists():
        profile = Path(root_s) / "fixed-hosts-1204/veteran-profile.json"
    env = dict(
        os.environ,
        SPIREHOST_GAME_DIR=f"{host_root}/host/game",
        DOTNET_ROOT=f"{root_s}/dotnet",
        STS2_NOSL_VETERAN_PROFILE=str(profile),
        LC_ALL="C.UTF-8",
        DOTNET_PROCESSOR_COUNT="1",
        DOTNET_EnableCrashReport="0",
    )
    env.pop("STS2_NOSL_EXPORT_PROFILE", None)
    host_cfg = HostConfig(
        command=(f"{root_s}/dotnet/dotnet", f"{host_root}/host/out/bin/SpireHost/release/SpireHost.dll", "--serve"),
        cwd=f"{host_root}/py",
        env=env,
        transport="stdio",
        log_path=os.devnull,
        expected_hashes=(m.vocab.hash, m.catalog.hash),
        max_restarts=1,
        start_timeout=120,
        reset_timeout=90,
        step_timeout=90,
    )
    chars = parse_lineup(role, m.vocab)
    host = HostProcess(host_cfg)
    records: list[dict[str, Any]] = []
    saved_frames = 0
    save_dir = Path(save_frames_dir_s) if save_frames_dir_s else None

    try:
        for job in run_jobs:
            pidx = int(job["pidx"])
            seed = str(job["seed"])
            has_pandora = bool(job["has_pandora"])
            targets = sorted(job["targets"], key=lambda x: x["seq"])
            if not targets:
                continue
            wire_path = Path(split_dir_s) / "wire" / role / f"{pidx:06d}.wire.gz"
            whdr, wacts = read_wire_actions(wire_path)
            wire_flags = int(whdr.get("reset_flags", -1))
            max_seq = targets[-1]["seq"]
            target_by_seq = {t["seq"]: t for t in targets}
            target_floors = {t["floor"] for t in targets if t.get("floor") is not None}

            rc = EpisodeJob(chars, role, 10, seed).reset_cmd(reset_flags, max_decisions=20_000)
            fr = host.reset_with(rc)
            tc = m.tok.config
            hist = PublicHistory(m.tok.width) if tc.public_history else None
            cyc_kw: dict[str, Any] = {}
            if getattr(tc, "mask_dominated_potion_discard", False):
                cyc_kw["mask_dominated_potion_discard"] = True
            if getattr(tc, "mask_reward_relic_before_card", False):
                cyc_kw["mask_reward_relic_before_card"] = True
            cyc = CycleBan(m.vocab, commit_select=tc.commit_select, removal=m.removal, mode=tc.rules_mode, **cyc_kw) if tc.cycle_ban else None

            aborted_reason: str | None = None
            for seq in range(max_seq + 1):
                cur_floor = int(fr.gvals[G.TOTAL_FLOOR])
                need_track = (cur_floor in target_floors) or (seq in target_by_seq)
                observed_smp = None
                if seq in target_by_seq:
                    tgt = target_by_seq[seq]
                    # Strict verification against recorded trace
                    cards = fr.table(Table.CARDS)
                    rebuilt_offers = [
                        (m.vocab.name("card", int(c[CardCol.CARD_ID])), int(c[CardCol.UPGRADE_LEVEL]))
                        for c in cards
                        if int(c[CardCol.ZONE]) == int(Zone.OFFER)
                    ]
                    rebuilt_deck: Counter[str] = Counter()
                    for c in cards:
                        if int(c[CardCol.ZONE]) == int(Zone.DECK):
                            dk = f"{m.vocab.name('card', int(c[CardCol.CARD_ID]))}+{int(c[CardCol.UPGRADE_LEVEL])}"
                            rebuilt_deck[dk] += max(1, int(c[CardCol.COUNT]))
                    acts = _describe_actions(fr, m.vocab, S)
                    rebuilt_has_skip = any(a["kind"] == "skip" for a in acts)
                    rebuilt_act = int(fr.gvals[G.ACT_INDEX]) + 1
                    rebuilt_floor = int(fr.gvals[G.TOTAL_FLOOR])
                    reason = None
                    if not fr.is_obs or int(fr.kind) != int(Kind.CARD_REWARD):
                        reason = f"kind_mismatch:{int(fr.kind)}"
                    elif int(fr.gvals[G.ASCENSION]) != 10 or int(fr.gvals[G.N_SEATS]) != 1:
                        reason = "scope_mismatch"
                    elif tgt["floor"] is not None and rebuilt_floor != tgt["floor"]:
                        reason = f"floor_mismatch:{rebuilt_floor}!={tgt['floor']}"
                    elif tgt["act"] is not None and rebuilt_act != tgt["act"]:
                        reason = f"act_mismatch:{rebuilt_act}!={tgt['act']}"
                    elif sorted(rebuilt_offers) != sorted(tgt["offers"]):
                        reason = "offers_mismatch"
                    elif rebuilt_has_skip != tgt["has_skip"]:
                        reason = "skip_mismatch"
                    elif dict(rebuilt_deck) != tgt["deck_counts"]:
                        reason = "deck_mismatch"

                    if reason is not None:
                        records.append({
                            "pidx": pidx,
                            "seq": seq,
                            "status": "excluded",
                            "reason": reason,
                            "has_pandora": has_pandora,
                            "wire_flags": wire_flags,
                            "tags": tgt["tags"],
                        })
                    else:
                        raw_logits, probs, bans, hist_vec, observed_smp = _score_frame(m, fr, hist, cyc, torch)
                        masked = raw_logits.copy()
                        for b in bans:
                            if 0 <= b < len(masked):
                                masked[b] = -1e9
                        top_idx = int(masked.argmax())
                        top_act = acts[top_idx]
                        skip_rows = [a["action_idx"] for a in acts if a["kind"] == "skip" and a["action_idx"] not in bans]
                        skip_idx = skip_rows[0] if skip_rows else None
                        leg_idx = _match_legacy_choice(tgt["chosen"], acts)
                        order = list(np.argsort(-masked))

                        rec_out: dict[str, Any] = {
                            "pidx": pidx,
                            "seq": seq,
                            "status": "ok",
                            "has_pandora": has_pandora,
                            "wire_flags": wire_flags,
                            "tags": tgt["tags"],
                            "act": rebuilt_act,
                            "floor": rebuilt_floor,
                            "n_actions": int(fr.n_actions),
                            "bans": sorted(bans),
                            "top_kind": top_act["kind"],
                            "top_card_id": top_act["card_id"],
                            "top_upgrade": top_act["upgrade"],
                            "top_prob": round(float(probs[top_idx]), 5),
                            "legacy_kind": tgt["chosen"][0],
                            "legacy_card_id": tgt["chosen"][1] if tgt["chosen"][0] == "pick" and len(tgt["chosen"]) > 1 else None,
                            "legacy_matches_v22": bool(leg_idx is not None and leg_idx == top_idx),
                            "d_top_skip": round(float(raw_logits[top_idx] - raw_logits[skip_idx]), 4) if skip_idx is not None else None,
                            "top_is_skip": bool(top_act["kind"] == "skip"),
                            "legacy_is_skip": bool(tgt["chosen"][0] == "skip"),
                        }
                        if role == "SILENT" and "shiv_first_accuracy" in tgt["tags"]:
                            acc_rows = [a["action_idx"] for a in acts if a["kind"] == "pick" and a["card_id"] == "ACCURACY"]
                            if acc_rows:
                                bi = acc_rows[0]
                                acc_rank = order.index(bi) + 1
                                rec_out["acc_rank"] = acc_rank
                                rec_out["acc_is_top"] = bool(top_idx == bi)
                                rec_out["acc_prob"] = round(float(probs[bi]), 6)
                                rec_out["acc_upgrade"] = acts[bi]["upgrade"]
                                rec_out["d_top_acc"] = round(float(raw_logits[top_idx] - raw_logits[bi]), 4)
                                rec_out["d_acc_skip"] = round(float(raw_logits[bi] - raw_logits[skip_idx]), 4) if skip_idx is not None else None
                                rec_out["acc_beats_skip"] = bool(skip_idx is not None and raw_logits[bi] > raw_logits[skip_idx])
                                rec_out["top_is_direct_poison"] = bool(top_act["card_id"] in DIRECT_POISON)
                                # Real-frame controlled probes on direct-poison subset (clean runs)
                                if (
                                    run_silent_probes
                                    and not has_pandora
                                    and "shiv_first_accuracy_vs_direct_poison" in tgt["tags"]
                                    and fm_mod is not None
                                ):
                                    rec_out["probes"] = _run_silent_real_probes(
                                        m, fr, hist_vec, raw_logits, acts, bans, catalog, fm_mod, ae_mod, torch
                                    )
                                    # Save a few clean real frames to remote private 0700 dir for P3 patching
                                    if save_dir is not None and saved_frames < max_saved_per_worker:
                                        save_dir.mkdir(parents=True, exist_ok=True)
                                        os.chmod(save_dir, 0o700)
                                        out_bin = save_dir / f"real_{role.lower()}_p{pidx:06d}_s{seq}.bin"
                                        out_bin.write_bytes(bytes(fr.payload))
                                        os.chmod(out_bin, 0o600)
                                        out_meta = save_dir / f"real_{role.lower()}_p{pidx:06d}_s{seq}.json"
                                        out_meta.write_text(json.dumps({
                                            "role": role,
                                            "act": rebuilt_act,
                                            "floor": rebuilt_floor,
                                            "actions": acts,
                                            "raw_logits": [round(float(x), 6) for x in raw_logits],
                                            "bans": sorted(bans),
                                            "history": hist_vec.tolist() if hist_vec is not None else None,
                                        }, indent=2), encoding="utf-8")
                                        os.chmod(out_meta, 0o600)
                                        saved_frames += 1

                        records.append(rec_out)

                if seq == max_seq:
                    break
                if seq not in wacts:
                    aborted_reason = f"missing_wire_seq:{seq}"
                    break
                act = wacts[seq]
                if act >= fr.n_actions:
                    aborted_reason = f"prefix_oob_seq:{seq}:act={act}>={fr.n_actions}"
                    break
                if need_track:
                    if observed_smp is None:
                        smp = m.tok.encode(fr)
                        if hist is not None:
                            smp.history = hist.observe(fr)
                        if cyc is not None:
                            cyc.observe(fr, smp)
                    else:
                        smp = observed_smp
                    if hist is not None:
                        hist.record(fr, smp, act)
                    if cyc is not None:
                        if act in getattr(cyc, "active_bans", ()):
                            # Legacy trajectory executed an action masked by v2.2 CycleBan
                            # (e.g., card reward before relic or reopen); reset CycleBan cleanly.
                            cyc.clear()
                        else:
                            cyc.record(fr, act)
                fr = host.step(act)
                if not fr.is_obs:
                    aborted_reason = f"ended_early_seq:{seq}"
                    break

            if aborted_reason is not None:
                done_seqs = {r["seq"] for r in records if r["pidx"] == pidx}
                for tgt in targets:
                    if tgt["seq"] not in done_seqs:
                        records.append({
                            "pidx": pidx,
                            "seq": tgt["seq"],
                            "status": "excluded",
                            "reason": aborted_reason,
                            "has_pandora": has_pandora,
                            "wire_flags": wire_flags,
                            "tags": tgt["tags"],
                        })
    finally:
        host.close()
    return records


def cluster_rate_stats(items: list[dict[str, Any]], pred_fn, n_boot: int = 2000, seed: int = 20261206) -> dict[str, Any]:
    """Decision-level & run-clustered rate with cluster bootstrap 95% CI (grouped by pidx)."""
    if not items:
        return {"n": 0, "runs": 0, "count": 0, "rate": None, "run_mean": None, "cluster_se": None, "ci95_cluster_boot": None}
    by_run: dict[int, list[int]] = defaultdict(list)
    total_y = 0
    for r in items:
        y = 1 if pred_fn(r) else 0
        total_y += y
        by_run[int(r["pidx"])].append(y)
    runs = sorted(by_run.keys())
    g = len(runs)
    n = len(items)
    p_dec = total_y / n
    run_counts = np.array([len(by_run[k]) for k in runs], dtype=np.float64)
    run_sums = np.array([sum(by_run[k]) for k in runs], dtype=np.float64)
    run_means = run_sums / run_counts

    # Ratio estimator cluster-robust SE for decision-level rate p_dec = sum(run_sums) / sum(run_counts)
    if g > 1:
        resid = run_sums - p_dec * run_counts
        var_ratio = (g / (g - 1.0)) * float(np.sum(resid * resid)) / (float(n) ** 2)
        se = math.sqrt(max(0.0, var_ratio))
    else:
        se = 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(n_boot, g))
    boot_num = run_sums[idx].sum(axis=1)
    boot_den = run_counts[idx].sum(axis=1)
    boot_rates = boot_num / boot_den
    lo, hi = np.quantile(boot_rates, [0.025, 0.975])
    return {
        "n": n,
        "runs": g,
        "count": total_y,
        "rate": round(p_dec, 5),
        "run_mean": round(float(np.mean(run_means)), 5),
        "cluster_se": round(se, 5),
        "ci95_cluster_boot": [round(float(lo), 5), round(float(hi), 5)],
    }


def dist_stats(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0}
    arr = np.array(vals, dtype=np.float64)
    q10, q25, q50, q75, q90 = np.quantile(arr, [0.10, 0.25, 0.50, 0.75, 0.90])
    return {
        "n": int(len(arr)),
        "mean": round(float(np.mean(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "p10": round(float(q10), 4),
        "p25": round(float(q25), 4),
        "median": round(float(q50), 4),
        "p75": round(float(q75), 4),
        "p90": round(float(q90), 4),
        "max": round(float(np.max(arr)), 4),
    }


def summarize_bucket(records: list[dict[str, Any]], *, role: str, tag: str | None = None, clean_only: bool = True) -> dict[str, Any]:
    subset = [r for r in records if (tag is None or tag in r.get("tags", []))]
    if clean_only:
        subset = [r for r in subset if not r.get("has_pandora")]
    ok = [r for r in subset if r["status"] == "ok"]
    excl = [r for r in subset if r["status"] != "ok"]
    out: dict[str, Any] = {
        "source_decisions": len(subset),
        "source_runs": len({r["pidx"] for r in subset}),
        "v22_rescored_decisions": len(ok),
        "v22_rescored_runs": len({r["pidx"] for r in ok}),
        "excluded_decisions": len(excl),
        "excluded_reasons": dict(Counter(r.get("reason", "unknown") for r in excl)),
        "wire_reset_flags_seen": sorted({int(r.get("wire_flags", -1)) for r in subset}),
        "v22_vs_legacy_top1_agreement": cluster_rate_stats(ok, lambda r: r["legacy_matches_v22"]),
        "v22_skip_rate": cluster_rate_stats(ok, lambda r: r["top_is_skip"]),
        "legacy_skip_rate": cluster_rate_stats(ok, lambda r: r["legacy_is_skip"]),
        "top_prob_dist": dist_stats([r["top_prob"] for r in ok]),
        "d_top_skip_dist": dist_stats([r["d_top_skip"] for r in ok if r.get("d_top_skip") is not None]),
        "v22_top_cards_top10": Counter(
            "SKIP" if r["top_is_skip"] else (r.get("top_card_id") or r.get("top_kind"))
            for r in ok
        ).most_common(10),
    }
    if role == "SILENT" and tag in ("shiv_first_accuracy", "shiv_first_accuracy_vs_direct_poison"):
        acc_ok = [r for r in ok if "acc_rank" in r]
        out["accuracy_v22_top1"] = cluster_rate_stats(acc_ok, lambda r: r["acc_is_top"])
        out["accuracy_legacy_chosen"] = cluster_rate_stats(acc_ok, lambda r: r["legacy_card_id"] == "ACCURACY")
        out["accuracy_beats_skip_v22"] = cluster_rate_stats(acc_ok, lambda r: r["acc_beats_skip"])
        out["direct_poison_v22_top1"] = cluster_rate_stats(acc_ok, lambda r: r["top_is_direct_poison"])
        out["direct_poison_legacy_chosen"] = cluster_rate_stats(acc_ok, lambda r: r["legacy_card_id"] in DIRECT_POISON)
        out["accuracy_rank_counts"] = dict(sorted(Counter(r["acc_rank"] for r in acc_ok).items()))
        out["d_top_acc_dist"] = dist_stats([r["d_top_acc"] for r in acc_ok])
        out["d_acc_skip_dist"] = dist_stats([r["d_acc_skip"] for r in acc_ok if r.get("d_acc_skip") is not None])
        out["acc_prob_dist"] = dist_stats([r["acc_prob"] for r in acc_ok])

        # Summarize real-frame controlled probes if present
        probed = [r for r in acc_ok if isinstance(r.get("probes"), dict) and r["probes"]]
        if probed:
            probe_names = sorted({k for r in probed for k in r["probes"].keys() if k != "already_top"})
            probe_summary: dict[str, Any] = {
                "probed_decisions": len(probed),
                "probed_runs": len({r["pidx"] for r in probed}),
                "already_top_count": sum(1 for r in probed if r["probes"].get("already_top")),
                "by_probe": {},
            }
            for pn in probe_names:
                p_items = [r for r in probed if isinstance(r["probes"].get(pn), dict) and r["probes"][pn].get("status") == "ok"]
                p_skip = [r for r in probed if isinstance(r["probes"].get(pn), dict) and r["probes"][pn].get("status") != "ok"]
                probe_summary["by_probe"][pn] = {
                    "tested": len(p_items),
                    "runs": len({r["pidx"] for r in p_items}),
                    "skipped": len(p_skip),
                    "outcomes": dict(Counter(r["probes"][pn]["outcome"] for r in p_items)),
                    "switched_to_acc_rate": cluster_rate_stats(p_items, lambda r, pn=pn: r["probes"][pn]["outcome"] == "switched_to_b"),
                    "acc_beats_skip_after": cluster_rate_stats(p_items, lambda r, pn=pn: r["probes"][pn]["acc_beats_skip"]),
                    "delta_d_ab_dist": dist_stats([r["probes"][pn]["delta_d_ab"] for r in p_items]),
                    "delta_d_bs_dist": dist_stats([r["probes"][pn]["delta_d_bs"] for r in p_items if r["probes"][pn].get("delta_d_bs") is not None]),
                }
            out["real_frame_probes"] = probe_summary
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="P2 v2.2 rescoring of historical A10 CARD_REWARD decisions.")
    ap.add_argument("--root", required=True, help="Inspire sts2-parity root directory")
    ap.add_argument("--server-dir", default="", help="Directory containing frame_mutator.py and advisor_explain.py")
    ap.add_argument("--split", choices=["formal", "holdout"], required=True)
    ap.add_argument("--roles", nargs="+", default=["SILENT"])
    ap.add_argument("--bucket", choices=["silent_accuracy", "all_rewards"], default="silent_accuracy")
    ap.add_argument("--max-runs-per-role", type=int, default=0, help="Deterministic prefix cap on panel_index (0 = all)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--run-silent-probes", action="store_true")
    ap.add_argument("--save-sample-frames", default="", help="Private 0700 dir to save up to a few real rebuilt .bin frames for P3")
    ap.add_argument("--out", required=True, help="Output aggregate summary JSON path")
    args = ap.parse_args()

    root = Path(args.root)
    split_dir = root / (FORMAL_SUBDIR if args.split == "formal" else HOLDOUT_SUBDIR)
    host_dll = root / "fixed-hosts-1204/spirenet-fool/host/out/bin/SpireHost/release/SpireHost.dll"
    t0 = time.perf_counter()

    summary: dict[str, Any] = {
        "schema": "spirelens_p2_v22_rescore_v1",
        "split": args.split,
        "dataset_path": str(split_dir),
        "bucket": args.bucket,
        "game_version": "v0.114.0",
        "mode": "Standard",
        "ascension": 10,
        "host_dll": str(host_dll),
        "host_dll_sha256": sha256_file(host_dll),
        "reset_flags_rebuilt": 134216475,
        "rules_mode": "free",
        "ux_guard": False,
        "precision": "float32",
        "roles": {},
    }

    for role in args.roles:
        role = role.upper()
        wfile, exp_sha = WEIGHT_FILES[role]
        wpath = root / "v22-eval-20261205/weights" / wfile
        actual_sha = sha256_file(wpath)
        if actual_sha != exp_sha:
            raise RuntimeError(f"Weight SHA-256 mismatch for {role}: {actual_sha} != {exp_sha}")

        seeds = load_seed_map(split_dir, role)
        pidxs = sorted(seeds.keys())
        if args.max_runs_per_role > 0:
            pidxs = pidxs[: args.max_runs_per_role]

        t_scan = time.perf_counter()
        with cf.ProcessPoolExecutor(max_workers=min(args.workers, len(pidxs) or 1)) as ex:
            scans = list(ex.map(scan_trace_targets, [(str(split_dir), role, p, args.bucket) for p in pidxs]))
        scan_s = time.perf_counter() - t_scan

        jobs = []
        pandora_runs = 0
        clean_runs = 0
        for sc in scans:
            if sc["has_pandora"]:
                pandora_runs += 1
            else:
                clean_runs += 1
            if sc["targets"]:
                jobs.append({
                    "pidx": sc["pidx"],
                    "seed": seeds[sc["pidx"]],
                    "has_pandora": sc["has_pandora"],
                    "targets": sc["targets"],
                })

        # Partition jobs round-robin across workers
        n_workers = max(1, min(args.workers, len(jobs)))
        shards: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]
        for i, j in enumerate(jobs):
            shards[i % n_workers].append(j)

        t_rep = time.perf_counter()
        worker_args = [
            (
                str(root),
                args.server_dir,
                str(split_dir),
                role,
                sh,
                bool(args.run_silent_probes),
                args.save_sample_frames,
                1 if wi < 5 else 0,
            )
            for wi, sh in enumerate(shards)
            if sh
        ]
        all_recs: list[dict[str, Any]] = []
        if worker_args:
            with cf.ProcessPoolExecutor(max_workers=len(worker_args)) as ex:
                for chunk_recs in ex.map(_worker_replay, worker_args):
                    all_recs.extend(chunk_recs)
        rep_s = time.perf_counter() - t_rep

        role_out: dict[str, Any] = {
            "weight_file": wfile,
            "weight_sha256": actual_sha,
            "scanned_runs": len(pidxs),
            "clean_runs": clean_runs,
            "pandora_runs": pandora_runs,
            "runs_with_targets": len(jobs),
            "scan_seconds": round(scan_s, 2),
            "replay_seconds": round(rep_s, 2),
        }
        if role == "SILENT" and args.bucket == "silent_accuracy":
            role_out["shiv_first_accuracy_clean"] = summarize_bucket(all_recs, role=role, tag="shiv_first_accuracy", clean_only=True)
            role_out["shiv_first_accuracy_all_incl_pandora"] = summarize_bucket(all_recs, role=role, tag="shiv_first_accuracy", clean_only=False)
            role_out["shiv_first_accuracy_vs_direct_poison_clean"] = summarize_bucket(all_recs, role=role, tag="shiv_first_accuracy_vs_direct_poison", clean_only=True)
            role_out["shiv_first_accuracy_vs_direct_poison_all_incl_pandora"] = summarize_bucket(all_recs, role=role, tag="shiv_first_accuracy_vs_direct_poison", clean_only=False)
        else:
            role_out["all_rewards_clean"] = summarize_bucket(all_recs, role=role, tag=None, clean_only=True)
            role_out["all_rewards_incl_pandora"] = summarize_bucket(all_recs, role=role, tag=None, clean_only=False)
            if role == "SILENT":
                role_out["shiv_first_accuracy_clean"] = summarize_bucket(all_recs, role=role, tag="shiv_first_accuracy", clean_only=True)
                role_out["shiv_first_accuracy_vs_direct_poison_clean"] = summarize_bucket(all_recs, role=role, tag="shiv_first_accuracy_vs_direct_poison", clean_only=True)

        summary["roles"][role] = role_out
        print(f"[{args.split}/{role}] scanned={len(pidxs)} runs_with_targets={len(jobs)} scan={scan_s:.1f}s replay={rep_s:.1f}s", file=sys.stderr, flush=True)

    summary["total_seconds"] = round(time.perf_counter() - t0, 2)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
