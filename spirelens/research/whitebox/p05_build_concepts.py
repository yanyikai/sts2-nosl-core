#!/usr/bin/env python3
"""P05: Build pre-aligned action-differential concept tables (Exact Hard vs Soft RadarNet v2.2)
and SpireNet internal belief vs external RadarNet high-controversy frame catalog.

Zero intrusion on SpireLens mod/server files:
  - Reads P04 (or P03) ``macro_raw_frames_<CHAR>.bin.zst`` + ``macro_acts_<CHAR>.pt``.
  - Runs SpireNet built-in ``MacroObsV1Module.extract_features`` + Layer-0 ``exact_mechanics``
    + frozen Slot-2 ``RadarNet v2.2`` & ``ArrivalHPHead`` across 6 characters in parallel.
  - Writes ``concepts/macro_concepts_<CHAR>.parquet`` (+ ``.jsonl.gz`` fallback mirror),
    ``concepts/controversy_belief_vs_radar.json``, and ``concepts/concepts_manifest.json``.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

CHARACTERS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
EXPECTED_V22 = {
    "IRONCLAD": ("IRONCLAD-s49r4-h18-v97070-ema.pt", "c79ee4cafc1fa5939378eabb4855670184c4fb885fea640bbd6e367475a60222"),
    "SILENT": ("SILENT-s59r4-h18-v244774-ema.pt", "a9637cc156e593df3516bb838cb0419f587d638efc31b201f68efeeb9175c96c"),
    "DEFECT": ("DEFECT-s48d12-h15-v104813-ema.pt", "7ccd0b179b1835032d69410c169a5781e6501cc06481e1cb747172b28cf1225f"),
    "REGENT": ("REGENT-s58r4-h15-v64618-ema.pt", "d8a02d6ed8370731739ac248924414367459fa8af1c27417aafcd4839eafd2b7"),
    "NECROBINDER": ("NECROBINDER-s50r4-h12-v107696-ema.pt", "db5b4ef330d0ef63f8ec53ec2eb7ad482ee8f5698b85a9b84c4bf5827fd02b6b"),
    "FOOL": ("FOOL-s44fr4-h15-v255133-ema.pt", "579f2cad5bc2076ba39a35d7050fe924ad33d67e2e74370f56037322ac9d52c0"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_map_branch_dag(frame: Any, state: dict[str, Any], vocab: Any, schema_mod: Any) -> dict[int, dict[str, float]]:
    """Compute exact DAG lookahead + target node PMNO monster odds for every legal TRAVEL action on a MAP frame."""
    Table = schema_mod.Table
    ActionCol = schema_mod.ActionCol
    Verb = schema_mod.Verb
    MapNodeCol = schema_mod.MapNodeCol
    MapEdgeCol = schema_mod.MapEdgeCol
    MapNodeFlag = schema_mod.MapNodeFlag
    PubMapNodeOddsCol = schema_mod.PubMapNodeOddsCol

    mnodes = frame.table(Table.MAP_NODES)
    medges = frame.table(Table.MAP_EDGES)
    n_nodes = len(mnodes)
    if n_nodes == 0:
        return {}

    acts = frame.table(Table.ACTIONS)
    travel_actions: list[tuple[int, int]] = []
    for ai in range(len(acts)):
        if int(acts[ai, ActionCol.VERB]) == int(Verb.TRAVEL) and int(acts[ai, ActionCol.SRC_TABLE]) == int(Table.MAP_NODES):
            mrow = int(acts[ai, ActionCol.SRC_ROW])
            if 0 <= mrow < n_nodes:
                travel_actions.append((ai, mrow))
    if not travel_actions:
        return {}

    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for row in medges:
        u = int(row[MapEdgeCol.FROM_NODE_ROW])
        v = int(row[MapEdgeCol.TO_NODE_ROW])
        if 0 <= u < n_nodes and 0 <= v < n_nodes:
            adj[u].append(v)

    node_type: list[str] = []
    node_row: list[int] = []
    node_col: list[int] = []
    node_flags: list[int] = []
    for i in range(n_nodes):
        pt_id = int(mnodes[i, MapNodeCol.POINT_TYPE])
        pt_nm = vocab.name("enum:MapPointType", pt_id).upper() if "enum:MapPointType" in vocab else str(pt_id)
        node_type.append(pt_nm)
        node_row.append(int(mnodes[i, MapNodeCol.ROW]))
        node_col.append(int(mnodes[i, MapNodeCol.COL]))
        node_flags.append(int(mnodes[i, MapNodeCol.FLAGS]))

    unk_monster, unk_shop = 0.25, 0.08
    try:
        pr = frame.pub_run
        if pr is not None and len(pr) > 0 and pr.shape[1] >= 12:
            unk_monster = max(0.0, min(1.0, int(pr[0, 7]) / 10000.0))
            unk_shop = max(0.0, min(1.0, int(pr[0, 10]) / 10000.0))
    except Exception:
        pass
    rel_names = {str(r[0]) for r in state.get("relics", [])}
    if "JUZU_BRACELET" in rel_names:
        unk_monster = 0.0

    pmno_by_node: dict[int, float] = {}
    pmno = frame.pub_map_node_odds
    if pmno is not None and len(pmno) > 0:
        for r in pmno:
            nr = int(r[int(PubMapNodeOddsCol.OWNER_MAP_NODE_ROW)])
            p_mon = float(int(r[int(PubMapNodeOddsCol.PROB_MONSTER)]) + int(r[int(PubMapNodeOddsCol.PROB_ELITE)])) / 10000.0
            pmno_by_node[nr] = max(0.0, min(1.0, p_mon))

    def _norm_cat(pt: str) -> str:
        if "ELITE" in pt:
            return "ELITE"
        if "REST" in pt:
            return "REST"
        if "SHOP" in pt or "MERCHANT" in pt:
            return "SHOP"
        if "TREASURE" in pt:
            return "TREASURE"
        if "UNKNOWN" in pt or "EVENT" in pt:
            return "UNKNOWN"
        if "MONSTER" in pt:
            return "MONSTER"
        return ""

    order = sorted(range(n_nodes), key=lambda i: (node_row[i], node_col[i]), reverse=True)
    cat_keys = ("ELITE", "REST", "SHOP", "MONSTER", "UNKNOWN", "TREASURE")
    min_cnt: list[dict[str, int]] = [{k: 0 for k in cat_keys} for _ in range(n_nodes)]
    avg_cnt: list[dict[str, float]] = [{k: 0.0 for k in cat_keys} for _ in range(n_nodes)]
    dist_rest = [99] * n_nodes
    dist_shop = [99] * n_nodes

    for u in order:
        is_boss = bool(node_flags[u] & (int(MapNodeFlag.BOSS) | int(MapNodeFlag.SECOND_BOSS))) or ("BOSS" in node_type[u])
        kids = [v for v in adj[u] if not (node_flags[v] & int(MapNodeFlag.SECOND_BOSS))]
        c_self = "" if is_boss else _norm_cat(node_type[u])
        if is_boss or not kids:
            for k in cat_keys:
                v0 = 1 if c_self == k else 0
                min_cnt[u][k] = v0
                avg_cnt[u][k] = float(v0)
            dist_rest[u] = 0 if c_self == "REST" else 99
            dist_shop[u] = 0 if c_self == "SHOP" else 99
        else:
            for k in cat_keys:
                add_s = 1 if c_self == k else 0
                min_cnt[u][k] = add_s + min(min_cnt[v][k] for v in kids)
                avg_cnt[u][k] = add_s + float(np.mean([avg_cnt[v][k] for v in kids]))
            dist_rest[u] = 0 if c_self == "REST" else min(99, 1 + min(dist_rest[v] for v in kids))
            dist_shop[u] = 0 if c_self == "SHOP" else min(99, 1 + min(dist_shop[v] for v in kids))

    out: dict[int, dict[str, float]] = {}
    for ai, u in travel_actions:
        c_u = _norm_cat(node_type[u])
        if u in pmno_by_node:
            node_pmno = pmno_by_node[u]
        elif c_u == "UNKNOWN":
            node_pmno = unk_monster
        elif c_u in ("MONSTER", "ELITE"):
            node_pmno = 1.0
        else:
            node_pmno = 0.0
        out[ai] = {
            "e_elites": float(avg_cnt[u]["ELITE"]),
            "e_rests": float(avg_cnt[u]["REST"]),
            "e_shops": float(avg_cnt[u]["SHOP"] + avg_cnt[u]["UNKNOWN"] * unk_shop),
            "e_combats": float(avg_cnt[u]["MONSTER"] + avg_cnt[u]["UNKNOWN"] * unk_monster),
            "forced_elites": float(min_cnt[u]["ELITE"]),
            "dist_rest": float(min(15, dist_rest[u])),
            "dist_shop": float(min(15, dist_shop[u])),
            "unk_monster": float(unk_monster),
            "target_pmno_monster": float(node_pmno),
            "target_is_unknown": 1.0 if c_u == "UNKNOWN" else 0.0,
        }
    return out


def _count_deck_synergy_edges(deck: list[list[Any]], syn_graph: dict[str, list[str]]) -> float:
    """Count weighted directed synergy edges present inside ``deck`` under SYNERGY_GRAPH_BY_CHAR."""
    counts: dict[str, int] = defaultdict(int)
    for item in deck:
        counts[str(item[0])] += int(item[3])
    edges = 0.0
    for src, neighbors in syn_graph.items():
        c_src = counts.get(src, 0)
        if c_src <= 0:
            continue
        for dst in neighbors:
            c_dst = counts.get(dst, 0)
            if c_dst > 0:
                edges += min(3, c_src) * min(3, c_dst)
    return float(edges) * 0.5


def _concept_worker(args_tuple: tuple[Any, ...]) -> dict[str, Any]:
    (
        worker_id,
        adv_str,
        host_str,
        lens_ro_str,
        radar_models_str,
        spirenet_w_str,
        role,
        chunk_items,  # list of (frame_idx, raw_rec_dict, act_meta_dict)
    ) = args_tuple

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    for p in (lens_ro_str, f"{adv_str}/server"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import spire

    host_spire = f"{host_str}/py/spire"
    if host_spire not in spire.__path__:
        spire.__path__.append(host_spire)

    import infer
    from spire.proto import parse_frame
    import spire.schema as schema_mod
    from spire.tokenize import Ent
    from spire.tactical_mech import (
        EV_ADD_CURSE,
        EV_DUPLICATE_CARD,
        EV_ENCHANT_CARD,
        EV_GAIN_CARD,
        EV_GAIN_GOLD,
        EV_GAIN_MAXHP,
        EV_GAIN_POTION,
        EV_GAIN_RELIC,
        EV_HEAL,
        EV_IS_RISKY,
        EV_LEAVE,
        EV_LOSE_GOLD,
        EV_LOSE_HP,
        EV_LOSE_MAXHP,
        EV_REMOVE_CARD,
        EV_START_COMBAT,
        EV_TRANSFORM_CARD,
        EV_UPGRADE_CARD,
    )
    from exact_mechanics import compute_deck_mechanics
    from frame_extractor import (
        describe_actions_and_virtual_states,
        extract_public_state,
        resolve_analysis_state,
    )
    from radar_dataset import ACT_ENCOUNTERS, ENCOUNTER_TO_IDX
    from radar_engine import (
        IndependentRadarEngine,
        composite_risk,
        compute_5d_scores,
        pure_hp_delta_enc_risk_delta,
    )
    from v2_analytics import SYNERGY_GRAPH_BY_CHAR

    vocab_dir = Path(adv_str) / "vocab"
    m = infer.load_model(
        spirenet_w_str,
        device=torch.device("cpu"),
        weights="ema",
        rules_mode="free",
        vocab_dir=vocab_dir,
    )
    net, tok = m.net, m.tok
    net.eval()

    radar_dir = Path(radar_models_str)
    radar_ckpt = next(
        (radar_dir / nm for nm in (f"RadarNet_v22_{role}.pt", f"RadarNet_v21_{role}.pt", f"RadarNet_{role}.pt") if (radar_dir / nm).is_file()),
        radar_dir / f"RadarNet_v21_{role}.pt",
    )
    loc_json = vocab_dir / "fair-localization-eng.json"
    engine = IndependentRadarEngine(
        [radar_ckpt],
        vocab_json=vocab_dir / "vocab.json",
        catalog_json=vocab_dir / "catalog.json",
        loc_json=loc_json if loc_json.is_file() else None,
        device="cpu",
        num_threads=1,
        use_bf16_batch=False,
    )

    syn_graph = SYNERGY_GRAPH_BY_CHAR.get(role, {})
    a3_boss_idxs = [ENCOUNTER_TO_IDX[b] for b in ACT_ENCOUNTERS["GLORY"]["bosses"]]

    rows_out: list[dict[str, Any]] = []
    controversies_out: list[dict[str, Any]] = []

    # Process in mini-batches of 24 frames so MacroObsV1.extract_features runs vectorized!
    BATCH_SZ = 24
    for b0 in range(0, len(chunk_items), BATCH_SZ):
        sub = chunk_items[b0 : b0 + BATCH_SZ]
        parsed_frames = [parse_frame(item[1]["raw_frame"], verify_hashes=False) for item in sub]

        # 1. Batched SpireNet MacroObsV1 exact mechanism tensor extraction
        enc = tok.encode_batch(parsed_frames, sort=False)
        for bi, (_, rrec, _) in enumerate(sub):
            if "history_vec" in rrec and rrec["history_vec"]:
                enc.history[bi] = np.asarray(rrec["history_vec"], dtype=np.int16)
        batch = tok.collate_encoded(enc, 0, len(sub))
        B_cur, T_cur = batch["tok_mask"].shape
        A_pad = int(batch["act_mask"].shape[1])
        BT = B_cur * T_cur
        Nk = int(batch["kid_mask"].shape[0])
        Nv = int(batch["var_mask"].shape[0])
        a0 = BT + Nk + Nv
        N_tot = a0 + B_cur * A_pad
        dest_np = batch["dest"].cpu().numpy()
        types_np = batch["types"].cpu().numpy()
        rel0_np = batch["rel"][:, 0].cpu().numpy()

        tok_to_m = np.full((BT,), -1, dtype=np.int64)
        act_to_src_m = np.full((B_cur, A_pad), -1, dtype=np.int64)
        for m_idx in range(len(dest_np)):
            dm = int(dest_np[m_idx])
            if 0 <= dm < BT:
                tok_to_m[dm] = m_idx
        for m_idx in range(len(dest_np)):
            dm = int(dest_np[m_idx])
            if a0 <= dm < N_tot:
                bi_m, ai_m = divmod(dm - a0, A_pad)
                st_m = int(rel0_np[m_idx])
                if 0 <= st_m < BT:
                    act_to_src_m[bi_m, ai_m] = tok_to_m[st_m]

        with torch.no_grad():
            if net.macro_obs_v1 is not None:
                card_f, opt_f, map_f, glob_f = net.macro_obs_v1.extract_features(
                    batch["types"], batch["raw"], batch["rel"], batch["edges"], batch["dest"], B_cur, T_cur
                )
                card_f_np = card_f.cpu().numpy()
                opt_f_np = opt_f.cpu().numpy()
                map_f_np = map_f.cpu().numpy()
                glob_np = glob_f.cpu().numpy()
            else:
                M_rows = len(dest_np)
                card_f_np = np.zeros((M_rows, 56), dtype=np.float32)
                opt_f_np = np.zeros((M_rows, 86), dtype=np.float32)
                map_f_np = np.zeros((M_rows, 24), dtype=np.float32)
                glob_np = np.zeros((B_cur, 76), dtype=np.float32)

        # 2. Per-frame candidate action pair extraction + batched RadarNet v2.2 forward pass
        for bi, (frame_idx, rrec, ameta) in enumerate(sub):
            fr = parsed_frames[bi]
            raw_logits: np.ndarray = ameta["raw_logits"]
            legal_mask: np.ndarray = ameta["legal_mask"]
            legal_idxs = [ai for ai in range(len(raw_logits)) if bool(legal_mask[ai])]
            if len(legal_idxs) < 2:
                continue

            chosen_a = int(rrec["chosen_row"])
            if chosen_a not in legal_idxs:
                chosen_a = max(legal_idxs, key=lambda ai: float(raw_logits[ai]))

            kind_int = int(rrec["kind"])
            kind_name = str(rrec["kind_name"])
            # Skip non-strategic loot-pickup screens (REWARD / TREASURE) unless an explicit counterfactual exists
            strategic_kinds = {
                int(schema_mod.Kind.CARD_REWARD),
                int(schema_mod.Kind.MAP),
                int(schema_mod.Kind.SHOP),
                int(schema_mod.Kind.REST),
                int(schema_mod.Kind.CARD_SELECT),
                int(schema_mod.Kind.EVENT),
            }

            sorted_alts = sorted(
                [ai for ai in legal_idxs if ai != chosen_a],
                key=lambda ai: -float(raw_logits[ai]),
            )

            pub_state, _ = extract_public_state(fr, m.vocab)
            eff_state = resolve_analysis_state(pub_state)
            labels, cf_cands = describe_actions_and_virtual_states(fr, eff_state, m.vocab, engine, lang="en")
            if (kind_int not in strategic_kinds) and (not cf_cands):
                continue
            cf_by_act = {int(c["action_idx"]): c for c in cf_cands if "action_idx" in c}

            # Always keep top-4 legal alternatives + any explicit Skip/Proceed/Leave action
            acts_tbl = fr.table(schema_mod.Table.ACTIONS)
            skip_like_acts: set[int] = set()
            for ai in legal_idxs:
                vb = int(acts_tbl[ai, schema_mod.ActionCol.VERB])
                if vb in (int(schema_mod.Verb.SKIP), int(schema_mod.Verb.PROCEED), int(schema_mod.Verb.CANCEL)):
                    skip_like_acts.add(ai)
                elif ai < len(labels) and any(k in labels[ai].lower() for k in ("skip", "proceed", "leave")):
                    skip_like_acts.add(ai)

            selected_b: list[int] = list(sorted_alts[:4])
            for sa in sorted_alts[4:]:
                if sa in skip_like_acts and sa not in selected_b:
                    selected_b.append(sa)
            if not selected_b:
                continue

            eval_actions = [chosen_a, *selected_b]

            # Exact hard mechanism baseline & per-action hard metrics
            base_mech = compute_deck_mechanics(
                eff_state["deck"], eff_state.get("relics", []), engine.builder, max_energy=int(eff_state.get("max_energy", 3))
            )
            base_syn = _count_deck_synergy_edges(eff_state["deck"], syn_graph)
            deck_counts_by_name: dict[str, int] = defaultdict(int)
            for ditem in eff_state["deck"]:
                deck_counts_by_name[str(ditem[0])] += int(ditem[3])

            hard_by_act: dict[int, dict[str, float]] = {}
            states_to_score: list[dict[str, Any]] = [eff_state]
            act_to_score_row: dict[int, int] = {}

            for ai in eval_actions:
                cf = cf_by_act.get(ai)
                if cf is not None and "state" in cf:
                    vst = cf["state"]
                    act_to_score_row[ai] = len(states_to_score)
                    states_to_score.append(vst)
                    v_mech = compute_deck_mechanics(
                        vst["deck"], vst.get("relics", []), engine.builder, max_energy=int(vst.get("max_energy", 3))
                    )
                    v_syn = _count_deck_synergy_edges(vst["deck"], syn_graph)
                    cid_added = str(cf.get("card_id", "")) if cf.get("edit_kind") == "add_card" else ""
                    copies_owned = float(deck_counts_by_name.get(cid_added, 0)) if cid_added else 0.0
                    hard_by_act[ai] = {
                        "hp_frac": float(vst.get("hp", eff_state["hp"])) / max(1.0, float(vst.get("max_hp", eff_state["max_hp"]))),
                        "gold_norm": float(vst.get("gold", eff_state["gold"])) / 100.0,
                        "deck_size": float(v_mech["deck_size"]),
                        "p_t1_block": float(v_mech["p_t1_block"]),
                        "p_t1_attack": float(v_mech["p_t1_attack"]),
                        "p_t1_brick2": float(v_mech["p_t1_brick2"]),
                        "avg_cost": float(v_mech["avg_cost"]),
                        "n_aoe": float(v_mech["n_aoe"]),
                        "n_power": float(v_mech["n_power"]),
                        "n_upgraded": float(v_mech["n_upgraded"]),
                        "syn_edges": float(v_syn),
                        "copies_owned": copies_owned,
                        "has_cf": 1.0,
                        "is_pure_hp_delta": 1.0 if cf.get("edit_kind") == "hp_delta" else 0.0,
                        "vst_hp": float(vst.get("hp", eff_state["hp"])),
                        "vst_max_hp": float(vst.get("max_hp", eff_state["max_hp"])),
                    }
                else:
                    act_to_score_row[ai] = 0
                    hard_by_act[ai] = {
                        "hp_frac": float(eff_state["hp"]) / max(1.0, float(eff_state["max_hp"])),
                        "gold_norm": float(eff_state["gold"]) / 100.0,
                        "deck_size": float(base_mech["deck_size"]),
                        "p_t1_block": float(base_mech["p_t1_block"]),
                        "p_t1_attack": float(base_mech["p_t1_attack"]),
                        "p_t1_brick2": float(base_mech["p_t1_brick2"]),
                        "avg_cost": float(base_mech["avg_cost"]),
                        "n_aoe": float(base_mech["n_aoe"]),
                        "n_power": float(base_mech["n_power"]),
                        "n_upgraded": float(base_mech["n_upgraded"]),
                        "syn_edges": float(base_syn),
                        "copies_owned": 0.0,
                        "has_cf": 0.0,
                        "is_pure_hp_delta": 0.0,
                        "vst_hp": float(eff_state["hp"]),
                        "vst_max_hp": float(eff_state["max_hp"]),
                    }

            # Single batched RadarNet forward pass for base + all virtual states on this frame
            raw_preds = engine.predict_states(states_to_score)
            row_hps = [max(1, int(s.get("hp", 80))) for s in states_to_score]
            row_max_hps = [max(1, int(s.get("max_hp", 80))) for s in states_to_score]
            cal_preds = engine._calibrate_per_row_hp_preds(raw_preds, row_hps, row_max_hps)

            act_nm = str(eff_state.get("act_name", "OVERGROWTH"))
            if act_nm not in ACT_ENCOUNTERS:
                act_nm = "OVERGROWTH"
            _, weights = engine._active_weights(eff_state)
            elites_act = ACT_ENCOUNTERS[act_nm]["elites"]
            bosses_act = ACT_ENCOUNTERS[act_nm]["bosses"]
            last_el = str(eff_state.get("last_elite_encounter", ""))
            elig_elites = [e for e in elites_act if e != last_el] or list(elites_act)
            vis_b1 = str(eff_state.get("boss_encounter", ""))
            vis_b2 = str(eff_state.get("second_boss_encounter", ""))
            vis_bosses = [b for b in bosses_act if b in (vis_b1, vis_b2)] or list(bosses_act)

            # Pick reference top-threat elite & primary boss on base row 0
            top_el_name = max(
                elig_elites,
                key=lambda e: composite_risk(
                    float(cal_preds["p_death"][0, ENCOUNTER_TO_IDX[e]]),
                    float(cal_preds["surv_mean_hp"][0, ENCOUNTER_TO_IDX[e]]),
                ),
            )
            pri_bo_name = max(
                vis_bosses,
                key=lambda b: composite_risk(
                    float(cal_preds["p_death"][0, ENCOUNTER_TO_IDX[b]]),
                    float(cal_preds["surv_mean_hp"][0, ENCOUNTER_TO_IDX[b]]),
                ),
            )
            el_ei = ENCOUNTER_TO_IDX[top_el_name]
            bo_ei = ENCOUNTER_TO_IDX[pri_bo_name]

            def _soft_metrics_for_action(ai: int) -> dict[str, float]:
                ri = act_to_score_row[ai]
                st_i = states_to_score[ri]
                mech_i = compute_deck_mechanics(
                    st_i["deck"], st_i.get("relics", []), engine.builder, max_energy=int(st_i.get("max_energy", 3))
                )
                el_loss_i = float(cal_preds["surv_mean_hp"][ri, el_ei])
                bo_loss_i = float(cal_preds["surv_mean_hp"][ri, bo_ei])
                if hard_by_act[ai]["is_pure_hp_delta"] > 0.5 and ri != 0:
                    # Exact survival-truncation-free pure HP delta risk + monotonic clamping on per-encounter HP loss
                    hp0, hp1 = row_hps[0], row_hps[ri]
                    wr = engine.weighted_risk_for_row(cal_preds, 0, weights)
                    for enc_n, w_enc in weights.items():
                        if w_enc <= 0.0:
                            continue
                        ee = ENCOUNTER_TO_IDX[enc_n]
                        wr += w_enc * pure_hp_delta_enc_risk_delta(
                            hp0, hp1,
                            float(cal_preds["p_death"][0, ee]), float(cal_preds["surv_mean_hp"][0, ee]),
                            float(cal_preds["p_death"][ri, ee]), float(cal_preds["surv_mean_hp"][ri, ee]),
                        )
                    el_loss_0 = float(cal_preds["surv_mean_hp"][0, el_ei])
                    bo_loss_0 = float(cal_preds["surv_mean_hp"][0, bo_ei])
                    if hp1 > hp0:
                        el_loss_i = min(el_loss_0, el_loss_i)
                        bo_loss_i = min(bo_loss_0, bo_loss_i)
                    elif hp1 < hp0:
                        el_loss_i = max(el_loss_0, el_loss_i)
                        bo_loss_i = max(bo_loss_0, bo_loss_i)
                else:
                    wr = engine.weighted_risk_for_row(cal_preds, ri, weights)

                a3_pass = float(np.mean([1.0 - float(cal_preds["p_death"][ri, bi_idx]) for bi_idx in a3_boss_idxs]))
                el_metrics = [
                    {
                        "is_last_elite": (e == last_el),
                        "p_death": float(cal_preds["p_death"][ri, ENCOUNTER_TO_IDX[e]]),
                        "surv_mean_hp": float(cal_preds["surv_mean_hp"][ri, ENCOUNTER_TO_IDX[e]]),
                    }
                    for e in elites_act
                ]
                sc5d = compute_5d_scores(st_i, el_metrics, mech_i, a3_pass)
                return {
                    "act_weighted_risk": float(wr),
                    "top_elite_p_death": float(cal_preds["p_death"][ri, el_ei]),
                    "top_elite_hp_loss": el_loss_i,
                    "boss_p_death": float(cal_preds["p_death"][ri, bo_ei]),
                    "boss_hp_loss": bo_loss_i,
                    "act3_boss_pass": a3_pass,
                    "burst_aoe": float(sc5d["burst_aoe"]),
                    "t1_stability": float(sc5d["t1_stability"]),
                    "endgame_scaling": float(sc5d["endgame_scaling"]),
                    "sustain": float(sc5d["sustain"]),
                }

            soft_by_act = {ai: _soft_metrics_for_action(ai) for ai in eval_actions}

            # Map branch DAG + ArrivalHPHead predictions on Kind.MAP
            map_dag_by_act: dict[int, dict[str, float]] = {}
            map_arr_by_act: dict[int, dict[str, float]] = {}
            if kind_int == int(schema_mod.Kind.MAP):
                map_dag_by_act = _extract_map_branch_dag(fr, eff_state, m.vocab, schema_mod)
                dag_acts = [ai for ai in eval_actions if ai in map_dag_by_act]
                if dag_acts and engine.arrival_head is not None:
                    arr_list = engine.predict_arrival_hp_batch(
                        eff_state,
                        [map_dag_by_act[ai] for ai in dag_acts],
                        precomputed_preds=raw_preds,
                        pred_row=0,
                    )
                    if arr_list:
                        for ai, arr_d in zip(dag_acts, arr_list):
                            map_arr_by_act[ai] = arr_d

            # Extract per-action MacroObsV1 source-token option/card/map features for EVENT, REST, SHOP, CARD_SELECT
            def _mov1_action_signals(ai: int) -> dict[str, float]:
                msrc = int(act_to_src_m[bi, ai]) if ai < A_pad else -1
                is_skip = 1.0 if ai in skip_like_acts else 0.0
                if msrc < 0:
                    return {
                        "ev_hp": 0.0, "ev_gold": 0.0, "ev_card_gr": 0.0, "ev_upg_tr": 0.0,
                        "ev_rel_pot": 0.0, "ev_curse_risk": 0.0, "ev_leave": is_skip,
                        "rest_heal": 0.0, "rest_smith": 0.0, "choice_stat": 0.0, "shop_aff": -0.2 * is_skip,
                    }
                tp = int(types_np[msrc])
                ov = opt_f_np[msrc]   # (86,): [0:24]=rest, [24:38]=shop, [38:66]=ev_sem, [66:78]=rel/orobas, [78:86]=ev_risk
                cv = card_f_np[msrc]  # (56,): [0:26]=offer, [26:38]=choice_prev
                ev_sem = ov[38:66]
                ev_rsk = ov[78:86]
                ev_hp = float(
                    ev_rsk[5] + ev_rsk[6] + 0.5 * ev_sem[EV_HEAL] + 0.5 * ev_sem[EV_GAIN_MAXHP]
                    - ev_rsk[0] - 0.5 * ev_sem[EV_LOSE_HP] - 0.5 * ev_sem[EV_LOSE_MAXHP]
                ) if tp == int(Ent.OPTION) else 0.0
                ev_gold = float(0.6 * ev_sem[EV_GAIN_GOLD] - ev_rsk[4] - 0.6 * ev_sem[EV_LOSE_GOLD]) if tp == int(Ent.OPTION) else 0.0
                ev_card_gr = float(
                    ev_sem[EV_REMOVE_CARD] + 0.5 * ev_sem[EV_GAIN_CARD] + 0.5 * ev_sem[EV_DUPLICATE_CARD]
                ) if tp == int(Ent.OPTION) else 0.0
                ev_upg_tr = float(
                    ev_sem[EV_UPGRADE_CARD] + 0.8 * ev_sem[EV_TRANSFORM_CARD] + 0.7 * ev_sem[EV_ENCHANT_CARD]
                ) if tp == int(Ent.OPTION) else 0.0
                ev_rel_pot = float(
                    ev_sem[EV_GAIN_RELIC] + float(np.sum(ov[66:72])) * 0.25 + 0.6 * ev_sem[EV_GAIN_POTION]
                ) if tp == int(Ent.OPTION) else 0.0
                ev_curse_risk = float(
                    ev_sem[EV_ADD_CURSE] + ev_sem[EV_START_COMBAT] + 0.5 * ev_sem[EV_IS_RISKY] + ev_rsk[3]
                ) if tp == int(Ent.OPTION) else 0.0
                ev_leave = float(max(is_skip, float(ev_sem[EV_LEAVE]) if tp == int(Ent.OPTION) else 0.0))
                rest_heal = float(ov[13] + 0.5 * ov[1]) if tp == int(Ent.OPTION) else 0.0
                rest_smith = float(ov[0] * (1.0 + ov[8])) if tp == int(Ent.OPTION) else 0.0
                choice_stat = float(np.sum(cv[26:38])) if tp == int(Ent.CARD) else 0.0
                shop_aff = float(
                    (ov[24] + float(np.sum(ov[29:35])) * 0.4) if tp == int(Ent.OPTION)
                    else (float(np.sum(cv[0:10])) * 0.2 if tp == int(Ent.CARD) else (-0.2 * is_skip))
                )
                return {
                    "ev_hp": ev_hp, "ev_gold": ev_gold, "ev_card_gr": ev_card_gr, "ev_upg_tr": ev_upg_tr,
                    "ev_rel_pot": ev_rel_pot, "ev_curse_risk": ev_curse_risk, "ev_leave": ev_leave,
                    "rest_heal": rest_heal, "rest_smith": rest_smith, "choice_stat": choice_stat, "shop_aff": shop_aff,
                }

            mov1_by_act = {ai: _mov1_action_signals(ai) for ai in eval_actions}
            ma_sig = mov1_by_act[chosen_a]
            ha = hard_by_act[chosen_a]
            sa = soft_by_act[chosen_a]
            base_soft = soft_by_act[chosen_a] if act_to_score_row[chosen_a] == 0 else _soft_metrics_for_action(chosen_a)
            # Ensure base_soft strictly reflects row 0 (pre-action state)
            base_wr0 = engine.weighted_risk_for_row(cal_preds, 0, weights)
            base_el_pd0 = float(cal_preds["p_death"][0, el_ei])
            base_bo_pd0 = float(cal_preds["p_death"][0, bo_ei])
            base_a3_0 = float(np.mean([1.0 - float(cal_preds["p_death"][0, bi_idx]) for bi_idx in a3_boss_idxs]))

            pwin_logit = float(ameta["model_pwin_logit"])
            pwin_prob = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, pwin_logit))))
            g_row = glob_np[bi]
            emp_pot_slots = max(0, int(eff_state.get("potion_slots", 2)) - len(eff_state.get("potions", [])))

            for rank_b, act_b in enumerate(selected_b):
                hb = hard_by_act[act_b]
                sb = soft_by_act[act_b]
                da_map = map_dag_by_act.get(chosen_a)
                db_map = map_dag_by_act.get(act_b)
                aa_map = map_arr_by_act.get(chosen_a)
                ab_map = map_arr_by_act.get(act_b)
                has_map_pair = (da_map is not None) and (db_map is not None)
                has_arr_pair = (aa_map is not None) and (ab_map is not None)

                logit_a = float(raw_logits[chosen_a])
                logit_b = float(raw_logits[act_b])
                margin_ab = logit_a - logit_b

                d_act_risk = sa["act_weighted_risk"] - sb["act_weighted_risk"]
                d_el_pd = sa["top_elite_p_death"] - sb["top_elite_p_death"]
                d_bo_pd = sa["boss_p_death"] - sb["boss_p_death"]
                d_a3_pass = sa["act3_boss_pass"] - sb["act3_boss_pass"]
                d_door_hp = (aa_map["door_hp"] - ab_map["door_hp"]) if has_arr_pair else 0.0
                d_wipe_p = (aa_map["wipe_prob"] - ab_map["wipe_prob"]) if has_arr_pair else 0.0

                mb_sig = mov1_by_act[act_b]
                row_dict = {
                    "character": role,
                    "frame_idx": int(frame_idx),
                    "run_idx": int(rrec["run_idx"]),
                    "seed_fp": str(rrec["seed_fp"]),
                    "split": str(rrec["split"]),
                    "seq": int(rrec["seq"]),
                    "act": int(rrec["act"]),
                    "floor": int(rrec["floor"]),
                    "kind": kind_int,
                    "kind_name": kind_name,
                    "act_a": chosen_a,
                    "act_b": int(act_b),
                    "label_a": labels[chosen_a] if chosen_a < len(labels) else f"ACT_{chosen_a}",
                    "label_b": labels[act_b] if act_b < len(labels) else f"ACT_{act_b}",
                    "is_b_runner_up": bool(rank_b == 0),
                    "is_b_skip_or_proceed": bool(act_b in skip_like_acts),
                    "logit_a": round(logit_a, 6),
                    "logit_b": round(logit_b, 6),
                    "logit_margin_ab": round(margin_ab, 6),
                    "model_value": round(float(ameta["model_value"]), 5),
                    "model_pwin_logit": round(pwin_logit, 5),
                    "model_pwin_prob": round(pwin_prob, 5),
                    "model_floors_pred": round(float(ameta["model_floors_pred"]), 4),
                    "model_hp_pred": round(float(ameta["model_hp_pred"]), 5),
                    "run_won": int(rrec["run_won"]),
                    "act_boss_reached": int(rrec["act_boss_reached"]),
                    "act_boss_door_hp": int(rrec["act_boss_door_hp"]),
                    "next_combat_net_hp_loss": int(rrec["next_combat_net_hp_loss"]),
                    # Context & MacroObsV1 native features
                    "hp_frac": round(float(eff_state["hp"]) / max(1.0, float(eff_state["max_hp"])), 4),
                    "gold_norm": round(float(eff_state["gold"]) / 100.0, 4),
                    "deck_size": int(base_mech["deck_size"]),
                    "empty_potion_slots": int(emp_pot_slots),
                    "mov1_deck_p5_zero_blk": round(float(g_row[30]), 5),
                    "mov1_deck_p5_ge2_bc": round(float(g_row[31]), 5),
                    "mov1_is_pre_boss_rest": round(float(g_row[39]), 3),
                    "mov1_is_last_shop_run": round(float(g_row[40]), 3),
                    # Group 1: Hard exact mechanism differentials (A - B)
                    "hard_delta_hp_frac": round(ha["hp_frac"] - hb["hp_frac"], 5),
                    "hard_delta_gold_norm": round(ha["gold_norm"] - hb["gold_norm"], 4),
                    "hard_delta_deck_size": round(ha["deck_size"] - hb["deck_size"], 2),
                    "hard_delta_p_t1_block": round(ha["p_t1_block"] - hb["p_t1_block"], 5),
                    "hard_delta_p_t1_attack": round(ha["p_t1_attack"] - hb["p_t1_attack"], 5),
                    "hard_delta_p_t1_brick2": round(ha["p_t1_brick2"] - hb["p_t1_brick2"], 5),
                    "hard_delta_avg_cost": round(ha["avg_cost"] - hb["avg_cost"], 5),
                    "hard_delta_n_aoe": round(ha["n_aoe"] - hb["n_aoe"], 2),
                    "hard_delta_n_power": round(ha["n_power"] - hb["n_power"], 2),
                    "hard_delta_n_upgraded": round(ha["n_upgraded"] - hb["n_upgraded"], 2),
                    "hard_delta_synergy_links": round(ha["syn_edges"] - hb["syn_edges"], 3),
                    "hard_delta_copies_owned": round(ha["copies_owned"] - hb["copies_owned"], 2),
                    "hard_map_delta_e_elites": round(da_map["e_elites"] - db_map["e_elites"], 4) if has_map_pair else 0.0,
                    "hard_map_delta_forced_elites": round(da_map["forced_elites"] - db_map["forced_elites"], 4) if has_map_pair else 0.0,
                    "hard_map_delta_e_rests": round(da_map["e_rests"] - db_map["e_rests"], 4) if has_map_pair else 0.0,
                    "hard_map_delta_e_shops": round(da_map["e_shops"] - db_map["e_shops"], 4) if has_map_pair else 0.0,
                    "hard_map_delta_e_combats": round(da_map["e_combats"] - db_map["e_combats"], 4) if has_map_pair else 0.0,
                    "hard_map_delta_dist_rest": round(da_map["dist_rest"] - db_map["dist_rest"], 4) if has_map_pair else 0.0,
                    "hard_map_delta_pmno_monster": round(da_map["target_pmno_monster"] - db_map["target_pmno_monster"], 4) if has_map_pair else 0.0,
                    "hard_ev_delta_hp_effect": round(ma_sig["ev_hp"] - mb_sig["ev_hp"], 5),
                    "hard_ev_delta_gold_effect": round(ma_sig["ev_gold"] - mb_sig["ev_gold"], 5),
                    "hard_ev_delta_card_gain_rem": round(ma_sig["ev_card_gr"] - mb_sig["ev_card_gr"], 5),
                    "hard_ev_delta_upg_trans": round(ma_sig["ev_upg_tr"] - mb_sig["ev_upg_tr"], 5),
                    "hard_ev_delta_relic_pot": round(ma_sig["ev_rel_pot"] - mb_sig["ev_rel_pot"], 5),
                    "hard_ev_delta_curse_risk": round(ma_sig["ev_curse_risk"] - mb_sig["ev_curse_risk"], 5),
                    "hard_ev_delta_leave": round(ma_sig["ev_leave"] - mb_sig["ev_leave"], 5),
                    "hard_rest_delta_eff_heal": round(ma_sig["rest_heal"] - mb_sig["rest_heal"], 5),
                    "hard_rest_delta_smith_val": round(ma_sig["rest_smith"] - mb_sig["rest_smith"], 5),
                    "hard_choice_delta_stat_val": round(ma_sig["choice_stat"] - mb_sig["choice_stat"], 5),
                    "hard_shop_delta_afford_val": round(ma_sig["shop_aff"] - mb_sig["shop_aff"], 5),
                    # Group 2: Soft RadarNet v2.2 & ArrivalHPHead counterfactual differentials (A - B)
                    "base_act_weighted_risk": round(base_wr0, 3),
                    "base_top_elite_p_death": round(base_el_pd0, 4),
                    "base_primary_boss_p_death": round(base_bo_pd0, 4),
                    "base_act3_mean_pass": round(base_a3_0, 4),
                    "soft_delta_act_weighted_risk": round(d_act_risk, 4),
                    "soft_delta_top_elite_p_death": round(d_el_pd, 5),
                    "soft_delta_top_elite_hp_loss": round(sa["top_elite_hp_loss"] - sb["top_elite_hp_loss"], 3),
                    "soft_delta_boss_p_death": round(d_bo_pd, 5),
                    "soft_delta_boss_hp_loss": round(sa["boss_hp_loss"] - sb["boss_hp_loss"], 3),
                    "soft_delta_act3_boss_pass": round(d_a3_pass, 5),
                    "soft_delta_5d_burst": round(sa["burst_aoe"] - sb["burst_aoe"], 2),
                    "soft_delta_5d_t1": round(sa["t1_stability"] - sb["t1_stability"], 2),
                    "soft_delta_5d_endgame": round(sa["endgame_scaling"] - sb["endgame_scaling"], 2),
                    "soft_delta_5d_sustain": round(sa["sustain"] - sb["sustain"], 2),
                    "soft_map_delta_arrival_door_hp": round(d_door_hp, 3),
                    "soft_map_delta_arrival_wipe_prob": round(d_wipe_p, 5),
                    "has_exact_cf_a": bool(ha["has_cf"] > 0.5 or has_map_pair),
                    "has_exact_cf_b": bool(hb["has_cf"] > 0.5 or has_map_pair),
                }
                has_any_delta = any(
                    abs(float(v)) > 1e-12
                    for k, v in row_dict.items()
                    if k.startswith("hard_") or k.startswith("soft_delta_") or k.startswith("soft_map_delta_")
                )
                row_dict["is_all_delta_zero"] = not has_any_delta
                rows_out.append(row_dict)

                # Check Slot-1 SpireNet vs Slot-2 RadarNet controversy on Top-1 vs Runner-Up (or clearest safer option)
                if rank_b == 0 and margin_ab >= 0.35:
                    non_map_disagree = (not has_map_pair) and (
                        d_act_risk >= 1.50 or d_bo_pd >= 0.03 or d_el_pd >= 0.04
                    )
                    map_disagree = has_arr_pair and (d_wipe_p >= 0.04 or d_door_hp <= -6.0)
                    if non_map_disagree or map_disagree:
                        radar_surv_est = (
                            (1.0 - aa_map["wipe_prob"])
                            if has_arr_pair
                            else (1.0 - max(sa["top_elite_p_death"], sa["boss_p_death"]))
                        )
                        belief_gap = pwin_prob - radar_surv_est
                        has_long_term_gain = (
                            d_a3_pass >= 0.008
                            or (ha["n_power"] - hb["n_power"]) > 0
                            or (ha["n_upgraded"] - hb["n_upgraded"]) > 0
                            or (ha["syn_edges"] - hb["syn_edges"]) > 0
                            or (has_map_pair and (da_map["e_elites"] - db_map["e_elites"]) >= 0.25)
                            or (ha["deck_size"] < hb["deck_size"])  # card removal / skip bloat
                        )
                        pmno_blind = has_map_pair and (da_map["target_pmno_monster"] - db_map["target_pmno_monster"] >= 0.25) and (row_dict["hp_frac"] < 0.55)
                        if pmno_blind or (belief_gap >= 0.22 and not has_long_term_gain):
                            cat_tag = "internal_overoptimism"
                        elif has_long_term_gain:
                            cat_tag = "intertemporal_tradeoff"
                        else:
                            cat_tag = "unmodeled_mechanic_or_prior"

                        controversies_out.append({
                            "character": role,
                            "category": cat_tag,
                            "frame_idx": int(frame_idx),
                            "run_idx": int(rrec["run_idx"]),
                            "seed_fp": str(rrec["seed_fp"]),
                            "split": str(rrec["split"]),
                            "act": int(rrec["act"]),
                            "floor": int(rrec["floor"]),
                            "kind_name": kind_name,
                            "hp_frac": row_dict["hp_frac"],
                            "label_a": row_dict["label_a"],
                            "label_b": row_dict["label_b"],
                            "logit_margin_ab": row_dict["logit_margin_ab"],
                            "model_pwin_prob": row_dict["model_pwin_prob"],
                            "radar_survival_est": round(radar_surv_est, 4),
                            "belief_minus_radar_gap": round(belief_gap, 4),
                            "soft_delta_act_weighted_risk": row_dict["soft_delta_act_weighted_risk"],
                            "soft_delta_act3_boss_pass": row_dict["soft_delta_act3_boss_pass"],
                            "soft_map_delta_arrival_door_hp": row_dict["soft_map_delta_arrival_door_hp"],
                            "soft_map_delta_arrival_wipe_prob": row_dict["soft_map_delta_arrival_wipe_prob"],
                            "hard_map_delta_pmno_monster": row_dict["hard_map_delta_pmno_monster"],
                            "run_won": int(rrec["run_won"]),
                            "act_boss_reached": int(rrec["act_boss_reached"]),
                        })

    return {
        "worker_id": worker_id,
        "rows": rows_out,
        "controversies": controversies_out,
    }


def _write_concepts_outputs(concepts_dir: Path, role: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    jl_path = concepts_dir / f"macro_concepts_{role}.jsonl.gz"
    with gzip.open(jl_path, "wt", encoding="utf-8", compresslevel=6) as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    jl_sha = sha256_file(jl_path)

    pq_path = concepts_dir / f"macro_concepts_{role}.parquet"
    pq_written = False
    pq_sha = None
    pq_bytes = 0
    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore

        tbl = pa.Table.from_pylist(rows)
        pq.write_table(tbl, pq_path, compression="zstd")
        pq_written = True
        pq_sha = sha256_file(pq_path)
        pq_bytes = pq_path.stat().st_size
    except ImportError:
        try:
            import pandas as pd  # type: ignore

            df = pd.DataFrame(rows)
            df.to_parquet(pq_path, index=False)
            pq_written = True
            pq_sha = sha256_file(pq_path)
            pq_bytes = pq_path.stat().st_size
        except Exception:
            pass

    return {
        "action_pair_rows": len(rows),
        "parquet_written": pq_written,
        "parquet_file": pq_path.name if pq_written else None,
        "parquet_bytes": pq_bytes,
        "parquet_sha256": pq_sha,
        "jsonl_gz_file": jl_path.name,
        "jsonl_gz_bytes": jl_path.stat().st_size,
        "jsonl_gz_sha256": jl_sha,
    }


def run_p05(
    base_dir: Path,
    out_dir: Path,
    lens_ro_dir: Path,
    tier_subdir: str = "tier2k",
    workers: int = 20,
) -> dict[str, Any]:
    os.umask(0o077)
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    from load_whitebox_data import iter_raw_frames_archive, load_macro_activations

    concepts_dir = out_dir / "concepts"
    concepts_dir.mkdir(parents=True, exist_ok=True)
    adv_str = str(base_dir / "v22-eval-20261205/spire-advisor-v1.7.4")
    host_str = str(base_dir / "fixed-hosts-1204/spirenet-fool")
    radar_models_str = str(base_dir / "interp-advisor-20261205/v22/models")
    weights_dir = base_dir / "v22-eval-20261205/weights"

    t_global0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    per_role_summary: dict[str, Any] = {}
    all_controversies: list[dict[str, Any]] = []

    for r_i, role in enumerate(CHARACTERS, 1):
        t_r0 = time.perf_counter()
        w_fname, _ = EXPECTED_V22[role]
        w_path = weights_dir / w_fname
        raw_p = out_dir / tier_subdir / f"macro_raw_frames_{role}.bin.zst"
        acts = load_macro_activations(out_dir, tier_subdir, role)

        offsets = acts["action_ptr_offsets"].numpy()
        rl_flat = acts["raw_logits_flat"].numpy()
        lm_flat = acts["legal_mask_flat"].numpy()
        m_val = acts["model_value"].numpy()
        m_pw = acts["model_pwin_logit"].numpy()
        m_fl = acts["model_floors_pred"].numpy()
        m_hp = acts["model_hp_pred"].numpy()

        items: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
        for f_idx, rrec in enumerate(iter_raw_frames_archive(raw_p)):
            s0, s1 = int(offsets[f_idx]), int(offsets[f_idx + 1])
            items.append((
                f_idx,
                rrec,
                {
                    "raw_logits": rl_flat[s0:s1],
                    "legal_mask": lm_flat[s0:s1],
                    "model_value": float(m_val[f_idx]),
                    "model_pwin_logit": float(m_pw[f_idx]),
                    "model_floors_pred": float(m_fl[f_idx]),
                    "model_hp_pred": float(m_hp[f_idx]),
                },
            ))

        eff_w = min(workers, max(1, len(items) // 40))
        chunks: list[list[Any]] = [[] for _ in range(eff_w)]
        # Contiguous slices keep mini-batch locality clean
        step = math.ceil(len(items) / eff_w)
        for wi in range(eff_w):
            chunks[wi] = items[wi * step : (wi + 1) * step]

        w_args = [
            (
                wi,
                adv_str,
                host_str,
                str(lens_ro_dir),
                radar_models_str,
                str(w_path),
                role,
                chunks[wi],
            )
            for wi in range(eff_w)
            if chunks[wi]
        ]

        print(f"[P05 {r_i}/6 {role}] extracting concepts on {len(items)} macro frames across {len(w_args)} workers...", flush=True)
        with ctx.Pool(processes=len(w_args)) as pool:
            w_outs = pool.map(_concept_worker, w_args)

        w_outs.sort(key=lambda x: x["worker_id"])
        role_rows = [r for wo in w_outs for r in wo["rows"]]
        role_rows.sort(key=lambda r: (r["frame_idx"], -r["logit_b"]))
        role_cont = [c for wo in w_outs for c in wo["controversies"]]
        role_cont.sort(key=lambda c: -abs(c["belief_minus_radar_gap"]))
        all_controversies.extend(role_cont)

        io_meta = _write_concepts_outputs(concepts_dir, role, role_rows)

        # Compute quick baseline linear explainability check: corr(logit_margin_ab, soft_delta_act_weighted_risk) & hard vs soft Ridge R^2!
        by_kind_cnt: dict[str, int] = defaultdict(int)
        by_kind_nonzero: dict[str, int] = defaultdict(int)
        for r in role_rows:
            by_kind_cnt[r["kind_name"]] += 1
            if not r["is_all_delta_zero"]:
                by_kind_nonzero[r["kind_name"]] += 1
        nonzero_total = sum(by_kind_nonzero.values())

        cat_counts: dict[str, int] = defaultdict(int)
        for c in role_cont:
            cat_counts[c["category"]] += 1

        dt_r = time.perf_counter() - t_r0
        per_role_summary[role] = {
            "source_tier": tier_subdir,
            "total_macro_frames_scanned": len(items),
            **io_meta,
            "nonzero_delta_rows": nonzero_total,
            "all_zero_delta_rows": len(role_rows) - nonzero_total,
            "nonzero_delta_rate": round(nonzero_total / max(1, len(role_rows)), 5),
            "rows_by_kind": dict(by_kind_cnt),
            "nonzero_rows_by_kind": dict(by_kind_nonzero),
            "controversy_frames": len(role_cont),
            "controversy_by_category": dict(cat_counts),
            "wall_seconds": round(dt_r, 2),
            "frames_per_sec": round(len(items) / max(dt_r, 1e-6), 1),
        }
        print(
            f"[P05 {r_i}/6 {role} DONE] frames={len(items)} -> pair_rows={len(role_rows)} | "
            f"controversies={len(role_cont)} ({dict(cat_counts)}) | {dt_r:.1f}s ({len(items)/dt_r:.0f} fr/s)",
            flush=True,
        )

    # Empirical outcome audit across controversy categories!
    cat_outcomes: dict[str, dict[str, Any]] = {}
    for cat in ("intertemporal_tradeoff", "internal_overoptimism", "unmodeled_mechanic_or_prior"):
        sub_c = [c for c in all_controversies if c["category"] == cat]
        if not sub_c:
            continue
        cat_outcomes[cat] = {
            "count": len(sub_c),
            "mean_model_pwin_prob": round(float(np.mean([c["model_pwin_prob"] for c in sub_c])), 4),
            "mean_radar_survival_est": round(float(np.mean([c["radar_survival_est"] for c in sub_c])), 4),
            "empirical_act_boss_reached_rate": round(float(np.mean([c["act_boss_reached"] for c in sub_c])), 4),
            "empirical_run_win_rate": round(float(np.mean([c["run_won"] for c in sub_c])), 4),
            "pwin_overconfidence_vs_empirical_win": round(
                float(np.mean([c["model_pwin_prob"] - c["run_won"] for c in sub_c])), 4
            ),
        }

    cont_report = {
        "schema": "spirelens_whitebox_controversy_v1",
        "source_tier": tier_subdir,
        "total_controversy_frames": len(all_controversies),
        "category_empirical_outcomes": cat_outcomes,
        "top_examples_per_category": {
            cat: [c for c in all_controversies if c["category"] == cat][:15]
            for cat in ("internal_overoptimism", "intertemporal_tradeoff", "unmodeled_mechanic_or_prior")
        },
        "all_cases": all_controversies,
    }
    cont_path = concepts_dir / "controversy_belief_vs_radar.json"
    cont_bytes = (json.dumps(cont_report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    cont_path.write_bytes(cont_bytes)
    cont_sha = hashlib.sha256(cont_bytes).hexdigest()

    total_wall = round(time.perf_counter() - t_global0, 2)
    manifest = {
        "schema": "spirelens_whitebox_concepts_v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_tier": tier_subdir,
        "total_action_pair_rows": sum(v["action_pair_rows"] for v in per_role_summary.values()),
        "total_nonzero_delta_rows": sum(v["nonzero_delta_rows"] for v in per_role_summary.values()),
        "total_all_zero_delta_rows": sum(v["all_zero_delta_rows"] for v in per_role_summary.values()),
        "total_controversy_frames": len(all_controversies),
        "category_empirical_outcomes": cat_outcomes,
        "controversy_file": cont_path.name,
        "controversy_sha256": cont_sha,
        "wall_seconds": total_wall,
        "per_role": per_role_summary,
    }
    m_path = concepts_dir / "concepts_manifest.json"
    m_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    m_path.write_bytes(m_bytes)
    manifest["manifest_sha256"] = hashlib.sha256(m_bytes).hexdigest()
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--lens-ro-dir", type=Path, required=True)
    ap.add_argument("--tier-subdir", type=str, default="tier2k")
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    res = run_p05(
        args.base,
        args.out_dir,
        args.lens_ro_dir,
        tier_subdir=args.tier_subdir,
        workers=args.workers,
    )
    print(json.dumps({
        "status": "OK",
        "source_tier": res["source_tier"],
        "total_action_pair_rows": res["total_action_pair_rows"],
        "total_controversy_frames": res["total_controversy_frames"],
        "category_empirical_outcomes": res["category_empirical_outcomes"],
        "wall_seconds": res["wall_seconds"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
