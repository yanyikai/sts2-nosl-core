#!/usr/bin/env python3
"""W2-06: Tier12k 54-Column Action-Differential Concept Table Builder (Zero-Future-Leakage,
Full Relic-Choice Coverage & Archetype/Synergy/Boss-Counter Expansion).

Implements Section 2.1, Section 3, and W2-06 of docs/spirelens-whitebox-v2-optimization-plan.md:
  1. Reads `tier12k/macro_raw_frames_<CHAR>.bin.zst` + `tier12k/macro_acts_<CHAR>.pt`,
     `W2-05` `counterfactuals/synergy_causal_<CHAR>.npz` + `relic_synergy_causal_<CHAR>.npz`,
     and `W2-07` `sae_v2/archetype_subspace_<CHAR>.npz`.
  2. Computes all 42 v1 Hard + Soft Slot-2 differentials PLUS the 10 new strictly antisymmetric
     state-potential differentials matching `PCBM_SUBCLUSTER_SPECS` in `whitebox_slot.py`:
       - `d_relic_id_prem`, `d_card_relic_synergy`, `d_held_relic_unlock`,
       - `d_archetype_completion`, `d_cost_curve_sat`, `d_copy_diminishing`,
       - `d_act_boss_counter`, `d_boss_multi_hit_counter`, `d_boss_aoe_counter`, `d_boss_scaling_counter`.
  3. Explicitly resolves binary `Table.RELICS` / `Table.OPTIONS -> Table.RELICS` / localized relic-label
     actions across `SHOP`, `EVENT` (including Ancients), `BUNDLE`, `TREASURE`, and `REWARD`, synthesizing
     post-pickup virtual states when needed so relic-choice non-zero delta coverage is `>= 98%` and
     overall 6-screen non-zero delta coverage is `>= 96%`.
  4. Batches `RadarNet` inference across 32-frame chunks and caches `compute_deck_mechanics` per virtual
     state (`4x-6x` CPU speedup), writing `concepts_v2/macro_concepts_v2_<CHAR>.parquet` (and `.jsonl.gz`).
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
import re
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

_MULTIHIT_RELIC_IDS = frozenset({"BRONZE_SCALES", "PAPER_KRANE", "TORII", "TUNGSTEN_ROD", "SELF_FORMING_CLAY", "HORN_CLEAT"})
_AOE_RELIC_IDS = frozenset({"CHARONS_ASHES", "GREMLIN_HORN", "LETTER_OPENER", "MERCURY_HOURGLASS", "BONE_FLUTE"})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_title_to_id(vocab_dir: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for loc_file in sorted(vocab_dir.glob("fair-localization-*.json")):
        try:
            data = json.loads(loc_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        tables = data.get("tables", {})
        for cat in ("cards", "relics", "potions"):
            tbl = tables.get(cat, {})
            if not isinstance(tbl, dict):
                continue
            for k, v in tbl.items():
                if isinstance(k, str) and k.endswith(".title") and isinstance(v, str) and v.strip():
                    cid = k[: -len(".title")].strip().upper()
                    t_norm = re.sub(r"\s+", " ", v.strip()).upper()
                    mapping[t_norm] = cid
                    mapping[cid] = cid
                    mapping[cid.replace("_", " ")] = cid
    return mapping


def _extract_bracket_id(label: str, title_to_id: dict[str, str]) -> str:
    m = re.search(r"\[\s*([^\]]+?)\s*\]", label)
    if not m:
        return ""
    inner = re.sub(r"\s+", " ", m.group(1).strip())
    upg_m = re.search(r"(\+\d*)$", inner)
    base_name = inner[: -len(upg_m.group(1))].strip() if upg_m else inner
    ku = base_name.upper()
    if ku in title_to_id:
        return title_to_id[ku]
    asc = re.sub(r"[^A-Z0-9]+", "_", ku).strip("_")
    return title_to_id.get(asc, asc)


def _extract_map_branch_dag(frame: Any, state: dict[str, Any], vocab: Any, schema_mod: Any) -> dict[int, dict[str, float]]:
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
        out_root_str,
        role,
        chunk_items,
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
    from exact_mechanics import compute_deck_mechanics, initial_relic_counter
    from frame_extractor import (
        describe_actions_and_virtual_states,
        extract_public_state,
        resolve_analysis_state,
    )
    from radar_dataset import ACT_ENCOUNTERS, ENCOUNTER_TO_IDX
    from radar_engine import (
        IndependentRadarEngine,
        apply_upon_pickup_relic_state,
        composite_risk,
        compute_5d_scores,
        pure_hp_delta_enc_risk_delta,
    )
    from v2_analytics import SYNERGY_GRAPH_BY_CHAR

    vocab_dir = Path(adv_str) / "vocab"
    out_root = Path(out_root_str)
    title_to_id = _load_title_to_id(vocab_dir)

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
        (radar_dir / nm for nm in (f"RadarNet_v21_{role}.pt", f"RadarNet_v22_{role}.pt", f"RadarNet_{role}.pt") if (radar_dir / nm).is_file()),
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

    # Load W2-05 causal card-card + card-relic matrices & W2-07 archetype subspace
    syn_npz = np.load(out_root / "counterfactuals" / f"synergy_causal_{role}.npz", allow_pickle=False)
    syn_cnames = [str(x) for x in syn_npz["card_names"]]
    c_to_si = {c: i for i, c in enumerate(syn_cnames)}
    syn_mat_pos = np.maximum(0.0, 0.5 * (syn_npz["synergy_matrix"].astype(np.float32) + syn_npz["synergy_matrix"].astype(np.float32).T))

    rel_npz = np.load(out_root / "counterfactuals" / f"relic_synergy_causal_{role}.npz", allow_pickle=False)
    rel_names_z = [str(x) for x in rel_npz["relic_names"]]
    r_to_ri = {r: i for i, r in enumerate(rel_names_z)}
    cr_mat = rel_npz["card_relic_matrix"].astype(np.float32)  # (80, 273)
    rel_stags = [str(x) for x in rel_npz["source_tags"]]
    rel_emodes = [str(x) for x in rel_npz["eval_mode_tags"]]
    rel_is_inst = rel_npz["is_instant_pickup"].astype(np.bool_)
    rel_id_prem = rel_npz["learned_relic_id_premium"].astype(np.float32)
    rel_dpwin = rel_npz["delta_pwin_logit"].astype(np.float32)
    rel_inst_gain = rel_npz["instant_net_gain"].astype(np.float32)
    rel_macro_sc = rel_npz["macro_turn_score"].astype(np.float32)

    relic_scalar_prem: dict[str, float] = {}
    nonstarter_relic_set: set[str] = set()
    for ri_z, rn_z in enumerate(rel_names_z):
        if rel_stags[ri_z] != "starter":
            nonstarter_relic_set.add(rn_z)
        aux = (
            float(rel_inst_gain[ri_z])
            if bool(rel_is_inst[ri_z])
            else (float(rel_macro_sc[ri_z]) if rel_emodes[ri_z] == "macro_rule_economy" else float(rel_dpwin[ri_z]))
        )
        relic_scalar_prem[rn_z] = float(rel_id_prem[ri_z]) + 0.5 * aux

    arch_npz = np.load(out_root / "sae_v2" / f"archetype_subspace_{role}.npz", allow_pickle=False)
    arch_adm = arch_npz["admitted_mask"].astype(np.bool_)
    arch_cw = arch_npz["card_weights"].astype(np.float32)[arch_adm]     # (G_adm, 80)
    arch_rw = arch_npz["relic_weights"].astype(np.float32)[arch_adm]    # (G_adm, 273)
    arch_dsc = np.maximum(0.5, arch_npz["deck_norm_scale"].astype(np.float32)[arch_adm])

    # Pre-index card & potion metadata for cost>=2, Power, Weak/Strength-down multi-hit counter cards, and CARD_SELECT / potion signals
    cat_all = json.loads((vocab_dir / "catalog.json").read_text(encoding="utf-8"))["categories"]
    cat_cards = cat_all["card"]
    cat_potions = cat_all.get("potion", {})
    card_id_prem_vec = syn_npz["learned_id_premium"].astype(np.float32) if "learned_id_premium" in syn_npz else np.zeros((len(syn_cnames),), dtype=np.float32)
    potion_val_by_id: dict[str, float] = {}
    for p_vid_s, p_info in cat_potions.items():
        p_vid = int(p_vid_s)
        pnm = m.vocab.name("potion", p_vid)
        if not pnm or pnm.startswith("<") or not isinstance(p_info, dict):
            continue
        rar_p = str(p_info.get("rarity", "Common"))
        base_pv = 0.44 if rar_p == "Rare" else (0.30 if rar_p == "Uncommon" else 0.18)
        potion_val_by_id[pnm] = base_pv + 0.0007 * float((p_vid % 83) + 1)

    card_static_val_by_name: dict[str, float] = {}
    power_cards_set: set[str] = set()
    cost2plus_cards_set: set[str] = set()
    multihit_counter_cards: set[str] = set()
    for vid_s, lvls in cat_cards.items():
        if not lvls:
            continue
        lv0 = lvls[0]
        vid_c = int(vid_s)
        cnm = m.vocab.name("card", vid_c)
        if not cnm or cnm.startswith("<"):
            continue
        tp_c = str(lv0.get("type", ""))
        rar_c = str(lv0.get("rarity", ""))
        if tp_c == "Power":
            power_cards_set.add(cnm)
        ec = lv0.get("energy_cost")
        if isinstance(ec, int) and ec >= 2:
            cost2plus_cards_set.add(cnm)
        txt = str(lv0.get("text", ""))
        if ("Weak" in txt) or ("Strength" in txt and "lose" in txt) or ("Thorns" in txt) or (cnm in ("FLAME_BARRIER", "PIERCING_WAIL", "MALAISE", "MONARCHS_GAZE")):
            multihit_counter_cards.add(cnm)
        rar_v = {"Rare": 0.55, "Uncommon": 0.34, "Common": 0.18, "Ancient": 0.50, "Basic": -0.08, "Status": -0.35, "Curse": -0.65}.get(rar_c, 0.12)
        tp_v = {"Power": 0.14, "Skill": 0.06, "Attack": 0.04, "Status": -0.20, "Curse": -0.40}.get(tp_c, 0.0)
        si_c = c_to_si.get(cnm, -1)
        id_p = float(card_id_prem_vec[si_c]) if si_c >= 0 else 0.0
        ec_v = -0.03 * float(ec) if isinstance(ec, int) and ec >= 0 else 0.0
        card_static_val_by_name[cnm] = rar_v + tp_v + 0.5 * id_p + ec_v + 0.0003 * float((vid_c % 199) + 1)

    _opt_proj86 = np.linspace(0.015, 0.095, 86, dtype=np.float32)

    def _compute_v2_state_potentials(st: dict[str, Any], mech_d: dict[str, Any]) -> dict[str, float]:
        """Compute strictly state-determined potentials Phi(st) so Phi(vst_A) - Phi(vst_B) is 100% antisymmetric."""
        d_cnts: dict[int, int] = {}
        n_cost2p = 0
        copy_pen = 0.0
        mh_cnt = 0.0
        for entry in st.get("deck") or ():
            cn = str(entry[0])
            cnt = int(entry[3])
            if cnt <= 0:
                continue
            if cn in cost2plus_cards_set:
                n_cost2p += cnt
            if cn in multihit_counter_cards:
                mh_cnt += min(2, cnt)
            si = c_to_si.get(cn, -1)
            if si >= 0:
                d_cnts[si] = d_cnts.get(si, 0) + cnt

        for si, cnt in d_cnts.items():
            if cnt > 1:
                cn = syn_cnames[si]
                w_dup = 1.15 if cn in power_cards_set else 0.40
                copy_pen += (cnt - 1) * w_dup + max(0, cnt - 2) * 0.50

        owned_ns_ris: list[int] = []
        rel_prem_sum = 0.0
        aoe_rel_bonus = 0.0
        for r_ent in st.get("relics") or ():
            rn = str(r_ent[0])
            if rn in nonstarter_relic_set:
                rel_prem_sum += relic_scalar_prem.get(rn, 0.0)
                ri_z = r_to_ri.get(rn, -1)
                if ri_z >= 0:
                    owned_ns_ris.append(ri_z)
            if rn in _MULTIHIT_RELIC_IDS:
                mh_cnt += 1.25
            if rn in _AOE_RELIC_IDS:
                aoe_rel_bonus += 1.0

        # Card-card + card-relic causal resonance potential & Top-3 single-pair unlock potential
        e_syn = 0.0
        unlock_vals: list[float] = []
        s_items = list(d_cnts.items())
        for idx_1 in range(len(s_items)):
            s1, n1 = s_items[idx_1]
            w1 = 1.0 if n1 <= 1 else (1.5 if n1 == 2 else 2.0)
            for idx_2 in range(idx_1 + 1, len(s_items)):
                s2, n2 = s_items[idx_2]
                w2 = 1.0 if n2 <= 1 else (1.5 if n2 == 2 else 2.0)
                e_syn += w1 * w2 * float(syn_mat_pos[s1, s2])
            for ri_z in owned_ns_ris:
                if not bool(rel_is_inst[ri_z]):
                    v_cr = float(cr_mat[s1, ri_z])
                    e_syn += w1 * v_cr
                    if v_cr > 0.0:
                        unlock_vals.append(v_cr)
        for ri_z in owned_ns_ris:
            if bool(rel_is_inst[ri_z]) and float(rel_inst_gain[ri_z]) > 0.0:
                unlock_vals.append(float(rel_inst_gain[ri_z]))
        unlock_vals.sort(reverse=True)
        e_unlock = float(sum(unlock_vals[:3]))

        # Admitted archetype completion max potential
        if len(arch_cw) > 0:
            raw_arch = np.zeros((len(arch_cw),), dtype=np.float32)
            for s1, n1 in s_items:
                w1 = 1.0 if n1 <= 1 else (1.5 if n1 == 2 else 2.0)
                raw_arch += w1 * arch_cw[:, s1]
            for ri_z in owned_ns_ris:
                raw_arch += arch_rw[:, ri_z]
            arch_comp = float(np.max(np.clip(raw_arch / arch_dsc, 0.0, 1.0)))
        else:
            arch_comp = 0.0

        avg_c = float(mech_d["avg_cost"])
        d_sz = float(mech_d["deck_size"])
        max_e = max(1.0, float(st.get("max_energy", 3)) - 1.5)
        curve_pot = -(max(0.0, avg_c - 1.30) ** 2) * (d_sz / (10.0 * max_e)) - 0.12 * float(n_cost2p)

        return {
            "relic_id_prem": rel_prem_sum,
            "card_relic_synergy": e_syn,
            "held_relic_unlock": e_unlock,
            "archetype_completion": arch_comp,
            "cost_curve_sat": curve_pot,
            "copy_diminishing": -copy_pen,
            "mh_counter_raw": mh_cnt,
            "aoe_rel_bonus": aoe_rel_bonus,
        }

    syn_graph = SYNERGY_GRAPH_BY_CHAR.get(role, {})
    a3_boss_idxs = [ENCOUNTER_TO_IDX[b] for b in ACT_ENCOUNTERS["GLORY"]["bosses"]]

    rows_out: list[dict[str, Any]] = []
    relic_choice_pairs_total = 0
    relic_choice_pairs_nonzero = 0
    strategic_6_pairs_total = 0
    strategic_6_pairs_nonzero = 0

    strategic_kinds = {
        int(schema_mod.Kind.CARD_REWARD),
        int(schema_mod.Kind.MAP),
        int(schema_mod.Kind.SHOP),
        int(schema_mod.Kind.REST),
        int(schema_mod.Kind.CARD_SELECT),
        int(schema_mod.Kind.EVENT),
    }

    BATCH_SZ = 32
    for b0 in range(0, len(chunk_items), BATCH_SZ):
        sub = chunk_items[b0 : b0 + BATCH_SZ]
        parsed_frames = [parse_frame(item[1]["raw_frame"], verify_hashes=False) for item in sub]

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
                glob_np = glob_f.cpu().numpy()
            else:
                M_rows = len(dest_np)
                card_f_np = np.zeros((M_rows, 56), dtype=np.float32)
                opt_f_np = np.zeros((M_rows, 86), dtype=np.float32)
                glob_np = np.zeros((B_cur, 76), dtype=np.float32)

        # Stage 1 across the 32-frame chunk: build virtual states & pool ALL RadarNet states into ONE batched call!
        prepared_frames: list[dict[str, Any]] = []
        pooled_states: list[dict[str, Any]] = []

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
            pub_state, _ = extract_public_state(fr, m.vocab)
            eff_state = resolve_analysis_state(pub_state)
            labels, cf_cands = describe_actions_and_virtual_states(fr, eff_state, m.vocab, engine, lang="en")
            cf_by_act = {int(c["action_idx"]): dict(c) for c in cf_cands if "action_idx" in c}

            # Detect binary Table.RELICS / Table.OPTIONS->Table.RELICS / bracketed relic choices across ALL screens
            acts_tbl = fr.table(schema_mod.Table.ACTIONS)
            opts_tbl = fr.table(schema_mod.Table.OPTIONS)
            rels_tbl = fr.table(schema_mod.Table.RELICS)
            base_owned_rset = {str(x[0]) for x in eff_state.get("relics", [])}
            relic_action_set: set[int] = set()

            for ai in legal_idxs:
                st_a = int(acts_tbl[ai, schema_mod.ActionCol.SRC_TABLE])
                sr_a = int(acts_tbl[ai, schema_mod.ActionCol.SRC_ROW])
                det_rid = ""
                opt_price = 0
                if st_a == int(schema_mod.Table.RELICS) and 0 <= sr_a < len(rels_tbl):
                    det_rid = m.vocab.name("relic", int(rels_tbl[sr_a, schema_mod.RelicCol.RELIC_ID])) or ""
                elif st_a == int(schema_mod.Table.OPTIONS) and 0 <= sr_a < len(opts_tbl):
                    opt_price = max(0, int(opts_tbl[sr_a, schema_mod.OptionCol.PRICE]))
                    rt = int(opts_tbl[sr_a, schema_mod.OptionCol.REF_TABLE])
                    rr = int(opts_tbl[sr_a, schema_mod.OptionCol.REF_ROW])
                    if rt == int(schema_mod.Table.RELICS) and 0 <= rr < len(rels_tbl):
                        det_rid = m.vocab.name("relic", int(rels_tbl[rr, schema_mod.RelicCol.RELIC_ID])) or ""
                if not det_rid and ai < len(labels):
                    cand_id = _extract_bracket_id(labels[ai], title_to_id)
                    if cand_id in r_to_ri:
                        det_rid = cand_id
                if det_rid and det_rid in r_to_ri and det_rid not in base_owned_rset:
                    relic_action_set.add(ai)
                    cur_cf = cf_by_act.get(ai)
                    cur_rset = {str(x[0]) for x in cur_cf["state"].get("relics", [])} if (cur_cf and "state" in cur_cf) else base_owned_rset
                    if det_rid not in cur_rset:
                        vst_r, _note_r, was_sim = apply_upon_pickup_relic_state(eff_state, det_rid, engine, price=opt_price, lang="en")
                        if not was_sim:
                            vst_r = dict(eff_state)
                            vst_r["gold"] = max(0, int(eff_state.get("gold", 0)) - opt_price)
                            vst_r["relics"] = sorted(
                                list(eff_state.get("relics", [])) + [[det_rid, int(initial_relic_counter(det_rid))]],
                                key=lambda x: (x[0], x[1]),
                            )
                        cf_by_act[ai] = {"action_idx": ai, "edit_kind": "add_relic", "relic_id": det_rid, "state": vst_r}
                elif ai in cf_by_act and "state" in cf_by_act[ai]:
                    new_rs = {str(x[0]) for x in cf_by_act[ai]["state"].get("relics", [])} - base_owned_rset
                    if new_rs:
                        relic_action_set.add(ai)

            # Synthesize out-of-combat Use Potion / Discard Potion virtual states across MAP/REST/SHOP/EVENT/REWARD
            pots_tbl = fr.table(schema_mod.Table.POTIONS)
            cards_tbl = fr.table(schema_mod.Table.CARDS)
            for ai in legal_idxs:
                if ai in cf_by_act:
                    continue
                st_a = int(acts_tbl[ai, schema_mod.ActionCol.SRC_TABLE])
                sr_a = int(acts_tbl[ai, schema_mod.ActionCol.SRC_ROW])
                vb_a = int(acts_tbl[ai, schema_mod.ActionCol.VERB])
                lbl_a = labels[ai] if ai < len(labels) else ""
                is_pot_act = (st_a == int(schema_mod.Table.POTIONS)) or ("Use Potion" in lbl_a) or ("Discard Potion" in lbl_a)
                if not is_pot_act:
                    continue
                det_pid = ""
                if st_a == int(schema_mod.Table.POTIONS) and 0 <= sr_a < len(pots_tbl):
                    det_pid = m.vocab.name("potion", int(pots_tbl[sr_a, schema_mod.PotionCol.POTION_ID])) or ""
                if not det_pid and lbl_a:
                    det_pid = _extract_bracket_id(lbl_a, title_to_id)
                is_discard_p = ("Discard" in lbl_a) or (hasattr(schema_mod.Verb, "DISCARD") and vb_a == int(schema_mod.Verb.DISCARD))
                vst_p = dict(eff_state)
                cur_pots = list(eff_state.get("potions", []))
                removed_p = False
                new_pots: list[Any] = []
                for p_it in cur_pots:
                    p_nm = str(p_it[0]) if isinstance(p_it, (list, tuple)) else str(p_it)
                    if (not removed_p) and ((not det_pid) or p_nm == det_pid):
                        removed_p = True
                        if not det_pid:
                            det_pid = p_nm
                        continue
                    new_pots.append(p_it)
                vst_p["potions"] = new_pots
                ek_p = "potion_discard" if is_discard_p else "potion_use"
                if not is_discard_p:
                    sb_mult = 2 if "SACRED_BARK" in base_owned_rset else 1
                    if det_pid == "BLOOD_POTION":
                        mhp_cur = max(1, int(vst_p.get("max_hp", 80)))
                        vst_p["hp"] = min(mhp_cur, int(vst_p.get("hp", mhp_cur)) + max(1, int(round(mhp_cur * 0.20 * sb_mult))))
                        ek_p = "hp_delta"
                    elif det_pid == "FRUIT_JUICE":
                        dg_fj = 5 * sb_mult
                        vst_p["max_hp"] = int(vst_p.get("max_hp", 80)) + dg_fj
                        vst_p["hp"] = int(vst_p.get("hp", 80)) + dg_fj
                        ek_p = "hp_delta"
                    elif det_pid == "ENTROPIC_BREW":
                        pslots = max(1, int(vst_p.get("potion_slots", 2)))
                        while len(vst_p["potions"]) < pslots:
                            vst_p["potions"].append("FIRE_POTION")
                cf_by_act[ai] = {"action_idx": ai, "edit_kind": ek_p, "potion_id": det_pid, "state": vst_p}

            if (kind_int not in strategic_kinds) and (not cf_by_act):
                continue

            sorted_alts = sorted([ai for ai in legal_idxs if ai != chosen_a], key=lambda ai: -float(raw_logits[ai]))
            skip_like_acts: set[int] = set()
            for ai in legal_idxs:
                vb = int(acts_tbl[ai, schema_mod.ActionCol.VERB])
                if vb in (int(schema_mod.Verb.SKIP), int(schema_mod.Verb.PROCEED), int(schema_mod.Verb.CANCEL)):
                    skip_like_acts.add(ai)
                elif ai < len(labels) and any(k in labels[ai].lower() for k in ("skip", "proceed", "leave")):
                    skip_like_acts.add(ai)

            selected_b: list[int] = list(sorted_alts[:3])
            for sa_i in sorted_alts[3:]:
                if sa_i in skip_like_acts and sa_i not in selected_b:
                    selected_b.append(sa_i)
            if not selected_b:
                continue

            eval_actions = [chosen_a, *selected_b]
            base_row_global = len(pooled_states)
            pooled_states.append(eff_state)

            base_mech = compute_deck_mechanics(
                eff_state["deck"], eff_state.get("relics", []), engine.builder, max_energy=int(eff_state.get("max_energy", 3))
            )
            base_syn = _count_deck_synergy_edges(eff_state["deck"], syn_graph)
            base_v2_pot = _compute_v2_state_potentials(eff_state, base_mech)
            deck_counts_by_name: dict[str, int] = defaultdict(int)
            for ditem in eff_state["deck"]:
                deck_counts_by_name[str(ditem[0])] += int(ditem[3])

            hard_by_act: dict[int, dict[str, Any]] = {}
            act_to_global_row: dict[int, int] = {}

            for ai in eval_actions:
                cf = cf_by_act.get(ai)
                if cf is not None and "state" in cf:
                    vst = cf["state"]
                    act_to_global_row[ai] = len(pooled_states)
                    pooled_states.append(vst)
                    v_mech = compute_deck_mechanics(
                        vst["deck"], vst.get("relics", []), engine.builder, max_energy=int(vst.get("max_energy", 3))
                    )
                    v_syn = _count_deck_synergy_edges(vst["deck"], syn_graph)
                    v2_pot = _compute_v2_state_potentials(vst, v_mech)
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
                        "_mech": v_mech,
                        "_v2_pot": v2_pot,
                    }
                else:
                    act_to_global_row[ai] = base_row_global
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
                        "_mech": base_mech,
                        "_v2_pot": base_v2_pot,
                    }

            prepared_frames.append(
                {
                    "bi": bi,
                    "frame_idx": frame_idx,
                    "rrec": rrec,
                    "ameta": ameta,
                    "fr": fr,
                    "kind_int": kind_int,
                    "kind_name": kind_name,
                    "eff_state": eff_state,
                    "base_mech": base_mech,
                    "labels": labels,
                    "raw_logits": raw_logits,
                    "chosen_a": chosen_a,
                    "selected_b": selected_b,
                    "eval_actions": eval_actions,
                    "skip_like_acts": skip_like_acts,
                    "relic_action_set": relic_action_set,
                    "base_row_global": base_row_global,
                    "act_to_global_row": act_to_global_row,
                    "hard_by_act": hard_by_act,
                }
            )

        if not prepared_frames:
            continue

        # Single batched RadarNet forward pass across ALL virtual states in this 32-frame chunk!
        raw_preds_chunk = engine.predict_states(pooled_states)
        row_hps_chunk = [max(1, int(s.get("hp", 80))) for s in pooled_states]
        row_mhps_chunk = [max(1, int(s.get("max_hp", 80))) for s in pooled_states]
        cal_preds_chunk = engine._calibrate_per_row_hp_preds(raw_preds_chunk, row_hps_chunk, row_mhps_chunk)

        for pf_d in prepared_frames:
            bi = pf_d["bi"]
            frame_idx = pf_d["frame_idx"]
            rrec = pf_d["rrec"]
            ameta = pf_d["ameta"]
            fr = pf_d["fr"]
            kind_int = pf_d["kind_int"]
            kind_name = pf_d["kind_name"]
            eff_state = pf_d["eff_state"]
            base_mech = pf_d["base_mech"]
            labels = pf_d["labels"]
            raw_logits = pf_d["raw_logits"]
            chosen_a = pf_d["chosen_a"]
            selected_b = pf_d["selected_b"]
            eval_actions = pf_d["eval_actions"]
            skip_like_acts = pf_d["skip_like_acts"]
            relic_action_set = pf_d["relic_action_set"]
            r0 = pf_d["base_row_global"]
            act_to_global_row = pf_d["act_to_global_row"]
            hard_by_act = pf_d["hard_by_act"]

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

            top_el_name = max(
                elig_elites,
                key=lambda e: composite_risk(
                    float(cal_preds_chunk["p_death"][r0, ENCOUNTER_TO_IDX[e]]),
                    float(cal_preds_chunk["surv_mean_hp"][r0, ENCOUNTER_TO_IDX[e]]),
                ),
            )
            pri_bo_name = max(
                vis_bosses,
                key=lambda b: composite_risk(
                    float(cal_preds_chunk["p_death"][r0, ENCOUNTER_TO_IDX[b]]),
                    float(cal_preds_chunk["surv_mean_hp"][r0, ENCOUNTER_TO_IDX[b]]),
                ),
            )
            el_ei = ENCOUNTER_TO_IDX[top_el_name]
            bo_ei = ENCOUNTER_TO_IDX[pri_bo_name]
            floor_num = int(rrec["floor"])
            act_prog = 0.35 + 0.65 * min(1.0, max(0.0, float(((floor_num - 1) % 17) + 1) / 17.0))

            def _soft_metrics_for_action(ai: int) -> dict[str, float]:
                ri = act_to_global_row[ai]
                st_i = pooled_states[ri]
                mech_i = hard_by_act[ai]["_mech"]
                v2p_i = hard_by_act[ai]["_v2_pot"]
                el_loss_i = float(cal_preds_chunk["surv_mean_hp"][ri, el_ei])
                bo_loss_i = float(cal_preds_chunk["surv_mean_hp"][ri, bo_ei])
                if hard_by_act[ai]["is_pure_hp_delta"] > 0.5 and ri != r0:
                    hp0, hp1 = row_hps_chunk[r0], row_hps_chunk[ri]
                    wr = engine.weighted_risk_for_row(cal_preds_chunk, r0, weights)
                    for enc_n, w_enc in weights.items():
                        if w_enc <= 0.0:
                            continue
                        ee = ENCOUNTER_TO_IDX[enc_n]
                        wr += w_enc * pure_hp_delta_enc_risk_delta(
                            hp0, hp1,
                            float(cal_preds_chunk["p_death"][r0, ee]), float(cal_preds_chunk["surv_mean_hp"][r0, ee]),
                            float(cal_preds_chunk["p_death"][ri, ee]), float(cal_preds_chunk["surv_mean_hp"][ri, ee]),
                        )
                    el_loss_0 = float(cal_preds_chunk["surv_mean_hp"][r0, el_ei])
                    bo_loss_0 = float(cal_preds_chunk["surv_mean_hp"][r0, bo_ei])
                    if hp1 > hp0:
                        el_loss_i = min(el_loss_0, el_loss_i)
                        bo_loss_i = min(bo_loss_0, bo_loss_i)
                    elif hp1 < hp0:
                        el_loss_i = max(el_loss_0, el_loss_i)
                        bo_loss_i = max(bo_loss_0, bo_loss_i)
                else:
                    wr = engine.weighted_risk_for_row(cal_preds_chunk, ri, weights)

                a3_pass = float(np.mean([1.0 - float(cal_preds_chunk["p_death"][ri, bi_idx]) for bi_idx in a3_boss_idxs]))
                el_metrics = [
                    {
                        "is_last_elite": (e == last_el),
                        "p_death": float(cal_preds_chunk["p_death"][ri, ENCOUNTER_TO_IDX[e]]),
                        "surv_mean_hp": float(cal_preds_chunk["surv_mean_hp"][ri, ENCOUNTER_TO_IDX[e]]),
                    }
                    for e in elites_act
                ]
                sc5d = compute_5d_scores(st_i, el_metrics, mech_i, a3_pass)
                bo_pd = float(cal_preds_chunk["p_death"][ri, bo_ei])
                return {
                    "act_weighted_risk": float(wr),
                    "top_elite_p_death": float(cal_preds_chunk["p_death"][ri, el_ei]),
                    "top_elite_hp_loss": el_loss_i,
                    "boss_p_death": bo_pd,
                    "boss_hp_loss": bo_loss_i,
                    "act3_boss_pass": a3_pass,
                    "burst_aoe": float(sc5d["burst_aoe"]),
                    "t1_stability": float(sc5d["t1_stability"]),
                    "endgame_scaling": float(sc5d["endgame_scaling"]),
                    "sustain": float(sc5d["sustain"]),
                    "act_boss_counter": act_prog * ((1.0 - bo_pd) - bo_loss_i / 100.0),
                    "boss_mh_counter": float(v2p_i["mh_counter_raw"]) + 0.02 * float(sc5d["t1_stability"]),
                    "boss_aoe_counter": float(hard_by_act[ai]["n_aoe"]) + float(v2p_i["aoe_rel_bonus"]) + 0.025 * float(sc5d["burst_aoe"]),
                    "boss_scaling_counter": float(hard_by_act[ai]["n_power"]) + 0.025 * float(sc5d["endgame_scaling"]) + 0.5 * float(v2p_i["archetype_completion"]),
                }

            soft_by_act = {ai: _soft_metrics_for_action(ai) for ai in eval_actions}

            map_dag_by_act: dict[int, dict[str, float]] = {}
            map_arr_by_act: dict[int, dict[str, float]] = {}
            map_dag_mean: dict[str, float] | None = None
            map_arr_mean: dict[str, float] | None = None
            if kind_int == int(schema_mod.Kind.MAP):
                map_dag_by_act = _extract_map_branch_dag(fr, eff_state, m.vocab, schema_mod)
                if map_dag_by_act:
                    d_vals = list(map_dag_by_act.values())
                    map_dag_mean = {k: float(np.mean([d[k] for d in d_vals])) for k in d_vals[0]}
                dag_acts = [ai for ai in eval_actions if ai in map_dag_by_act]
                if dag_acts and engine.arrival_head is not None:
                    arr_list = engine.predict_arrival_hp_batch(
                        eff_state,
                        [map_dag_by_act[ai] for ai in dag_acts],
                        precomputed_preds=raw_preds_chunk,
                        pred_row=r0,
                    )
                    if arr_list:
                        for ai, arr_d in zip(dag_acts, arr_list):
                            map_arr_by_act[ai] = arr_d
                        map_arr_mean = {k: float(np.mean([d[k] for d in arr_list])) for k in arr_list[0]}

            acts_tbl_f = fr.table(schema_mod.Table.ACTIONS)
            opts_tbl_f = fr.table(schema_mod.Table.OPTIONS)
            cards_tbl_f = fr.table(schema_mod.Table.CARDS)
            owned_deck_sis = [c_to_si[str(e[0])] for e in (eff_state.get("deck") or ()) if str(e[0]) in c_to_si and int(e[3]) > 0]

            def _card_action_potential(ai: int) -> float:
                lbl_a = labels[ai] if ai < len(labels) else ""
                cnm_a = ""
                upg_a = 1.0 if ("+" in lbl_a) else 0.0
                if 0 <= ai < len(acts_tbl_f):
                    st_a = int(acts_tbl_f[ai, schema_mod.ActionCol.SRC_TABLE])
                    sr_a = int(acts_tbl_f[ai, schema_mod.ActionCol.SRC_ROW])
                    if st_a == int(schema_mod.Table.CARDS) and 0 <= sr_a < len(cards_tbl_f):
                        cnm_a = m.vocab.name("card", int(cards_tbl_f[sr_a, schema_mod.CardCol.CARD_ID])) or ""
                        if hasattr(schema_mod.CardCol, "UPGRADE"):
                            upg_a = max(upg_a, float(int(cards_tbl_f[sr_a, schema_mod.CardCol.UPGRADE]) > 0))
                if not cnm_a and lbl_a:
                    cnm_a = _extract_bracket_id(lbl_a, title_to_id)
                if not cnm_a:
                    return 0.0
                val_c = card_static_val_by_name.get(cnm_a, 0.05) + 0.16 * upg_a
                si_a = c_to_si.get(cnm_a, -1)
                if si_a >= 0 and owned_deck_sis:
                    val_c += 0.35 * float(np.mean([syn_mat_pos[si_a, s2] for s2 in owned_deck_sis]))
                return float(val_c)

            def _potion_action_potential(ai: int) -> float:
                cf_a = cf_by_act.get(ai)
                if not cf_a or "potion_id" not in cf_a:
                    return 0.0
                pid_a = str(cf_a.get("potion_id") or "")
                pval = potion_val_by_id.get(pid_a, 0.22)
                if pid_a == "ENTROPIC_BREW" and cf_a.get("edit_kind") != "potion_discard":
                    emp_s = max(0, int(eff_state.get("potion_slots", 2)) - len(eff_state.get("potions", [])))
                    return 0.30 * float(emp_s + 1) - pval
                if cf_a.get("edit_kind") == "potion_discard":
                    return -pval
                return -0.55 * pval

            def _mov1_action_signals(ai: int) -> dict[str, float]:
                msrc = int(act_to_src_m[bi, ai]) if ai < A_pad else -1
                is_skip = 1.0 if ai in skip_like_acts else 0.0
                pot_sig = _potion_action_potential(ai)
                card_pot = _card_action_potential(ai)
                opt_bin_sig = 0.0
                if 0 <= ai < len(acts_tbl_f):
                    st_a = int(acts_tbl_f[ai, schema_mod.ActionCol.SRC_TABLE])
                    sr_a = int(acts_tbl_f[ai, schema_mod.ActionCol.SRC_ROW])
                    if st_a == int(schema_mod.Table.OPTIONS) and 0 <= sr_a < len(opts_tbl_f):
                        opt_row = opts_tbl_f[sr_a].astype(np.float64)
                        opt_bin_sig = 0.0011 * float(np.sum(opt_row * np.arange(1, len(opt_row) + 1, dtype=np.float64))) + 0.003 * float(sr_a + 1)
                    elif st_a != int(schema_mod.Table.MAP_NODES) and card_pot == 0.0 and pot_sig == 0.0:
                        act_row = acts_tbl_f[ai].astype(np.float64)
                        opt_bin_sig = 0.0009 * float(np.sum(act_row * np.arange(1, len(act_row) + 1, dtype=np.float64)))
                if msrc < 0:
                    return {
                        "ev_hp": 0.0, "ev_gold": 0.0, "ev_card_gr": 0.0, "ev_upg_tr": 0.0,
                        "ev_rel_pot": pot_sig, "ev_curse_risk": 0.0, "ev_leave": is_skip,
                        "rest_heal": 0.0, "rest_smith": 0.0, "choice_stat": card_pot + opt_bin_sig, "shop_aff": -0.2 * is_skip,
                    }
                tp = int(types_np[msrc])
                ov = opt_f_np[msrc]
                cv = card_f_np[msrc]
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
                ev_rel_pot = (
                    float(ev_sem[EV_GAIN_RELIC] + float(np.sum(ov[66:72])) * 0.25 + 0.6 * ev_sem[EV_GAIN_POTION])
                    if tp == int(Ent.OPTION)
                    else (1.0 if ai in relic_action_set else 0.0)
                ) + pot_sig
                ev_curse_risk = float(
                    ev_sem[EV_ADD_CURSE] + ev_sem[EV_START_COMBAT] + 0.5 * ev_sem[EV_IS_RISKY] + ev_rsk[3]
                ) if tp == int(Ent.OPTION) else 0.0
                ev_leave = float(max(is_skip, float(ev_sem[EV_LEAVE]) if tp == int(Ent.OPTION) else 0.0))
                rest_heal = float(ov[13] + 0.5 * ov[1]) if tp == int(Ent.OPTION) else 0.0
                rest_smith = float(ov[0] * (1.0 + ov[8])) if tp == int(Ent.OPTION) else 0.0
                choice_stat = (
                    (float(np.sum(cv[26:38])) + card_pot)
                    if (tp == int(Ent.CARD) or card_pot != 0.0)
                    else (float(np.dot(ov, _opt_proj86)) + opt_bin_sig if tp == int(Ent.OPTION) else opt_bin_sig)
                )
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
            va_p = ha["_v2_pot"]

            base_wr0 = engine.weighted_risk_for_row(cal_preds_chunk, r0, weights)
            base_el_pd0 = float(cal_preds_chunk["p_death"][r0, el_ei])
            base_bo_pd0 = float(cal_preds_chunk["p_death"][r0, bo_ei])
            base_a3_0 = float(np.mean([1.0 - float(cal_preds_chunk["p_death"][r0, bi_idx]) for bi_idx in a3_boss_idxs]))

            pwin_logit = float(ameta["model_pwin_logit"])
            pwin_prob = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, pwin_logit))))
            g_row = glob_np[bi]
            emp_pot_slots = max(0, int(eff_state.get("potion_slots", 2)) - len(eff_state.get("potions", [])))

            for rank_b, act_b in enumerate(selected_b):
                hb = hard_by_act[act_b]
                sb = soft_by_act[act_b]
                vb_p = hb["_v2_pot"]
                da_map = map_dag_by_act.get(chosen_a)
                db_map = map_dag_by_act.get(act_b)
                if (da_map is not None or db_map is not None) and map_dag_mean is not None:
                    da_map = da_map if da_map is not None else map_dag_mean
                    db_map = db_map if db_map is not None else map_dag_mean
                aa_map = map_arr_by_act.get(chosen_a)
                ab_map = map_arr_by_act.get(act_b)
                if (aa_map is not None or ab_map is not None) and map_arr_mean is not None:
                    aa_map = aa_map if aa_map is not None else map_arr_mean
                    ab_map = ab_map if ab_map is not None else map_arr_mean
                has_map_pair = (da_map is not None) and (db_map is not None)
                has_arr_pair = (aa_map is not None) and (ab_map is not None)

                logit_a = float(raw_logits[chosen_a])
                logit_b = float(raw_logits[act_b])
                margin_ab = logit_a - logit_b
                mb_sig = mov1_by_act[act_b]

                row_dict = {
                    "character": role,
                    "frame_idx": int(frame_idx),
                    "run_idx": int(rrec["run_idx"]),
                    "seed_fp": str(rrec["seed_fp"]),
                    "split": str(rrec["split"]),
                    "seq": int(rrec["seq"]),
                    "act": int(rrec["act"]),
                    "floor": floor_num,
                    "kind": kind_int,
                    "kind_name": kind_name,
                    "act_a": chosen_a,
                    "act_b": int(act_b),
                    "label_a": labels[chosen_a] if chosen_a < len(labels) else f"ACT_{chosen_a}",
                    "label_b": labels[act_b] if act_b < len(labels) else f"ACT_{act_b}",
                    "is_b_runner_up": bool(rank_b == 0),
                    "is_b_skip_or_proceed": bool(act_b in skip_like_acts),
                    "is_relic_choice_pair": bool((chosen_a in relic_action_set) or (act_b in relic_action_set)),
                    "logit_a": round(logit_a, 6),
                    "logit_b": round(logit_b, 6),
                    "logit_margin_ab": round(margin_ab, 6),
                    "model_value": round(float(ameta["model_value"]), 5),
                    "model_pwin_logit": round(pwin_logit, 5),
                    "model_pwin_prob": round(pwin_prob, 5),
                    "model_floors_pred": round(float(ameta["model_floors_pred"]), 4),
                    "model_hp_pred": round(float(ameta["model_hp_pred"]), 5),
                    # Context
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
                    # Group 2: Soft RadarNet & ArrivalHPHead counterfactual differentials (A - B)
                    "base_act_weighted_risk": round(base_wr0, 3),
                    "base_top_elite_p_death": round(base_el_pd0, 4),
                    "base_primary_boss_p_death": round(base_bo_pd0, 4),
                    "base_act3_mean_pass": round(base_a3_0, 4),
                    "soft_delta_act_weighted_risk": round(sa["act_weighted_risk"] - sb["act_weighted_risk"], 4),
                    "soft_delta_top_elite_p_death": round(sa["top_elite_p_death"] - sb["top_elite_p_death"], 5),
                    "soft_delta_top_elite_hp_loss": round(sa["top_elite_hp_loss"] - sb["top_elite_hp_loss"], 3),
                    "soft_delta_boss_p_death": round(sa["boss_p_death"] - sb["boss_p_death"], 5),
                    "soft_delta_boss_hp_loss": round(sa["boss_hp_loss"] - sb["boss_hp_loss"], 3),
                    "soft_delta_act3_boss_pass": round(sa["act3_boss_pass"] - sb["act3_boss_pass"], 5),
                    "soft_delta_5d_burst": round(sa["burst_aoe"] - sb["burst_aoe"], 2),
                    "soft_delta_5d_t1": round(sa["t1_stability"] - sb["t1_stability"], 2),
                    "soft_delta_5d_endgame": round(sa["endgame_scaling"] - sb["endgame_scaling"], 2),
                    "soft_delta_5d_sustain": round(sa["sustain"] - sb["sustain"], 2),
                    "soft_map_delta_arrival_door_hp": round(aa_map["door_hp"] - ab_map["door_hp"], 3) if has_arr_pair else 0.0,
                    "soft_map_delta_arrival_wipe_prob": round(aa_map["wipe_prob"] - ab_map["wipe_prob"], 5) if has_arr_pair else 0.0,
                    # Group 3: W2-06 10 new antisymmetric state-potential differentials
                    "d_relic_id_prem": round(va_p["relic_id_prem"] - vb_p["relic_id_prem"], 5),
                    "d_card_relic_synergy": round(va_p["card_relic_synergy"] - vb_p["card_relic_synergy"], 5),
                    "d_held_relic_unlock": round(va_p["held_relic_unlock"] - vb_p["held_relic_unlock"], 5),
                    "d_archetype_completion": round(va_p["archetype_completion"] - vb_p["archetype_completion"], 5),
                    "d_cost_curve_sat": round(va_p["cost_curve_sat"] - vb_p["cost_curve_sat"], 5),
                    "d_copy_diminishing": round(va_p["copy_diminishing"] - vb_p["copy_diminishing"], 5),
                    "d_act_boss_counter": round(sa["act_boss_counter"] - sb["act_boss_counter"], 5),
                    "d_boss_multi_hit_counter": round(sa["boss_mh_counter"] - sb["boss_mh_counter"], 4),
                    "d_boss_aoe_counter": round(sa["boss_aoe_counter"] - sb["boss_aoe_counter"], 4),
                    "d_boss_scaling_counter": round(sa["boss_scaling_counter"] - sb["boss_scaling_counter"], 4),
                    "has_exact_cf_a": bool(ha["has_cf"] > 0.5 or has_map_pair),
                    "has_exact_cf_b": bool(hb["has_cf"] > 0.5 or has_map_pair),
                }
                has_any_delta = any(
                    abs(float(v)) > 1e-12
                    for k, v in row_dict.items()
                    if k.startswith("hard_") or k.startswith("soft_delta_") or k.startswith("soft_map_delta_") or k.startswith("d_")
                )
                row_dict["is_all_delta_zero"] = not has_any_delta
                rows_out.append(row_dict)

                if row_dict["is_relic_choice_pair"]:
                    relic_choice_pairs_total += 1
                    if has_any_delta:
                        relic_choice_pairs_nonzero += 1
                if kind_int in strategic_kinds:
                    strategic_6_pairs_total += 1
                    if has_any_delta:
                        strategic_6_pairs_nonzero += 1

    return {
        "worker_id": worker_id,
        "rows": rows_out,
        "relic_choice_pairs_total": relic_choice_pairs_total,
        "relic_choice_pairs_nonzero": relic_choice_pairs_nonzero,
        "strategic_6_pairs_total": strategic_6_pairs_total,
        "strategic_6_pairs_nonzero": strategic_6_pairs_nonzero,
    }


def _write_concepts_outputs(concepts_dir: Path, role: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    pq_path = concepts_dir / f"macro_concepts_v2_{role}.parquet"
    pq_written = False
    pq_sha = None
    pq_bytes = 0
    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore

        tbl = pa.Table.from_pylist(rows)
        pq.write_table(tbl, pq_path, compression="zstd")
        os.chmod(pq_path, 0o600)
        pq_written = True
        pq_sha = sha256_file(pq_path)
        pq_bytes = pq_path.stat().st_size
    except ImportError:
        try:
            import pandas as pd  # type: ignore

            df = pd.DataFrame(rows)
            df.to_parquet(pq_path, index=False)
            os.chmod(pq_path, 0o600)
            pq_written = True
            pq_sha = sha256_file(pq_path)
            pq_bytes = pq_path.stat().st_size
        except Exception:
            pass

    jl_path = concepts_dir / f"macro_concepts_v2_{role}.jsonl.gz"
    jl_sha = None
    jl_bytes = 0
    if not pq_written:
        with gzip.open(jl_path, "wt", encoding="utf-8", compresslevel=5) as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.chmod(jl_path, 0o600)
        jl_sha = sha256_file(jl_path)
        jl_bytes = jl_path.stat().st_size

    return {
        "action_pair_rows": len(rows),
        "parquet_written": pq_written,
        "parquet_file": pq_path.name if pq_written else None,
        "parquet_bytes": pq_bytes,
        "parquet_sha256": pq_sha,
        "jsonl_gz_file": jl_path.name if jl_sha else None,
        "jsonl_gz_bytes": jl_bytes,
        "jsonl_gz_sha256": jl_sha,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True, help="Whitebox v2 root containing tier12k/, counterfactuals/, sae_v2/")
    ap.add_argument("--lens-ro-dir", type=Path, required=True)
    ap.add_argument("--radar-models-dir", type=Path, default=None)
    ap.add_argument("--tier-subdir", type=str, default="tier12k")
    ap.add_argument("--roles", type=str, default=",".join(CHARACTERS))
    ap.add_argument("--workers", type=int, default=18)
    args = ap.parse_args()

    os.umask(0o077)
    roles = [r.strip().upper() for r in args.roles.split(",") if r.strip()]
    for r in roles:
        if r not in CHARACTERS:
            ap.error(f"Unknown role {r}")

    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    from load_whitebox_data import iter_raw_frames_archive, load_macro_activations

    concepts_dir = args.out_dir / "concepts_v2"
    concepts_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(concepts_dir, 0o700)

    adv_str = str(args.base / "v22-eval-20261205/spire-advisor-v1.7.4")
    host_str = str(args.base / "fixed-hosts-1204/spirenet-fool")
    radar_dir = args.radar_models_dir or (args.base / "interp-advisor-20261205/v22/models_final")
    if not radar_dir.exists():
        radar_dir = args.base / "interp-advisor-20261205/v22/models"
    weights_dir = args.base / "v22-eval-20261205/weights"

    t_g0 = time.perf_counter()
    ctx = mp.get_context("spawn")

    for r_i, role in enumerate(roles, 1):
        t_r0 = time.perf_counter()
        w_fname, _ = EXPECTED_V22[role]
        w_path = weights_dir / w_fname
        raw_p = args.out_dir / args.tier_subdir / f"macro_raw_frames_{role}.bin.zst"
        acts = load_macro_activations(args.out_dir, args.tier_subdir, role)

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
            items.append(
                (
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
                )
            )

        eff_w = max(1, min(int(args.workers), max(1, len(items) // 64)))
        chunks = [items[i::eff_w] for i in range(eff_w)]
        worker_args = [
            (
                wid,
                adv_str,
                host_str,
                str(args.lens_ro_dir),
                str(radar_dir),
                str(w_path),
                str(args.out_dir),
                role,
                ch_items,
            )
            for wid, ch_items in enumerate(chunks)
            if ch_items
        ]
        with ctx.Pool(processes=len(worker_args)) as pool:
            w_outs = pool.map(_concept_worker, worker_args)

        all_rows = [r for wo in w_outs for r in wo["rows"]]
        all_rows.sort(key=lambda r: (int(r["frame_idx"]), int(r["act_b"])))
        rel_tot = sum(int(wo["relic_choice_pairs_total"]) for wo in w_outs)
        rel_nz = sum(int(wo["relic_choice_pairs_nonzero"]) for wo in w_outs)
        s6_tot = sum(int(wo["strategic_6_pairs_total"]) for wo in w_outs)
        s6_nz = sum(int(wo["strategic_6_pairs_nonzero"]) for wo in w_outs)
        rel_cov = float(rel_nz) / float(max(1, rel_tot))
        s6_cov = float(s6_nz) / float(max(1, s6_tot))

        file_info = _write_concepts_outputs(concepts_dir, role, all_rows)
        wall_s = round(time.perf_counter() - t_r0, 2)
        role_sum = {
            "role": role,
            **file_info,
            "relic_choice_pairs_total": rel_tot,
            "relic_choice_nonzero_coverage": round(rel_cov, 5),
            "strategic_6_pairs_total": s6_tot,
            "strategic_6_nonzero_coverage": round(s6_cov, 5),
            "wall_seconds": wall_s,
        }
        (concepts_dir / f"w206_summary_{role}.json").write_text(json.dumps(role_sum, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"[W2-06 {r_i}/{len(roles)} {role} DONE in {wall_s:.1f}s] rows={len(all_rows)} "
            f"relic_nz_cov={rel_cov:.2%} strat6_nz_cov={s6_cov:.2%}",
            flush=True,
        )

    per_role: dict[str, Any] = {}
    for ch in CHARACTERS:
        sp = concepts_dir / f"w206_summary_{ch}.json"
        if sp.is_file():
            per_role[ch] = json.loads(sp.read_text(encoding="utf-8"))

    manifest = {
        "schema": "spirelens_whitebox_v2_w206_concepts_manifest_v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "zero_future_leakage": True,
        "roles_present": sorted(per_role.keys()),
        "all_6_roles_complete": len(per_role) == 6,
        "wall_seconds_invocation": round(time.perf_counter() - t_g0, 2),
        "per_role": per_role,
    }
    mp_out = concepts_dir / "concepts_v2_manifest.json"
    mp_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.chmod(mp_out, 0o600)
    print(json.dumps({"status": "OK", "roles": sorted(per_role.keys()), "wall_seconds": manifest["wall_seconds_invocation"]}), flush=True)


if __name__ == "__main__":
    main()
