#!/usr/bin/env python3
"""End-to-End Local Windows TCP Test for SpireLens Dual-Slot Server.

Starts spirelens_server.py on 127.0.0.1:47820 as a child subprocess (stopped cleanly on exit),
speaks the exact [u32 N][u32 J][JSON][OBS frame] binary wire protocol used by SpireLens.dll
(LensClient.cs), and verifies:
  1. Pure-Coach Mode (Slot 1 empty, Slot 2 = independent RadarNet and ArrivalHPHead)
  2. Real Steam v0.114.0 binary frames across MAP / CARD_REWARD / REST / SHOP / EVENT / COMBAT
  3. Three-layer strictly labeled rationale ([精确机制] / [反事实后果] / [模型归因]) + 36-encounter 7-head Radar + Wishlist
  4. Honest Local Windows CPU latency reporting (true cold-frame per screen + warm single-frame P50/P95)
  5. Live Slot-1 hot-swap (`reload_policy`, auto-discovering local SpireAdvisor models) and Slot-2 zero-interference (`max_diff == 0.0`)
"""
from __future__ import annotations

import base64
import gzip
import json
import os
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER_DIR = ROOT / "server"
sys.path.insert(0, str(SERVER_DIR))

from protocol import encode_request, read_message, write_message


def rpc(sock: socket.socket, header: dict, frame_bytes: bytes = b"") -> dict:
    write_message(sock, encode_request(header, frame_bytes))
    raw = read_message(sock)
    assert raw is not None, "Server closed TCP socket unexpectedly"
    return json.loads(raw.decode("utf-8"))


def assert_public(value):
    if isinstance(value, dict):
        for key, item in value.items():
            assert not key.startswith("_"), key
            assert_public(item)
    elif isinstance(value, list):
        for item in value:
            assert_public(item)


def measure_dual(sock, samples, pure):
    """Cold screens after reset. Only policy initialization is already warm."""
    timings = {}
    assert rpc(sock, {"op": "reset", "game": "dual_timed"})["ok"]
    for i, sample in enumerate(samples):
        kind = sample["kind"]
        macro = kind != "COMBAT"
        data = base64.b64decode(sample.get("raw_b64") or sample["frame_b64"])
        req = {"op": "infer", "id": 9200 + i, "game": "dual_timed", "wishlist": macro,
               "attribution": macro, "defer_attribution": True}
        start = time.perf_counter()
        first = rpc(sock, req, data)
        first_ms = (time.perf_counter() - start) * 1000
        full = first
        if macro:
            assert first["attribution_pending"], first.get("error")
            full = rpc(sock, {"op": "attribution", "game": req["game"], "id": req["id"]})
        total_ms = (time.perf_counter() - start) * 1000
        assert first["ok"] and full["ok"] and not full["attribution_pending"]
        assert first["id"] == full["id"] == req["id"] and first["game"] == full["game"] == req["game"]
        assert full["policy"]["mounted"] and full["policy"]["device"] == "cpu"
        assert "whitebox" in first and first["whitebox"]["affects_gameplay"] is False, first.get("whitebox")
        if first["policy"].get("model_file") == "IRONCLAD-s49r4-h18-v97070-ema.pt":
            assert first["whitebox"]["active"] is True, first["whitebox"]
        if first["whitebox"]["active"]:
            assert first["whitebox"]["reason"] == "sha256_matched" and first["whitebox"]["hooks"]["d_model"] == 384
        assert first["policy"] == full["policy"] and first["radar"] == full["radar"]
        if kind == "CARD_REWARD":
            choices = first["rationale"]["choices"]
            assert [x["kind"] for x in choices] == ["take"] * 3 + ["skip"], choices
            assert all(x[k] for x in choices for k in ("brief", "now", "fit", "future", "threat", "cost"))
            pair = first["rationale"]["comparison"]
            assert pair == full["rationale"]["comparison"]
            assert pair["preferred_action"] == first["policy"]["top_action_idx"]
            assert pair["preferred_action"] != pair["focus_action"]
            focus = next(x for x in choices if x["action_idx"] == pair["focus_action"])
            assert focus["comparison"] == pair and all(pair[k] for k in ("question", "answer", "evidence"))
            assert all(c.get("comparison", {}).get("focus_action") == c["action_idx"]
                       for c in choices if c.get("comparison"))
            assert "pick_history" not in first["rationale"]
            assert first["rationale"]["policy_flips"]["status"] == "pending"
            result = full["rationale"]["policy_flips"]
            assert result["status"] == "verified" and result["nearest"]["hp"] == 22, result
            assert full["rationale"]["choices"] == choices
        if kind == "COMBAT":
            assert first["combat"]["enemies"][0]["hp"] == 48
            battle = first["combat"]
            assert battle["scope"] == "historical_policy" and battle["phase"] == "opening", battle
            assert 0 < battle["death"] < 1 and -16 <= battle["net_loss"] <= 64, battle
            assert battle["support"] >= 30 and battle["character_support"] > 0
            assert battle["fewer_potions_if_alive"] is None
        for row in first["radar"]["elites"] + first["radar"]["bosses"]:
            assert abs(row["direct_pass"]["current"] + row["p_death"] - 1) < .0002
            assert 0 <= row["direct_pass"]["hp80"] <= row["direct_pass"]["full"] <= 1
        assert_public(first)
        assert_public(full)
        for group in ("elites", "bosses", "hard_normals"):
            assert pure[f"{i}:{kind}"][group] == full["radar"][group], (kind, group)
        attr = full["rationale"]["model_attribution"]["mode"]
        assert attr == ("isolated_scores" if macro else "combat_skipped"), (kind, attr)
        timings[kind] = {"first_ms": round(first_ms, 2), "complete_ms": round(total_ms, 2),
                         "attribution_ms": full.get("attribution_ms", 0), "mode": attr}
    return timings


def verify_tickets(sock, samples):
    # A later decision, reset, wrong ID or another client may not fetch a stale reply.
    data = base64.b64decode(samples[0].get("raw_b64") or samples[0]["frame_b64"])
    req = dict(op="infer", game="expired", id=9500, wishlist=True, attribution=True, defer_attribution=True)
    assert rpc(sock, req, data)["attribution_pending"]
    assert not rpc(sock, dict(op="attribution", game="expired", id=9501))["ok"]
    assert rpc(sock, dict(op="reset", game="expired"))["ok"]
    assert not rpc(sock, dict(op="attribution", game="expired", id=9500))["ok"]
    assert rpc(sock, req, data)["attribution_pending"]
    ticket = dict(op="attribution", game=req["game"], id=req["id"])
    with socket.create_connection(sock.getpeername(), timeout=15) as other:
        assert not rpc(other, ticket)["ok"]
        assert rpc(other, dict(req, game="concurrent"), data)["attribution_pending"]
        done = rpc(sock, ticket)
        assert done["ok"] and not done["attribution_pending"]
        assert not rpc(sock, ticket)["ok"]
        assert rpc(other, dict(ticket, game="concurrent"))["ok"]
    assert rpc(sock, req, data)["attribution_pending"]
    assert rpc(sock, dict(req, id=9502, attribution=False), data)["ok"]
    assert not rpc(sock, ticket)["ok"]


def wait_port(host: str, port: int, proc: subprocess.Popen, timeout_s: float = 25.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"SpireLens server exited early (rc={proc.returncode}):\n{out}")
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.15)
    proc.terminate()
    out = proc.stdout.read() if proc.stdout else ""
    raise TimeoutError(f"SpireLens server did not open {host}:{port} within {timeout_s}s.\nServer output:\n{out}")


def main() -> None:
    host = "127.0.0.1"
    # Avoid accidentally sending reset/reload requests to an existing game service.
    with socket.socket() as probe:
        probe.bind((host, int(os.environ.get("SPIRELENS_TEST_PORT", "0"))))
        port = probe.getsockname()[1]
    radar_ckpt = ROOT / "models" / "RadarNet_v21_IRONCLAD.pt"
    if not radar_ckpt.is_file():
        radar_ckpt = ROOT / "models" / "RadarNet_v20_IRONCLAD.pt"
    if not radar_ckpt.is_file():
        radar_ckpt = ROOT / "models" / "RadarNet_v12_best.pt"
    if not radar_ckpt.is_file():
        radar_ckpt = ROOT / "models" / "RadarNet_v11_best.pt"
    sample_path = ROOT / "tests" / "phase2_sample_frames.json.gz"
    vocab_dir = ROOT / "vocab"

    assert radar_ckpt.is_file(), f"Missing independent RadarNet weight: {radar_ckpt}"
    assert sample_path.is_file(), f"Missing real v0.114.0 sample frames: {sample_path}"

    with gzip.open(sample_path, "rt", encoding="utf-8") as f:
        raw_obj = json.load(f)
    if isinstance(raw_obj, dict):
        order = ["MAP", "CARD_REWARD", "SHOP", "REST", "EVENT", "COMBAT"]
        samples = [raw_obj[k] for k in order if k in raw_obj] + [v for k, v in raw_obj.items() if k not in order]
    else:
        samples = list(raw_obj)
    required = {"MAP", "CARD_REWARD", "SHOP", "REST", "EVENT", "COMBAT"}
    assert {s["kind"] for s in samples} == required and len(samples) == len(required)
    assert samples[0]["kind"] == "MAP"

    cmd = [
        sys.executable, "-u", "-B", str(SERVER_DIR / "spirelens_server.py"),
        "--host", host,
        "--port", str(port),
        "--vocab-dir", str(vocab_dir),
        "--radar-weights", str(radar_ckpt),
        "--device", "cpu",
        "--threads", "4",
        "--policy-device", "cpu",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        wait_port(host, port, proc, timeout_s=25.0)
        with socket.create_connection((host, port), timeout=30.0) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

            # 1. Handshake in Pure-Coach Mode
            hello = rpc(sock, {"op": "hello", "client": "SpireLens-E2E/4.6.0"})
            assert hello["ok"] is True
            assert hello["version"] == "4.6.0", hello
            assert hello["slots"]["mode"] == "pure_coach", hello
            assert hello["slots"]["slot1_policy"] is None
            assert hello["slots"]["radar_ensemble_size"] == 1
            assert sorted(hello["slots"].get("calibrated_characters", [])) == [
                "DEFECT", "FOOL", "IRONCLAD", "NECROBINDER", "REGENT", "SILENT"
            ], hello
            print(f"[PASS] Handshake Pure-Coach ({hello['version']}): {hello['slots']}")

            # 1b. Verify op=sync_loc (official live game Chinese tables) + live ZH <-> EN switch
            sync_resp = rpc(
                sock,
                {
                    "op": "sync_loc",
                    "game_lang": "zhs",
                    "ui_lang": "zh",
                    "cards": {"WHIRLWIND": "旋风斩", "POMMEL_STRIKE": "剑柄打击", "SHRUG_IT_OFF": "耸肩无视", "STRIKE_IRONCLAD": "打击", "DEFEND_IRONCLAD": "防御", "BASH": "痛击"},
                    "potions": {"FIRE_POTION": "火焰药水", "BLOCK_POTION": "格挡药水", "FLEX_POTION": "活动肌肉药水", "STRENGTH_POTION": "力量药水"},
                    "encounters": {"AEONGLASS_BOSS": "永劫沙漏", "QUEEN_BOSS": "蚁后女王", "TEST_SUBJECT_BOSS": "实验体", "BYRDONIS_ELITE": "异鸟巢母"},
                    "acts": {"OVERGROWTH": "蔓生荒野", "UNDERDOCKS": "幽暗船坞", "HIVE": "虫巢深处", "GLORY": "荣耀圣殿"},
                },
            )
            assert sync_resp["ok"] is True and sync_resp["game_lang"] == "zhs", sync_resp
            sample0_b = base64.b64decode(samples[0].get("raw_b64") or samples[0]["frame_b64"])
            r_zh = rpc(sock, {"op": "infer", "id": 7701, "game": "e2e_loc", "lang": "zh", "wishlist": True, "attribution": False}, sample0_b)
            r_en = rpc(sock, {"op": "infer", "id": 7702, "game": "e2e_loc", "lang": "en", "wishlist": True, "attribution": False}, sample0_b)
            assert r_zh["ok"] is True and r_zh["lang"] == "zh"
            assert r_en["ok"] is True and r_en["lang"] == "en"
            assert r_zh["radar"]["act_display"] != r_en["radar"]["act_display"], (r_zh["radar"]["act_display"], r_en["radar"]["act_display"])
            assert "Act " in r_en["radar"]["act_display"]
            assert any(b["display_name"].startswith("永劫沙漏") for b in r_zh["radar"]["act3_endgame"]["bosses"]), r_zh["radar"]["act3_endgame"]["bosses"]
            assert any(b["display_name"].startswith("Aeonglass") for b in r_en["radar"]["act3_endgame"]["bosses"]), r_en["radar"]["act3_endgame"]["bosses"]
            assert "Mode A+" in r_en["radar"]["act3_endgame"]["mode_note"]
            assert "口径 A+" in r_zh["radar"]["act3_endgame"]["mode_note"]
            # Verify synced Chinese card title appears in Wishlist removal/upgrade for starter deck
            zh_rem_names = [x["display_name"] for x in (r_zh["wishlist"]["top_remove"] + r_zh["wishlist"]["top_upgrade"])]
            en_rem_names = [x["display_name"] for x in (r_en["wishlist"]["top_remove"] + r_en["wishlist"]["top_upgrade"])]
            assert any(any("\u4e00" <= ch <= "\u9fff" for ch in nm) for nm in zh_rem_names), zh_rem_names
            assert all(all(ord(ch) < 128 for ch in nm) for nm in en_rem_names), en_rem_names
            # Verify reload_radar preserves synced native_game_lang (zhs)
            rl_rad = rpc(sock, {"op": "reload_radar", "ckpts": str(radar_ckpt)})
            assert rl_rad["ok"] is True, rl_rad
            r_zh_after = rpc(sock, {"op": "infer", "id": 7703, "game": "e2e_loc", "lang": "zh", "wishlist": False, "attribution": False}, sample0_b)
            assert any(b["display_name"].startswith("永劫沙漏") for b in r_zh_after["radar"]["act3_endgame"]["bosses"]), r_zh_after["radar"]["act3_endgame"]["bosses"]
            print(f"[PASS] sync_loc, reload_radar loc-preservation & live ZH<->EN toggle verified: zh_act={r_zh['radar']['act_display']} | en_act={r_en['radar']['act_display']}")

            # Reset game state
            rst = rpc(sock, {"op": "reset", "game": "e2e_run_1"})
            assert rst["ok"] is True

            # 2. Replay all recorded real Steam v0.114.0 frames
            seen_kinds: set[str] = set()
            pure_radar_snapshots: dict[str, dict] = {}
            single_latencies_ms: list[float] = []
            cold_frame_ms_by_screen: dict[str, float] = {}
            cold_wishlist_ms: list[float] = []
            cached_wishlist_ms: list[float] = []

            for idx, item in enumerate(samples):
                fbytes = base64.b64decode(item.get("raw_b64") or item["frame_b64"])
                kind = item["kind"]
                is_combat = (kind == "COMBAT")

                # First call (with Wishlist on macro frames)
                t0 = time.perf_counter()
                resp = rpc(
                    sock,
                    {
                        "op": "infer",
                        "id": idx + 1,
                        "game": "e2e_run_1",
                        "wishlist": not is_combat,
                        "attribution": not is_combat,
                    },
                    fbytes,
                )
                wall_ms = (time.perf_counter() - t0) * 1000.0
                cold_frame_ms_by_screen[kind] = round(wall_ms, 2)
                assert resp["ok"] is True, f"Frame #{idx} ({kind}) failed: {resp}"
                assert_public(resp)
                assert resp["policy"]["mounted"] is False
                seen_kinds.add(resp["screen_kind"])

                rad = resp["radar"]
                assert len(rad["elites"]) == 3 and len(rad["bosses"]) == 3
                assert len(rad.get("hard_normals", [])) == 3, rad.get("hard_normals")
                for e in rad["elites"] + rad["bosses"] + rad["hard_normals"]:
                    assert 0.0 <= e["p_death"] <= 1.0
                    assert e["surv_mean_hp"] >= 0.0
                    assert "surv_p10_hp" in e and "surv_p50_hp" in e and "surv_p90_hp" in e, e
                    assert "exp_rem_hp" in e and e["exp_rem_hp"] >= 0.0, e
                    assert e["surv_p10_hp"] <= e["surv_p50_hp"] + 1e-3 <= e["surv_p90_hp"] + 2e-3, e
                eg = rad["act3_endgame"]
                assert len(eg["bosses"]) == 3
                for b in eg["bosses"]:
                    for pk in ("pass_cur", "pass_60", "pass_80", "pass_100"):
                        assert 0.0 <= b[pk] <= 1.0
                assert "potion_retention" in eg
                if not is_combat:
                    assert len(eg["top_potions_to_keep"]) == 3
                pure_radar_snapshots[f"{idx}:{kind}"] = rad

                rat = resp["rationale"]
                assert isinstance(rat["exact_mechanics"], list)
                assert isinstance(rat["counterfactuals"], list)
                assert isinstance(rat["model_attribution"]["bullets"], list)

                if kind in ("CARD_REWARD", "SHOP", "MAP", "REST") and rat["counterfactuals"]:
                    te_base = rad["top_threat_elite"]
                    pb_base = rad["primary_boss"]
                    a3_base = eg["hp_summary"]["cur"]["mean_pass"]
                    for cf in rat["counterfactuals"]:
                        assert cf.get("key"), cf
                        if cf.get("edit_kind") == "delayed_event_option":
                            continue
                        assert "top_elite_after" in cf and "primary_boss_after" in cf and "per_encounter_after" in cf, cf
                        te_a = cf["top_elite_after"]
                        pb_a = cf["primary_boss_after"]
                        assert te_a["encounter_id"] == te_base["encounter_id"], (te_a, te_base)
                        assert abs(te_a["p_death_before"] - te_base["p_death"]) <= 1e-4, (te_a, te_base)
                        assert pb_a["encounter_id"] == pb_base["encounter_id"], (pb_a, pb_base)
                        assert abs(pb_a["p_death_before"] - pb_base["p_death"]) <= 1e-4, (pb_a, pb_base)
                        assert len(cf["per_encounter_after"]) >= 6, cf["per_encounter_after"]
                        a3_a = cf["act3_endgame_after"]
                        assert a3_a is not None and abs(a3_a["mean_pass_cur_before"] - a3_base) <= 1e-4, (a3_a, a3_base)
                        assert isinstance(a3_a["per_boss"], dict) and len(a3_a["per_boss"]) == 3
                        assert 0 <= a3_a["mean_pass_80_after"] <= 1
                        assert all(0 <= boss["pass_80_after"] <= 1 for boss in a3_a["per_boss"].values())
                        assert isinstance(cf["delta_exp_rem_hp"], (int, float))
                        for enc in cf["per_encounter_after"].values():
                            assert 0 <= enc["exp_rem_hp_before"] and 0 <= enc["exp_rem_hp_after"]
                        assert "deck_mechanics_after" in cf and "weaknesses_4d_after" in cf and "scores_5d_after" in cf, cf
                    sample_cf = rat["counterfactuals"][0]
                    print(
                        f"[PASS] Full-dynamic preview ({kind}, {len(rat['counterfactuals'])} cands): {sample_cf['label']} "
                        f"Δrisk={sample_cf['delta_weighted_risk']:+.2f} | "
                        f"Elite {sample_cf['top_elite_after']['p_death_before']*100:.0f}%->{sample_cf['top_elite_after']['p_death_after']*100:.0f}% "
                        f"({sample_cf['top_elite_after']['delta_surv_hp']:+.1f}HP) | "
                        f"Boss {sample_cf['primary_boss_after']['p_death_before']*100:.0f}%->{sample_cf['primary_boss_after']['p_death_after']*100:.0f}% | "
                        f"Act3 {sample_cf['act3_endgame_after']['delta_mean_pass_cur']*100:+.1f}%"
                    )

                # Verify v2 analytics payload
                v2 = resp.get("v2") or {}
                assert "potion_plans" in v2 and len(v2["potion_plans"]["plans"]) >= 1, v2
                plans = v2["potion_plans"]["plans"]
                assert plans[0]["starts_empty"] and not plans[0]["potions"], plans
                assert all(not row["is_strict_no_potion"] for row in plans), plans
                event = v2.get("delayed_event")
                if event:
                    assert event["causal_prior"] is None and event["causal_prior_significant"] is False, event
                assert rad.get("character") == "IRONCLAD" and rad.get("character_calibrated") is True, rad
                if not is_combat:
                    assert "outs_5d" in v2 and len(v2["outs_5d"]["scores_5d"]) == 5, v2
                if kind == "SHOP":
                    assert v2.get("shop") and len(v2["shop"]["items"]) >= 10, v2.get("shop")
                    prices = v2["shop"]["price_thresholds"]
                    assert prices["status"] == "price_only" and prices["thresholds"][0]["gold_gap"] == 52
                    assert "policy_flips" not in rat
                if kind == "REST":
                    assert v2.get("rest") and v2["rest"]["heal"].get("label") and v2["rest"].get("verdict"), v2.get("rest")
                    assert v2["rest"].get("recommended_action") in ("rest", "smith"), v2["rest"]
                    assert isinstance(v2["rest"].get("extra_options"), list), v2["rest"]
                    assert isinstance(v2["rest"]["heal"]["delta_exp_rem_hp"], (int, float))
                    assert all(isinstance(u["delta_exp_rem_hp"], (int, float)) for u in v2["rest"]["top_smith"])
                if kind == "MAP":
                    mr = v2.get("map_routes")
                    assert mr and len(mr["branches"]) >= 1, mr
                    assert mr.get("recommended_branch_key"), mr
                    assert mr["history"]["groups"] == 1
                    assert len({b["history"]["key"] for b in mr["branches"]}) == 1
                    h = mr["branches"][0]["history"]
                    assert (h["n"], h["reach"], h["clear"]) == (711, 693, 672), h
                    for b in mr["branches"]:
                        assert b.get("calibrated_arrival_head") is True, b
                        assert b.get("archetype") and b.get("hp_ledger", {}).get("formula_str"), b
                        for suffix in ("", "_nopot"):
                            assert 0 <= b["expected_boss_door_hp" + suffix] <= rad["max_hp"], b
                            assert 0 <= b["route_wipe_prob" + suffix] <= 1, b
                        assert "max_no_rest_elite_streak" in b and "pre_elite_buffer" in b, b
                    map_cfs_chk = [c for c in rat["counterfactuals"] if str(c.get("key", "")).startswith("map_r")]
                    assert len(map_cfs_chk) >= 1, rat["counterfactuals"]
                    # Verify map hover keeps current-floor elites anchored at current HP (decoupled from Boss door HP)
                    for mc in map_cfs_chk:
                        te_mc = mc["top_elite_after"]
                        assert abs(te_mc["p_death_after"] - te_mc["p_death_before"]) <= 1e-6, mc

                if not is_combat:
                    wl = resp["wishlist"]
                    assert wl is not None and not wl["cached"], kind
                    assert wl["pool_size"] == 80, f"Unexpected pool_size={wl['pool_size']}"
                    assert len(wl["top_add"]) == 5 and len(wl["anti_wishlist"]) == 3
                    # Strictly ban all 7 STS2 static Eternal unremovable cards from top_remove!
                    eternal_ban = {
                        "ASCENDERS_BANE", "CURSE_OF_THE_BELL", "ENTHRALLED",
                        "FOLLY", "FORBIDDEN_GRIMOIRE", "GREED", "BAD_LUCK",
                    }
                    rem_ids = {item["card_id"] for item in wl.get("top_remove", [])}
                    assert rem_ids.isdisjoint(eternal_ban), f"Eternal unremovable card leaked into top_remove: {rem_ids}"
                    if kind == "SHOP":
                        shop_rem_cf = next((c for c in rat["counterfactuals"] if c.get("key") == "shop_rem"), None)
                        if shop_rem_cf is not None:
                            assert shop_rem_cf.get("card_id") not in eternal_ban, f"Eternal card leaked into shop_rem: {shop_rem_cf}"
                        assert all(it.get("key") for it in v2["shop"]["items"]), v2["shop"]["items"][:3]
                    if kind == "CARD_REWARD":
                        add_cfs = [c for c in rat["counterfactuals"] if c.get("edit_kind") == "add_card"]
                        assert any("wishlist_rank" in c for c in add_cfs), f"Missing wishlist_rank on CARD_REWARD cfs: {add_cfs}"
                        assert any("synergy_preview" in c for c in add_cfs), f"Missing synergy_preview on CARD_REWARD cfs: {add_cfs}"
                    if not wl["cached"]:
                        cold_wishlist_ms.append(float(wl["wishlist_latency_ms"]))
                    # Repeat same frame -> verify cached Wishlist + warm latency
                    t1 = time.perf_counter()
                    resp2 = rpc(
                        sock,
                        {"op": "infer", "id": 1000 + idx, "game": "e2e_run_1", "wishlist": True, "attribution": True},
                        fbytes,
                    )
                    rep_ms = (time.perf_counter() - t1) * 1000.0
                    assert resp2["ok"] is True and resp2["wishlist"]["cached"] is True
                    cached_wishlist_ms.append(rep_ms)

                    # Single-frame latency without Wishlist (typical cached/interactive frame)
                    t2 = time.perf_counter()
                    resp3 = rpc(
                        sock,
                        {"op": "infer", "id": 2000 + idx, "game": "e2e_run_1", "wishlist": False, "attribution": False},
                        fbytes,
                    )
                    assert resp3["ok"] is True
                    single_latencies_ms.append((time.perf_counter() - t2) * 1000.0)
                else:
                    assert resp["wishlist"] is None
                    assert isinstance(resp["alerts"], list)
                    single_latencies_ms.append(wall_ms)
                if not is_combat:
                    # In Pure-Coach Mode (Slot 1 unmounted), Slot-3 whitebox_puzzle & whitebox_ledger MUST be silently absent
                    assert "whitebox_puzzle" not in (resp["wishlist"] or {}), resp["wishlist"]
                    assert "whitebox_ledger" not in (resp["rationale"] or {}), resp["rationale"]

            # Repeat each first-screen measurement with fresh decision caches.
            # Model loading and application startup are outside all intervals.
            cold_rounds = [cold_frame_ms_by_screen]
            for trial in (2, 3):
                assert rpc(sock, dict(op="reset", game="e2e_run_1"))["ok"]
                measured = {}
                for i, sample in enumerate(samples):
                    kind = sample["kind"]
                    macro = kind != "COMBAT"
                    data = base64.b64decode(sample.get("raw_b64") or sample["frame_b64"])
                    start = time.perf_counter()
                    reply = rpc(sock, dict(op="infer", id=3000 + trial * 10 + i, game="e2e_run_1",
                                           wishlist=macro, attribution=macro), data)
                    measured[kind] = round((time.perf_counter() - start) * 1000, 2)
                    assert reply["ok"] and (not macro or not reply["wishlist"]["cached"])
                    assert_public(reply)
                cold_rounds.append(measured)
            cold_frame_ms_by_screen = {k: statistics.median(r[k] for r in cold_rounds)
                                       for k in cold_rounds[0]}

            # Warm benchmark loop (20 single-frame RPCs)
            sample0_bytes = base64.b64decode(samples[0].get("raw_b64") or samples[0]["frame_b64"])
            assert rpc(sock, {"op": "infer", "id": 4999, "game": "e2e_run_1",
                              "wishlist": False, "attribution": False}, sample0_bytes)["ok"]
            warm_ms: list[float] = []
            for k in range(20):
                t0 = time.perf_counter()
                r = rpc(sock, {"op": "infer", "id": 5000 + k, "game": "e2e_run_1", "wishlist": False, "attribution": False}, sample0_bytes)
                assert r["ok"] is True
                warm_ms.append((time.perf_counter() - t0) * 1000.0)

            p50 = statistics.median(warm_ms)
            p95 = sorted(warm_ms)[int(0.95 * (len(warm_ms) - 1))]
            wl_cold = statistics.median(cold_wishlist_ms) if cold_wishlist_ms else 0.0
            wl_cached = statistics.median(cached_wishlist_ms) if cached_wishlist_ms else 0.0
            print(f"[PASS] Pure-Coach real v0.114.0 frames verified ({len(samples)} frames, kinds={sorted(seen_kinds)})")
            print(f"       Local Windows CPU TCP Latency (4 threads): single-frame P50={p50:.2f}ms, P95={p95:.2f}ms | Wishlist cold={wl_cold:.1f}ms, cached-roundtrip={wl_cached:.2f}ms")
            assert p50 <= 50.0 and p95 <= 50.0, f"Single-frame TCP latency exceeded 50ms gate: P50={p50:.2f}ms P95={p95:.2f}ms"

            # 3. Hot-Swap Slot-1 Error Handling + Optional Live Dual-Slot Check
            bad = rpc(sock, {"op": "reload_policy", "ckpt": "Z:/does_not_exist_policy.pt"})
            assert bad["ok"] is False
            print("[PASS] reload_policy missing-file guard verified")

            # Try mounting a compatible local SpireNet checkpoint/dir if present (env, bundled, or %LOCALAPPDATA%\SpireAdvisor\models)
            cand_policy = os.environ.get("SPIRELENS_TEST_POLICY", "").strip()
            local_app = os.environ.get("LOCALAPPDATA", "").strip()
            adv_models_dir = Path(local_app) / "SpireAdvisor" / "models" if local_app else Path("__none__")
            policy_paths = [Path(cand_policy)] if cand_policy else [
                adv_models_dir,
                ROOT / "models" / "IRONCLAD-s49r4-h18-v97070-ema.pt",
                ROOT.parent / "runs" / "baseline-20261203" / "spire" / "ironclad-4m-ema.pt",
            ]
            mounted_dual = False
            dual_slot_info: dict = {}
            for pp in policy_paths:
                if pp.is_file() or (pp.is_dir() and any(pp.glob("*.pt"))):
                    rl = rpc(sock, {"op": "reload_policy", "ckpt": str(pp)})
                    if rl.get("ok"):
                        assert rl["slots"]["mode"] == "dual_slot"
                        # Re-run sample 0 and verify Slot-2 radar bit-for-bit identical!
                        r_dual = rpc(sock, {"op": "infer", "id": 9001, "game": "e2e_dual", "wishlist": True, "attribution": True}, sample0_bytes)
                        assert r_dual["ok"] is True and r_dual["policy"]["mounted"] is True
                        assert_public(r_dual)
                        assert len(r_dual["policy"]["candidates"]) >= 1
                        assert r_dual["rationale"]["model_attribution"]["mode"] in ("isolated_scores", "single_action"), r_dual["rationale"]["model_attribution"]
                        if r_dual.get("whitebox", {}).get("active"):
                            wb_puz = (r_dual.get("wishlist") or {}).get("whitebox_puzzle")
                            assert isinstance(wb_puz, dict) and wb_puz.get("available") is True, wb_puz
                            assert wb_puz.get("affects_gameplay") is False
                            assert float(wb_puz.get("latency_ms", 99.0)) < 0.50, wb_puz
                            wb_dl = r_dual["whitebox"].get("decision_ledger")
                            assert isinstance(wb_dl, dict) and wb_dl.get("available") is True, wb_dl
                            assert wb_dl.get("affects_gameplay") is False
                            assert float(wb_dl.get("latency_ms", 99.0)) < 1.0, wb_dl
                            assert len(wb_dl.get("personas", [])) == 4, wb_dl
                            if len(r_dual["policy"]["candidates"]) >= 2 and samples[0]["kind"] != "COMBAT":
                                assert wb_dl["ledger"]["available"] is True, wb_dl
                                assert wb_dl["ledger"]["pathway"]["identity_abs_err"] < 1e-4, wb_dl["ledger"]["pathway"]
                            r_dual_warm = rpc(sock, {"op": "infer", "id": 9002, "game": "e2e_dual", "wishlist": False, "attribution": False}, sample0_bytes)
                            assert float(r_dual_warm["whitebox"]["decision_ledger"]["latency_ms"]) < 1.0, r_dual_warm["whitebox"]["decision_ledger"]
                            wb_sae = r_dual_warm["whitebox"].get("sae_indicators")
                            assert isinstance(wb_sae, dict) and wb_sae.get("available") is True, wb_sae
                            assert wb_sae.get("affects_gameplay") is False
                            assert len(wb_sae.get("strip_badges", [])) <= 2, wb_sae
                            assert float(wb_sae.get("latency_ms", 99.0)) < 0.20, wb_sae
                            if samples[0]["kind"] == "MAP":
                                wb_mg = r_dual_warm["whitebox"].get("map_guardrail")
                                assert isinstance(wb_mg, dict) and wb_mg.get("available") is True, wb_mg
                                assert wb_mg.get("affects_gameplay") is False
                            combat_sample = next((s for s in samples if s["kind"] == "COMBAT"), None)
                            if combat_sample is not None:
                                r_comb_dual = rpc(
                                    sock,
                                    {"op": "infer", "id": 9003, "game": "e2e_dual_combat", "wishlist": False, "attribution": False},
                                    base64.b64decode(combat_sample.get("raw_b64") or combat_sample["frame_b64"]),
                                )
                                assert r_comb_dual["ok"] is True
                                wb_cm = r_comb_dual["whitebox"].get("combat_micro_tip")
                                assert isinstance(wb_cm, dict) and wb_cm.get("available") is True, wb_cm
                                assert wb_cm.get("affects_gameplay") is False
                            rc_dual = rpc(sock, {"op": "run_recap", "game": "e2e_dual", "lang": "zh"})
                            assert rc_dual["ok"] is True, rc_dual
                            assert rc_dual["sae_timeline"]["slot3_monitored"] is True, rc_dual
                            assert "1–50 层 AI 内部状态指示灯时间轴" in rc_dual["markdown"], rc_dual["markdown"]
                        r0_pure = pure_radar_snapshots[f"0:{samples[0]['kind']}"]
                        max_diff = 0.0
                        for a, b in zip(r0_pure["elites"] + r0_pure["bosses"], r_dual["radar"]["elites"] + r_dual["radar"]["bosses"]):
                            max_diff = max(max_diff, abs(a["p_death"] - b["p_death"]), abs(a["surv_mean_hp"] - b["surv_mean_hp"]))
                        assert max_diff == 0.0, f"Slot-2 changed after Slot-1 hot-swap! max_diff={max_diff}"
                        rounds = [measure_dual(sock, samples, pure_radar_snapshots) for _ in range(3)]
                        dual_timing = {kind: {
                            **{key: statistics.median(r[kind][key] for r in rounds)
                               for key in ("first_ms", "complete_ms", "attribution_ms")},
                            "mode": row["mode"],
                        } for kind, row in rounds[0].items()}
                        verify_tickets(sock, samples)
                        # Hot-unmount back to Pure-Coach Mode
                        rl_off = rpc(sock, {"op": "reload_policy", "ckpt": ""})
                        assert rl_off["ok"] is True and rl_off["slots"]["mode"] == "pure_coach"
                        dual_slot_info = {
                            "source": str(pp.name),
                            "model_file": r_dual["policy"].get("model_file", ""),
                            "p_win": r_dual["policy"].get("p_win"),
                            "slot2_max_diff": max_diff,
                            "cpu_deferred_by_screen": dual_timing,
                            "cpu_deferred_rounds": rounds,
                            "attribution_mode": r_dual["rationale"]["model_attribution"]["mode"],
                        }
                        print(f"[PASS] Hot-Swap Dual-Slot verified ({pp.name} -> {dual_slot_info['model_file']}): top1={r_dual['policy']['candidates'][0]['label']}, p_win={r_dual['policy']['p_win']}, Slot-2 max_diff={max_diff}")
                        mounted_dual = True
                        break
                    else:
                        print(f"[INFO] Skipped incompatible checkpoint {pp.name}: {rl.get('error')}")

            if not mounted_dual:
                assert not cand_policy, "Explicit SPIRELENS_TEST_POLICY could not be mounted"
                print("[INFO] No v0.114.0-compatible local SpireNet Slot-1 checkpoint mounted in E2E (Pure-Coach & reload_policy verified).")

            # 4. Cross-check the loaded checkpoint metadata, not the legacy v21 filenames.
            from radar_engine import IndependentRadarEngine
            verified_chars = []
            expected_version = json.loads((ROOT / "tests" / "eval_v21_all_chars_summary.json").read_text(encoding="utf-8"))["version"]
            for ch in ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"):
                ck = ROOT / "models" / f"RadarNet_v21_{ch}.pt"
                assert ck.is_file(), f"Missing {ck}"
                eng = IndependentRadarEngine(
                    ckpt_paths=[ck],
                    vocab_json=vocab_dir / "vocab.json",
                    catalog_json=vocab_dir / "catalog.json",
                    loc_json=vocab_dir / "fair-localization-eng.json",
                    device="cpu",
                    num_threads=4,
                )
                assert len(eng.encounters) == 36, (ch, len(eng.encounters))
                assert eng.has_exp_rem_hp and eng.has_potion_policy, f"Missing HP or potion policy head on {ch}"
                assert eng.arrival_head is not None, f"Missing ArrivalHPHead for {ch}"
                radar_version = eng.ckpt_meta[0]["version"].removeprefix("radarnet_")
                assert radar_version == expected_version, (ch, eng.ckpt_meta)
                assert eng.arrival_version == f"arrival_hp_head_{radar_version}", (ch, eng.arrival_version)
                verified_chars.append(ch)
            print(f"[PASS] RadarNet + ArrivalHPHead {radar_version} verified on CPU: {verified_chars}")

            # 5. Direct unit verification of Eternal (static + runtime dynamic) card removal exclusion
            ic_eng = IndependentRadarEngine(
                ckpt_paths=[ROOT / "models" / "RadarNet_v21_IRONCLAD.pt"],
                vocab_json=vocab_dir / "vocab.json",
                catalog_json=vocab_dir / "catalog.json",
                loc_json=vocab_dir / "fair-localization-eng.json",
                device="cpu",
                num_threads=4,
            )
            eternal_all = {
                "ASCENDERS_BANE", "CURSE_OF_THE_BELL", "ENTHRALLED",
                "FOLLY", "FORBIDDEN_GRIMOIRE", "GREED", "BAD_LUCK",
            }
            assert eternal_all.issubset(ic_eng.unremovable_cards), ic_eng.unremovable_cards
            test_state = {
                "character": "IRONCLAD",
                "act_name": "OVERGROWTH",
                "act_index": 0,
                "act_floor": 4,
                "hp": 68,
                "max_hp": 80,
                "gold": 120,
                "max_energy": 3,
                "potion_slots": 2,
                "boss_encounter": "VANTOM_BOSS",
                "second_boss_encounter": "",
                "deck": [
                    ["ASCENDERS_BANE", 0, "", 1],
                    ["CURSE_OF_THE_BELL", 0, "", 1],
                    ["FOLLY", 0, "", 1],
                    ["GREED", 0, "", 1],
                    ["REGRET", 0, "", 1],
                    ["STRIKE_IRONCLAD", 0, "", 5],
                    ["DEFEND_IRONCLAD", 0, "", 4],
                    ["BASH", 0, "", 1],
                ],
                "unremovable_cards": [["BASH", 0, ""]],  # Dynamic runtime Eternal tag test!
                "relics": [["BURNING_BLOOD", 0]],
                "potions": [],
            }
            wl_u = ic_eng.compute_wishlist(test_state, top_k=5, lang="zh")
            rem_u = [x["card_id"] for x in wl_u["top_remove"]]
            assert set(rem_u).isdisjoint(eternal_all), f"Static Eternal leaked: {rem_u}"
            assert "BASH" not in rem_u, f"Dynamic Eternal leaked: {rem_u}"
            assert rem_u[0] == "REGRET", f"Expected removable curse REGRET #1 in top_remove, got {rem_u}"
            assert "STRIKE_IRONCLAD" in rem_u and "DEFEND_IRONCLAD" in rem_u, f"Expected Strike & Defend in top_remove: {rem_u}"
            assert all(x.get("remove_reason") for x in wl_u["top_remove"]), wl_u["top_remove"]
            best_rem = ic_eng.pick_best_default_removal(test_state)
            assert best_rem == ("REGRET", 0, ""), f"Expected removable curse REGRET to be picked first, got {best_rem}"
            print(f"[PASS] Static (7) + dynamic Eternal & Curse->Basic removal guard verified: top_remove={rem_u}, default_rem={best_rem}")

            # 6. Direct verification of v2.2.2 P0+P1 invariants (priors, no-repeat elite, 6-char starters/synergy, 5D invariance, Lee's Waffle sim)
            priors_path = ROOT / "models" / "causal_event_priors.json"
            priors_d = json.loads(priors_path.read_text(encoding="utf-8"))
            assert priors_d == {}, "Exploratory event priors must remain outside the release payload"

            # 6b. No-repeat elite rule
            st_el = dict(test_state)
            st_el["last_elite_encounter"] = "BYGONE_EFFIGY_ELITE"
            _, w_el = ic_eng._active_weights(st_el)
            assert w_el["BYGONE_EFFIGY_ELITE"] == 0.0, w_el
            assert abs(w_el["BYRDONIS_ELITE"] - w_el["PHROG_PARASITE_ELITE"]) < 1e-6 and w_el["BYRDONIS_ELITE"] > 0.25, w_el
            rad_el = ic_eng.evaluate_radar(st_el, include_endgame_pot_scan=False, lang="zh")
            assert rad_el["top_threat_elite"]["encounter_id"] != "BYGONE_EFFIGY_ELITE", rad_el["top_threat_elite"]

            # 6c. 5D baseline == 5D hover invariance on identical state
            from radar_engine import apply_upon_pickup_relic_state, compute_5d_scores
            from v2_analytics import DEFAULT_SYNERGY_HUBS_BY_CHAR, SYNERGY_GRAPH_BY_CHAR, evaluate_outs_synergy_and_5d
            wl_base = ic_eng.compute_wishlist(test_state, top_k=5, lang="zh")
            rad_base = ic_eng.evaluate_radar(test_state, include_endgame_pot_scan=False, lang="zh")
            o5d = evaluate_outs_synergy_and_5d(test_state, rad_base, wl_base, [], None, ic_eng, lang="zh")
            noop_cf = ic_eng.evaluate_counterfactuals(test_state, [{"key": "noop", "label": "noop", "edit_kind": "noop", "state": dict(test_state)}], lang="zh")[0]
            for dk in ("burst_aoe", "t1_stability", "endgame_scaling", "sustain"):
                assert o5d["scores_5d"][dk]["score"] == noop_cf["scores_5d_after"][dk], (dk, o5d["scores_5d"][dk], noop_cf["scores_5d_after"][dk])

            # 6d. Track-2 upon-pickup relic sims (Lee's Waffle, Fake Lee's Waffle, Empty Cage) + enchantment preservation + multi-upgrade label
            from radar_engine import edit_deck
            low_hp_st = dict(test_state)
            low_hp_st["hp"] = 32
            waffle_st, waffle_note, was_sim = apply_upon_pickup_relic_state(low_hp_st, "LEES_WAFFLE", ic_eng, price=150, lang="zh")
            assert was_sim and waffle_st["max_hp"] == 87 and waffle_st["hp"] == 87 and "87" in waffle_note, (waffle_st, waffle_note)
            waffle_cf = ic_eng.evaluate_counterfactuals(low_hp_st, [{"key": "shop_rel_LEES_WAFFLE", "label": "Lee's Waffle", "edit_kind": "add_relic", "relic_id": "LEES_WAFFLE", "state": waffle_st}], lang="zh")[0]
            assert waffle_cf["hp_after"] == 87 and waffle_cf["delta_weighted_risk"] < -3.0 and "delta_exp_rem_hp" in waffle_cf, waffle_cf
            fw_st, _, fw_sim = apply_upon_pickup_relic_state(low_hp_st, "FAKE_LEES_WAFFLE", ic_eng, price=50, lang="zh")
            assert fw_sim and fw_st["max_hp"] == 80 and fw_st["hp"] == 40, fw_st
            cage_st, _, cage_sim = apply_upon_pickup_relic_state(test_state, "EMPTY_CAGE", ic_eng, price=0, lang="zh")
            assert cage_sim and sum(x[3] for x in cage_st["deck"]) == sum(x[3] for x in test_state["deck"]) - 2, cage_st
            ench_deck = edit_deck(test_state["deck"], add_cards=[("STRIKE_IRONCLAD", 0, "VIGOROUS", 1)])
            assert any(r[0] == "STRIKE_IRONCLAD" and r[2] == "VIGOROUS" and r[3] == 1 for r in ench_deck), ench_deck
            assert ic_eng.card_label("DINGY_DAGGER", 3, lang="en").endswith("+3"), ic_eng.card_label("DINGY_DAGGER", 3, lang="en")
            assert all("delta_exp_rem_hp" in u for u in wl_u["top_upgrade"]), wl_u["top_upgrade"]

            # 6e. All 6 characters' synergy graphs + hubs exist in legal singleplayer class pools + signature basic protection
            for ch in ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"):
                pool_ch = set(ic_eng.char_pools.get(ch, []))
                hubs_ch = DEFAULT_SYNERGY_HUBS_BY_CHAR[ch]
                assert len(hubs_ch) >= 8 and all(c in pool_ch for c in hubs_ch), (ch, [c for c in hubs_ch if c not in pool_ch])
                for src_c, partners in SYNERGY_GRAPH_BY_CHAR[ch].items():
                    assert src_c in pool_ch, (ch, src_c)
                    missing_p = [p for p in partners if p not in pool_ch]
                    assert not missing_p, (ch, src_c, missing_p)
            reg_eng = IndependentRadarEngine(
                ckpt_paths=[ROOT / "models" / "RadarNet_v21_REGENT.pt"],
                vocab_json=vocab_dir / "vocab.json",
                catalog_json=vocab_dir / "catalog.json",
                loc_json=vocab_dir / "fair-localization-eng.json",
                device="cpu",
                num_threads=4,
            )
            reg_st = dict(test_state)
            reg_st["character"] = "REGENT"
            reg_st["relics"] = [["DIVINE_RIGHT", 0]]
            reg_st["deck"] = [["STRIKE_REGENT", 0, "", 4], ["DEFEND_REGENT", 0, "", 4], ["FALLING_STAR", 0, "", 1], ["VENERATE", 0, "", 1]]
            wl_reg = reg_eng.compute_wishlist(reg_st, top_k=5, lang="zh")
            for item in wl_reg["top_remove"]:
                if item["card_id"] in ("FALLING_STAR", "VENERATE"):
                    assert item["is_basic"] is False, item
            reg_rem_ids = [x["card_id"] for x in wl_reg["top_remove"]]
            assert reg_rem_ids[:2] == ["STRIKE_REGENT", "DEFEND_REGENT"] or set(reg_rem_ids[:2]) == {"STRIKE_REGENT", "DEFEND_REGENT"}, reg_rem_ids
            print("[PASS] No exploratory event priors, no-repeat elite, 5D invariance, Lee's Waffle sim, 6-char synergy & starters")

            # 7. v2.3.1 Exact Δ breakdown conservation & Policy-vs-RadarNet divergence explanation unit checks
            from spirelens_server import build_divergence_explanation
            card_st_a = dict(test_state)
            card_st_a["deck"] = [list(x) for x in test_state["deck"]] + [["WHIRLWIND", 0, "", 1]]
            card_st_b = dict(test_state)
            card_st_b["deck"] = [list(x) for x in test_state["deck"]] + [["DEMON_FORM", 0, "", 1]]
            cf_pair = ic_eng.evaluate_counterfactuals(
                test_state,
                [
                    {"key": "pick_WHIRLWIND_0", "action_idx": 0, "label": "抓 [旋风斩]", "edit_kind": "add_card", "card_id": "WHIRLWIND", "state": card_st_a},
                    {"key": "pick_DEMON_FORM_0", "action_idx": 1, "label": "抓 [恶魔形态]", "edit_kind": "add_card", "card_id": "DEMON_FORM", "state": card_st_b},
                ],
                lang="zh",
            )
            for cf_i in cf_pair:
                rb = cf_i.get("risk_breakdown")
                assert isinstance(rb, dict) and rb.get("plain_explain"), cf_i
                dr_tot = float(cf_i["delta_weighted_risk"])
                assert abs((rb["delta_elite_risk"] + rb["delta_boss_risk"]) - dr_tot) <= 0.05, (rb, dr_tot)
                assert abs((rb["delta_lethal_part"] + rb["delta_hp_part"]) - dr_tot) <= 0.05, (rb, dr_tot)
                assert rb["elite_weight_pct"] + rb["boss_weight_pct"] == 100, rb
            # Verify divergence diagnostics: (a) Dual-slot Skip vs negative-Δ card, (b) Dual-slot Endgame scaling pick, (c) Pure-Coach horizon split
            syn_cf_fast = {"action_idx": 0, "edit_kind": "add_card", "label": "抓 [铁斩波]", "delta_weighted_risk": -4.8, "risk_breakdown": {"delta_elite_risk": -3.1, "delta_boss_risk": -1.7}, "act3_endgame_after": {"delta_mean_pass_cur": 0.01}, "deck_mechanics_after": {"avg_cost": 1.18, "p_t1_brick2": 0.14, "p_t1_block": 0.72}}
            syn_cf_scale = {"action_idx": 1, "edit_kind": "add_card", "label": "抓 [恶魔形态]", "delta_weighted_risk": 1.2, "risk_breakdown": {"delta_elite_risk": 1.8, "delta_boss_risk": -0.6}, "act3_endgame_after": {"delta_mean_pass_cur": 0.16}, "synergy_preview": {"lamp": "green", "p_hit_top3_piece": 0.62}}
            div_skip = build_divergence_explanation(
                "CARD_REWARD", test_state,
                {"mounted": True, "candidates": [{"action_idx": 99, "label": "跳过", "prob": 0.68}, {"action_idx": 0, "label": "抓 [铁斩波]", "prob": 0.22}]},
                [syn_cf_fast, syn_cf_scale], rad_base, {}, lang="zh",
                choices=[{"action_idx": 99, "kind": "skip"}],
            )
            assert div_skip and div_skip["diverged"] is True and "跳过" in div_skip["headline"] and "薄牌库" not in div_skip["detail"] and "无法据此" in div_skip["detail"], div_skip
            div_scale = build_divergence_explanation(
                "CARD_REWARD", test_state,
                {"mounted": True, "candidates": [{"action_idx": 1, "label": "抓 [恶魔形态]", "prob": 0.74}, {"action_idx": 0, "label": "抓 [铁斩波]", "prob": 0.18}]},
                [syn_cf_fast, syn_cf_scale], rad_base, {}, lang="zh",
            )
            assert div_scale and div_scale["diverged"] is True and "三层" in div_scale["detail"] and "绿灯" not in div_scale["detail"], div_scale
            div_pc = build_divergence_explanation(
                "CARD_REWARD", test_state,
                {"mounted": False, "candidates": []},
                [syn_cf_fast, syn_cf_scale], rad_base, {}, lang="zh",
            )
            assert div_pc and div_pc["status"] == "horizon_split" and "SpireAdvisor" in div_pc["detail"], div_pc
            print("[PASS] v2.3.1 exact Δ breakdown conservation & SpireAdvisor divergence explanations verified")

            # 8. Bare-model RadarNet CPU FP32 D1-D3 invariants (zero inference guardrails!)
            import numpy as np
            def_eng = IndependentRadarEngine(
                ckpt_paths=[ROOT / "models" / "RadarNet_v21_DEFECT.pt"],
                vocab_json=vocab_dir / "vocab.json",
                catalog_json=vocab_dir / "catalog.json",
                loc_json=vocab_dir / "fair-localization-eng.json",
                device="cpu",
                num_threads=4,
            )
            def_st = {
                "character": "DEFECT", "act_name": "OVERGROWTH", "act_index": 0, "act_floor": 7,
                "hp": 50, "max_hp": 75, "gold": 120, "max_energy": 3, "potion_slots": 2,
                "boss_encounter": "VANTOM_BOSS", "second_boss_encounter": "",
                "deck": [["STRIKE_DEFECT", 0, "", 4], ["DEFEND_DEFECT", 0, "", 4], ["ZAP", 0, "", 1], ["DUALCAST", 0, "", 1]],
                "relics": [["CRACKED_CORE", 0]], "potions": [],
            }
            # 8a. D2 exact split invariance on CPU FP32 (STRIKE x4 vs STRIKE x2 + STRIKE x2)
            def_split = dict(def_st)
            def_split["deck"] = [["STRIKE_DEFECT", 0, "", 2], ["STRIKE_DEFECT", 0, "", 2], ["DEFEND_DEFECT", 0, "", 4], ["ZAP", 0, "", 1], ["DUALCAST", 0, "", 1]]
            raw_sp = def_eng.predict_states([def_st, def_split])
            sp_diff_pd = float(np.max(np.abs(raw_sp["p_death"][1] - raw_sp["p_death"][0])))
            sp_diff_hp = float(np.max(np.abs(raw_sp["surv_mean_hp"][1] - raw_sp["surv_mean_hp"][0])))
            assert sp_diff_pd < 1e-4 and sp_diff_hp < 1e-3, (sp_diff_pd, sp_diff_hp)
            # 8b. D1 bare-model 7-HP grid monotonicity on DEFECT (zero PAVA!)
            hp_grid = [15, 25, 35, 45, 55, 65, 75]
            grid_sts = [dict(def_st, hp=h) for h in hp_grid]
            raw_g = def_eng.predict_states(grid_sts)
            max_inv_pp = 0.0
            for j in range(len(hp_grid) - 1):
                inv = float(np.max(raw_g["p_death"][j + 1] - raw_g["p_death"][j])) * 100.0
                max_inv_pp = max(max_inv_pp, inv)
            assert max_inv_pp < 0.3, f"Bare DEFECT 7-HP inversion too high: {max_inv_pp:.3f} pp"
            assert "exp_rem_hp_frac" in raw_g and raw_g["exp_rem_hp_frac"].shape == (7, 36)
            # 8c. D3 bare-model cost-drop upgrade ZAP -> ZAP+ (1->0 cost) must not regress risk
            def_zap = dict(def_st)
            def_zap["deck"] = [["STRIKE_DEFECT", 0, "", 4], ["DEFEND_DEFECT", 0, "", 4], ["ZAP", 1, "", 1], ["DUALCAST", 0, "", 1]]
            raw_u = def_eng.predict_states([def_st, def_zap])
            r_u0 = raw_u["p_death"][0] * 100.0 + (1.0 - raw_u["p_death"][0]) * raw_u["surv_mean_hp"][0]
            r_u1 = raw_u["p_death"][1] * 100.0 + (1.0 - raw_u["p_death"][1]) * raw_u["surv_mean_hp"][1]
            zap_mean_dr = float(np.mean(r_u1[:6] - r_u0[:6]))
            assert zap_mean_dr <= 0.2, f"Bare DEFECT ZAP+ regressed Act-1 risk: {zap_mean_dr:+.3f}"
            print(f"[PASS] Bare-Model RadarNet {radar_version} CPU FP32 verified (split_pd={sp_diff_pd:.2e}, 7-HP max_inv={max_inv_pp:.3f}pp, ZAP+ Act1 dR={zap_mean_dr:+.2f})")

            summary = {
                "version": "4.6.0",
                "radar_weights_version": radar_version,
                "verified_characters": verified_chars,
                "bare_split_diff_pd": round(sp_diff_pd, 8),
                "bare_defect_7hp_max_inv_pp": round(max_inv_pp, 4),
                "bare_defect_zap_act1_dr": round(zap_mean_dr, 3),
                "eternal_unremovable_guard_verified": True,
                "n_frames": len(samples),
                "screen_kinds": sorted(seen_kinds),
                "timing": {"threads": 4, "device": "cpu", "cold_aggregation": "median_of_3_cache_resets",
                           "warm_screen": "MAP", "warm_count": 20, "warm_wishlist": False,
                           "warm_attribution": False, "startup_included": False},
                "cold_frame_ms_by_screen": cold_frame_ms_by_screen,
                "cold_rounds_ms": cold_rounds,
                "single_frame_p50_ms": round(p50, 2),
                "single_frame_p95_ms": round(p95, 2),
                "wishlist_cold_ms": round(wl_cold, 2),
                "wishlist_cached_roundtrip_ms": round(wl_cached, 2),
                "dual_slot_hotswap_verified": mounted_dual,
                "dual_slot_info": dual_slot_info,
            }
            out_json = Path(os.environ.get("SPIRELENS_E2E_REPORT", ROOT / "tests" / "e2e_tcp_report.json"))
            out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
            print(f"[ALL PASS] Saved E2E report -> {out_json}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
