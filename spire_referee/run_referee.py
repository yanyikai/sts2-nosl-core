#!/usr/bin/env python3
"""「这一抓抓什么」Same-Seed Counterfactual Full-Run Causal Referee (CRN Engine).

Runs strictly paired common-random-number (CRN) full-run rollouts on SpireHost v3
(FlagGame + ModeResample) for any controversy decision:
  - Source A: Mined runs from seed + deterministic prefix_actions
  - Source B: Live Steam Mod [导出考题] SerializableRun JSON + room_actions via CmdLoadSave (=6)
  - Source C: Constructed ScenarioSpec JSON files

Two-stage independent-seed discipline:
  - Stage 1 (K1=32): rapid screening
  - Stage 2 (K2=64 or 128, strictly disjoint seeds): confirmatory inference (only Stage-2
    metrics enter headline win rates, paired Newcombe 95% CIs, and exact McNemar p-values).
Optional sensitivity checks change combat sampling temperature only, not player skill.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("KMP_BLOCKTIME", "0")

import argparse
import hashlib
from contextlib import ExitStack
import json
import multiprocessing as mp
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from render import render_case_markdown, render_showcase_html
from stats import align_option_runs, compare_paired_options, outcome_error, summarize_option_runs

CONTRACT = 'paired-world-v3.2'

BASE = Path(os.environ.get("STS2_RUNTIME", "runtime")).resolve()
WORK = BASE / "interp-advisor-20261205"
ADV = BASE / "v22-eval-20261205/spire-advisor-v1.7.4"
FOOL_PY = BASE / "fixed-hosts-1204/spirenet-fool/py/spire"
HOST_EXE = WORK / "host-bin/current/SpireHost"
WEIGHTS_DEFAULT = BASE / "v22-eval-20261205/weights/IRONCLAD-s49r4-h18-v97070-ema.pt"
PROFILE = BASE / "original/veteran-profile.json"

_LEN = struct.Struct("<I")
CMD_LOAD_SAVE = 6
CMD_MAGIC = 0x4D435053


def encode_load_save(save_path: str, flags: int, view_mode: int = 0, view_seat: int = -1, max_decisions: int = 0) -> bytes:
    """Wire message for CmdType.LoadSave (=6) in SpireHost v3."""
    p = save_path.encode("utf-8")
    pad = (-len(p)) % 4
    body = struct.pack("<8i", CMD_MAGIC, CMD_LOAD_SAVE, flags, view_mode, view_seat, max_decisions, len(p), 0)
    body += p + b"\0" * pad
    return _LEN.pack(len(body)) + body


def init_spire():
    if f"{ADV}/server" not in sys.path:
        sys.path.insert(0, f"{ADV}/server")
    import spire
    if str(FOOL_PY) not in spire.__path__:
        spire.__path__.append(str(FOOL_PY))
    import infer
    from spire.actor import parse_lineup
    from spire.cycle import CycleBan
    from spire.gym import (
        FLAG_DIE_WITH_PARENT,
        FLAG_GAME,
        MODE_RESAMPLE,
        MSG_FORKED,
        encode_fork,
        msg_type,
        parse_forked,
        parse_hello,
        same_obs,
    )
    from spire.history import PublicHistory
    from spire.proto import ResetCmd, encode_reset, encode_step, parse_frame
    from spire.schema import (
        ActionCol,
        CardCol,
        G,
        ItemZone,
        OptionCol,
        OptionFlag,
        OptionKind,
        Verb,
        Kind,
        MsgType,
        RelicCol,
        SeatCol,
        Table,
        reset_flags_for,
    )
    return locals()


def model_reset_flags(m, S) -> int:
    return int(m.reset_flags)


def recv_exact_fd(stream, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            raise EOFError(f"pipe EOF {got}/{n}")
        mv[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


def read_pipe_msg(stdout) -> bytes:
    (n,) = _LEN.unpack(recv_exact_fd(stdout, 4))
    return recv_exact_fd(stdout, n)


def recv_exact_sock(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(mv[got:])
        if k == 0:
            raise EOFError(f"sock EOF {got}/{n}")
        got += k
    return bytes(buf)


def read_sock_msg(sock: socket.socket) -> bytes:
    (n,) = _LEN.unpack(recv_exact_sock(sock, 4))
    return recv_exact_sock(sock, n)


def spawn_host() -> subprocess.Popen:
    env = os.environ.copy()
    env["DOTNET_ROOT"] = f"{BASE}/dotnet"
    env["SPIREHOST_GAME_DIR"] = str(BASE / "game")
    env["STS2_NOSL_VETERAN_PROFILE"] = str(PROFILE)
    env["LC_ALL"] = "C.UTF-8"
    env["DOTNET_EnableCrashReport"] = "0"
    env["DOTNET_PROCESSOR_COUNT"] = "1"
    env["DOTNET_gcServer"] = "0"
    env["DOTNET_TieredCompilation"] = "0"
    env["DOTNET_EnableWriteXorExecute"] = "0"
    env["LD_LIBRARY_PATH"] = f"{BASE}/runtime-libs/icu73:" + env.get("LD_LIBRARY_PATH", "")
    env.pop("STS2_NOSL_EXPORT_PROFILE", None)
    return subprocess.Popen(
        [str(HOST_EXE), "--serve", "--search", "--game-dir", str(BASE / "game"), "--game-log", "off"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env,
        bufsize=0,
    )


def make_trackers(m, S):
    tc = m.tok.config
    hist = S["PublicHistory"](m.tok.width) if tc.public_history else None
    cyc_kw: dict[str, Any] = {}
    if getattr(tc, "mask_dominated_potion_discard", False):
        cyc_kw["mask_dominated_potion_discard"] = True
    if getattr(tc, "mask_reward_relic_before_card", False):
        cyc_kw["mask_reward_relic_before_card"] = True
    cyc = S["CycleBan"](m.vocab, commit_select=tc.commit_select, removal=m.removal, mode=tc.rules_mode, **cyc_kw) if tc.cycle_ban else None
    return hist, cyc


def choose_actions(
    m,
    frames,
    hists,
    cycs,
    S,
    combat_temp: float = 0.0,
    rngs: list[np.random.Generator] | None = None,
    forced_actions: list[int | None] | None = None,
) -> list[int]:
    forced = [None] * len(frames) if forced_actions is None else forced_actions
    if len(forced) != len(frames):
        raise ValueError("Missing forced actions")
    enc = m.tok.encode_batch(frames, sort=False)
    samples = enc.samples()
    for i, f in enumerate(frames):
        if hists[i] is not None:
            enc.history[i] = hists[i].observe(f)
        if cycs[i] is not None:
            cycs[i].observe(f, samples[i])
    if any(a is None for a in forced):
        batch = m.tok.collate_encoded(enc, 0, len(frames))
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=True):
            logits_np = m.net(batch)["logits"].float().numpy()
    acts = []
    for i, f in enumerate(frames):
        act = forced[i]
        if act is None:
            logits = logits_np[i, :f.n_actions]
            if not np.isfinite(logits).any() or np.isnan(logits).any() or np.isposinf(logits).any():
                raise ValueError("Invalid policy logits")
            if combat_temp > 0 and int(f.kind) == int(S["Kind"].COMBAT) and f.n_actions >= 2:
                if rngs is None:
                    raise ValueError("Missing paired combat RNG")
                probs = np.exp((logits.astype(np.float64) - np.max(logits)) / combat_temp)
                act = int(rngs[i].choice(f.n_actions, p=probs / probs.sum()))
            else:
                act = int(np.argmax(logits))
        if type(act) is not int or not 0 <= act < f.n_actions:
            raise ValueError(f"Invalid action {act!r} at step {f.step_id}")
        if cycs[i] is not None and act in cycs[i].active_bans:
            raise ValueError(f"Action {act} violates tracker mask at step {f.step_id}")
        if hists[i] is not None:
            hists[i].record(f, samples[i], act)
        if cycs[i] is not None:
            cycs[i].record(f, act)
        acts.append(act)
    return acts


def _register_fork(expected, fk, parent, tag, seeds, mode):
    if (fk.episode_id, fk.step_id, fk.tag, fk.n, fk.mode) != (
            parent.episode_id, parent.step_id, tag, len(seeds), mode):
        raise ValueError("FORKED has wrong world coordinates")
    if len(fk.pids) != len(seeds) or len(set(fk.pids)) != len(seeds) or min(fk.pids) <= 0:
        raise ValueError("FORKED has missing or duplicate processes")
    for i, pid in enumerate(fk.pids):
        expected[tag, i] = (pid, parent.episode_id, parent.step_id, mode, seeds[i])


def _claim_world(expected, hello, parent_pid, flags):
    key = (hello.tag, hello.index)
    if (expected.get(key) != (hello.pid, hello.episode_id, hello.step_id, hello.mode, hello.seed)
            or hello.parent_pid != parent_pid or hello.root_pid != parent_pid or hello.depth != 1 or hello.flags != flags):
        raise ValueError("Duplicate, unexpected or mismatched HELLO")
    del expected[key]


def _invalidate(ch, error):
    ch["res"] = {"seed": ch["seed"], "won": None, "error": error, "steps": ch["steps"]}
    ch["done"] = True
    ch["conn"].close()


def run_paired_crn_batch(
    proc,
    parent,
    trackers,
    start_act: int,
    option_actions: list[int],
    seeds: tuple[int, ...],
    m,
    S,
    sock_path: str,
    watch_relic: str | None = None,
    combat_temp: float = 0.0,
    batch_chunk_seeds: int = 32,
) -> dict[int, list[dict[str, Any]]]:
    """Fork FlagGame CRN children for all options on the exact same seeds, stepping in batches."""
    step_id = parent.step_id
    if not seeds or len(set(seeds)) != len(seeds) or any(type(k) is not int or k < 0 for k in seeds):
        raise ValueError("Invalid paired seeds")
    if (not option_actions or len(set(option_actions)) != len(option_actions)
            or any(type(a) is not int or not 0 <= a < parent.n_actions for a in option_actions)):
        raise ValueError("Invalid or duplicate candidate actions")
    results: dict[int, list[dict[str, Any]]] = {ai: [] for ai in option_actions}
    G = S["G"]
    Table = S["Table"]
    SeatCol = S["SeatCol"]
    RelicCol = S["RelicCol"]
    ItemZone = S["ItemZone"]
    # Boss room type enum value
    rt_boss = m.vocab["enum:RoomType"].index.get("Boss", -1) if "enum:RoomType" in m.vocab else -1
    watch_rel_id = m.vocab["relic"].index.get(watch_relic, -1) if watch_relic else -1

    flags = S["FLAG_GAME"] | S["FLAG_DIE_WITH_PARENT"]
    if watch_relic and watch_rel_id <= 1:
        raise ValueError(f"Unknown delayed relic: {watch_relic}")
    for offset in range(0, len(seeds), batch_chunk_seeds):
        with ExitStack() as stack:
            chunk_seeds = seeds[offset : offset + batch_chunk_seeds]
            srv = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
            srv.bind(sock_path)
            stack.callback(Path(sock_path).unlink, missing_ok=True)
            srv.listen(256)
            srv.settimeout(45.0)

            # Spawn len(option_actions) * len(chunk_seeds) children (tagged by option index)
            expected = {}
            for tag_i in range(len(option_actions)):
                fmsg = S["encode_fork"](
                    step_id, chunk_seeds, S["MODE_RESAMPLE"], tag_i, sock_path,
                    flags=flags,
                )
                proc.stdin.write(fmsg)
                proc.stdin.flush()
                ack = read_pipe_msg(proc.stdout)
                if S["msg_type"](ack) != S["MSG_FORKED"]:
                    srv.close()
                    raise RuntimeError(f"FORK failed (mt={S['msg_type'](ack)}) at step={step_id}")
                fk = S["parse_forked"](ack)
                _register_fork(expected, fk, parent, tag_i, chunk_seeds, S["MODE_RESAMPLE"])

            children = []
            while expected:
                conn, _ = srv.accept()
                stack.enter_context(conn)
                conn.settimeout(60.0)
                h = S["parse_hello"](read_sock_msg(conn))
                _claim_world(expected, h, proc.pid, flags)
                r0 = read_sock_msg(conn)
                if S["msg_type"](r0) != int(S["MsgType"].OBS) or not S["same_obs"](r0, parent.payload):
                    raise ValueError("Fork root does not match the parent decision")
                hist, cyc = (t.fork() if t is not None else None for t in trackers)
                children.append({
                    "conn": conn,
                    "opt_idx": option_actions[h.tag],
                    "seed_pos": h.index,
                    "seed": int(chunk_seeds[h.index]),
                    "raw": r0,
                    "mt": S["msg_type"](r0),
                    "prev": parent,
                    "hist": hist,
                    "cyc": cyc,
                    "rng": np.random.default_rng(h.seed),
                    "first": True,
                    "done": False,
                    "steps": 0,
                    "cur_act_boss_door_hp": None,
                    "act3_boss_door_hp": None,
                    "delayed_fulfilled": False if watch_rel_id > 0 else None,
                    "res": None,
                })
            srv.close()

            while True:
                active = []
                for ch in children:
                    if ch["done"]:
                        continue
                    if ch["mt"] == int(S["MsgType"].TERMINAL):
                        tf = S["parse_frame"](ch["raw"])
                        if tf.elided and ch["prev"] is not None:
                            tf.resolve_elided(ch["prev"])
                        terminal = {"won": int(tf.result) == 1, "result": int(tf.result),
                                    "terminal_reason": int(tf.gvals[G.TERMINAL_REASON])}
                        error = outcome_error(terminal)
                        if error:
                            _invalidate(ch, error)
                            continue
                        ch["res"] = {
                            "seed": ch["seed"],
                            **terminal,
                            "end_act": int(tf.gvals[G.ACT_INDEX]),
                            "end_floor": int(tf.gvals[G.TOTAL_FLOOR]),
                            "steps": ch["steps"],
                            "cur_act_boss_door_hp": ch["cur_act_boss_door_hp"],
                            "act3_boss_door_hp": ch["act3_boss_door_hp"],
                            "delayed_fulfilled": ch["delayed_fulfilled"],
                        }
                        ch["done"] = True
                        try:
                            ch["conn"].close()
                        except OSError:
                            pass
                    elif ch["mt"] == int(S["MsgType"].OBS):
                        f = S["parse_frame"](ch["raw"])
                        if f.elided and ch["prev"] is not None:
                            f.resolve_elided(ch["prev"])
                        ch["prev"] = f

                        # Record Boss-door HP on first combat frame inside Boss room
                        if int(f.kind) == int(S["Kind"].COMBAT) and int(f.gvals[G.ROOM_TYPE]) == rt_boss:
                            act_i = int(f.gvals[G.ACT_INDEX])
                            seat = f.table(Table.SEATS)
                            hp_now = int(seat[0, SeatCol.HP]) if len(seat) else None
                            if act_i == start_act and ch["cur_act_boss_door_hp"] is None and hp_now is not None:
                                ch["cur_act_boss_door_hp"] = hp_now
                            if act_i == 2 and ch["act3_boss_door_hp"] is None and hp_now is not None:
                                ch["act3_boss_door_hp"] = hp_now

                        # Check delayed payoff relic acquisition
                        if watch_rel_id > 0 and not ch["delayed_fulfilled"]:
                            rtbl = f.table(Table.RELICS)
                            for rr in rtbl:
                                if int(rr[RelicCol.ZONE]) == int(ItemZone.OWNED) and int(rr[RelicCol.RELIC_ID]) == watch_rel_id:
                                    ch["delayed_fulfilled"] = True
                                    break

                        if ch["steps"] >= 1800:
                            _invalidate(ch, "step_cap")
                        else:
                            active.append((ch, f))
                    else:
                        _invalidate(ch, f"unexpected_message_{ch['mt']}")

                if not active:
                    break
                acts = choose_actions(
                    m, [f for _, f in active], [ch["hist"] for ch, _ in active], [ch["cyc"] for ch, _ in active],
                    S, combat_temp=combat_temp, rngs=[ch["rng"] for ch, _ in active],
                    forced_actions=[ch["opt_idx"] if ch["first"] else None for ch, _ in active],
                )
                for (ch, f), a in zip(active, acts):
                    ch["first"] = False
                    ch["steps"] += 1
                    try:
                        ch["conn"].sendall(S["encode_step"](f.step_id, a))
                        ch["raw"] = read_sock_msg(ch["conn"])
                        ch["mt"] = S["msg_type"](ch["raw"])
                    except (EOFError, OSError) as exc:
                        _invalidate(ch, type(exc).__name__)

        # Keep exact seed alignment order!
        by_opt_pos: dict[int, list[tuple[int, dict[str, Any]]]] = {ai: [] for ai in option_actions}
        for ch in children:
            by_opt_pos[ch["opt_idx"]].append((ch["seed_pos"], ch["res"]))
        for ai in option_actions:
            by_opt_pos[ai].sort(key=lambda x: x[0])
            results[ai].extend(r for _, r in by_opt_pos[ai])

    return results


def _validate_decision(case, frame, vocab, S):
    G, T, A, O = S["G"], S["Table"], S["ActionCol"], S["OptionCol"]
    g = frame.gvals
    if (vocab.game_version.lstrip("v") != "0.114.0" or g[G.N_SEATS] != 1 or g[G.ASCENSION] != 10
            or vocab.name("enum:GameMode", g[G.GAME_MODE]) != "Standard"):
        raise ValueError("Referee only supports v0.114.0 single-player standard A10")
    ctx = case.get("context") or {}
    seat = frame.table(T.SEATS)[0]
    for k, observed in (("act_floor", g[G.ACT_FLOOR]), ("total_floor", g[G.TOTAL_FLOOR]),
                        ("hp", seat[S["SeatCol"].HP]), ("max_hp", seat[S["SeatCol"].MAX_HP]),
                        ("gold", seat[S["SeatCol"].GOLD])):
        if k in ctx and ctx[k] != observed:
            raise ValueError(f"Replay state mismatch: {k}")
    kind = S["Kind"](frame.kind).name
    expected = case.get("category", ctx.get("screen_kind"))
    if expected and expected != kind:
        raise ValueError("Replay decision kind mismatch")
    if case.get("event_id") and vocab.name("event", g[G.EVENT_ID]) != case["event_id"]:
        raise ValueError("Replay event mismatch")
    cands = case["candidate_actions"]
    seen = set()
    for c in cands:
        idx = c["action_idx"]
        if type(idx) is not int or idx in seen or not 0 <= idx < frame.n_actions:
            raise ValueError("Invalid or duplicate candidate action")
        seen.add(idx)
        row = frame.actions[idx]
        if "action_row" in c and not np.array_equal(c["action_row"], row):
            raise ValueError("Candidate action row changed")
        label = c["label"]
        verb, table, src = row[A.VERB], row[A.SRC_TABLE], row[A.SRC_ROW]
        if label.startswith(("Event:Opt#", "Rest:Opt#", "Alt:Opt#")):
            opts = frame.table(T.OPTIONS)
            prefix, _, pos = label.partition("#")
            expected_kind = {"Event:Opt": "EVENT_OPTION", "Rest:Opt": "REST_OPTION",
                             "Alt:Opt": "CARD_REWARD_ALT"}[prefix]
            if ((prefix == "Event:Opt" and (kind != "EVENT" or g[G.EVENT_FLAGS] & 4))
                    or verb != S["Verb"].CHOOSE_OPTION or table != T.OPTIONS or not 0 <= src < len(opts)
                    or S["OptionKind"](opts[src, O.KIND]).name != expected_kind
                    or opts[src, O.POS] != int(pos) or int(pos) < 0
                    or int(opts[src, O.FLAGS]) & int(S["OptionFlag"].LOCKED | S["OptionFlag"].IS_PROCEED)):
                raise ValueError("Candidate option does not match the legal button")
        elif label.startswith("Pick "):
            cards, C = frame.table(T.CARDS), S["CardCol"]
            if verb != S["Verb"].PICK_OFFER_CARD or table != T.CARDS or not 0 <= src < len(cards):
                raise ValueError("Not an offered card")
            upg = int(cards[src, C.UPGRADE_LEVEL])
            name = vocab.name("card", int(cards[src, C.CARD_ID]))
            if label != "Pick " + name + ("" if not upg else "+" if upg == 1 else f"+{upg}"):
                raise ValueError("Card label mismatch")
        elif label in ("PROCEED", "SKIP") and S["Verb"](verb).name != label:
            raise ValueError("Candidate verb mismatch")
        elif kind in ("CARD_REWARD", "EVENT") and "action_row" not in c:
            raise ValueError("Unverified candidate label, supply action_row")
    if not seen:
        raise ValueError("No candidates")


def stage_seeds(case_num, stage, count):
    # Keep distinct even if a downstream RNG consumes just the low 31 bits.
    if (type(case_num) is not int or not 0 <= case_num < 300_000 or stage not in (1, 2, 3)
            or type(count) is not int or not 1 <= count <= 2048):
        raise ValueError("Invalid case, stage or sample count")
    return tuple(1 + (case_num * 3 + stage - 1) * 2048 + k for k in range(count))


def select_primary(case, summaries):
    pair = case.get("primary_pair")
    if pair is None:
        # Stable ties retain candidate order. No stage-2 observation is consulted.
        return sorted(summaries, key=lambda a: summaries[a]["wins"], reverse=True)[:2]
    if (not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
            or any(type(i) is not int or i not in summaries for i in pair)):
        raise ValueError("primary_pair must contain two different candidate action indices")
    return pair


def headline(p, excluded):
    a, b = p["a_label"], p["b_label"]
    dwr, hp = p["delta_win_rate"], p["delta_cur_act_boss_door_hp"]
    inference = "整局胜率尚未分清"
    if excluded:
        inference = "含异常剔除，仅描述有效世界，整局胜率尚未分清"
    elif p["mcnemar_p"] < 0.05:
        inference = f"本题【{a if dwr > 0 else b}】整局胜率较高（未做跨题校正）"
    door = "没有双方均到达本幕 Boss 的配对"
    if hp is not None:
        door = f"双方均到达本幕 Boss 的 {p['n_paired_cur_act_boss_door']} 对，门前血差 {hp:+.1f} HP"
        if hp:
            door += f"（【{a if hp > 0 else b}】样本均值较高）"
    return (f"预选【{a}】减【{b}】，有效 {p['n_pairs']} 对，整局胜率差 {100*dwr:+.1f} 个百分点"
            f"（McNemar p={p['mcnemar_p']:.4g}）。{inference}。{door}。")


def sensitivity_summary(primary, alt, excluded):
    reversed_order = primary["delta_win_rate"] * alt["delta_win_rate"] < 0
    flipped = (not excluded and reversed_order and primary["mcnemar_p"] < 0.05
               and alt["mcnemar_p"] < 0.05)
    note = "两次比较方向相反，均达到单题显著线" if flipped else (
        "样本顺序变化，尚不足以确认反转" if reversed_order else "未观察到顺序反转，不能据此断言稳健")
    return {"flipped": flipped, "sample_order_reversed": reversed_order,
            "summary": (f"【{primary['a_label']}】减【{primary['b_label']}】，"
                        f"胜率差 {alt['delta_win_rate']*100:+.1f} 个百分点"
                        f"（p={alt['mcnemar_p']:.4g}）。{note}。")}


def _case_digest(case, settings):
    blob = json.dumps([CONTRACT, case, settings], sort_keys=True, allow_nan=False).encode()
    if case.get("source") == "mod_snapshot":
        blob += Path(case["save_json_path"]).read_bytes()
    return hashlib.sha256(blob).hexdigest()


def _read_result(path, case, settings):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (payload.get("contract") != CONTRACT or payload.get("case_id") != case["case_id"]
            or payload.get("case_digest") != _case_digest(case, settings)):
        raise ValueError(f"Stale or incompatible result {path}, use a separate output directory")
    return payload


def _worker_eval_cases(worker_args):
    wid, cases, weights_path, out_dir_str, settings = worker_args
    k1, k2, max_k2, sens_temp, sens_k = settings["sampling"]
    S = init_spire()
    torch.set_num_threads(1)
    m = S["infer"].load_model(weights_path, device=torch.device("cpu"), weights="ema", rules_mode="free", vocab_dir=str(ADV / "vocab"))
    rflags = model_reset_flags(m, S)
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = spawn_host()
    tmpdir = tempfile.mkdtemp(prefix=f"ref_w{wid}_")
    sock_path = os.path.join(tmpdir, "fk.sock")
    done_ids = []

    try:
        for case in cases:
            cid = case["case_id"]
            out_file = out_dir / f"{cid}.json"
            if out_file.is_file():
                _read_result(out_file, case, settings)
                done_ids.append(cid)
                continue

            if case.get("ascension", 10) != 10:
                raise ValueError("Expected A10")
            digest = _case_digest(case, settings)
            t0 = time.perf_counter()
            # Replay parent run to the exact decision step
            if case.get("source") == "mod_snapshot":
                proc.stdin.write(encode_load_save(case["save_json_path"], rflags))
                proc.stdin.flush()
                prefix = list(case.get("room_actions", []))
            else:
                rcmd = S["ResetCmd"](
                    characters=S["parse_lineup"](case.get("character", "IRONCLAD"), m.vocab),
                    ascension=int(case.get("ascension", 10)),
                    seed=int(case["reset_int"]),
                    flags=rflags,
                )
                proc.stdin.write(S["encode_reset"](rcmd))
                proc.stdin.flush()
                prefix = list(case["prefix_actions"])

            prev = None
            raw = read_pipe_msg(proc.stdout)
            if S["msg_type"](raw) != int(S["MsgType"].OBS):
                raise RuntimeError(f"Case {cid}: initial message not OBS (mt={S['msg_type'](raw)})")
            f = S["parse_frame"](raw)
            prev = f
            trackers = make_trackers(m, S)
            for a in prefix:
                choose_actions(m, [f], [trackers[0]], [trackers[1]], S, forced_actions=[a])
                proc.stdin.write(S["encode_step"](f.step_id, a))
                proc.stdin.flush()
                raw = read_pipe_msg(proc.stdout)
                if S["msg_type"](raw) != int(S["MsgType"].OBS):
                    raise RuntimeError(f"Case {cid}: ended early during prefix replay!")
                f = S["parse_frame"](raw)
                if f.elided and prev is not None:
                    f.resolve_elided(prev)
                prev = f

            _validate_decision(case, f, m.vocab, S)
            cands = list(case["candidate_actions"])
            opt_idxs = [int(c["action_idx"]) for c in cands]
            start_act = int(f.gvals[S["G"].ACT_INDEX])
            watch_relic = case.get("delayed_watch_relic") or (case.get("meta") or {}).get("delayed_watch_relic")
            audit = {}

            def stage(name, num, count, actions, temp=0.0):
                seeds = stage_seeds(case["case_num"], num, count)
                raw = run_paired_crn_batch(proc, f, trackers, start_act, actions, seeds, m, S,
                                           sock_path, watch_relic=watch_relic, combat_temp=temp)
                aligned, audit[name] = align_option_runs(raw, seeds)
                return aligned

            res_s1 = stage("screen", 1, k1, opt_idxs)
            s1_summaries = {ai: summarize_option_runs(res_s1[ai]) for ai in opt_idxs}
            top2 = select_primary(case, s1_summaries)
            k2_use = case.get("stage2_k", k2)
            if max_k2 > 0:
                k2_use = min(k2_use, max_k2)
            res_s2 = stage("confirm", 2, k2_use, opt_idxs)
            excluded = sum(a["excluded_worlds"] for a in audit.values())

            opts_out = []
            for c in cands:
                ai = int(c["action_idx"])
                opts_out.append({
                    "action_idx": ai,
                    "label": c["label"],
                    "action_row": f.actions[ai].tolist(),
                    "stage1_win_rate": s1_summaries[ai]["win_rate"],
                    "summary": summarize_option_runs(res_s2[ai]),
                })
            # Rank options by Stage-2 win rate, tie-break by Act-3 Boss door HP then current-act Boss door HP
            opts_out.sort(
                key=lambda o: (
                    o["summary"]["win_rate"],
                    o["summary"]["mean_act3_boss_door_hp"] or -1.0,
                    o["summary"]["mean_cur_act_boss_door_hp"] or -1.0,
                ),
                reverse=True,
            )
            best_ai = opts_out[0]["action_idx"]
            pairwise = []
            for o in opts_out[1:]:
                p_cmp = compare_paired_options(res_s2[best_ai], res_s2[o["action_idx"]])
                p_cmp["excluded_worlds"] = audit["confirm"]["excluded_worlds"]
                p_cmp["best_idx"] = best_ai
                p_cmp["other_idx"] = o["action_idx"]
                p_cmp["best_label"] = opts_out[0]["label"]
                p_cmp["other_label"] = o["label"]
                pairwise.append(p_cmp)

            primary = None
            sens_out = None
            if len(top2) == 2:
                a, b = top2
                labels = {o["action_idx"]: o["label"] for o in opts_out}
                primary = compare_paired_options(res_s2[a], res_s2[b])
                primary.update(a_idx=a, b_idx=b, a_label=labels[a], b_label=labels[b],
                               selection="explicit" if case.get("primary_pair") else "stage1",
                               excluded_worlds=audit["confirm"]["excluded_worlds"],
                               complete=not excluded)
                verdict = headline(primary, excluded)
            else:
                verdict = f"单一评估项【{opts_out[0]['label']}】，无法比较。"

            if case.get("run_sensitivity") and sens_temp > 0.0 and primary:
                res_sens = stage("sensitivity", 3, sens_k, top2, sens_temp)
                s_cmp = compare_paired_options(res_sens[a], res_sens[b])
                sens_out = {
                    "alt_policy_label": f"仅改变战斗采样温度 T={sens_temp}",
                    "k": s_cmp["n_pairs"],
                    "opt0_label": labels[a],
                    "opt1_label": labels[b],
                    "opt0_wr": s_cmp["win_rate_a"],
                    "opt1_wr": s_cmp["win_rate_b"],
                    "delta_wr": s_cmp["delta_win_rate"],
                    "mcnemar_p": s_cmp["mcnemar_p"],
                    **sensitivity_summary(primary, s_cmp, excluded or audit["sensitivity"]["excluded_worlds"]),
                }

            ctx = case.get("context") or {}
            act_map = {"OVERGROWTH": "第一幕·蔓生荒野", "UNDERDOCKS": "第一幕·幽暗船坞", "HIVE": "第二幕·虫巢深处", "GLORY": "第三幕·荣耀圣殿"}
            act_nm = str(ctx.get("act_name", case.get("act_name", "OVERGROWTH")))
            meta_norm = dict(case.get("meta") or {})
            meta_norm.setdefault("title", str(case.get("title", cid)))
            meta_norm.setdefault("screen_kind", str(case.get("category", ctx.get("screen_kind", "OTHER"))))
            meta_norm.setdefault("act_name", act_nm)
            meta_norm.setdefault("act_display", act_map.get(act_nm, act_nm))
            meta_norm.setdefault("act_floor", int(ctx.get("act_floor", 0)))
            meta_norm.setdefault("total_floor", int(ctx.get("total_floor", 0)))
            meta_norm.setdefault("hp", int(ctx.get("hp", 0)))
            meta_norm.setdefault("max_hp", int(ctx.get("max_hp", 80)))
            meta_norm.setdefault("gold", int(ctx.get("gold", 0)))
            meta_norm.setdefault("deck_size", int(ctx.get("n_deck", ctx.get("deck_size", 0))))
            meta_norm.setdefault("n_relics", int(ctx.get("n_relics", 0)))
            meta_norm.setdefault("potions", list(ctx.get("potions", [])))
            meta_norm.setdefault("event_id", str(case.get("event_id", "")))
            meta_norm.setdefault("is_delayed_event", bool(case.get("is_delayed_event", False)))
            meta_norm["delayed_watch_relic"] = watch_relic
            if case.get("delayed_option_label"):
                meta_norm["delayed_option_label"] = case["delayed_option_label"]
            meta_norm.setdefault("policy_gap", ctx.get("policy_gap"))

            payload = {
                "case_id": cid,
                "contract": CONTRACT,
                "case_digest": digest,
                "settings": settings,
                "tracker_origin": "room_snapshot" if case.get("source") == "mod_snapshot" else "reset",
                "world_audit": audit,
                "primary_comparison": primary,
                "pairwise_scope": "exploratory",
                "title": meta_norm["title"],
                "category": meta_norm["screen_kind"],
                "event_id": meta_norm["event_id"],
                "is_delayed_event": meta_norm["is_delayed_event"],
                "delayed_watch_relic": meta_norm["delayed_watch_relic"],
                "meta": meta_norm,
                "rollout_policy": Path(weights_path).name,
                "stage1_k": k1,
                "stage2_k": k2_use,
                "headline_verdict": verdict,
                "options": opts_out,
                "pairwise_vs_best": pairwise,
                "policy_sensitivity": sens_out,
                "spirelens_rationale": case.get("spirelens_rationale", {}),
                "wall_seconds": round(time.perf_counter() - t0, 1),
            }
            tmp_f = out_dir / f".{cid}.json.tmp"
            tmp_f.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_f, out_file)
            done_ids.append(cid)
            print(f"[REF] {cid} ({meta_norm['screen_kind']}) done in {payload['wall_seconds']}s: {verdict}", flush=True)
    finally:
        proc.kill()
        proc.wait()
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass
    return done_ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--weights", default=str(WEIGHTS_DEFAULT))
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--k1", type=int, default=32)
    ap.add_argument("--k2", type=int, default=64)
    ap.add_argument("--max-k2", type=int, default=0)
    ap.add_argument("--sensitivity-temp", type=float, default=0.65)
    ap.add_argument("--sensitivity-k", type=int, default=48)
    ap.add_argument("--case-start", type=int, default=0)
    ap.add_argument("--case-end", type=int, default=-1)
    ap.add_argument("--render-html", default="")
    ap.add_argument("--render-md", default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    raw_cases = json.loads(Path(args.cases_json).read_text(encoding="utf-8"))
    cases = raw_cases["cases"] if isinstance(raw_cases, dict) and "cases" in raw_cases else list(raw_cases)
    for i, c in enumerate(cases):
        cid = c["case_id"]
        if not cid or Path(cid).name != cid or cid == "referee_all_cases":
            raise ValueError("Invalid or reserved case_id")
        c.setdefault("case_num", i)
    if len({c["case_id"] for c in cases}) != len(cases) or len({c["case_num"] for c in cases}) != len(cases):
        raise ValueError("Duplicate case_id or case_num")
    settings = {
        "sampling": [args.k1, args.k2, args.max_k2, args.sensitivity_temp, args.sensitivity_k],
        "weights_sha256": hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(),
        "host_sha256": hashlib.sha256(HOST_EXE.read_bytes()).hexdigest(),
    }
    c_lo = max(0, int(args.case_start))
    c_hi = len(cases) if args.case_end < 0 else min(len(cases), int(args.case_end))
    cases_slice = cases[c_lo:c_hi]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    nw = max(1, min(args.workers, max(1, len(cases_slice))))
    chunks = [cases_slice[i::nw] for i in range(nw)]
    with mp.get_context("spawn").Pool(nw) as pool:
        pool.map(
            _worker_eval_cases,
            [(wi, ch, args.weights, str(out_dir), settings) for wi, ch in enumerate(chunks) if ch],
        )

    all_done = []
    for c in cases:
        p = out_dir / f"{c['case_id']}.json"
        if p.is_file():
            all_done.append(_read_result(p, c, settings))

    summary_path = out_dir / "referee_all_cases.json"
    summary_path.write_text(json.dumps(all_done, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.render_md:
        md_parts = [f"# 「这一抓抓什么」同种子整局因果裁判报告（共 {len(all_done)} 题）\n"]
        for c in all_done:
            md_parts.append(render_case_markdown(c))
        Path(args.render_md).write_text("\n".join(md_parts), encoding="utf-8")

    if args.render_html:
        render_showcase_html(all_done, Path(args.render_html))

    print(f"[ALL DONE] Evaluated {len(all_done)}/{len(cases)} causal cases in {time.perf_counter() - t0:.1f}s -> {summary_path}")


if __name__ == "__main__":
    main()
