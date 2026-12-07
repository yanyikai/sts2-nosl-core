"""Play one pass of a Table 3 AlphaDefect policy on a private seed panel."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3
import struct
import sys
import time
from typing import NamedTuple


class ReleasedPolicy(NamedTuple):
    version: int
    obs_format: int
    game: str
    sha256: str


POLICIES = {
    "DEFECT": ReleasedPolicy(165018, 19, "v0.111.0", "f51545673c578e0d2970a3cf1fd5cb47fd894bc4bbbdcfe962c2b472828ac44e"),
    "REGENT": ReleasedPolicy(54603, 20, "v0.111.0", "744256ed7049691f0e25c61d58f892d244cecc92ad34ec864c81dd21776c478d"),
    "SILENT": ReleasedPolicy(26428, 23, "v0.111.0", "800b8cc293d834661c890deb72fc7940ed85766e767e58a84cdd5495b6d85d82"),
    "FOOL": ReleasedPolicy(24181, 27, "v0.113.1", "6ea4fdc5fbb49cb61558f45269a3b2194b54b9dce5969662bc64745a0e99241d"),
    "NECROBINDER": ReleasedPolicy(25875, 28, "v0.113.1", "587be7c75b4b19ecc2c8694894e12dc122d5db0da0a0738f94a07749a9d8d674"),
    "IRONCLAD": ReleasedPolicy(24782, 28, "v0.113.1", "78ba58312335b1a49823fdaf6aa263ee46f9dae46b5d4753bc609eb671588f20"),
}
GAME_1131_SHA256 = "62ecbe91093e1fa862de4329aac865209dcb297804caf0f0520d92d8c0b4a9c3"
GAME_1140_SHA256 = "ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def public_draw_view(obs, panel_index, step):
    """Canonicalize unknown draw-card records and their selection buttons."""
    import numpy as np
    from sts2env.protocol import ActionKind, TokenKind, Zone

    ti = obs.tok_ints
    draw = np.flatnonzero(ti[:, 2] == Zone.DRAW)
    if not draw.size:
        return obs, range(obs.num_actions)
    ci = obs.cand_ints
    select = np.flatnonzero(ci[:, 0] == ActionKind.SELECT_CARD)
    choosing_draw = any(ci[j, 1] in draw for j in select)
    # Each card is a parent token followed by its public modifiers. Token
    # positions are references, so sorting individual rows would break them.
    groups = {}
    keys = {}
    zones = (Zone.DRAW, Zone.UPGRADE_PREVIEW) if choosing_draw else (Zone.DRAW,)
    for zone in zones:
        rows = draw if zone == Zone.DRAW else np.flatnonzero(ti[:, 2] == zone)
        for i in rows.tolist():
            parent = i if ti[i, 0] == TokenKind.CARD else int(ti[i, 3])
            groups.setdefault(parent, []).append(i)
    for parent, rows in groups.items():
        block = ti[rows]
        keys[parent] = (int(block[0, 1]), float(obs.tok_feats[parent, 3]),
                        block[:, :3].tobytes(), block[:, 4].tobytes(), obs.tok_feats[rows].tobytes())

    def public_ref(ref):
        return (1, keys[ref]) if ref in keys else (0, int(ref))

    # The availability of an otherwise identical card is public. Retain it
    # in the key so previously selected copies do not reveal pile positions.
    links = {}
    if choosing_draw:
        for j in select:
            a, b = ci[j, 1:3]
            edge = (ci[j, 3:].tobytes(), obs.cand_feats[j].tobytes())
            for root, other in ((a, b), (b, a)):
                if root in keys:
                    links.setdefault(root, []).append((public_ref(other), edge))
        # An indistinguishable pair has no public first copy. Break such ties
        # independently of the game seed and hidden physical arrangement.
        rng = random.Random((panel_index << 32) + step)

    row_order = np.arange(len(ti))
    new_card_index = {}
    for zone in zones:
        parents = [p for p in groups if ti[p, 2] == zone]
        target_rows = [i for p in parents for i in groups[p]]
        if choosing_draw and zone == Zone.DRAW:
            rng.shuffle(parents)
        preview_owner = {}
        if zone == Zone.UPGRADE_PREVIEW:
            for j in select:
                a, b = ci[j, 1:3]
                preview_owner[b] = new_card_index.get(a, a)
        parents.sort(key=lambda p: (keys[p], sorted(links.get(p, ())), preview_owner.get(p, -1)))
        old_rows = [i for p in parents for i in groups[p]]
        row_order[target_rows] = old_rows
        new_card_index.update(zip(old_rows, target_rows))
    old_to_new = np.empty_like(row_order)
    old_to_new[row_order] = np.arange(len(ti))
    new_ti = ti[row_order]
    owners = new_ti[:, 3] >= 0
    new_ti[owners, 3] = old_to_new[new_ti[owners, 3]]
    new_ci = ci.copy()
    refs = new_ci[:, 1:3]
    valid = refs >= 0
    refs[valid] = old_to_new[refs[valid]]
    action_order = np.arange(len(ci))
    if choosing_draw:
        action_order[select] = sorted(select, key=lambda j: (tuple(new_ci[j]), obs.cand_feats[j].tobytes()))
    return replace(obs, tok_ints=new_ti, tok_feats=obs.tok_feats[row_order], tok_priv=obs.tok_priv[row_order],
                   cand_ints=new_ci[action_order], cand_feats=obs.cand_feats[action_order]), action_order


def greedy_actions(net, frames, device):
    import numpy as np
    import torch
    from sts2rl.actor import MODE_RUN
    from sts2rl.features import Ragged, collate_ragged

    ragged = Ragged.from_obs(frames, np.full(len(frames), MODE_RUN))
    batch = collate_ragged(ragged).to(device)
    logits, _ = net(batch)
    legal_scores = logits[batch["cand_step"], batch["cand_slot"]]
    if not torch.isfinite(legal_scores).all().item():
        raise ValueError("Model produced a non-finite legal-action score")
    return logits.argmax(-1).tolist()


def run(args):
    source = args.source.resolve(strict=True)
    host = args.host.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    policy = POLICIES[args.character]
    if sha256(checkpoint) != policy.sha256:
        raise ValueError(f"Checkpoint differs from the paper's {args.character} policy")
    source_version = (source / "engine/game_version.txt").read_text(encoding="utf-8").strip()
    config = json.loads(host.with_suffix(".runtimeconfig.json").read_text(encoding="utf-8"))
    properties = config["runtimeOptions"]["configProperties"]
    if source_version not in ("v0.113.1", "v0.114.0") or properties["Sts2GameVersion"] != source_version:
        raise ValueError("The game version, host and upstream Python catalog must match")
    vocab_hash = sha256(Path(properties["Sts2Vocab"]))
    if vocab_hash != sha256(source / "engine/catalog/vocab.txt"):
        raise ValueError("The host and Python package use different vocabularies")
    vocabulary = (source / "engine/catalog/vocab.txt").read_text(encoding="utf-8-sig").splitlines()
    character_token = vocabulary.index(f"CHARACTER.{args.character}")
    game = Path(properties["Sts2GameDir"])
    game_hash = sha256(game / "sts2.dll")
    if source_version == "v0.113.1" and game_hash != GAME_1131_SHA256:
        raise ValueError("Game assembly differs from the paper's v0.113.1 build")
    if source_version == "v0.114.0" and game_hash != GAME_1140_SHA256:
        raise ValueError("Game assembly differs from v0.114.0 build 26909018")
    if (game / "release_info.json").is_file():
        actual = json.loads((game / "release_info.json").read_text(encoding="utf-8-sig"))["version"]
        if actual != source_version:
            raise ValueError(f"Engine expects {source_version}, game reports {actual}")
    panel = json.loads(args.panel.read_text(encoding="utf-8-sig"))
    seeds = panel["seeds"] if isinstance(panel, dict) else panel
    if not isinstance(seeds, list) or not seeds or not all(isinstance(s, str) and s for s in seeds):
        raise ValueError("Use a JSON list of seed strings or an object with a seeds list")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate seeds")
    if not 1 <= args.workers <= 64 or min(args.max_steps, args.cpu_threads, args.timeout) < 1:
        raise ValueError("Invalid workers, CPU threads, timeout or step limit")

    sys.path[:0] = [str(source / "tools"), str(source / "python")]
    import numpy as np
    import torch
    import sts2env.env as transport
    from sts2env.protocol import DecisionKind, TokenKind, parse
    from ability_test import load_net

    transport.DOTNET = args.dotnet.resolve(strict=True)
    # The stock presenter includes the engine's internal move name in addition
    # to the intent icons. Keep the visible intent features, omit move records.
    os.environ["STS2_NO_MOVES"] = "1"
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net, blob = load_net(str(checkpoint))
    # The original Defect export predates the character field and is identified
    # by the published SHA-256, version and observation format.
    recorded_character = blob.get("character", "DEFECT")
    if (blob["version"], recorded_character, blob["obs_format"]) != (policy.version, args.character, policy.obs_format):
        raise ValueError("Unexpected checkpoint metadata")
    routes = blob["config"]["route_summary"]
    net.to(args.device).eval()
    profile = host.parent / "veteran-profile.json"
    observation_adapter = host.parent / "multiclass-observation.txt"
    if args.character != "IRONCLAD" and not observation_adapter.is_file():
        raise ValueError("Multi-character evaluation requires the public draw and arrow observation adapter")
    settings = dict(model=policy.sha256, policy_version=policy.version, policy_game_version=policy.game,
                    obs_format=policy.obs_format, game_version=source_version, game_sha256=game_hash,
                    observation_adapter=observation_adapter.read_text().strip() if observation_adapter.is_file() else None,
                    profile_sha256=sha256(profile) if profile.is_file() else None,
                    code_sha256=sha256(Path(__file__)), python=sys.version, vocab_sha256=vocab_hash,
                    host_sha256=sha256(host), panel_sha256=sha256(args.panel), workers=args.workers,
                    device=args.device, torch=torch.__version__, cpu_threads=args.cpu_threads,
                    max_steps=args.max_steps, response_timeout_s=args.timeout, paper_cuts=args.paper_cuts,
                    move_forecasts=False, privileged=False, oracle=False, canonical_draw=True,
                    route_summary=routes, auto_gold=True, auto_relics=True, ascension=10, character=args.character,
                    gpu=torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve each seed atomically before reset. A reader can monitor the database
    # during a run. A restart skips all attempted seeds, including interrupted ones.
    with ExitStack() as stack:
        db = sqlite3.connect(args.output, timeout=2)
        stack.callback(db.close)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, body TEXT NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS results
                   (seed TEXT PRIMARY KEY, pos INTEGER UNIQUE, status TEXT, steps INTEGER DEFAULT 0,
                    floor INTEGER, act INTEGER, hp INTEGER, digest TEXT, detail TEXT)""")
        serial = json.dumps(settings, sort_keys=True)
        db.execute("INSERT OR IGNORE INTO config VALUES (1,?)", (serial,))
        if db.execute("SELECT body FROM config WHERE id=1").fetchone()[0] != serial:
            raise ValueError("Existing results use different settings or seed panel")
        db.commit()
        attempted = {s for (s,) in db.execute("SELECT seed FROM results")}
        todo = iter((i, s) for i, s in enumerate(seeds) if s not in attempted)
        print(json.dumps(settings), flush=True)
        if len(attempted) == len(seeds):
            return
        log = stack.enter_context(args.output.with_suffix(".engines.log").open("ab"))
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=args.workers))
        envs = {}
        def make_host(i):
            env = transport.Sts2Env(dll=host, log=log, engine="csharp")
            envs[i] = env
            stack.callback(env.close)
        for i in range(min(len(seeds) - len(attempted), args.workers)):
            make_host(i)
        active = {}
        panel_positions = {}
        seen_steps, started_at = 0, time.monotonic()
        pending_commands = {}

        def start(i):
            for pos, seed in todo:
                reserved = db.execute("INSERT OR IGNORE INTO results(seed,pos,status) VALUES (?,?,'started')",
                                      (seed, pos)).rowcount
                db.commit()
                if reserved:
                    break
            else:
                return
            active[i] = (seed, 0, hashlib.sha256())
            panel_positions[i] = pos
            pending_commands[i] = dict(op="reset", mode="run", character=args.character, ascension=10,
                                       seed=seed, game_mode="standard", obs_format=policy.obs_format, snapshots=False,
                                       route_summary=routes, auto_gold=True, auto_relics=True, labels=False,
                                       privileged=False, future_content=False, oracle=False,
                                       loop_cut=args.paper_cuts, stall_turns=20 if args.paper_cuts else 0)

        def finish(i, status, obs=None, detail=""):
            seed, steps, digest = active.pop(i)
            state = (obs.floor, obs.act, obs.hp) if obs is not None else (None, None, None)
            db.execute("UPDATE results SET status=?,steps=?,floor=?,act=?,hp=?,digest=?,detail=? WHERE seed=?",
                       (status, steps, *state, digest.hexdigest(), detail, seed))
            db.commit()

        def exchange(env, command):
            env._proc.send(command)
            return parse(env._proc.recv())

        for i in envs:
            start(i)
        with torch.inference_mode():
            while pending_commands:
                jobs = {pool.submit(exchange, envs[i], cmd): i for i, cmd in pending_commands.items()}
                pending_commands = {}
                _, timed_out = wait(jobs, timeout=args.timeout)
                for future in timed_out:
                    envs[jobs[future]]._proc.p.kill()
                ids, frames, action_maps, failed_workers = [], [], [], []
                for future, i in jobs.items():
                    if future in timed_out:
                        finish(i, "timeout", detail=f"No engine response within {args.timeout} s")
                        failed_workers.append(i)
                        continue
                    try:
                        obs = future.result()
                    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
                        finish(i, "engine_error", detail=str(exc)[:800])
                        failed_workers.append(i)
                        continue
                    if obs.header[0] != policy.obs_format or np.any(obs.tok_priv) or obs.extra or obs.labels:
                        raise ValueError("Unexpected observation format or non-public payload")
                    if active[i][1] == 0:
                        actor = obs.tok_ints[obs.tok_ints[:, 0] == TokenKind.GLOBAL, 1]
                        if actor.tolist() != [character_token]:
                            raise ValueError(f"Engine did not start the requested character {args.character}")
                    if np.isin(obs.tok_ints[:, 0], (TokenKind.FUTURE_CONTENT, TokenKind.ORACLE, TokenKind.MOVE)).any():
                        raise ValueError("Received future-content, oracle or internal monster-move records")
                    if obs.stuck or obs.decision == DecisionKind.STUCK:
                        finish(i, "stuck", obs)
                    elif obs.done and obs.decision == DecisionKind.GAME_OVER:
                        finish(i, "win" if obs.victory else "loss", obs)
                    elif obs.done or obs.decision == DecisionKind.GAME_OVER or obs.num_actions == 0:
                        finish(i, "engine_error", obs, "Invalid non-playable frame")
                    elif active[i][1] >= args.max_steps:
                        finish(i, "step_cap", obs)
                    else:
                        public, action_map = public_draw_view(obs, panel_positions[i], active[i][1])
                        frames.append(public)
                        action_maps.append(action_map)
                        ids.append(i)
                        continue
                    start(i)
                if len(failed_workers) == len(jobs):
                    raise RuntimeError("All pending engine requests failed. Reserved seeds stay recorded.")
                for i in failed_workers:
                    envs[i].close()
                    make_host(i)
                    start(i)
                if frames:
                    actions = greedy_actions(net, frames, args.device)
                    for i, obs, action, action_map in zip(ids, frames, actions, action_maps):
                        if not 0 <= action < obs.num_actions:
                            raise ValueError("Action is outside the current legal set")
                        seed, steps, digest = active[i]
                        digest.update(struct.pack("<5i", obs.floor, obs.hp, obs.decision, obs.num_actions, action))
                        active[i] = (seed, steps + 1, digest)
                        pending_commands[i] = {"op": "step", "action": int(action_map[action])}
                    seen_steps += len(frames)
                if len(frames) < len(jobs):
                    complete = db.execute("SELECT COUNT(*) FROM results WHERE status != 'started'").fetchone()[0]
                    print(f"{complete}/{len(seeds)} completed, {seen_steps / (time.monotonic() - started_at):.1f} actions/s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "host", "dotnet", "checkpoint", "panel", "output"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--character", type=str.upper, choices=POLICIES, default="IRONCLAD")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cpu-threads", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=90, help="Seconds to wait for an engine response")
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--paper-cuts", action="store_true", help="Use the published repeat-state and stall guards")
    run(ap.parse_args())
