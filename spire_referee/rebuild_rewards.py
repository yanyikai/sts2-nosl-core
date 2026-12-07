#!/usr/bin/env python3
"""Rebuild mined A10 Ironclad rewards on the private CPU host, then freeze paired cases.

From the project root on Inspire (the default paths match m2_scan_onefish.py):
    python spire_referee/rebuild_rewards.py --scan-only
    python spire_referee/rebuild_rewards.py --workers 1 --limit 4 --sample 1 --out-dir smoke
    python spire_referee/rebuild_rewards.py --workers 16 --sample 32 --out-dir rewards
    python spire_referee/run_referee.py --cases-json rewards/cases.json --out-dir paired --workers 8

Only summary.json is aggregate. Keep the two private inputs/outputs (cases.json and
rebuilt.jsonl) in the private run directory. Neither old action scores nor game
outcomes are used. The sample is conditional on the historical mining filter and
current disagreement. It cannot measure natural preference or win rates.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys

if __package__:
    from . import run_referee as ref
else:
    import run_referee as ref

ROLE = "IRONCLAD"
POLICY_SHA = "c79ee4cafc1fa5939378eabb4855670184c4fb885fea640bbd6e367475a60222"
RADAR_SHA = "b85f24ba0fcdaad6ac85c758ca0971c2fc27911443e938fcb0f8478867960388"
SHARDS = ref.WORK / "data/m2_scan/shards"
RADAR = ref.WORK / "v21/models_final/RadarNet_v21_IRONCLAD.pt"


class Rejected(ValueError):
    """Fixed codes only. No private observations in shared diagnostics."""


def check(ok, code):
    if not ok:
        raise Rejected(code)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_keys(shard):
    """Only read the locator and scope. Never accept a serialized save or a case pool."""
    check(shard.get("character") == ROLE and isinstance(shard.get("mined_cases"), list), "shard_schema")
    for c in shard["mined_cases"]:
        if c.get("category") != "CARD_REWARD":
            continue
        check(c.get("character") == ROLE and c.get("ascension") == 10, "source_scope")
        check("save_json_path" not in c and c.get("source") != "mod_snapshot", "snapshot")
        seed = c.get("seed_int")
        actions = c.get("prefix_actions")
        check(type(seed) is int and 0 <= seed < 2**64, "seed")
        check(isinstance(actions, list) and 0 < len(actions) < 20_000
              and all(type(a) is int and a >= 0 for a in actions), "prefix")
        yield seed, tuple(actions)


def order_key(key):
    # Fixed before any outcomes, independent of file iteration order and pool size.
    return hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()


def load_keys(folder):
    keys = set()
    shards = sorted(folder.glob("shard_[0-9][0-9][0-9].json"))
    check(shards, "missing_shards")
    for path in shards:
        check(not path.is_symlink(), "unexpected_link")
        for key in source_keys(json.loads(path.read_text(encoding="utf-8"))):
            check(key not in keys, "duplicate_prefix")
            keys.add(key)
    check(keys, "missing_prefixes")
    return sorted(keys, key=order_key), len(shards)


def decode(frame, vocab, S):
    """Keep each physical choice, including duplicate identities and non-card actions."""
    T, A, C, O = S.Table, S.ActionCol, S.CardCol, S.OptionCol
    g, seats = frame.gvals, frame.table(T.SEATS)
    check(frame.is_obs and not frame.elided and frame.kind == S.Kind.CARD_REWARD
          and not g[S.G.IN_COMBAT] and g[S.G.N_SEATS] == len(seats) == 1
          and g[S.G.ASCENSION] == 10 and vocab.game_version.lstrip("v") == "0.114.0"
          and vocab.name("enum:GameMode", g[S.G.GAME_MODE]) == "Standard"
          and vocab.name("character", seats[0, S.SeatCol.CHARACTER_ID]) == ROLE, "reward_scope")
    cards, opts = frame.table(T.CARDS), frame.table(T.OPTIONS)
    offers = {i for i, c in enumerate(cards) if c[C.ZONE] == S.Zone.OFFER}
    buttons = {i for i, o in enumerate(opts) if o[O.KIND] == S.OptionKind.CARD_REWARD_ALT
               and not int(o[O.FLAGS]) & S.OptionFlag.LOCKED}
    check(sorted(int(cards[i, C.POS]) for i in offers) == list(range(len(offers))), "offer_positions")
    results = []
    for ai, row in enumerate(frame.actions):
        check(row[A.SEAT] == 0, "action_seat")
        verb, src, idx = row[A.VERB], row[A.SRC_TABLE], int(row[A.SRC_ROW])
        item = {"action_idx": ai, "action_row": row.tolist()}
        if verb == S.Verb.PICK_OFFER_CARD:
            check(src == T.CARDS and idx in offers, "pick_reference")
            offers.remove(idx)
            card = cards[idx]
            check(card[C.COUNT] == 1 and card[C.SEAT] == 0 and card[C.CARD_ID] > 1, "pick_identity")
            cid = vocab.name("card", int(card[C.CARD_ID]))
            level, eid = int(card[C.UPGRADE_LEVEL]), int(card[C.ENCHANT_ID])
            check(level >= 0 and eid != 1, "card_attributes")
            ench = vocab.name("enchantment", eid) if eid > 1 else ""
            label = "Pick " + cid + ("" if not level else "+" if level == 1 else f"+{level}")
            item.update(kind="pick", label=label, pos=int(card[C.POS]), card_id=cid, upgrade=level,
                        enchantment=ench, enchant_amount=int(card[C.ENCHANT_AMOUNT]),
                        affliction_id=int(card[C.AFFLICTION_ID]))
        elif verb == S.Verb.CHOOSE_OPTION:
            check(src == T.OPTIONS and idx in buttons and opts[idx, O.SEAT] == 0, "button_reference")
            buttons.remove(idx)
            alt = vocab.name("card_reward_alt", int(opts[idx, O.KEY_ID]))
            pos = int(opts[idx, O.POS])
            check(alt in ("SKIP", "REROLL", "SACRIFICE") and pos >= 0, "unknown_alternative")
            item.update(kind=alt.lower(), label=f"Alt:Opt#{pos}", pos=pos)
        elif verb == S.Verb.SKIP:
            item.update(kind="skip", label="SKIP")
        elif verb in (S.Verb.USE_POTION, S.Verb.DISCARD_POTION):
            item.update(kind="potion", label=S.Verb(verb).name)
        else:
            raise Rejected("unexpected_action")
        results.append(item)
    check(not offers and not buttons and len(results) == frame.n_actions, "incomplete_actions")
    return results


def identity(row):
    return row["card_id"], row["upgrade"], row.get("enchantment") or ""


def choose(rows, policy, estimates):
    """Match the live divergence score among modeled picks. Never assign Skip a fictitious delta."""
    actions = policy["actions"]
    check(len(rows) == len(actions) and {a["row"] for a in actions} == set(range(len(rows))),
          "policy_coverage")
    top = policy["top_action_idx"]
    check(actions and actions[0]["row"] == top and not actions[0]["banned"], "policy_top")
    for a in actions:
        check(math.isfinite(a["prob"]) and 0 <= a["prob"] <= 1, "policy_prob")
        rows[a["row"]].update(prob=a["prob"], banned=a["banned"])
    if rows[top]["kind"] not in ("pick", "skip"):
        return "other_policy_action", None
    skips = [i for i, row in enumerate(rows) if row["kind"] == "skip" and not row["banned"]]
    if len(skips) != 1:
        return "skip_not_unique", None
    scores = {}
    for c in estimates:
        if c.get("edit_kind") != "add_card":
            continue
        ai, score = c["action_idx"], float(c["delta_weighted_risk"])
        check(0 <= ai < len(rows) and rows[ai]["kind"] == "pick" and identity(c) == identity(rows[ai])
              and math.isfinite(score), "risk_mapping")
        check(scores.setdefault(identity(c), score) == score, "ambiguous_edit")
    choices = []
    for i, row in enumerate(rows):
        if row["kind"] != "pick" or row["banned"]:
            continue
        if (identity(row) not in scores or row["upgrade"] > 3 or row["affliction_id"] > 0
                or row["enchant_amount"] > 1):
            return "unsupported_edit", None
        row["delta_weighted_risk"] = scores[identity(row)]
        choices.append(i)
    if not choices:
        return "no_pick", None
    best = min(rows[i]["delta_weighted_risk"] for i in choices)
    winners = [i for i in choices if rows[i]["delta_weighted_risk"] == best]
    if top in winners:
        return "aligned", None
    if len({identity(rows[i]) for i in winners}) > 1:
        return "short_tie", None
    return "eligible", {"policy": top, "short": winners[0], "skip": skips[0]}


def make_case(index, key, rows, roles, context):
    a, b, skip = roles["policy"], roles["short"], roles["skip"]
    check(a != b and rows[b]["kind"] == "pick" and rows[skip]["kind"] == "skip", "bad_arms")
    unique = list(dict.fromkeys((a, b, skip)))
    candidates = [{k: rows[i][k] for k in ("action_idx", "action_row", "label")} for i in unique]
    return {"case_id": f"reward_{index:04d}",
            "character": ROLE, "category": "CARD_REWARD", "ascension": 10,
            "title": f"Advisor vs short horizon · {context['act_name']} F{context['act_floor']}",
            "reset_int": key[0], "prefix_actions": list(key[1]), "context": context,
            "meta": {"arm_rows": roles, "short_metric": "min_pick_delta_weighted_risk",
                     "policy_sha256": POLICY_SHA, "radar_sha256": RADAR_SHA,
                     "reward_actions": rows},
            "primary_pair": [a, b], "candidate_actions": candidates}


def sample_cases(records, count, *, smoke=False):
    # One disagreement per historical run. Index is assigned by the precommitted hash order.
    out, used = [], set()
    for rec in sorted(records, key=lambda x: x["index"]):
        case = rec.get("case")
        if case and case["reset_int"] not in used and len(out) < count:
            # Never reuse pilot rollout worlds in the complete panel, even when
            # the very same locator happens to be selected in both.
            case = dict(case)
            case["case_num"] = (240_000 if smoke else 250_000) + rec["index"]
            case["meta"] = {**case.get("meta", {}), "panel": "smoke" if smoke else "full"}
            out.append(case)
            used.add(case["reset_int"])
    return out


def assess(index, key, frame, policy, vocab, radar, server, S):
    rows = decode(frame, vocab, S)
    raw, _ = server.extract_public_state(frame, vocab)
    deck_size = sum(c[3] for c in raw["deck"])
    check(deck_size and deck_size == frame.table(S.Table.SEATS)[0, S.SeatCol.DECK_COUNT], "deck_scope")
    context = {k: raw[k] for k in ("act_name", "act_index", "act_floor", "total_floor", "hp",
                                   "max_hp", "gold", "potions")}
    context.update(n_deck=deck_size, n_relics=len(raw["relics"]))
    state = server.resolve_analysis_state(raw)
    with server.prediction_frame():
        _, edits = server.describe_actions_and_virtual_states(frame, state, vocab, radar, lang="en")
        estimates = radar.evaluate_counterfactuals(state, edits, lang="en")
    reason, roles = choose(rows, policy, estimates)
    record = {"index": index, "status": reason, "actions": rows, "policy": policy["top_action_idx"]}
    if roles:
        case = make_case(index, key, rows, roles, context)
        ref._validate_decision(case, frame, vocab, vars(S))
        record["case"] = case
    return record


def replay_group(proc, targets, slot, radar, server, S, proto):
    """Replay every actual action once for nested prefixes from the same reset."""
    targets = sorted(targets, key=lambda x: len(x[1][1]))
    seed, longest = targets[-1][1]
    check(all(k[0] == seed and longest[:len(k[1])] == k[1] for _, k in targets), "divergent_prefix")
    wanted = {len(k[1]): (i, k) for i, k in targets}
    gid, prev = "rebuild", -1
    slot.engine.reset_game(gid)
    m = slot.engine.model
    flags = int(m.reset_flags) & ~int(S.ResetFlag.ELIDE_UNCHANGED)
    reset = proto.ResetCmd(characters=(m.vocab.id("character", ROLE),), ascension=10, seed=seed,
                           flags=flags, max_decisions=20_000)
    command = proto.encode_reset(reset)
    for step in range(len(longest) + 1):
        proc.stdin.write(command)
        proc.stdin.flush()
        blob = ref.read_pipe_msg(proc.stdout)
        f = proto.parse_frame(blob)
        check(f.is_obs and not f.elided and f.n_actions > 0, "prefix_ended")
        # Feed executed rows, not previous policy recommendations. This also updates UXGuard.
        policy = slot.infer_single(gid, blob, f, ROLE, req_id=step+1, prev_action=prev)
        check(policy and policy.get("ok") and policy["model_character"] == ROLE, "policy_failed")
        if step in wanted:
            i, key = wanted[step]
            try:
                yield assess(i, key, f, policy, m.vocab, radar, server, S)
            except Rejected as exc:
                yield {"index": i, "status": str(exc)}
        if step < len(longest):
            prev = longest[step]
            cycle = slot.engine.games[gid].cycle
            check(0 <= prev < f.n_actions and (cycle is None or prev not in cycle.active_bans), "prefix_mask")
            command = proto.encode_step(f.step_id, prev)


def worker(args):
    opts, groups = args
    server_dir = (opts.lens_root / "server").resolve()
    sys.path.insert(0, str(server_dir))
    import spirelens_server as server
    from spire import schema as S, proto
    check(Path(server.__file__).resolve().parent == server_dir, "wrong_server")
    ref.torch.set_num_threads(1)
    vocab = opts.lens_root / "vocab"
    slot = server.OptionalPolicySlot(opts.policy, vocab, device="cpu")
    radar = server.IndependentRadarEngine([opts.radar], vocab / "vocab.json", vocab / "catalog.json",
                                          device="cpu", num_threads=1)
    proc = ref.spawn_host()
    records = []
    try:
        for group in groups:
            pending = {i for i, _ in group}
            try:
                for record in replay_group(proc, group, slot, radar, server, S, proto):
                    pending.remove(record["index"])
                    records.append(record)
            except Rejected as exc:
                records.extend({"index": i, "status": str(exc)} for i in pending)
    finally:
        proc.kill()
        proc.wait()
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", type=Path, default=SHARDS)
    ap.add_argument("--lens-root", type=Path, default=Path(__file__).resolve().parents[1] / "spirelens")
    ap.add_argument("--policy", type=Path, default=ref.WEIGHTS_DEFAULT)
    ap.add_argument("--radar", type=Path, default=RADAR)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="Hash-ordered smoke subset, 0 = all 2469")
    ap.add_argument("--sample", type=int, default=32, help="Maximum independent source runs")
    ap.add_argument("--scan-only", action="store_true", help="Validate locators without starting a game host")
    args = ap.parse_args()
    if args.limit < 0 or args.workers < 1 or args.sample < 1 or (not args.scan_only and not args.out_dir):
        ap.error("Need a new --out-dir, positive workers/sample, nonnegative limit")
    keys, files = load_keys(args.shards)
    summary = {"shards": files, "source_prefixes": len(keys), "source_runs": len({k[0] for k in keys})}
    print(json.dumps(summary), flush=True)
    if args.scan_only:
        return
    check(len(keys) == 2469 and files == 250 and summary["source_runs"] == 1574, "incomplete_input")
    check(sha(args.policy) == POLICY_SHA and sha(args.radar) == RADAR_SHA, "checkpoint_mismatch")
    os.umask(0o077)
    args.out_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    grouped = defaultdict(list)
    for i, key in enumerate(keys[:args.limit or None]):
        grouped[key[0]].append((i, key))
    groups = list(grouped.values())
    n = min(args.workers, len(groups))
    if n == 1:
        records = worker((args, groups))
    else:
        with mp.get_context("spawn").Pool(n) as pool:
            records = sum(pool.map(worker, [(args, groups[i::n]) for i in range(n)]), [])
    records.sort(key=lambda rec: rec["index"])
    check([r["index"] for r in records] == list(range(sum(map(len, groups)))), "incomplete_output")
    cases = sample_cases(records, args.sample, smoke=bool(args.limit))
    counts = Counter(r["status"] for r in records)
    rebuilt = sum("actions" in r for r in records)
    summary.update(panel="smoke" if args.limit else "full",
                   attempted=len(records), rebuilt=rebuilt, rejected=len(records)-rebuilt,
                   status=dict(counts), sampled=len(cases),
                   three_arms=sum(len(c["candidate_actions"]) == 3 for c in cases),
                   arm_sizes=dict(Counter(len(c["candidate_actions"]) for c in cases)),
                   selection="train/train_extra mined prefixes, hash order, one eligible case per reset",
                   scope="current policy vs minimum modeled pick loss, legal skip as separate control",
                   policy_sha256=POLICY_SHA, radar_sha256=RADAR_SHA, host_sha256=sha(ref.HOST_EXE))
    with (args.out_dir / "rebuilt.jsonl").open("x", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({k: v for k, v in r.items() if k != "case"}, allow_nan=False) + "\n")
    for name, obj in (("summary", summary), ("cases", {"cases": cases})):
        (args.out_dir / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary), flush=True)
    if not rebuilt or (not args.limit and not cases):
        raise SystemExit("No usable replay or comparison")


if __name__ == "__main__":
    main()
