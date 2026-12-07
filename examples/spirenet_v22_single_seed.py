"""Run a single STS2 v0.114.0 seed with official SpireNet v2.2 on the fixed original host and print a structured review.

Usage example (Windows local, after building the fixed 32-table NoSL host):
  runs\\baseline-20261203\\venv\\Scripts\\python.exe -u examples\\spirenet_v22_single_seed.py ^
    --character SILENT --ascension 10 --seed X6MB8T8NLGQ5 ^
    --weights "%LOCALAPPDATA%\\SpireAdvisor\\models\\SILENT-s59r4-h18-v244774-ema.pt" ^
    --host-src runs\\spirenet-v22-host-win\\host-src ^
    --dotnet runs\\engine-deploy\\dotnet-win\\dotnet.exe ^
    --out-dir runs\\seed-replay-out
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter
from typing import Any

ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
FLAGS_V22 = 134216475
EXPECTED_GAME_SHA = "ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d"
EXPECTED_PATCHED_OBSERVER_LF_SHA = "25672b3122d2a01fac64c5a733e49a6f7d8ce34d213d0fea6f2a9df0f0630d64"

# Official SpireNet v2.2 EMA weights (verified 2026-12-05 in docs/spirenet-author-resources.md)
V22_WEIGHTS: dict[str, tuple[str, str]] = {
    "IRONCLAD": (
        "IRONCLAD-s49r4-h18-v97070-ema.pt",
        "c79ee4cafc1fa5939378eabb4855670184c4fb885fea640bbd6e367475a60222",
    ),
    "SILENT": (
        "SILENT-s59r4-h18-v244774-ema.pt",
        "a9637cc156e593df3516bb838cb0419f587d638efc31b201f68efeeb9175c96c",
    ),
    "DEFECT": (
        "DEFECT-s48d12-h15-v104813-ema.pt",
        "7ccd0b179b1835032d69410c169a5781e6501cc06481e1cb747172b28cf1225f",
    ),
    "REGENT": (
        "REGENT-s58r4-h15-v64618-ema.pt",
        "d8a02d6ed8370731739ac248924414367459fa8af1c27417aafcd4839eafd2b7",
    ),
    "NECROBINDER": (
        "NECROBINDER-s50r4-h12-v107696-ema.pt",
        "db5b4ef330d0ef63f8ec53ec2eb7ad482ee8f5698b85a9b84c4bf5827fd02b6b",
    ),
    "FOOL": (
        "FOOL-s44fr4-h15-v255133-ema.pt",
        "579f2cad5bc2076ba39a35d7050fe924ad33d67e2e74370f56037322ac9d52c0",
    ),
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def encode_seed_word(seed: str) -> int:
    s = seed.strip().upper().replace("O", "0").replace("I", "1")
    if len(s) != 12 or any(ch not in ALPHABET for ch in s):
        raise ValueError(f"Invalid 12-character STS2 seed: {seed!r}")
    x = 0
    for ch in s:
        x = x * len(ALPHABET) + ALPHABET.index(ch)
    return x


def decode_seed_word(x: int) -> str:
    chars = []
    for _ in range(12):
        chars.append(ALPHABET[x % len(ALPHABET)])
        x //= len(ALPHABET)
    return "".join(reversed(chars))


def fmt_card(c: Any) -> str:
    if isinstance(c, list) and len(c) >= 2:
        return f"{c[0]}+{c[1]}" if int(c[1]) > 0 else str(c[0])
    return str(c)


def fmt_action(a: Any, pub: dict[str, Any] | None = None) -> str:
    if a is None:
        return "<unprojected>"
    if not isinstance(a, list) or not a:
        return str(a)
    kind = a[0]
    if kind == "play" and pub and "hand" in pub:
        idx = a[1]
        hand = pub["hand"]
        card_str = fmt_card(hand[idx]) if 0 <= idx < len(hand) else f"hand[{idx}]"
        tgt = ""
        if a[2] == "enemy" and "enemies" in pub:
            ep = a[3]
            ename = pub["enemies"][ep][0] if 0 <= ep < len(pub["enemies"]) else f"enemy[{ep}]"
            tgt = f" -> {ename}"
        elif a[2] == "ally":
            tgt = f" -> ally[{a[3]}]"
        return f"PLAY {card_str}{tgt}"
    if kind == "potion" and pub and "potions" in pub:
        slot = a[1]
        pots = pub["potions"]
        pname = pots[slot] if 0 <= slot < len(pots) else f"pot[{slot}]"
        tgt = ""
        if a[2] == "enemy" and "enemies" in pub:
            ep = a[3]
            ename = pub["enemies"][ep][0] if 0 <= ep < len(pub["enemies"]) else f"enemy[{ep}]"
            tgt = f" -> {ename}"
        return f"USE_POTION {pname}{tgt}"
    if kind == "pick":
        return f"PICK {fmt_card(a[1:])}"
    if kind == "buy":
        return f"BUY {a[1]}:{a[2]} ({a[3]}g)"
    if kind == "map":
        return f"MAP({a[1]},{a[2]})"
    if kind == "event":
        return f"EVENT_OPT {a[1]}"
    if kind == "event_relic":
        return f"EVENT_RELIC {a[1]}"
    if kind == "event_potion":
        return f"EVENT_POTION {a[1:]}"
    if kind == "rest":
        return f"REST {a[1]}"
    if kind == "treasure":
        return f"TREASURE {a[1]}"
    if kind == "claim":
        ref, amt = a[2], a[3]
        return f"CLAIM {a[1]}:{ref[0]}={ref[1]}" if ref else f"CLAIM {a[1]}({amt})"
    if kind in ("select", "select_group"):
        return f"{kind.upper()} {a[1:]}"
    return " ".join(str(x) for x in a)


def verify_host_and_weights(
    host_src: Path,
    weights: Path,
    character: str,
    allow_custom_weights: bool,
) -> dict[str, str]:
    weights_sha = sha256_file(weights)
    if not allow_custom_weights:
        _, expected_sha = V22_WEIGHTS[character]
        if weights_sha != expected_sha:
            raise ValueError(
                f"Weights SHA mismatch for {character}: got {weights_sha}, expected {expected_sha} "
                f"(pass --allow-custom-weights to bypass)"
            )
    game_sha = sha256_file(host_src / "host/game/sts2.dll")
    if game_sha != EXPECTED_GAME_SHA:
        raise ValueError(f"sts2.dll SHA mismatch: {game_sha} != {EXPECTED_GAME_SHA}")
    obs_patch_sha = sha256_lf(host_src / "host/SpireHost.Driver/DrawPileKnowledgePatches.cs")
    if obs_patch_sha != EXPECTED_PATCHED_OBSERVER_LF_SHA:
        raise ValueError(
            f"DrawPileKnowledgePatches.cs LF SHA mismatch: {obs_patch_sha} != {EXPECTED_PATCHED_OBSERVER_LF_SHA}. "
            "Rebuild from pristine template with examples/sts2_lockstep/followups/prepare_spirenet_transform_observer.py --advisor ..."
        )
    audit_dir = host_src / "host/out/nosl-audit"
    for name in ("encoder-audit.json", "observation-leak-test.json", f"observation-flags-{FLAGS_V22}.json"):
        rep = json.loads((audit_dir / name).read_text(encoding="utf-8-sig"))
        if rep.get("ok") is not True:
            raise ValueError(f"Host audit failed: {audit_dir / name}")
    profile = host_src.parent / "veteran-profile.json"
    expected_profile_sha = (audit_dir / "veteran-profile.sha256").read_text(encoding="utf-8").strip()
    if sha256_file(profile) != expected_profile_sha:
        raise ValueError(f"veteran-profile.json hash mismatch at {profile}")
    return {
        "weights_sha256": weights_sha,
        "sts2_dll_sha256": game_sha,
        "observer_patch_lf_sha256": obs_patch_sha,
        "veteran_profile_sha256": expected_profile_sha,
        "profile_path": str(profile),
    }


def summarize_trace(trace_path: Path) -> None:
    rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    decisions = [r for r in rows if r["type"] == "decision"]
    terminal = next((r for r in rows if r["type"] == "terminal"), None)

    act_maps: dict[int, dict[tuple[int, int], str]] = {}
    for d in decisions:
        pub = d.get("public") or {}
        if d.get("screen") == "map" and "map" in pub:
            act_maps[d["act"]] = {(n[0], n[1]): n[2] for n in pub["map"]}

    combats: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for d in decisions:
        if d["in_combat"]:
            key = (d["act"], d["floor"], d["combats_won"])
            pub = d.get("public") or {}
            if cur is None or cur["key"] != key:
                if cur is not None:
                    combats.append(cur)
                cur = {
                    "key": key,
                    "act": d["act"],
                    "floor": d["floor"],
                    "enemies": [e[0] for e in pub.get("enemies", [])],
                    "start_hp": d["hp"],
                    "start_pwin": d["pwin"],
                    "min_pwin": d["pwin"],
                    "end_pwin": d["pwin"],
                    "end_hp": d["hp"],
                    "next_hp": None,
                    "next_pwin": None,
                    "max_turn": pub.get("turn", 1),
                    "steps": 0,
                    "potions": [],
                }
            cur["steps"] += 1
            cur["max_turn"] = max(cur["max_turn"], pub.get("turn", 1))
            cur["min_pwin"] = min(cur["min_pwin"], d["pwin"])
            cur["end_pwin"] = d["pwin"]
            cur["end_hp"] = d["hp"]
            ca = d.get("chosen_action")
            if isinstance(ca, list) and ca and ca[0] == "potion":
                slot = ca[1]
                pots = pub.get("potions", [])
                pname = pots[slot] if 0 <= slot < len(pots) else f"slot{slot}"
                cur["potions"].append((pub.get("turn", 0), pname))
        elif cur is not None:
            cur["next_hp"] = d["hp"]
            cur["next_pwin"] = d["pwin"]
            combats.append(cur)
            cur = None
    if cur is not None:
        if terminal is not None:
            cur["next_hp"] = terminal["hp"]
        combats.append(cur)

    comb_dec = [d for d in decisions if d["in_combat"]]
    hi_comb = [d for d in comb_dec if d["pwin"] >= 0.90 and d["n_actions"] > 1]
    mean_ent = statistics.mean(d["entropy_norm"] for d in hi_comb) if hi_comb else None

    print("\n=== RUN SUMMARY ===")
    if terminal is not None:
        pre_term_hp = decisions[-1]["hp"] if decisions else terminal["hp"]
        pre_term_max = decisions[-1]["max_hp"] if decisions else terminal["max_hp"]
        print(
            f"Outcome={terminal['outcome']} ({terminal['terminal_reason']}) | "
            f"Act {terminal['act']} F{terminal['floor']} | CombatsWon={terminal['combats_won']} | "
            f"Pre-terminal HP={pre_term_hp}/{pre_term_max} | Gold={terminal['gold']} | "
            f"Decisions={len(decisions)} (combat={len(comb_dec)}, macro={len(decisions)-len(comb_dec)}) | "
            f"HiPwinNormEntropy={f'{mean_ent:.4f}' if mean_ent is not None else 'n/a'}"
        )

    print("\n=== COMBATS ===")
    net_loss = 0
    pot_count = 0
    for idx, c in enumerate(combats, 1):
        after_hp = c["next_hp"] if c["next_hp"] is not None else c["end_hp"]
        delta = after_hp - c["start_hp"]
        if delta < 0:
            net_loss += -delta
        pot_count += len(c["potions"])
        pots_s = ", ".join(f"T{t}:{p}" for t, p in c["potions"]) if c["potions"] else "-"
        print(
            f"#{idx:02d} A{c['act']} F{c['floor']:02d} | {', '.join(c['enemies'])} | "
            f"T={c['max_turn']} steps={c['steps']} | HP {c['start_hp']}->{after_hp} ({delta:+d}) | "
            f"P {c['start_pwin']:.3f}->min {c['min_pwin']:.3f}->{c['next_pwin'] or c['end_pwin']:.3f} | pots: {pots_s}"
        )
    print(f"Total combats={len(combats)}, net HP loss={net_loss}, combat potions used={pot_count}")

    print("\n=== MACRO DECISIONS ===")
    for d in decisions:
        if d["in_combat"]:
            continue
        pub = d.get("public") or {}
        scr = d.get("screen") or d["kind"]
        extra = ""
        if scr == "map":
            ca = d.get("chosen_action")
            if isinstance(ca, list) and ca and ca[0] == "map":
                extra = f" -> {act_maps.get(d['act'], {}).get((ca[1], ca[2]), '?')}"
            alts = [
                f"({t['action'][1]},{t['action'][2]}):{act_maps.get(d['act'], {}).get((t['action'][1], t['action'][2]), '?')} {t['prob']:.1%}"
                for t in d["top_actions"][:4]
                if isinstance(t["action"], list) and t["action"] and t["action"][0] == "map"
            ]
            if alts:
                extra += f" | opts: [{', '.join(alts)}]"
        else:
            if scr == "event":
                extra = f" event={pub.get('event')}"
            if d["n_actions"] > 1:
                alts = [f"{fmt_action(t['action'], pub)} ({t['prob']:.1%})" for t in d["top_actions"][:4]]
                extra += f" | opts: [{', '.join(alts)}]"
        print(
            f"seq={d['seq']:04d} A{d['act']} F{d['floor']:02d} [{scr:11s}] "
            f"HP={d['hp']:2d}/{d['max_hp']:2d} G={d['gold']:3d} P={d['pwin']:.3f} | "
            f"{fmt_action(d['chosen_action'], pub)} ({d['chosen_prob']:.1%}){extra}"
        )

    print("\n=== CLOSE MACRO DECISIONS (chosen_prob < 0.75) ===")
    close = sorted(
        (d for d in decisions if not d["in_combat"] and d["n_actions"] > 1 and d["chosen_prob"] < 0.75),
        key=lambda x: x["chosen_prob"],
    )
    for d in close[:12]:
        pub = d.get("public") or {}
        alts = " vs ".join(f"{fmt_action(t['action'], pub)} ({t['prob']:.1%})" for t in d["top_actions"][:4])
        print(f"seq={d['seq']:04d} A{d['act']} F{d['floor']:02d} [{d['screen']}] HP={d['hp']}/{d['max_hp']} G={d['gold']} | {alts}")

    if terminal is not None:
        print("\n=== FINAL DECK / RELICS / POTIONS ===")
        final_deck = terminal.get("deck") or []
        if not final_deck:
            for d in reversed(decisions):
                pub = d.get("public") or {}
                if pub.get("deck"):
                    final_deck = pub["deck"]
                    break
        counts = Counter(fmt_card(c) for c in final_deck)
        print("Deck:", len(final_deck), "cards:", ", ".join(f"{k}x{v}" if v > 1 else k for k, v in sorted(counts.items())))
        print("Relics:", ", ".join(terminal.get("relics", [])))
        print("Potions:", terminal.get("potions", []))


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--character", type=str.upper, choices=sorted(V22_WEIGHTS), default="IRONCLAD")
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--seed", type=str, required=True, help="12-character STS2 game seed")
    ap.add_argument("--weights", type=Path, help="Path to SpireNet v2.2 EMA .pt file (default: %%LOCALAPPDATA%%/SpireAdvisor/models/<char>.pt)")
    ap.add_argument("--allow-custom-weights", action="store_true", help="Skip official v2.2 SHA-256 check")
    ap.add_argument("--host-src", type=Path, default=repo / "runs/spirenet-v22-host-win/host-src")
    ap.add_argument("--dotnet", type=Path, default=repo / "runs/engine-deploy/dotnet-win/dotnet.exe")
    ap.add_argument("--device", choices=("cuda", "cpu", "auto"), default="auto")
    ap.add_argument("--max-decisions", type=int, default=20000)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--no-summary", action="store_true")
    args = ap.parse_args()

    if args.weights is None:
        default_name = V22_WEIGHTS[args.character][0]
        local_app = os.environ.get("LOCALAPPDATA", "")
        args.weights = Path(local_app) / "SpireAdvisor/models" / default_name

    host_src = args.host_src.resolve(strict=True)
    weights = args.weights.resolve(strict=True)
    dotnet = args.dotnet.resolve(strict=True)

    pins = verify_host_and_weights(host_src, weights, args.character, args.allow_custom_weights)
    seed_clean = args.seed.strip().upper().replace("O", "0").replace("I", "1")
    seed_word = encode_seed_word(seed_clean)
    assert decode_seed_word(seed_word) == seed_clean

    # Import SpireAdvisor v1.7.4/v2.2 inference stack first, and import sts2_lockstep as a package
    # so sts2_lockstep.original_frame uses relative `.protocol` instead of colliding with spirecombat/server/protocol.py.
    sys.path.insert(0, str(repo / "spirecombat/server"))
    sys.path.append(str(repo / "examples"))

    from infer import AdvisorEngine, load_model, resolve_device
    from spire import proto, schema
    from sts2_lockstep.original_frame import project

    t0 = perf_counter()
    model = load_model(
        weights,
        device=resolve_device(args.device),
        weights="ema",
        rules_mode="free",
        vocab_dir=repo / "spirecombat/vocab",
    )
    load_s = perf_counter() - t0
    if model.effective_character != args.character:
        raise ValueError(f"Model character {model.effective_character} != {args.character}")
    if int(model.reset_flags) != FLAGS_V22 or int(model.expected_n_tables) != 32:
        raise ValueError(f"Unexpected v2.2 contract: flags={model.reset_flags} tables={model.expected_n_tables}")

    engine = AdvisorEngine.from_loaded_model(
        model,
        ux_guard=False,
        allow_auto_switch=False,
        selected_adapter="none",
    )
    engine.reset_game("single_seed")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{seed_clean}_{args.character}_A{args.ascension}"
    trace_path = out_dir / f"{stem}_trace.jsonl"
    stderr_path = out_dir / f"{stem}_host.stderr.log"
    summary_path = out_dir / f"{stem}_summary.json"

    char_id = model.vocab.id("character", args.character)
    reset_cmd = proto.ResetCmd(
        (char_id,),
        args.ascension,
        seed_word,
        flags=FLAGS_V22,
        max_decisions=args.max_decisions,
    )

    host_bin = host_src / "host/out/bin/SpireHost/release"
    env = dict(os.environ)
    env["SPIREHOST_GAME_DIR"] = str(host_src / "host/game")
    env["STS2_NOSL_VETERAN_PROFILE"] = pins["profile_path"]
    env["DOTNET_EnableCrashReport"] = "0"
    env.pop("STS2_NOSL_EXPORT_PROFILE", None)

    print(
        f"[init] model={model.ckpt_path.name} v{model.version} char={args.character} A{args.ascension} "
        f"device={model.device} load_s={load_s:.2f} seed={seed_clean} (word={seed_word})",
        flush=True,
    )

    t_run0 = perf_counter()
    host_wait_s = infer_total_s = encode_ms_sum = infer_ms_sum = 0.0
    projection_errors: list[dict[str, Any]] = []
    previous_action = -1
    message = proto.encode_reset(reset_cmd)
    terminal_info: dict[str, Any] | None = None

    with stderr_path.open("wb") as errf, trace_path.open("w", encoding="utf-8") as trf:
        proc = subprocess.Popen(
            [str(dotnet), str(host_bin / "SpireHost.dll"), "--serve"],
            cwd=str(host_bin),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errf,
        )
        assert proc.stdin is not None and proc.stdout is not None
        try:
            for seq in range(args.max_decisions + 1):
                th0 = perf_counter()
                proto.write_message(proc.stdin, message)
                payload = proto.read_message(proc.stdout)
                host_wait_s += perf_counter() - th0
                if payload is None:
                    raise EOFError(f"Host closed stream at step {seq}")

                frame = proto.parse_frame(payload, verify_hashes=True)
                if frame.is_error:
                    raise RuntimeError(f"Host ERROR frame at step {seq}: code={int(frame.gvals[schema.G.ERROR_CODE])}")
                if frame.step_id != seq or frame.hd_rows >= 0 or int(frame.header[schema.H.N_TABLES]) != 32:
                    raise RuntimeError(f"Frame contract violation at step {seq}")
                if frame.vocab_hash != model.vocab.hash or frame.catalog_hash != model.catalog.hash:
                    raise RuntimeError("Vocab/Catalog hash mismatch between host and model")

                seat = frame.table(schema.Table.SEATS)[0]
                if int(seat[schema.SeatCol.CHARACTER_ID]) != char_id or int(frame.gvals[schema.G.ASCENSION]) != args.ascension:
                    raise RuntimeError("Character or ascension mismatch in frame")

                try:
                    proj = project(frame, model.vocab)
                except Exception as exc:
                    projection_errors.append({"seq": seq, "error": f"{type(exc).__name__}: {exc}"})
                    proj = None

                if frame.is_terminal:
                    reason = schema.TerminalReason(int(frame.gvals[schema.G.TERMINAL_REASON]))
                    outcome = {schema.TerminalReason.WIN: "win", schema.TerminalReason.DEATH: "loss"}.get(
                        reason, f"interrupted:{reason.name}"
                    )
                    deck = []
                    for r in frame.table(schema.Table.CARDS):
                        if int(r[schema.CardCol.ZONE]) == schema.Zone.DECK:
                            deck.extend(
                                [[model.vocab.name("card", int(r[schema.CardCol.CARD_ID])), int(r[schema.CardCol.UPGRADE_LEVEL])]]
                                * int(r[schema.CardCol.COUNT])
                            )
                    relics = [
                        model.vocab.name("relic", int(r[schema.RelicCol.RELIC_ID]))
                        for r in sorted(
                            (r for r in frame.table(schema.Table.RELICS) if int(r[schema.RelicCol.ZONE]) == schema.ItemZone.OWNED),
                            key=lambda r: int(r[schema.RelicCol.POS]),
                        )
                    ]
                    potions = [None] * int(seat[schema.SeatCol.POTION_SLOTS])
                    for r in frame.table(schema.Table.POTIONS):
                        if int(r[schema.PotionCol.ZONE]) == schema.ItemZone.OWNED:
                            potions[int(r[schema.PotionCol.SLOT])] = model.vocab.name("potion", int(r[schema.PotionCol.POTION_ID]))

                    terminal_info = {
                        "type": "terminal",
                        "seq": seq,
                        "outcome": outcome,
                        "terminal_reason": reason.name,
                        "act": int(frame.gvals[schema.G.ACT_INDEX]) + 1,
                        "floor": int(frame.gvals[schema.G.TOTAL_FLOOR]),
                        "combats_won": int(frame.gvals[schema.G.COMBATS_WON]),
                        "hp": int(seat[schema.SeatCol.HP]),
                        "max_hp": int(seat[schema.SeatCol.MAX_HP]),
                        "gold": int(seat[schema.SeatCol.GOLD]),
                        "deck": sorted(deck),
                        "relics": relics,
                        "potions": potions,
                        "proj": proj,
                    }
                    trf.write(json.dumps(terminal_info, ensure_ascii=False) + "\n")
                    break

                ti0 = perf_counter()
                resp = engine.infer(req_id=seq, game="single_seed", frame_bytes=bytes(payload), prev_action=previous_action)
                infer_total_s += perf_counter() - ti0
                if not resp.get("ok") or resp.get("character_mismatch") or int(resp.get("reset_flags", -1)) != FLAGS_V22:
                    raise RuntimeError(f"Invalid infer response at step {seq}")
                if resp["actions"][0]["banned"]:
                    raise RuntimeError(f"Top recommended action is banned at step {seq}")

                chosen_row = int(resp["actions"][0]["row"])
                if not (0 <= chosen_row < frame.n_actions):
                    raise RuntimeError(f"Chosen row {chosen_row} out of range")
                encode_ms_sum += float(resp["encode_ms"])
                infer_ms_sum += float(resp["infer_ms"])

                act_keys = proj["actions"] if proj is not None else None
                top_actions = [
                    {
                        "row": int(item["row"]),
                        "action": act_keys[int(item["row"])] if act_keys is not None and int(item["row"]) < len(act_keys) else None,
                        "prob": round(float(item["prob"]), 6),
                        "logit": round(float(item["logit"]), 4),
                        "delta_logit": round(float(item["delta_logit"]), 4),
                        "banned": bool(item["banned"]),
                    }
                    for item in resp["actions"][:6]
                ]

                rec = {
                    "type": "decision",
                    "seq": seq,
                    "act": int(frame.gvals[schema.G.ACT_INDEX]) + 1,
                    "floor": int(frame.gvals[schema.G.TOTAL_FLOOR]),
                    "in_combat": bool(frame.gvals[schema.G.IN_COMBAT]),
                    "combats_won": int(frame.gvals[schema.G.COMBATS_WON]),
                    "kind": schema.Kind(int(frame.gvals[schema.G.KIND])).name,
                    "screen": proj["screen"] if proj is not None else None,
                    "hp": int(seat[schema.SeatCol.HP]),
                    "max_hp": int(seat[schema.SeatCol.MAX_HP]),
                    "gold": int(seat[schema.SeatCol.GOLD]),
                    "pwin": round(float(resp["pwin"]), 6),
                    "value": round(float(resp["value"]), 6),
                    "hp_pred": round(float(resp["hp_pred"]), 4) if resp.get("hp_pred") is not None else None,
                    "floors_pred": round(float(resp["floors_pred"]), 4) if resp.get("floors_pred") is not None else None,
                    "entropy": round(float(resp["entropy"]), 6),
                    "entropy_norm": round(float(resp["entropy_norm"]), 6),
                    "n_actions": int(frame.n_actions),
                    "chosen_row": chosen_row,
                    "chosen_action": act_keys[chosen_row] if act_keys is not None else None,
                    "chosen_prob": round(float(resp["actions"][0]["prob"]), 6),
                    "top_actions": top_actions,
                    "public": proj["public"] if proj is not None else None,
                }
                trf.write(json.dumps(rec, ensure_ascii=False) + "\n")

                previous_action = chosen_row
                message = proto.encode_step(seq, chosen_row)

            try:
                proto.write_message(proc.stdin, proto.encode_quit())
            except Exception:
                pass
        finally:
            for stream in (proc.stdin, proc.stdout):
                try:
                    stream.close()
                except Exception:
                    pass
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
                proc.wait()

    wall_s = perf_counter() - t_run0
    summary = {
        "seed": seed_clean,
        "seed_word": seed_word,
        "character": args.character,
        "ascension": args.ascension,
        "model_file": model.ckpt_path.name,
        "model_version": model.version,
        "weights_sha256": pins["weights_sha256"],
        "sts2_dll_sha256": pins["sts2_dll_sha256"],
        "observer_patch_lf_sha256": pins["observer_patch_lf_sha256"],
        "veteran_profile_sha256": pins["veteran_profile_sha256"],
        "reset_flags": FLAGS_V22,
        "rules_mode": "free",
        "ux_guard": False,
        "device": str(model.device),
        "load_s": round(load_s, 3),
        "wall_s": round(wall_s, 3),
        "host_wait_s": round(host_wait_s, 3),
        "infer_total_s": round(infer_total_s, 3),
        "encode_ms_sum": round(encode_ms_sum, 2),
        "infer_ms_sum": round(infer_ms_sum, 2),
        "projection_error_count": len(projection_errors),
        "projection_errors": projection_errors[:10],
        "terminal": terminal_info,
        "trace_path": str(trace_path),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[done] outcome={terminal_info['outcome'] if terminal_info else 'none'} "
        f"act={terminal_info['act'] if terminal_info else '?'} floor={terminal_info['floor'] if terminal_info else '?'} "
        f"decisions={terminal_info['seq'] if terminal_info else '?'} wall_s={wall_s:.2f} "
        f"proj_errs={len(projection_errors)}",
        flush=True,
    )
    if not args.no_summary:
        summarize_trace(trace_path)


if __name__ == "__main__":
    main()
