#!/usr/bin/env python3
"""Offline Community Controversy Adjudication Lab (Direction 7).

Ingests exported SpireLens case JSONs, controversy bookmarks, or bundled sample frames
(`.json` / `.json.gz`), executes:
  1. Frozen Slot-1 SpireNet policy inference (exact probs & raw logit gaps),
  2. Unified schema-validated Counterfactual Ablation (`ablation_engine.py`),
  3. Independent Slot-2 RadarNet 36-encounter risk diagnostic (with no-potion contrast),
and emits a standardized, transparent Markdown controversy report suitable for community
discussion, separating verified policy-ablation facts, short-term RadarNet risk estimates,
and full-run CRN referee boundaries.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = ROOT / "server"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import torch

from ablation_engine import run_combat_ablation, run_screen_ablation
from frame_extractor import describe_actions_and_virtual_states, extract_public_state, resolve_analysis_state
from radar_engine import IndependentRadarEngine
from spire.proto import parse_frame
from spire.schema import G, Kind
from spire.vocab import Vocab
from spirelens_server import ALL_CHARACTERS, OptionalPolicySlot


def discover_radar_ckpts(weights_dir: Path) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {}
    if not weights_dir.is_dir():
        return found
    for ch in ALL_CHARACTERS:
        for cand_name in (
            f"RadarNet_v21_{ch}.pt",
            f"RadarNet_v21_{ch}_best.pt",
            f"RadarNet_v20_{ch}.pt",
            f"RadarNet_v20_{ch}_best.pt",
        ):
            p = weights_dir / cand_name
            if p.is_file():
                found[ch] = [p]
                break
    return found


def load_input_cases(input_path: Path, screen_filter: str = "ALL") -> list[dict[str, Any]]:
    """Load one or more frames from a bookmark/case JSON or sample bundle JSON(.gz)."""
    if input_path.suffix == ".gz":
        with gzip.open(input_path, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
    else:
        data = json.loads(input_path.read_text(encoding="utf-8"))

    cases: list[dict[str, Any]] = []
    if isinstance(data, dict) and (data.get("frame_b64") or data.get("raw_b64")):
        cases.append({
            "name": str(data.get("screen_kind") or data.get("kind") or input_path.stem),
            "raw_bytes": base64.b64decode(data.get("frame_b64") or data["raw_b64"]),
            "note": str(data.get("note") or ""),
            "action_labels": data.get("action_labels"),
        })
    elif isinstance(data, dict):
        for k, v in data.items():
            if isinstance(v, dict) and (v.get("frame_b64") or v.get("raw_b64")):
                cases.append({
                    "name": str(k),
                    "raw_bytes": base64.b64decode(v.get("frame_b64") or v["raw_b64"]),
                    "note": str(v.get("note") or ""),
                    "action_labels": v.get("action_labels"),
                })
    elif isinstance(data, list):
        for i, v in enumerate(data):
            if isinstance(v, dict) and (v.get("frame_b64") or v.get("raw_b64")):
                cases.append({
                    "name": str(v.get("screen_kind") or v.get("kind") or f"case_{i}"),
                    "raw_bytes": base64.b64decode(v.get("frame_b64") or v["raw_b64"]),
                    "note": str(v.get("note") or ""),
                    "action_labels": v.get("action_labels"),
                })

    sf = (screen_filter or "ALL").upper()
    if sf != "ALL":
        cases = [c for c in cases if c["name"].upper() == sf]
    return cases


def analyze_case(
    case: dict[str, Any],
    *,
    vocab: Vocab,
    vocab_dir: Path,
    slot: OptionalPolicySlot | None,
    radar_engines: dict[str, IndependentRadarEngine],
    char_ckpts: dict[str, list[Path]],
    lang: str = "zh",
    time_limit: float = 15.0,
) -> dict[str, Any]:
    raw_bytes = case["raw_bytes"]
    frame = parse_frame(raw_bytes, verify_hashes=True)
    kind_val = int(frame.kind)
    kind_name = Kind(kind_val).name
    raw_state, _ = extract_public_state(frame, vocab)
    state = resolve_analysis_state(raw_state)
    ch = str(state.get("character") or "IRONCLAD").upper()

    if ch not in radar_engines:
        ckpts = char_ckpts.get(ch) or next(iter(char_ckpts.values()))
        radar_engines[ch] = IndependentRadarEngine(
            ckpt_paths=ckpts,
            vocab_json=vocab_dir / "vocab.json",
            catalog_json=vocab_dir / "catalog.json",
            loc_json=vocab_dir / "fair-localization-eng.json",
            device="cpu",
        )
    radar_eng = radar_engines[ch]

    action_labels, _ = describe_actions_and_virtual_states(
        frame, state, vocab, radar_eng, lang=lang
    )
    if case.get("action_labels") and len(case["action_labels"]) == len(action_labels):
        action_labels = list(case["action_labels"])

    radar_out = radar_eng.evaluate_radar(state, lang=lang)
    pol_res = None
    ablation = None
    if slot is not None:
        gid = f"lab_{case['name']}"
        slot.reset_game(gid)
        pol_res = slot.infer_single(gid, raw_bytes, frame, ch)
        if pol_res and pol_res.get("ok"):
            if kind_val == int(Kind.COMBAT):
                ablation = run_combat_ablation(
                    slot,
                    gid,
                    raw_bytes,
                    pol_res,
                    action_labels,
                    relic_label_fn=lambda rid: radar_eng.relic_label(rid, lang=lang),
                    lang=lang,
                    time_limit=time_limit,
                )
            else:
                ablation = run_screen_ablation(
                    kind_val,
                    slot,
                    gid,
                    raw_bytes,
                    pol_res,
                    action_labels,
                    vocab_dir=vocab_dir,
                    card_label_fn=lambda cid, level=0: radar_eng.card_label(cid, level, lang=lang),
                    relic_label_fn=lambda rid: radar_eng.relic_label(rid, lang=lang),
                    potion_label_fn=lambda pid: radar_eng.potion_label(pid, lang=lang),
                    enc_label_fn=lambda eid: radar_eng.enc_label(eid, lang=lang),
                    lang=lang,
                    time_limit=time_limit,
                )

    top_candidates = []
    if pol_res and pol_res.get("ok"):
        for a in (pol_res.get("actions") or [])[:5]:
            r = int(a["row"])
            top_candidates.append({
                "action_idx": r,
                "label": action_labels[r] if r < len(action_labels) else f"#{r}",
                "prob": round(float(a["prob"]), 4),
                "logit": round(float(a["logit"]), 4),
                "banned": bool(a.get("banned")),
            })

    return {
        "name": case["name"],
        "note": case.get("note", ""),
        "screen_kind": kind_name,
        "character": ch,
        "floor": int(state.get("total_floor", state.get("floor", 0))),
        "act": str(state.get("act_name") or state.get("act") or ""),
        "hp": int(state.get("hp", 0)),
        "max_hp": int(state.get("max_hp", 80)),
        "gold": int(state.get("gold", 0)),
        "potions": list(state.get("potions") or []),
        "deck_size": int(radar_out["deck_mechanics"]["deck_size"]),
        "policy_model": str(pol_res.get("model_file", "")) if pol_res else "",
        "policy_top_candidates": top_candidates,
        "ablation": ablation,
        "radar_version": ", ".join(m["version"] for m in radar_eng.ckpt_meta),
        "radar_player_summary": radar_out.get("player_summary"),
        "radar_elites": radar_out.get("elites", []),
        "radar_bosses": radar_out.get("bosses", []),
    }


def render_controversy_markdown(results: list[dict[str, Any]], *, source_label: str = "") -> str:
    lines: list[str] = [
        "# SpireLens 社区争议裁决实验报告",
        "",
        f"- **数据来源**：`{source_label}`（共分析 **{len(results)}** 个局面）",
        "- **口径说明**　已验证的消融只支持实际复算的点。独立雷达短线风险体检按自然用药估计。整局胜率需要另做同种子 CRN 对照。",
        "",
    ]
    for r in results:
        lines.append(f"## 局面：{r['name']}（{r['character']} · {r['act']} 第 {r['floor']} 层 · {r['screen_kind']}）")
        if r.get("note"):
            lines.append(f"> 玩家备注：{r['note']}")
        pots_s = ", ".join(r["potions"]) if r["potions"] else "空（0 瓶）"
        lines.append(
            f"- **公开局面**：HP `{r['hp']}/{r['max_hp']}`｜金币 `{r['gold']}G`｜卡组 `{r['deck_size']} 张`｜药水 `{pots_s}`"
        )
        if r["policy_model"]:
            lines.append(f"- **冻结主策略**：`{r['policy_model']}`")
        lines.append("")

        lines.append("### 1. 策略排序（原始概率与 Pre-Mask Logit）")
        if r["policy_top_candidates"]:
            lines.append("| 排名 | 动作 | 概率 | Raw Logit | 规则禁用 |")
            lines.append("|---:|---|---:|---:|---|")
            for rank, c in enumerate(r["policy_top_candidates"], 1):
                lines.append(
                    f"| {rank} | {c['label']} | {c['prob']*100:.1f}% | {c['logit']:+.3f} | {'是' if c['banned'] else '否'} |"
                )
        else:
            lines.append("- 未挂载主策略（纯教练模式）。")
        lines.append("")

        lines.append("### 2. 全自动反事实消融结论（已验证重放）")
        abl = r.get("ablation")
        if isinstance(abl, dict) and abl.get("status") == "verified":
            lines.append(
                f"- **判定类型**：`{abl['verdict_kind']}`（前向次数 `{abl['n_forwards']}`，耗时 `{abl['elapsed_ms']:.0f} ms`，"
                f"基线重放最大概率误差 `{abl['baseline']['replay_max_prob_err']}`）"
            )
            for b in abl.get("bullets") or []:
                lines.append(f"- {b}")
            closers = abl.get("strongest_closers") or []
            if closers and abl["verdict_kind"] != "no_flip_observed":
                top_c = closers[0]
                net_s = f"（净效应 {top_c['delta_net']:+.2f}）" if top_c.get("delta_net") is not None else ""
                lines.append(f"- 次级拉近因素（未翻选）：{top_c['label']}（Δlogit `{top_c['delta_d_a_b']:+.2f}`{net_s}）")
        else:
            reason = abl.get("reason", "not_run") if isinstance(abl, dict) else "not_run"
            lines.append(f"- 未执行或不可用（`{reason}`）。")
        lines.append("")

        lines.append(f"### 3. 独立雷达短线风险体检（{r.get('radar_version') or '版本未记录'}）")
        ps = r.get("radar_player_summary") or {}
        if ps:
            te = ps.get("top_elite") or {}
            pb = ps.get("primary_boss") or {}
            lines.append(
                f"- **口径**：{ps.get('reference_scope', '')}｜"
                f"最危险精英 `{te.get('display_name', '')}` 暴毙 `{float(te.get('p_death', 0))*100:.1f}%`（空药带开局 `{float(te.get('nopot_p_death', 0))*100:.1f}%`）｜"
                f"本幕 Boss `{pb.get('display_name', '')}` 暴毙 `{float(pb.get('p_death', 0))*100:.1f}%` / 均掉 `{float(pb.get('surv_mean_hp', 0)):.1f}` / p90 `{float(pb.get('surv_p90_hp') or 0):.1f}`"
            )
        rows = (r.get("radar_elites") or []) + (r.get("radar_bosses") or [])
        if rows:
            lines.append("")
            lines.append("| 对手 | 暴毙率 | 幸存均掉血 | 生还 p90 掉血 | 预期交药 | 空药带暴毙率 | 暴毙率差（自然减空药带） |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for row in rows[:6]:
                np_d = row.get("nopot_p_death")
                np_s = f"{np_d*100:.1f}%" if np_d is not None else "—"
                sv = row.get("potion_save_death")
                sv_s = f"{-sv*100:+.1f}pp" if sv is not None else "—"
                mp = float(row.get("mean_pots") or 0.0)
                p90 = float(row.get("surv_p90_hp") or 0.0)
                lines.append(
                    f"| {row['display_name']} | {row['p_death']*100:.1f}% | {row['surv_mean_hp']:.1f} | "
                    f"{p90:.1f} | {mp:.2f} | {np_s} | {sv_s} |"
                )
        lines.append("")
        lines.append("---")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SpireLens Community Controversy Adjudication Lab")
    ap.add_argument("--input", required=True, help="Path to exported case/bookmark .json or sample frames .json.gz")
    ap.add_argument("--screen", default="ALL", help="Filter screen name (MAP/CARD_REWARD/SHOP/EVENT/REST/COMBAT/ALL)")
    ap.add_argument("--policy", default="", help="Path to SpireNet .pt checkpoint or models directory (optional)")
    ap.add_argument("--vocab-dir", default=str(ROOT / "vocab"), help="Directory containing vocab.json and catalog.json")
    ap.add_argument("--radar-dir", default=str(ROOT / "models"), help="Directory containing RadarNet weights")
    ap.add_argument("--lang", default="zh", choices=["zh", "en"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="", help="Output Markdown path (prints to stdout if omitted)")
    args = ap.parse_args(argv)

    torch.set_num_threads(max(1, int(args.threads)))
    vocab_dir = Path(args.vocab_dir)
    vocab = Vocab.load(vocab_dir / "vocab.json")
    char_ckpts = discover_radar_ckpts(Path(args.radar_dir))
    if not char_ckpts:
        raise FileNotFoundError(f"No RadarNet checkpoints found in {args.radar_dir}")

    slot = OptionalPolicySlot(args.policy, vocab_dir, device="cpu") if args.policy else None
    cases = load_input_cases(Path(args.input), screen_filter=args.screen)
    if not cases:
        raise SystemExit(f"No matching frames found in {args.input} (filter={args.screen})")

    radar_engines: dict[str, IndependentRadarEngine] = {}
    results = [
        analyze_case(
            c,
            vocab=vocab,
            vocab_dir=vocab_dir,
            slot=slot,
            radar_engines=radar_engines,
            char_ckpts=char_ckpts,
            lang=args.lang,
        )
        for c in cases
    ]
    md = render_controversy_markdown(results, source_label=str(Path(args.input).name))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md, encoding="utf-8")
        print(f"Wrote controversy report ({len(results)} cases) -> {out_p}")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
