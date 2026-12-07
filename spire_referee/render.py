#!/usr/bin/env python3
"""Render「这一抓抓什么」Causal Decision Referee results into clean Markdown & standalone interactive HTML cards."""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _pct(x: float | None, signed: bool = False) -> str:
    if x is None:
        return "—"
    return f"{x*100:+.1f}%" if signed else f"{x*100:.1f}%"


def _hp(x: float | None, signed: bool = False) -> str:
    if x is None:
        return "—"
    return f"{x:+.1f} HP" if signed else f"{x:.1f} HP"


def render_case_markdown(case: dict[str, Any]) -> str:
    """Render one evaluated causal case into concise, evidence-honest Markdown."""
    meta = case["meta"]
    opts = case["options"]
    verdict = case["headline_verdict"] if case.get("contract") else "历史读数，实际动作与世界配对未经复核。"
    valid = opts[0]["summary"]["n"]
    pw = case.get("pairwise_vs_best", [])
    sens = case.get("policy_sensitivity")
    sl = case.get("spirelens_rationale", {})

    lines = [
        f"## {case['case_id']} · {meta['title']}",
        "",
        f"- **局面**：{meta['act_display']} 第 {meta['act_floor']} 层（总第 {meta['total_floor']} 层）· HP `{meta['hp']}/{meta['max_hp']}` · 金币 `{meta['gold']}` · 牌库 `{meta['deck_size']}` 张 · 画面 `{meta['screen_kind']}`",
        f"- **评测口径**：同种子 CRN 整局配对分叉（`ModeResample + FlagGame`），续打策略 `{case['rollout_policy']}`，第二阶段有效世界 `{valid}/{case['stage2_k']}`（独立于 Stage-1 筛查种子）",
        f"- **预选对照**　**{verdict}**",
        "",
        "| 排名 | 选项 | 整局通关率 (95% CI) | 探索比较 · 本项减样本首位 (配对 95% CI, McNemar p) | 本幕 Boss 门前血 | 第三幕 Boss 门前血 | 各幕暴毙 (A1/A2/A3) | 延迟兑现率 |",
        "| :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    pw_map = {p["other_idx"]: p for p in pw}
    for rank, o in enumerate(opts, start=1):
        s = o["summary"]
        ci = s["ci95_wr"]
        wr_str = f"**{_pct(s['win_rate'])}** ({ci[0]*100:.1f}–{ci[1]*100:.1f}%)" if rank == 1 else f"{_pct(s['win_rate'])} ({ci[0]*100:.1f}–{ci[1]*100:.1f}%)"
        if rank == 1:
            diff_str = "样本首位"
        else:
            p = pw_map.get(o["action_idx"], {})
            dci = p.get("ci95_delta_wr", [0.0, 0.0])
            # Flip sign because pairwise is best - other; show other - best!
            dwr = -float(p.get("delta_win_rate", 0.0))
            diff_str = f"`{dwr*100:+.1f}%` ([{-dci[1]*100:+.1f}%, {-dci[0]*100:+.1f}%], p={p.get('mcnemar_p', 1.0):.4f})"
        wb = s["wipe_by_act"]
        wipe_str = f"{wb['act1']*100:.0f}% / {wb['act2']*100:.0f}% / {wb['act3']*100:.0f}%"
        lines.append(
            f"| {rank} | {o['label']} | {wr_str} | {diff_str} | {_hp(s['mean_cur_act_boss_door_hp'])} | {_hp(s['mean_act3_boss_door_hp'])} | {wipe_str} | {_pct(s.get('delayed_fulfillment_rate'))} |"
        )

    if sl:
        lines.append("")
        lines.append("**SpireLens 机理解释对照**：")
        for b in sl.get("bullets", [])[:5]:
            lines.append(f"- {b}")

    if sens and case.get("contract"):
        lines.append("")
        lines.append(
            f"**策略敏感性复核（{sens['alt_policy_label']}，K={sens['k']}）**：{sens['summary']}"
        )
    lines.append("")
    return "\n".join(lines)


def render_showcase_html(cases: list[dict[str, Any]], out_html: Path, title: str = "这一抓抓什么 · 同种子整局因果裁判展板") -> None:
    """Generate a single self-contained dark/light interactive HTML showcase for all evaluated causal cases."""
    data_json = json.dumps(cases, ensure_ascii=False).replace("<", r"\u003c")
    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg:#0d1117; --card:#161b22; --card2:#1c232d; --border:#2d3748;
    --fg:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --green:#3fb950;
    --amber:#d29922; --red:#f85149; --purple:#bc8cff;
  }}
  [data-theme="light"] {{
    --bg:#f6f8fa; --card:#ffffff; --card2:#f0f4f8; --border:#d0d7de;
    --fg:#1f2328; --muted:#57606a; --accent:#0969da; --green:#1a7f37;
    --amber:#9a6700; --red:#cf222e; --purple:#8250df;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--fg); line-height:1.55; }}
  header {{ padding:22px 24px 16px; border-bottom:1px solid var(--border); background:var(--card); display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; }}
  h1 {{ margin:0; font-size:20px; }}
  .sub {{ color:var(--muted); font-size:13px; margin-top:4px; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; }}
  button, select, input {{ background:var(--card2); color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font-size:13px; }}
  button {{ cursor:pointer; }} button:hover {{ border-color:var(--accent); }}
  .wrap {{ max-width:1180px; margin:0 auto; padding:18px 20px 48px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }}
  .kpi .v {{ font-size:22px; font-weight:700; color:var(--accent); }}
  .kpi .l {{ font-size:12px; color:var(--muted); }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px 18px; margin-bottom:16px; }}
  .card-hdr {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-start; gap:8px; margin-bottom:10px; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; background:var(--card2); border:1px solid var(--border); color:var(--accent); }}
  .badge.sig {{ color:var(--green); border-color:var(--green); }}
  .badge.sens {{ color:var(--amber); border-color:var(--amber); }}
  .verdict {{ background:var(--card2); border-left:3px solid var(--green); padding:8px 12px; border-radius:6px; margin:8px 0 12px; font-size:14px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; margin:8px 0; }}
  th, td {{ padding:8px 8px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ color:var(--muted); font-weight:600; font-size:12px; }}
  .bar-wrap {{ width:120px; height:8px; background:var(--card2); border-radius:4px; overflow:hidden; display:inline-block; vertical-align:middle; margin-right:6px; }}
  .bar {{ height:100%; background:var(--green); }}
  .bar.alt {{ background:var(--accent); }}
  .good {{ color:var(--green); font-weight:600; }}
  .bad {{ color:var(--red); font-weight:600; }}
  .muted {{ color:var(--muted); }}
  .rationale {{ margin-top:10px; padding:10px 12px; background:var(--card2); border-radius:8px; font-size:12.5px; }}
  .rationale ul {{ margin:4px 0 0 18px; padding:0; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>{html.escape(title)}</h1>
    <div class="sub">《杀戮尖塔 2》Steam v0.114.0 · A10 铁甲战士 · 同种子 CRN 整局配对分叉（表中为探索比较，预选对照按单题报告，未做跨题校正）</div>
  </div>
  <div class="controls">
    <select id="kindFilter"><option value="ALL">全部界面</option><option value="CARD_REWARD">选牌 CARD_REWARD</option><option value="EVENT">事件 EVENT</option><option value="SHOP">商店 SHOP</option><option value="MAP">路线 MAP</option><option value="REST">火堆 REST</option></select>
    <select id="sigFilter"><option value="ALL">全部显著性</option><option value="SIG">仅 p &lt; 0.05 显著</option><option value="SENS">含策略敏感性复核</option></select>
    <input id="qSearch" type="search" placeholder="搜索卡牌/事件/编号..." />
    <button onclick="toggleTheme()">切换深/浅色</button>
  </div>
</header>
<div class="wrap">
  <div class="kpis" id="kpis"></div>
  <div id="list"></div>
</div>
<script>
const CASES = {data_json};
function esc(s){{ return String(s??'').replace(/[&<>"]/g,m=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[m])); }}
function pct(x, signed=false){{ if(x===null||x===undefined) return '—'; const v=(x*100); return (signed&&v>0?'+':'')+v.toFixed(1)+'%'; }}
function hp(x){{ return (x===null||x===undefined)?'—':Number(x).toFixed(1)+' HP'; }}
function toggleTheme(){{ document.documentElement.dataset.theme = document.documentElement.dataset.theme==='light'?'':'light'; }}

function primaryP(c){{ return c.primary_comparison?.complete ? c.primary_comparison.mcnemar_p : 1; }}
function render(){{
  const kf = document.getElementById('kindFilter').value;
  const sf = document.getElementById('sigFilter').value;
  const q = document.getElementById('qSearch').value.trim().toLowerCase();
  const filtered = CASES.filter(c => {{
    if(kf!=='ALL' && c.meta.screen_kind!==kf) return false;
    const minP = primaryP(c);
    if(sf==='SIG' && minP>=0.05) return false;
    if(sf==='SENS' && !c.policy_sensitivity) return false;
    if(q && !JSON.stringify(c).toLowerCase().includes(q)) return false;
    return true;
  }});

  const nSig = CASES.filter(c => primaryP(c) < 0.05).length;
  const nSens = CASES.filter(c => !!c.policy_sensitivity).length;
  const totRuns = CASES.reduce((a,c)=>a + c.options.reduce((b,o)=>b+(o.summary.n||0),0), 0);
  document.getElementById('kpis').innerHTML = `
    <div class="kpi"><div class="v">${{CASES.length}}</div><div class="l">已评测同种子因果考题</div></div>
    <div class="kpi"><div class="v">${{nSig}}</div><div class="l">预选对照 McNemar p &lt; 0.05</div></div>
    <div class="kpi"><div class="v">${{totRuns.toLocaleString()}}</div><div class="l">正式 Stage-2 整局 CRN 对局数</div></div>
    <div class="kpi"><div class="v">${{nSens}}</div><div class="l">双策略敏感性复核考题</div></div>
  `;

  document.getElementById('list').innerHTML = filtered.map(c => {{
    const m = c.meta;
    const pwMap = Object.fromEntries((c.pairwise_vs_best||[]).map(p=>[p.other_idx, p]));
    const minP = primaryP(c);
    const rows = c.options.map((o, idx) => {{
      const s = o.summary;
      const p = pwMap[o.action_idx];
      const diffHtml = idx===0 ? '<span class="good">样本首位</span>' : (() => {{
        const d = -(p?.delta_win_rate||0);
        const ci = p?.ci95_delta_wr||[0,0];
        const cls = d < -0.02 ? 'bad' : (d > 0.02 ? 'good' : 'muted');
        return `<span class="${{cls}}">${{pct(d,true)}}</span> <span class="muted">([${{pct(-ci[1],true)}}, ${{pct(-ci[0],true)}}], p=${{(p?.mcnemar_p??1).toFixed(4)}})</span>`;
      }})();
      const wb = s.wipe_by_act;
      return `<tr>
        <td><b>${{esc(o.label)}}</b></td>
        <td><span class="bar-wrap"><span class="bar ${{idx===0?'':'alt'}}" style="width:${{Math.round((s.win_rate||0)*100)}}%"></span></span><b>${{pct(s.win_rate)}}</b> <span class="muted">(${{(s.ci95_wr[0]*100).toFixed(0)}}–${{(s.ci95_wr[1]*100).toFixed(0)}}%)</span></td>
        <td>${{diffHtml}}</td>
        <td>${{hp(s.mean_cur_act_boss_door_hp)}}</td>
        <td>${{hp(s.mean_act3_boss_door_hp)}}</td>
        <td class="muted">${{Math.round(wb.act1*100)}}% / ${{Math.round(wb.act2*100)}}% / ${{Math.round(wb.act3*100)}}%</td>
        <td>${{pct(s.delayed_fulfillment_rate)}}</td>
      </tr>`;
    }}).join('');
    const slBullets = (c.spirelens_rationale?.bullets||[]).map(b=>`<li>${{esc(b)}}</li>`).join('');
    const sensHtml = c.contract && c.policy_sensitivity ? `<div class="rationale"><b>策略敏感性复核（${{esc(c.policy_sensitivity.alt_policy_label)}}，K=${{c.policy_sensitivity.k}}）</b>：${{esc(c.policy_sensitivity.summary)}}</div>` : '';
    return `<div class="card">
      <div class="card-hdr">
        <div>
          <b>${{esc(c.case_id)}} · ${{esc(m.title)}}</b>
          <div class="sub">${{esc(m.act_display)}} 第 ${{m.act_floor}} 层 (F${{m.total_floor}}) · HP ${{m.hp}}/${{m.max_hp}} · 金币 ${{m.gold}} · 牌库 ${{m.deck_size}} 张 · 续打策略 ${{esc(c.rollout_policy)}} · 有效世界 ${{c.options[0].summary.n}}/${{c.stage2_k}}</div>
        </div>
        <div>
          <span class="badge">${{esc(m.screen_kind)}}</span>
          ${{minP<0.05?'<span class="badge sig">p &lt; 0.05 显著</span>':''}}
          ${{c.policy_sensitivity?'<span class="badge sens">含策略敏感性</span>':''}}
        </div>
      </div>
      <div class="verdict"><b>预选对照　</b>${{c.contract ? esc(c.headline_verdict) : '历史读数，实际动作与世界配对未经复核。'}}</div>
      <table><thead><tr><th>选项</th><th>整局通关率 (95% CI)</th><th>探索比较 · 本项减样本首位 (配对 CI / McNemar p)</th><th>本幕Boss门前血</th><th>第三幕Boss门前血</th><th>暴毙 A1/A2/A3</th><th>延迟兑现</th></tr></thead><tbody>${{rows}}</tbody></table>
      ${{slBullets ? `<div class="rationale"><b>SpireLens 机理解释对照</b><ul>${{slBullets}}</ul></div>` : ''}}
      ${{sensHtml}}
    </div>`;
  }}).join('');
}}
['kindFilter','sigFilter','qSearch'].forEach(id=>document.getElementById(id).addEventListener('input', render));
render();
</script>
</body>
</html>"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html_doc, encoding="utf-8")
