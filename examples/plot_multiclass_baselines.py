"""Plot the published five- or six-character A10 panel, including Wilson intervals."""

import argparse
import csv
from pathlib import Path

from compare_baselines import describe


CHARACTER_NAMES = {
    "IRONCLAD": "铁甲战士",
    "SILENT": "静默猎手",
    "DEFECT": "故障机器人",
    "REGENT": "储君",
    "NECROBINDER": "亡灵契约师",
    "FOOL": "愚者",
}
MODELS = (("spirenet", "SpireNet", "#006b67", "o", 0.15),
          ("alphadefect", "AlphaDefect", "#99500c", "s", -0.15))


def read_rates(source):
    results = {}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            role = row["character"]
            index = int(row["panel_index"])
            if role not in CHARACTER_NAMES:
                raise ValueError(f"Unknown character {role}")
            outcomes = results.setdefault(role, {"spirenet": {}, "alphadefect": {}})
            if index in outcomes["spirenet"]:
                raise ValueError(f"Duplicate panel position {index} for {role}")
            for model, values in outcomes.items():
                if not row[model]:
                    raise ValueError(f"Missing {model} outcome for {role} at {index}")
                values[index] = row[model]
    if set(results) not in (set(CHARACTER_NAMES), set(CHARACTER_NAMES) - {"IRONCLAD"}):
        raise ValueError("Expected the five non-Ironclad characters, optionally with Ironclad")
    rates = {}
    for role in CHARACTER_NAMES:
        if role in results:
            if set(results[role]["spirenet"]) != set(range(1000)):
                raise ValueError(f"Incomplete panel for {role}")
            rates[role] = {model: describe(values) for model, values in results[role].items()}
    return rates


def plot(source, output):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    rates = read_rates(source)
    has_ironclad = "IRONCLAD" in rates
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "SimHei") if f in fonts), None)
    if font:
        mpl.rcParams["font.family"] = font

    fig = plt.figure(figsize=(10, 6.15 if has_ironclad else 5.5), facecolor="white")
    grid = fig.add_gridspec(1, 2, width_ratios=(6.1, 1.2), left=0.13, right=0.97,
                           top=0.77, bottom=0.19 if has_ironclad else 0.16, wspace=0.04)
    axis = fig.add_subplot(grid[0, 0])
    differences = fig.add_subplot(grid[0, 1], sharey=axis)
    ink, muted = "#162d36", "#4b6169"
    if font:
        title = "六职业 A10 NoSL 通关率" if has_ironclad else "五职业 A10 NoSL 通关率"
        subtitle = "本机原游戏引擎 v0.114.0   ·   单人标准模式   ·   每职业两模型各打同一批 1,000 个种子"
        delta_title = "胜率差（百分点）"
        interval_note = "横线表示各模型通关率的 Wilson 95% 置信区间。"
        iron_note = "* 铁甲的 AlphaDefect 旧宿主可能暴露多张固有牌的未知顺序，对该千局胜率的影响未知。"
    else:
        title = f"A10 NoSL win rates across {len(rates)} characters"
        subtitle = "Local game engine v0.114.0   ·   Standard solo runs   ·   Same 1,000 seeds per model and character"
        delta_title = "Difference (pp)"
        interval_note = "Horizontal bars show 95% Wilson confidence intervals for the win rates."
        iron_note = "* The legacy Ironclad AlphaDefect host could reveal innate-card order. Its effect on the win rate is unknown."
    fig.text(0.035, 0.945, title, fontsize=22, fontweight="bold", color=ink, va="top")
    fig.text(0.035, 0.877, subtitle, fontsize=10, color=muted, va="top")
    handles = [Line2D([], [], marker=marker, color=color, lw=2.2, markersize=7, label=label)
               for _, label, color, marker, _ in MODELS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.033, 0.843), ncols=2,
               frameon=False, borderaxespad=0, fontsize=10)
    differences.set_title(delta_title + "\nSpireNet − AlphaDefect", fontsize=9, color=muted, pad=8)

    for i, (role, models) in enumerate(rates.items()):
        y = len(rates) - i - 1
        for model, _, color, marker, offset in MODELS:
            rate = models[model]["win_rate"]
            low, high = models[model]["wilson_95"]
            axis.errorbar(rate, y + offset, xerr=[[rate - low], [high - rate]], fmt=marker,
                          color=color, linewidth=2.1, markersize=6.6, capsize=3)
            value = f"{rate:.1%}" + ("*" if role == "IRONCLAD" and model == "alphadefect" else "")
            show_right = high < 0.92
            axis.text(high + 0.013 if show_right else low - 0.013, y + offset, value,
                      ha="left" if show_right else "right", va="center", color=color, fontsize=10.5)
        delta = 100 * (models["spirenet"]["win_rate"] - models["alphadefect"]["win_rate"])
        differences.text(0.5, y, f"{delta:+.1f}", ha="center", va="center", color=ink,
                         fontsize=13, fontweight="bold")

    for panel in (axis, differences):
        panel.set_ylim(-0.5, len(rates) - 0.5)
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, color=muted)
        for i in range(len(rates) - 1):
            panel.axhline(i + 0.5, color="#e4eaec", linewidth=0.8, zorder=0)
    labels = [CHARACTER_NAMES[role] if font else role.title() for role in reversed(rates)]
    axis.set_yticks(range(len(labels)), labels, fontsize=11, color=ink)
    axis.tick_params(axis="y", pad=9)
    axis.set_xlim(0, 1)
    axis.set_xticks([0, .2, .4, .6, .8, 1])
    axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.tick_params(axis="x", labelsize=9, labelcolor=muted, pad=6)
    axis.grid(axis="x", color="#d9e2e4", linewidth=0.8)
    axis.set_axisbelow(True)
    differences.set_xticks([])
    differences.tick_params(axis="y", labelleft=False)
    fig.text(0.035, 0.089 if has_ironclad else 0.058, interval_note, va="center", fontsize=9.5, color=muted)
    if has_ironclad:
        fig.text(0.035, 0.043, iron_note, va="center", fontsize=9.5, color=ink)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.pairs, args.output)
