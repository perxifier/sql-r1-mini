"""Draw the project's charts from bench/results/*.json into bench/charts/*.png.

    pip install -e .[charts] && python bench/make_charts.py

Every number comes from a committed results file, so the charts can be redrawn on any
machine. Colors follow one fixed assignment (a model keeps its color in every chart):
base = blue, SFT = orange, GRPO = aqua; gained/lost use a blue/red diverging pair.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
CHARTS = Path(__file__).resolve().parent / "charts"

# Validated categorical slots 1-3 (light surface) and chart chrome.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RED = "#ec4647"
INK, INK2 = "#191919", "#666666"
GRID, AXIS, MUTED = "#e7e7e7", "#c2c2c2", "#c2c2c2"
MODEL_COLOR = {"base": BLUE, "sft": ORANGE, "grpo": AQUA}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200,
    "axes.spines.top": False, "axes.spines.right": False,
})


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def acc(name: str) -> dict:
    m = load(name)["metrics"]
    out = {"Overall": m["overall"]["accuracy"]}
    for d in ("simple", "moderate", "challenging"):
        out[d.capitalize()] = m["by_difficulty"][d]["accuracy"]
    return {k: 100 * v for k, v in out.items()}


def grid(ax, axis: str = "y") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def finish(fig, name: str, note: str | None = None) -> None:
    if note:
        # Below the axes and x label: the tight bounding box grows to include it.
        fig.text(0.01, -0.03, note, color=INK2, fontsize=8, ha="left", va="top")
    CHARTS.mkdir(exist_ok=True)
    fig.savefig(CHARTS / name, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", CHARTS / name)


def dev_accuracy() -> None:
    series = [("Base", "base", acc("eval_base_dev_t1024.json")),
              ("SFT", "sft", acc("eval_sft_dev.json")),
              ("GRPO (ck250)", "grpo", acc("eval_grpo_ck250_dev_t1024.json"))]
    groups = list(series[0][2])
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    width = 0.26
    for i, (label, key, vals) in enumerate(series):
        xs = [g + (i - 1) * width for g in range(len(groups))]
        bars = ax.bar(xs, [vals[g] for g in groups], width, color=MODEL_COLOR[key],
                      edgecolor="white", linewidth=1.5, label=label)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8,
                    f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, 80)
    ax.set_ylabel("Execution accuracy (%)")
    ax.set_title("BIRD dev: GRPO +2.1 points over base; SFT -4.0")
    grid(ax)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=9)
    finish(fig, "dev_accuracy.png",
           "1,534 dev questions, greedy. Base and GRPO at 1,024 max tokens; SFT at 768 "
           "(base at 768: 60.3%).")


def flips() -> None:
    rows = load("flips_vs_base.json")["rows"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows, strict=True):
        ax.barh(y, r["gained"], color=BLUE, height=0.55, edgecolor="white", linewidth=1.5)
        ax.barh(y, -r["lost"], color=RED, height=0.55, edgecolor="white", linewidth=1.5)
        ax.text(r["gained"] + 3, y, f"+{r['gained']}", va="center", fontsize=8, color=INK)
        ax.text(-r["lost"] - 3, y, f"-{r['lost']}", va="center", ha="right", fontsize=8,
                color=INK)
        verdict = "significant" if r["p"] < 0.05 else "not significant"
        ax.text(205, y, f"p = {r['p']:.3f}  ({verdict})", va="center", fontsize=8,
                color=INK if r["p"] < 0.05 else INK2)
    ax.set_yticks(ys, [r["label"] for r in rows])
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_xlim(-215, 300)
    ax.set_xticks([-200, -100, 0, 100, 200], ["200", "100", "0", "100", "200"])
    ax.set_xlabel("Questions lost (left, red)  |  gained (right, blue) vs base")
    ax.set_title("Per-question flips vs the base model")
    grid(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    finish(fig, "dev_flips.png",
           "Only questions where the two models disagree count. "
           "Base vs base shows the run-to-run noise floor.")


def holdout_checkpoints() -> None:
    steps = [50, 100, 150, 200, 250, 290]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for tag, label, color, base_file in (
            ("_t1024", "1,024 max tokens (training length)", AQUA,
             "eval_base_holdout_t1024.json"),
            ("", "768 max tokens (cuts off long answers)", "#9c9c9c",
             "eval_base_holdout.json")):
        ys = [100 * load(base_file)["metrics"]["overall"]["accuracy"]]
        ys += [100 * load(f"eval_grpo_ck{s}_holdout{tag}.json")["metrics"]["overall"]["accuracy"]
               for s in steps]
        ax.plot([0] + steps, ys, color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
    ax.annotate("picked: ck250, 74.7%", xy=(250, 74.67), xytext=(175, 76.2), fontsize=8,
                color=INK, arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 0.8})
    ax.set_xticks([0] + steps, ["base"] + [str(s) for s in steps])
    ax.set_xlabel("GRPO step (checkpoint)")
    ax.set_ylabel("Holdout accuracy (%)")
    ax.set_ylim(68, 77)
    ax.set_title("Train holdout (300 questions): every checkpoint beats base")
    grid(ax)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    finish(fig, "holdout_checkpoints.png",
           "Greedy decoding. One holdout accuracy is uncertain by about +-2.6 points; "
           "the checkpoint was picked here, dev was run once.")


def prompt_filter() -> None:
    hist = {int(k): v for k, v in load("grpo_filter.json")["n_correct_histogram"].items()}
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for k, v in hist.items():
        kept = 0 < k < 8
        ax.bar(k, v, width=0.8, color=BLUE if kept else MUTED, edgecolor="white", linewidth=1.5)
        ax.text(k, v + 60, f"{v:,}", ha="center", va="bottom", fontsize=8, color=INK)
    kept_n = sum(v for k, v in hist.items() if 0 < k < 8)
    ax.text(4, 1300, f"kept for GRPO: {kept_n:,} questions ({kept_n / sum(hist.values()):.0%})",
            ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(9))
    ax.set_xlabel("Correct answers out of 8 (base model, temperature 1.0)")
    ax.set_ylabel("Train questions")
    ax.set_ylim(0, 4600)
    ax.set_title("Prompt filter: most questions are always or never solved")
    grid(ax)
    finish(fig, "prompt_filter.png",
           "Gray: dropped (all 8 answers score the same, so GRPO gets no gradient). "
           "7,113 train questions.")


def grpo_training() -> None:
    windows = load("grpo_train_summary.json")["windows"]
    mids = [(w["steps"][0] + w["steps"][1]) / 2 for w in windows]
    panels = [("reward", "Mean reward", None),
              ("mean_length", "Answer length (tokens)", None),
              ("frac_reward_zero_std", "Groups with no signal (%)", 100)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
    for ax, (key, title, scale) in zip(axes, panels, strict=True):
        ys = [w[key] * (scale or 1) for w in windows]
        ax.plot(mids, ys, color=AQUA, linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.axvline(145, color=AXIS, linewidth=1, linestyle=(0, (3, 3)))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("GRPO step")
        ax.set_xlim(0, 290)
        grid(ax)
    axes[0].text(150, axes[0].get_ylim()[0], " epoch 2", color=INK2, fontsize=8, va="bottom")
    fig.suptitle("GRPO training: reward and answer length rise; solved questions stop "
                 "giving signal", x=0.01, ha="left", fontsize=11, fontweight="bold", y=1.04)
    fig.tight_layout()
    finish(fig, "grpo_training.png",
           "Means over ~50-step windows of the run log. Epoch 2 repeats the same 1,156 "
           "questions: reward 0.650 -> 0.699.")


def serving() -> None:
    runs = {"vLLM 0.35": (BLUE, load("serve_vllm.json")),
            "SGLang 1.0": (ORANGE, load("serve_sglang.json"))}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for label, (color, r) in runs.items():
        levels = sorted(r["levels"], key=int)
        xs = [int(c) for c in levels]
        tput = [r["levels"][c]["output_tokens_per_s"] for c in levels]
        lat = [r["levels"][c]["latency_ms"]["p50"] / 1000 for c in levels]
        for ax, ys in ((axes[0], tput), (axes[1], lat)):
            ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1.5, label=label)
        axes[0].text(xs[-1] * 1.08, tput[-1], f"{tput[-1]:,.0f}", va="center", fontsize=8)
        axes[1].text(xs[-1] * 1.08, lat[-1], f"{lat[-1]:.2f} s", va="center", fontsize=8)
    for ax, title in ((axes[0], "Output tokens / s (higher is better)"),
                      (axes[1], "Median request latency, s (lower is better)")):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 8, 32, 64], ["1", "8", "32", "64"])
        ax.set_xlim(0.8, 110)
        ax.set_xlabel("Concurrent requests")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(bottom=0)
        grid(ax)
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle("Serving the merged model on one H100: vLLM leads under load",
                 x=0.01, ha="left", fontsize=11, fontweight="bold", y=1.04)
    fig.tight_layout()
    finish(fig, "serving.png",
           "256 dev prompts, greedy, 1,024 max tokens, default engine settings, 0.85 GPU memory. "
           "Accuracy equal: 52.7% vs 53.9%.")


def main() -> None:
    for draw in (dev_accuracy, flips, holdout_checkpoints, prompt_filter, grpo_training,
                 serving):
        draw()


if __name__ == "__main__":
    main()
