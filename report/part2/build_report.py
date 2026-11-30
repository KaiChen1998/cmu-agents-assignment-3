"""Build the Part 2 report from the two required JSONL logs."""

import json
import textwrap
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).with_name("part2.pdf")
RUNS = (
    ("p2a_number_search_reinforce", "REINFORCE", "#2166A5", "-"),
    ("p2b_number_search_grpo", "GRPO", "#AF521D", "--"),
)
TRAIN_STEPS = tuple(range(1, 51))
EVAL_STEPS = tuple(range(0, 51, 10))
INK = "#18232F"
MUTED = "#4A5967"
GRID = "#DFE5EB"


def read_log(name):
    path = ROOT / "runs" / f"{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    train = [row for row in rows if "train/success_rate" in row]
    evaluation = [row for row in rows if "eval/success_rate" in row]
    if tuple(row["step"] for row in train) != TRAIN_STEPS:
        raise ValueError(f"Expected training steps 1 through 50 in {path}")
    if tuple(row["step"] for row in evaluation) != EVAL_STEPS:
        raise ValueError(f"Expected six evaluations in {path}")
    return train, evaluation


def paragraph(fig, y, content):
    fig.text(0.09, y, textwrap.fill(content, width=91), va="top",
             fontsize=10.1, color=INK, linespacing=1.43)


def page(title, number):
    fig = plt.figure(figsize=(8.5, 11), facecolor="white")
    fig.text(0.09, 0.947, "PART 2  /  NUMBER SEARCH", color=MUTED,
             fontsize=10, weight="bold")
    fig.text(0.09, 0.904, title, color=INK, fontsize=23, weight="bold")
    fig.add_artist(Line2D([0.09, 0.92], [0.064, 0.064], transform=fig.transFigure,
                          color=GRID, linewidth=0.8))
    fig.text(0.09, 0.042, "Source data  •  runs/p2a_number_search_reinforce.jsonl and "
             "runs/p2b_number_search_grpo.jsonl", fontsize=8, color=MUTED)
    fig.text(0.92, 0.042, str(number), ha="right", fontsize=8, color=MUTED)
    return fig


def run_legend(fig, y):
    handles = [Line2D([], [], color=color, ls=style, lw=2, label=label)
               for _, label, color, style in RUNS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.09, y),
               borderaxespad=0, ncols=2, frameon=False, fontsize=9.5)


def plot(ax, datasets, keys, title, *, fraction=False, evaluation=False, exact_legend=False):
    for rows, key, (_, label, color, style) in zip(datasets, keys, RUNS, strict=True):
        values = [row.get(key, float("nan")) for row in rows]
        if not any(key in row for row in rows):
            raise ValueError(f"Missing {key} for {label}")
        ax.plot([row["step"] for row in rows], values,
                color=color, ls=style, lw=1.55,
                marker="o" if evaluation else ".", ms=4 if evaluation else 2.8,
                label=f"{label} · {key}")
    if fraction:
        ax.set_ylim(-0.035, 1.06)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.set_title(title, loc="left", fontsize=9.8, fontfamily="monospace", color=INK, pad=8)
    ax.set_xlim(-1, 51)
    ax.set_xticks(EVAL_STEPS)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0, pad=5)
    if exact_legend:
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.26), borderaxespad=0,
                  fontsize=8, frameon=False)


def reward_page(train, evaluation):
    fig = page("Synchronous REINFORCE and GRPO", 1)
    paragraph(fig, 0.865, "Both runs used Qwen3.5-4B with rank-32 LoRA on a local SkyRL backend. "
              "Each ran for 50 iterations with eight tasks per step. REINFORCE sampled once per task "
              "and GRPO sampled eight times. Each evaluation used 50 tasks with four rollouts per task.")
    run_legend(fig, 0.798)
    grid = fig.add_gridspec(2, 2, left=0.15, right=0.92, top=0.752, bottom=0.392,
                           hspace=0.41, wspace=0.29)
    plot(fig.add_subplot(grid[0, 0]), train, ("train/success_rate",) * 2,
         "train/success_rate", fraction=True)
    plot(fig.add_subplot(grid[0, 1]), evaluation, ("eval/success_rate",) * 2,
         "eval/success_rate", fraction=True, evaluation=True)
    train_pass = fig.add_subplot(grid[1, 0])
    plot(train_pass, train, ("train/pass@1", "train/pass@8"), "Training pass rates",
         fraction=True, exact_legend=True)
    eval_pass = fig.add_subplot(grid[1, 1])
    plot(eval_pass, evaluation, ("eval/pass@4",) * 2, "eval/pass@4",
         fraction=True, evaluation=True, exact_legend=True)
    for ax in (train_pass, eval_pass):
        ax.set_xlabel("Training step", fontsize=9, color=MUTED)

    reinforce, grpo = [{row["step"]: row for row in rows} for rows in evaluation]
    success = "eval/success_rate"
    pass4 = "eval/pass@4"
    late_train = [mean(row["train/success_rate"] for row in rows[-10:]) for rows in train]
    early_pass8 = mean(row["train/pass@8"] for row in train[1][:10])
    late_pass8 = mean(row["train/pass@8"] for row in train[1][-10:])
    first_pass4 = [min(step for step, row in run.items() if row[pass4] == 1)
                   for run in (reinforce, grpo)]
    thresholds = [next(row for row in rows if row[success] >= 0.80) for rows in evaluation]
    minutes = [(row["time"] - rows[0]["time"]) / 60
               for row, rows in zip(thresholds, evaluation, strict=True)]
    fig.text(0.09, 0.292, "Learning speed", fontsize=13, weight="bold", color=INK)
    paragraph(fig, 0.268,
              f"By step 20, GRPO validation success climbed from {grpo[0][success]:.1%} to "
              f"{grpo[20][success]:.1%}, compared with {reinforce[0][success]:.1%} to "
              f"{reinforce[20][success]:.1%} for REINFORCE, and they finished at "
              f"{grpo[50][success]:.1%} and {reinforce[50][success]:.1%}, respectively. "
              f"In the last ten steps, training success averaged {late_train[1]:.1%} and "
              f"{late_train[0]:.1%}, with REINFORCE’s train/pass@1 matching its success rate "
              f"and GRPO’s train/pass@8 rising from {early_pass8:.1%} to {late_pass8:.1%}. "
              f"Validation pass@4 first reached 100% at steps {first_pass4[1]} and {first_pass4[0]} "
              f"and finished at {grpo[50][pass4]:.0%} and {reinforce[50][pass4]:.0%}, respectively. "
              "GRPO’s faster gain per step is consistent with its within-task reward baseline and "
              "larger rollout budget, and this comparison also changes the token-level loss. "
              "From baseline completion to the first evaluation at 80% success or higher, "
              f"REINFORCE took {minutes[0]:.1f} min (step {thresholds[0]['step']}) and GRPO took "
              f"{minutes[1]:.1f} min (step {thresholds[1]['step']}).")
    return fig


def diagnostics_page(train):
    fig = page("Optimization and data health", 2)
    paragraph(fig, 0.865, "Each point is a logged training step. Gaps in GRPO curves mark skipped "
              "updates, where update-dependent metrics are absent.")
    run_legend(fig, 0.817)
    grid = fig.add_gridspec(3, 2, left=0.15, right=0.92, top=0.769, bottom=0.314,
                           hspace=0.57, wspace=0.29)
    metrics = ("train/grad_norm", "train/entropy_proxy", "train/importance_weight_mean",
               "train/importance_weight_max", "train/importance_weight_std",
               "train/frac_degenerate_groups")
    for index, key in enumerate(metrics):
        ax = fig.add_subplot(grid[index // 2, index % 2])
        plot(ax, train, (key,) * 2, key, fraction=key == "train/frac_degenerate_groups")
        if key == "train/importance_weight_mean":
            ax.axhline(1, color=MUTED, alpha=0.6, linewidth=0.8, zorder=0)
            ax.ticklabel_format(axis="y", useOffset=False, style="plain")
        if index // 2 == 2:
            ax.set_xlabel("Training step", fontsize=9, color=MUTED)

    def values(rows, key):
        return [row[key] for row in rows if key in row]

    grad_peaks = [max(values(rows, "train/grad_norm")) for rows in train]
    entropy = [(mean(values(rows[:10], "train/entropy_proxy")),
                mean(values(rows[-10:], "train/entropy_proxy"))) for rows in train]
    mean_gap = max(abs(value - 1) for rows in train
                   for value in values(rows, "train/importance_weight_mean"))
    ratio_stds = [value for rows in train for value in values(rows, "train/importance_weight_std")]
    ratio_peaks = [max(values(rows, "train/importance_weight_max")) for rows in train]
    early_deg = mean(values(train[1][:10], "train/frac_degenerate_groups"))
    late_deg = mean(values(train[1][-10:], "train/frac_degenerate_groups"))
    skip_count = sum(row.get("train/skipped", 0) for row in train[1])
    fig.text(0.09, 0.257, "Training dynamics", fontsize=13, weight="bold", color=INK)
    paragraph(fig, 0.233,
              f"Gradient norms peaked at {grad_peaks[0]:.3f} for REINFORCE and {grad_peaks[1]:.3f} "
              "for GRPO. The mean sampled-token entropy proxy over logged steps fell from "
              f"{entropy[0][0]:.3f} to {entropy[0][1]:.3f} for REINFORCE and from "
              f"{entropy[1][0]:.3f} to {entropy[1][1]:.3f} for GRPO between the first and last ten steps. "
              f"The largest deviation of a mean importance weight from 1 was {mean_gap:.4f}, "
              "consistent with synchronous sampling. The per-step standard deviation ranged from "
              f"{min(ratio_stds):.4f} to {max(ratio_stds):.4f} across both runs. "
              f"The largest token ratios were {ratio_peaks[0]:.3f} and {ratio_peaks[1]:.3f}, respectively. "
              f"GRPO’s degenerate-group fraction rose from {early_deg:.1%} to {late_deg:.2%} "
              "between the first and last ten steps as more groups had uniform rewards. "
              f"All groups were degenerate in {skip_count} iterations, leaving "
              f"{len(train[1]) - skip_count} optimizer updates. The logged zero for REINFORCE "
              "reflects its single-rollout advantage rule.")
    return fig


def main():
    train, evaluation = zip(*(read_log(name) for name, *_ in RUNS), strict=True)
    metadata = {"Title": "Part 2 — Synchronous REINFORCE and GRPO on Number Search",
                "Subject": "11-768 Assignment 3 · Part 2 experiment report"}
    with PdfPages(OUTPUT, metadata=metadata) as pdf:
        for build, datasets in ((reward_page, (train, evaluation)), (diagnostics_page, (train,))):
            figure = build(*datasets)
            pdf.savefig(figure)
            plt.close(figure)
    print(OUTPUT)


if __name__ == "__main__":
    main()
