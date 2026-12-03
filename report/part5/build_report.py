"""Build Part 5 with `python3 -m report.part5.build_report` from the repo root."""

import json
from pathlib import Path
from statistics import mean, median

from report.part3.build_report import EVAL_STEPS, GRID, INK, MUTED, ROOT, paragraph, read_run, values

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter


RUN = "p5_textcraft_grpo"
OUTPUT = Path(__file__).with_name("part5.pdf")
TRAIN_COLOR = "#2166A5"
EVAL_COLOR = "#007666"
IW = "train/importance_weight_"


def page(title, number, source):
    fig = plt.figure(figsize=(8.5, 11), facecolor="white")
    fig.text(0.09, 0.947, "PART 5  /  TEXTCRAFT-SYNTH", color=MUTED, fontsize=10, weight="bold")
    fig.text(0.09, 0.904, title, color=INK, fontsize=23, weight="bold")
    fig.add_artist(Line2D([0.09, 0.92], [0.064, 0.064], transform=fig.transFigure,
                          color=GRID, linewidth=0.8))
    fig.text(0.09, 0.042, source, fontsize=8, color=MUTED)
    fig.text(0.92, 0.042, str(number), ha="right", fontsize=8, color=MUTED)
    return fig


def plot(ax, rows, key, *, fraction=False, xlabel=False):
    is_eval = key.startswith("eval/")
    ax.plot([row["step"] for row in rows], [row[key] for row in rows],
            color=EVAL_COLOR if is_eval else TRAIN_COLOR,
            linewidth=1.5, marker="o" if is_eval else ".", markersize=4 if is_eval else 3)
    if fraction:
        ax.set_ylim(-0.04, 1.04)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    if key == IW + "mean":
        ax.axhline(1, color=MUTED, ls=":", linewidth=0.8, zorder=0)
        ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    ax.set_title(key, loc="left", fontsize=9.5, fontfamily="monospace", color=INK, pad=6)
    ax.set_xlim(-1, 51)
    ax.set_xticks(EVAL_STEPS)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0, pad=4)
    if xlabel:
        ax.set_xlabel("Training step", fontsize=9, color=MUTED)


def results_table(ax, held_out, snapshot):
    rows = []
    for model, label in (("base", "Base Qwen3.5-4B"), ("adapter", f"LoRA {snapshot}")):
        for split in ("medium", "hard"):
            result = held_out[model, split]
            rows.append((label, split.capitalize(), result["num_tasks"],
                         f"{result['success_rate']:.2%}", f"{result['pass@4']:.2%}"))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=("Model", "Split", "Tasks", "success_rate", "pass@4"),
                     colWidths=(0.31, 0.17, 0.11, 0.22, 0.19), cellLoc="right", bbox=(0, 0, 1, 1))
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.6)
        cell.set_facecolor("#F0F4F8" if row == 0 else "white")
        cell.get_text().set_color(INK)
        cell.get_text().set_ha("left" if col < 2 else "right")
        if row == 0:
            cell.get_text().set_weight("bold")


def results_page(train, evaluation, held_out, snapshot, depths):
    fig = page("Learning and held-out performance", 16,
               f"Source data  •  runs/{RUN}.jsonl and runs/p5_eval/*.json")
    paragraph(fig, 0.866,
              "We trained Qwen3.5-4B with rank-32 LoRA and asynchronous GRPO on the medium "
              "split. Each of 50 steps used 16 groups of eight rollouts. Training used one learner "
              "GPU and three sampling GPUs, with 32 workers and a maximum lag of four versions.")
    fig.text(0.09, 0.772, "Full validation splits · Four rollouts per task", fontsize=13, weight="bold", color=INK)
    results_table(fig.add_axes((0.09, 0.634, 0.83, 0.116)), held_out, snapshot)

    adapter = held_out["adapter", "medium"]
    base = held_out["base", "medium"]
    adapter_hard = held_out["adapter", "hard"]
    base_hard = held_out["base", "hard"]
    n_medium = adapter["num_tasks"] * adapter["episodes_per_task"]
    n_hard = adapter_hard["num_tasks"] * adapter_hard["episodes_per_task"]
    gain = 100 * (adapter["success_rate"] - base["success_rate"])
    paragraph(fig, 0.613,
              f"On medium, {snapshot} solved {round(adapter['success_rate'] * n_medium)} of {n_medium} "
              f"rollouts, up from {round(base['success_rate'] * n_medium)} for the base model "
              f"(+{gain:.2f} percentage points). On hard, each model scored 0/{n_hard}. "
              f"Median recipe depth rose from {depths['medium']:g} to {depths['hard']:g} while "
              "the 75-step limit stayed fixed. Both models averaged close to that limit "
              f"({adapter_hard['avg_steps']:.1f} steps for LoRA and {base_hard['avg_steps']:.1f} for base).")
    paragraph(fig, 0.509,
              "TextCraft awards success only after the agent obtains every target item and calls finish(). "
              "Individual trajectories would be needed to see how far the agent progressed on hard.")

    grid = fig.add_gridspec(2, 2, left=0.15, right=0.92, top=0.419, bottom=0.127,
                           hspace=0.61, wspace=0.30)
    for index, key in enumerate(("train/success_rate", "eval/success_rate", "train/pass@8", "eval/pass@4")):
        plot(fig.add_subplot(grid[index // 2, index % 2]), evaluation if key.startswith("eval/") else train,
             key, fraction=True, xlabel=index >= 2)
    return fig


def diagnostics_page(train, evaluation, summary, held_out):
    fig = page("Training diagnostics", 17, f"Source data  •  runs/{RUN}.jsonl and runs/p5_eval/*.log")
    baseline, final = evaluation[0], evaluation[-1]
    midrun_abandoned = [row["eval/abandoned_episodes"] for row in evaluation[1:-1]]
    n_eval = final["eval/num_tasks"] * final["eval/episodes_per_task"]
    paragraph(fig, 0.866,
              "During training, each evaluation used 50 medium tasks with four rollouts each. "
              f"Success rose from {baseline['eval/success_rate']:.0%} at baseline to "
              f"{final['eval/success_rate']:.0%} at step 50. Steps 10–40 counted "
              f"{min(midrun_abandoned)}–{max(midrun_abandoned)} abandoned episodes out of {n_eval} "
              "as failures per evaluation, depressing the intermediate scores.")

    grid = fig.add_gridspec(3, 2, left=0.15, right=0.92, top=0.752, bottom=0.315,
                           hspace=0.62, wspace=0.30)
    keys = ("train/grad_norm", IW + "mean", IW + "max", IW + "std",
            "train/frac_degenerate_groups", "train/entropy_proxy")
    for index, key in enumerate(keys):
        plot(fig.add_subplot(grid[index // 2, index % 2]), train, key,
             fraction=key == "train/frac_degenerate_groups", xlabel=index >= 4)

    deg = "train/frac_degenerate_groups"
    entropy = "train/entropy_proxy"
    paragraph(fig, 0.252,
              f"From the first to the last ten steps, the mean degenerate-group fraction fell from "
              f"{mean(values(train[:10], deg)):.1%} to {mean(values(train[-10:], deg)):.1%}, "
              f"and the entropy proxy fell from {mean(values(train[:10], entropy)):.3f} to "
              f"{mean(values(train[-10:], entropy)):.3f}. Mean importance ratios stayed near 1, "
              f"with a maximum observed ratio of {max(values(train, IW + 'max')):.2f}. "
              f"Gradient norms peaked at {max(values(train, 'train/grad_norm')):.4f}.")
    step_s = sum(values(train, "train/step_time_s"))
    wait_s = sum(values(train, "train/learner_wait_s"))
    abandoned = sum(row["abandoned_episodes"] for row in held_out.values())
    paragraph(fig, 0.157,
              f"Across {step_s / 3600:.1f} hours of logged training steps, learner wait accounted "
              f"for {wait_s / step_s:.1%} of the time. The learner consumed "
              f"{summary['summary/groups_consumed']} groups and dropped "
              f"{summary['summary/groups_dropped_stale']} as stale. The standalone evaluations "
              f"counted {abandoned} TypeError exceptions as failures. All LoRA hard rollouts ran "
              "without a logged exception.")
    return fig


def main():
    train, evaluation, summary = read_run(RUN)
    manifest = json.loads((ROOT / "runs" / f"{RUN}.checkpoints.json").read_text())
    snapshot = manifest["final_sampler_path"].rsplit("/", 1)[-1]
    held_out = {
        (model, split): json.loads((ROOT / "runs" / "p5_eval" / f"{model}_{split}.json").read_text())
        for model in ("base", "adapter") for split in ("medium", "hard")
    }
    depths = {}
    for split, filename in (("medium", "textcraft_val.jsonl"), ("hard", "textcraft_val_hard.jsonl")):
        tasks = [json.loads(line) for line in (ROOT / "data" / filename).read_text().splitlines()]
        depths[split] = median(task["info"]["max_depth"] for task in tasks)
        for model in ("base", "adapter"):
            result = held_out[model, split]
            if result["num_tasks"] != len(tasks) or result["episodes_per_task"] != 4:
                raise ValueError(f"Expected four rollouts for every {split} task in {model} evaluation")

    with PdfPages(OUTPUT, metadata={"Title": "Part 5 — TextCraft-Synth"}) as pdf:
        for fig in (results_page(train, evaluation, held_out, snapshot, depths),
                    diagnostics_page(train, evaluation, summary, held_out)):
            pdf.savefig(fig)
            plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
