"""Build the group-size ablation report from the three Number Search logs."""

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
OUTPUT = Path(__file__).with_name("part41.pdf")
RUNS = (
    ("p2a_number_search_reinforce", "P2a REINFORCE, G=1", "train/pass@1", "#2166A5", "-", "o"),
    ("p41_number_search_grpo_g2", "P41 GRPO, G=2", "train/pass@2", "#257451", "-.", "^"),
    ("p2b_number_search_grpo", "P2b GRPO, G=8", "train/pass@8", "#AF521D", "--", "s"),
)
EVAL_STEPS = tuple(range(0, 51, 10))
INK = "#18232F"
MUTED = "#4A5967"
GRID = "#DFE5EB"


def read_run(name):
    path = ROOT / "runs" / f"{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    train = [row for row in rows if "train/success_rate" in row]
    evaluation = [row for row in rows if "eval/success_rate" in row]
    if tuple(row["step"] for row in train) != tuple(range(1, 51)):
        raise ValueError(f"Expected training steps 1 through 50 in {path}")
    if tuple(row["step"] for row in evaluation) != EVAL_STEPS:
        raise ValueError(f"Expected six evaluations in {path}")
    return train, evaluation


def values(rows, key):
    return [row[key] for row in rows if key in row]


def paragraph(fig, y, content):
    fig.text(0.09, y, textwrap.fill(content, width=90), va="top", fontsize=10.0,
             color=INK, linespacing=1.42)


def page(title, number):
    fig = plt.figure(figsize=(8.5, 11), facecolor="white")
    fig.text(0.09, 0.947, "PART 4.1  /  NUMBER SEARCH", color=MUTED, fontsize=10, weight="bold")
    fig.text(0.09, 0.904, title, color=INK, fontsize=23, weight="bold")
    fig.add_artist(Line2D([0.09, 0.92], [0.064, 0.064], transform=fig.transFigure,
                          color=GRID, linewidth=0.8))
    fig.text(0.09, 0.042, "Logs in runs/  •  " + ", ".join(run[0] for run in RUNS),
             fontsize=7.5, color=MUTED)
    fig.text(0.92, 0.042, str(number), ha="right", fontsize=8, color=MUTED)
    return fig


def run_legend(fig, y):
    handles = [Line2D([], [], color=color, ls=style, lw=1.8, label=label)
               for _, label, _, color, style, _ in RUNS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.09, y),
               borderaxespad=0, ncols=3, frameon=False, fontsize=9)


def plot(ax, datasets, keys, title, *, fraction=False):
    for rows, key, (_, label, _, color, style, marker) in zip(datasets, keys, RUNS, strict=True):
        if key is None:
            continue
        if not any(key in row for row in rows):
            raise ValueError(f"Missing {key} for {label}")
        evaluation = key.startswith("eval/")
        ax.plot([row["step"] for row in rows], [row.get(key, float("nan")) for row in rows],
                color=color, ls=style, lw=1.45, marker=marker if evaluation else ".",
                ms=4 if evaluation else 2.5, label=key)
    if fraction:
        ax.set_ylim(-0.035, 1.065)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.set_title(title, loc="left", fontsize=9.5, fontfamily="monospace", color=INK, pad=8)
    ax.set_xlim(-1, 51)
    ax.set_xticks(EVAL_STEPS)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0, pad=5)


def learning_page(train, evaluation):
    fig = page("Group size in synchronous training", 10)
    paragraph(fig, 0.865,
              "All three runs sampled eight tasks per step for 50 steps. P41 and P2b use the "
              "same PPO loss and collect 16 and 64 rollouts per step, respectively. P2a uses "
              "one rollout per task and changes both the advantage rule and the token-level loss.")
    run_legend(fig, 0.795)
    grid = fig.add_gridspec(3, 2, left=0.15, right=0.92, top=0.752, bottom=0.294,
                           hspace=0.64, wspace=0.29)
    plot(fig.add_subplot(grid[0, 0]), train, ("train/success_rate",) * 3,
         "train/success_rate", fraction=True)
    plot(fig.add_subplot(grid[0, 1]), evaluation, ("eval/success_rate",) * 3,
         "eval/success_rate", fraction=True)
    train_pass = fig.add_subplot(grid[1, 0])
    plot(train_pass, train, tuple(run[2] for run in RUNS), "Training pass rates", fraction=True)
    train_pass.legend(loc="upper left", bbox_to_anchor=(0, -0.26), ncols=3, borderaxespad=0,
                      frameon=False, fontsize=7.2, columnspacing=0.75, handlelength=1.2,
                      handletextpad=0.45)
    plot(fig.add_subplot(grid[1, 1]), evaluation, ("eval/pass@4",) * 3, "eval/pass@4", fraction=True)
    degenerate_plot = fig.add_subplot(grid[2, 0])
    degenerate = "train/frac_degenerate_groups"
    plot(degenerate_plot, train, (None, degenerate, degenerate), degenerate, fraction=True)
    degenerate_plot.text(0.025, 0.88, "P2a N/A", transform=degenerate_plot.transAxes,
                         fontsize=8, color=RUNS[0][3])
    sequence_plot = fig.add_subplot(grid[2, 1])
    sequences = "train/num_sequences"
    plot(sequence_plot, train, (sequences,) * 3, sequences)
    for ax in (degenerate_plot, sequence_plot):
        ax.set_xlabel("Training step", fontsize=9, color=MUTED)

    success = "eval/success_rate"
    final_success = [rows[-1][success] for rows in evaluation]
    final_pass = [rows[-1]["eval/pass@4"] for rows in evaluation]
    small, large = train[1:]
    fig.text(0.09, 0.232, "Learning and retained sequences", fontsize=13, weight="bold", color=INK)
    paragraph(fig, 0.207,
              f"At step 20, validation success was {evaluation[1][2][success]:.1%} at G=2 and "
              f"{evaluation[2][2][success]:.1%} at G=8. Training success also rose earlier at G=8. "
              f"Final validation success was {final_success[0]:.1%}, {final_success[1]:.1%}, and "
              f"{final_success[2]:.1%} for P2a, P41, and P2b. Training pass rates use different k. "
              f"The common eval/pass@4 metric ended at {final_pass[0]:.0%}, {final_pass[1]:.0%}, "
              f"and {final_pass[2]:.0%}. Mean degeneracy was {mean(values(small, degenerate)):.1%} "
              f"at G=2 and {mean(values(large, degenerate)):.1%} at G=8, with "
              f"{mean(values(small, sequences)):.2f} and {mean(values(large, sequences)):.2f} "
              "retained sequences per step, respectively. Each mixed-reward group contributed "
              "G sequences. Degeneracy is N/A for REINFORCE.")
    return fig


def signal_table(ax, train):
    rows = (
        ("Mean adv_std", [f"{mean(values(run, 'train/adv_std')):.3f}" for run in train]),
        ("Seqs / step, last 10", [f"{mean(values(run[-10:], 'train/num_sequences')):.2f}" for run in train]),
        ("Skipped iterations", [str(sum(values(run, "train/skipped"))) for run in train]),
    )
    ax.set_title("Training batch statistics", loc="left", fontsize=10, color=INK, pad=8)
    ax.axis("off")
    table = ax.table(cellText=[(label, *metrics) for label, metrics in rows],
                     colLabels=("", "P2a", "P41", "P2b"), colWidths=(0.49, 0.17, 0.17, 0.17),
                     cellLoc="right", bbox=(0, 0, 1, 1))
    table.auto_set_font_size(False)
    table.set_fontsize(8.7)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.6)
        cell.set_facecolor("#F0F4F8" if row == 0 else "white")
        cell.get_text().set_color(INK)
        if col == 0:
            cell.get_text().set_ha("left")


def diagnostics_page(train):
    fig = page("Advantage variance and optimization", 11)
    paragraph(fig, 0.866,
              "For independent binary rewards with task success probability $p$, the group-mean "
              "baseline has variance $p(1-p)/G$, four times higher at G=2 than at G=8. Equal-reward "
              "groups occur with probability $p^G+(1-p)^G$, which grows as G decreases.")
    run_legend(fig, 0.798)
    grid = fig.add_gridspec(3, 2, left=0.15, right=0.92, top=0.755, bottom=0.323,
                           hspace=0.59, wspace=0.29)
    keys = ("train/grad_norm", "train/entropy_proxy", "train/importance_weight_mean",
            "train/importance_weight_max", "train/importance_weight_std")
    for index, key in enumerate(keys):
        ax = fig.add_subplot(grid[index // 2, index % 2])
        plot(ax, train, (key,) * 3, key)
        if key == "train/importance_weight_mean":
            ax.axhline(1, color=MUTED, alpha=0.75, ls=":", linewidth=0.8, zorder=0)
            ax.ticklabel_format(axis="y", useOffset=False, style="plain")
        if index == 4:
            ax.set_xlabel("Training step", fontsize=9, color=MUTED)
    signal_table(fig.add_subplot(grid[2, 1]), train)

    peak_grad = [max(values(run, "train/grad_norm")) for run in train]
    late_entropy = [mean(values(run[-10:], "train/entropy_proxy")) for run in train]
    max_iw_g8 = max(values(train[2], "train/importance_weight_max"))
    max_iw_std_g2 = max(values(train[1], "train/importance_weight_std"))
    fig.text(0.09, 0.264, "Baseline noise and token-level advantages", fontsize=13, weight="bold", color=INK)
    paragraph(fig, 0.239,
              "At fixed $p$, unfiltered centered advantages have variance $(1-1/G)p(1-p)$, "
              "which decreases with smaller G. The retained G=2 pairs always give advantages "
              "of ±0.5. The table averages action-token advantage standard deviations over "
              "updates with sequences, so its values reflect both group filtering and "
              "the number of action tokens per rollout.")
    paragraph(fig, 0.148,
              f"Gradient norms peaked at {peak_grad[0]:.3f}, {peak_grad[1]:.3f}, and {peak_grad[2]:.3f} "
              "for P2a, P41, and P2b. Mean importance ratios stayed near 1. The highest token "
              f"ratio was {max_iw_g8:.3f} in P2b, and the largest ratio standard deviation was "
              f"{max_iw_std_g2:.3f} in P41. Mean entropy proxies in the last ten steps were "
              f"{late_entropy[0]:.3f}, {late_entropy[1]:.3f}, and {late_entropy[2]:.3f} where logged. "
              "Gaps mark skipped updates.")
    return fig


def main():
    train, evaluation = zip(*(read_run(run[0]) for run in RUNS), strict=True)
    with PdfPages(OUTPUT, metadata={"Title": "Part 4.1 — Group Size on Number Search"}) as pdf:
        for build, args in ((learning_page, (train, evaluation)), (diagnostics_page, (train,))):
            figure = build(*args)
            pdf.savefig(figure)
            plt.close(figure)
    print(OUTPUT)


if __name__ == "__main__":
    main()
