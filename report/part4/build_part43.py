"""Build Part 4.3 with `python3 -m report.part4.build_part43` from the repo root."""

from pathlib import Path
from statistics import mean

from report.part3.build_report import EVAL_STEPS, GRID, INK, MUTED, page, paragraph, read_run, values

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter


OUTPUT = Path(__file__).with_name("part43.pdf")
PREFIX = "p43_number_search_async_stale4_"
SOURCE = f"Source data  •  runs/{PREFIX}{{noiw,iw_unclipped,iw}}.jsonl"
RUNS = (
    ("noiw", "No IW", "#A95018", "--", "s"),
    ("iw_unclipped", "IS (unclipped)", "#007666", "-.", "^"),
    ("iw", "PPO (clipped)", "#285CA0", "-", "o"),
)
EVAL_SUCCESS = "eval/success_rate"
EVAL_PASS = "eval/pass@4"
DEGENERACY = "train/frac_degenerate_groups"
IW = "train/importance_weight_"


def run_legend(fig, y):
    handles = [
        Line2D([], [], color=color, ls=style, marker=marker, ms=4, lw=1.6, label=label)
        for _, label, color, style, marker in RUNS
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.09, y),
               borderaxespad=0, ncols=3, frameon=False, fontsize=9.5)


def plot(ax, datasets, key, *, fraction=False):
    is_eval = key.startswith("eval/")
    for rows, (_, label, color, style, marker) in zip(datasets, RUNS, strict=True):
        if not any(key in row for row in rows):
            raise ValueError(f"Missing {key} for {label}")
        ax.plot([row["step"] for row in rows], [row.get(key, float("nan")) for row in rows],
                color=color, ls=style, lw=1.4, marker=marker if is_eval else ".",
                ms=4.3 if is_eval else 3)
    if fraction:
        ax.set_ylim(-0.04, 1.07)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    if key == IW + "mean":
        ax.axhline(1, color=MUTED, ls=":", lw=0.8, zorder=0)
        ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    ax.set_title(key, loc="left", fontsize=9.4, fontfamily="monospace", color=INK, pad=6)
    ax.set_xlim(-1, 51)
    ax.set_xticks(EVAL_STEPS)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0, pad=4)


def draw_table(ax, rows, widths, *, fontsize=8.6):
    ax.axis("off")
    table = ax.table(
        cellText=rows, colLabels=("", "No IW", "Unclipped IS", "PPO"),
        colWidths=widths, cellLoc="right", bbox=(0, 0, 1, 1),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.6)
        cell.set_facecolor("#F0F4F8" if row == 0 else "white")
        cell.get_text().set_color(INK)
        if col == 0:
            cell.get_text().set_ha("left")
        if row == 0:
            cell.get_text().set_weight("bold")


def learning_page(train, evaluations, summaries):
    fig = page("Importance weighting at staleness 4", 14, SOURCE, part="4.3")
    paragraph(fig, 0.867,
              "Three async GRPO runs used a maximum lag of four policy versions and eight groups "
              "of eight rollouts per step. No IW used advantage-weighted cross-entropy. Unclipped IS "
              "used the raw importance ratio, and PPO used the clipped surrogate. Evaluations "
              "sampled four rollouts on each of 50 held-out tasks.")
    run_legend(fig, 0.777)
    grid = fig.add_gridspec(3, 2, left=0.15, right=0.92, top=0.734, bottom=0.347,
                           hspace=0.58, wspace=0.3)
    keys = ("train/success_rate", EVAL_SUCCESS, "train/pass@8", EVAL_PASS,
            DEGENERACY, "train/entropy_proxy")
    for index, key in enumerate(keys):
        ax = fig.add_subplot(grid[index // 2, index % 2])
        plot(ax, evaluations if key.startswith("eval/") else train, key,
             fraction=key != "train/entropy_proxy")
        if index >= 4:
            ax.set_xlabel("Training step", fontsize=9, color=MUTED)

    at_step_20 = [next(row[EVAL_SUCCESS] for row in run if row["step"] == 20) for run in evaluations]
    final = [run[-1][EVAL_SUCCESS] for run in evaluations]
    full_pass = [next(row["step"] for row in run if row[EVAL_PASS] == 1) for run in evaluations]
    updates = [sum(not row.get("train/skipped") for row in run) for run in train]
    dropped = [run["summary/groups_dropped_stale"] for run in summaries]
    table_rows = [
        ("Baseline eval success", *(f"{run[0][EVAL_SUCCESS]:.1%}" for run in evaluations)),
        ("Eval success at step 20", *(f"{score:.1%}" for score in at_step_20)),
        ("Final eval success at step 50", *(f"{score:.1%}" for score in final)),
        ("First eval step with pass@4 = 100%", *full_pass),
        ("Optimizer updates out of 50", *updates),
        ("Stale groups dropped", *dropped),
    ]
    draw_table(fig.add_axes((0.09, 0.166, 0.83, 0.135)), table_rows, (0.46, 0.18, 0.18, 0.18))
    gain_is = 100 * (at_step_20[1] - at_step_20[0])
    gap_ppo = 100 * (at_step_20[1] - at_step_20[2])
    paragraph(fig, 0.146,
              f"At step 20, adding IS coincided with a {gain_is:.1f}-point gain over no IW. "
              f"With PPO clipping, success was {gap_ppo:.1f} points lower than with unclipped IS. "
              "Training success rose earlier in both runs without ratio clipping, and the entropy "
              "proxy fell in all three. Final pass@4 was 100% for all three. The final success "
              "rates differed by at most two rollouts out of 200.")
    return fig


def diagnostics_page(train, summaries):
    fig = page("Ratio tails and learner updates", 15, SOURCE, part="4.3")
    paragraph(fig, 0.867,
              "The diagnostic ratio compares the learner's action-token probability with the "
              "probability recorded during sampling. For no IW it is logged as a diagnostic. "
              "All three runs used the same optimizer gradient clipping threshold of 1.0.")
    run_legend(fig, 0.794)
    grid = fig.add_gridspec(3, 2, left=0.15, right=0.92, top=0.747, bottom=0.326,
                           hspace=0.58, wspace=0.3)
    keys = ("train/grad_norm", IW + "mean", IW + "min", IW + "max", IW + "std")
    for index, key in enumerate(keys):
        ax = fig.add_subplot(grid[index // 2, index % 2])
        plot(ax, train, key)
        if index >= 3:
            ax.set_xlabel("Training step", fontsize=9, color=MUTED)

    table_rows = [
        ("Min. ratio", *(f"{min(values(run, IW + 'min')):.3f}" for run in train)),
        ("Max. ratio", *(f"{max(values(run, IW + 'max')):.3f}" for run in train)),
        ("Peak ratio SD", *(f"{max(values(run, IW + 'std')):.3f}" for run in train)),
        ("Peak grad norm", *(f"{max(values(run, 'train/grad_norm')):.3f}" for run in train)),
    ]
    ax = fig.add_subplot(grid[2, 1])
    ax.set_title("Across optimizer updates", loc="left", fontsize=9.4, color=INK, pad=6)
    draw_table(ax, table_rows, (0.37, 0.18, 0.28, 0.17), fontsize=7.3)

    last_ten = [mean(values(run[-10:], DEGENERACY)) for run in train]
    consumed = summaries[0]["summary/groups_consumed"]
    paragraph(fig, 0.271,
              "Mean ratios stayed close to 1. The raw ratios spread widest with unclipped IS, "
              "which also had the largest peak gradient norm. PPO showed narrower observed tails. "
              "Estimating how often PPO clipping was active would require token-level ratios "
              "and advantage signs.")
    paragraph(fig, 0.183,
              f"In the final ten steps, {last_ten[0]:.1%}, {last_ten[1]:.1%}, and {last_ten[2]:.1%} "
              "of groups had zero within-group reward variation for no IW, unclipped IS, and PPO, "
              "respectively. Fully degenerate batches yielded no optimizer update and leave gaps "
              f"in the entropy, gradient, and ratio curves. Each run consumed {consumed} groups. "
              "Only one stale group was discarded across the three runs. With one run per loss, "
              "the learning and stability comparison is specific to these runs.")
    return fig


def main():
    train, evaluations, summaries = zip(
        *(read_run(PREFIX + suffix) for suffix, *_ in RUNS), strict=True
    )
    with PdfPages(OUTPUT, metadata={"Title": "Part 4.3 — Importance Weighting under Higher Staleness"}) as pdf:
        for fig in (learning_page(train, evaluations, summaries), diagnostics_page(train, summaries)):
            pdf.savefig(fig)
            plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
