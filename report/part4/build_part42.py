"""Build Part 4.2 with `python3 -m report.part4.build_part42` from the repo root."""

from pathlib import Path
from statistics import mean, median

from report.part3.build_report import (
    GRID,
    INK,
    MUTED,
    P2B,
    P3,
    page,
    paragraph,
    plot,
    read_run,
    run_legend,
    values,
)
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


OUTPUT = Path(__file__).with_name("part42.pdf")
SOURCE = f"Source data  •  runs/{P2B}.jsonl and runs/{P3}.jsonl"


def learning_page(train, evaluation, sync, sync_evaluation):
    fig = page("Synchronous vs. asynchronous GRPO", 12, SOURCE, part="4.2")
    paragraph(fig, 0.865,
              "Both runs consumed eight groups of eight rollouts per iteration and evaluated "
              "50 tasks with four rollouts each. P2b shared two GPUs for training and sampling. "
              "P3 used one GPU for each and allowed a staleness of two policy versions.")
    run_legend(fig, 0.799)
    grid = fig.add_gridspec(3, 2, left=0.15, right=0.92, top=0.75, bottom=0.29,
                           hspace=0.56, wspace=0.29)
    keys = ("train/success_rate", "eval/success_rate", "train/pass@8", "eval/pass@4",
            "train/frac_degenerate_groups", "train/entropy_proxy")
    for index, key in enumerate(keys):
        ax = fig.add_subplot(grid[index // 2, index % 2])
        rows, sync_rows = (evaluation, sync_evaluation) if key.startswith("eval/") else (train, sync)
        plot(ax, rows, sync_rows, key, fraction=key != "train/entropy_proxy")
        if index >= 4:
            ax.set_xlabel("Training step", fontsize=9, color=MUTED)

    success = "eval/success_rate"
    sync_final, p3_final = sync_evaluation[-1], evaluation[-1]
    n_sync = sync_final["eval/num_tasks"] * sync_final["eval/episodes_per_task"]
    n_p3 = p3_final["eval/num_tasks"] * p3_final["eval/episodes_per_task"]
    gap = 100 * (sync_final[success] - p3_final[success])
    sync_deg, p3_deg = [mean(values(rows, "train/frac_degenerate_groups")) for rows in (sync, train)]
    sync_entropy, p3_entropy = [mean(values(rows[-10:], "train/entropy_proxy")) for rows in (sync, train)]
    fig.text(0.09, 0.232, "Validation and rollout quality", fontsize=13, weight="bold", color=INK)
    paragraph(fig, 0.207,
              f"P2b’s training success rose earlier and its step-20 validation success was "
              f"{sync_evaluation[2][success]:.1%}, versus {evaluation[2][success]:.1%} for P3. "
              "Both runs ended at 100% on train/pass@8 and eval/pass@4. At the final evaluation, "
              f"P2b solved {round(sync_final[success] * n_sync)}/{n_sync} episodes and P3 solved "
              f"{round(p3_final[success] * n_p3)}/{n_p3}, a gap of {gap:.1f} percentage points. "
              f"Mean degeneracy was {sync_deg:.1%} in P2b and {p3_deg:.1%} in P3, rising late in both. "
              "The entropy proxy fell in both runs and averaged "
              f"{sync_entropy:.3f} and {p3_entropy:.3f} over logged updates in the final ten steps.")
    return fig


def results_table(ax, sync, train, sync_evaluation, evaluation):
    timing = (
        ("Mean step time (s)", "train/step_time_s", mean),
        ("Median step time (s)", "train/step_time_s", median),
        ("Mean learner wait (s)", "train/learner_wait_s", mean),
        ("Mean update time (s)", "train/update_time_s", mean),
    )
    rows = [(label, f"{stat(values(sync, key)):.2f}", f"{stat(values(train, key)):.2f}")
            for label, key, stat in timing]
    rows.append(("Final eval success", f"{sync_evaluation[-1]['eval/success_rate']:.1%}",
                 f"{evaluation[-1]['eval/success_rate']:.1%}"))
    ax.set_title("Wall-clock timing and final success", loc="left", fontsize=10, color=INK, pad=8)
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=("", "P2b sync", "P3 async"),
                     colWidths=(0.52, 0.24, 0.24), cellLoc="right", bbox=(0, 0, 1, 1))
    table.auto_set_font_size(False)
    table.set_fontsize(8.6)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.6)
        cell.set_facecolor("#F0F4F8" if row in (0, len(rows)) else "white")
        cell.get_text().set_color(INK)
        if col == 0:
            cell.get_text().set_ha("left")


def diagnostics_page(train, evaluation, summary, sync, sync_evaluation):
    fig = page("Speedup and the cost of staleness", 13, SOURCE, part="4.2")
    paragraph(fig, 0.865,
              "Importance weights compare training and rollout probabilities per action token. "
              "The dotted reference marks a ratio of 1. Gaps mark skipped optimizer updates.")
    run_legend(fig, 0.81)
    grid = fig.add_gridspec(3, 2, left=0.15, right=0.92, top=0.756, bottom=0.316,
                           hspace=0.58, wspace=0.29)
    keys = ("train/grad_norm", "train/importance_weight_mean", "train/importance_weight_min",
            "train/importance_weight_max", "train/importance_weight_std")
    for index, key in enumerate(keys):
        ax = fig.add_subplot(grid[index // 2, index % 2])
        plot(ax, train, sync, key)
        if key == "train/importance_weight_mean":
            ax.axhline(1, color=MUTED, alpha=0.75, ls=":", linewidth=0.8, zorder=0)
            ax.ticklabel_format(axis="y", useOffset=False, style="plain")
        if index == 4:
            ax.set_xlabel("Training step", fontsize=9, color=MUTED)
    results_table(fig.add_subplot(grid[2, 1]), sync, train, sync_evaluation, evaluation)

    sync_seconds, p3_seconds = [mean(values(rows, "train/step_time_s")) for rows in (sync, train)]
    sync_grad, p3_grad = [max(values(rows, "train/grad_norm")) for rows in (sync, train)]
    sync_lows, p3_lows = [min(values(rows, "train/importance_weight_min")) for rows in (sync, train)]
    sync_highs, p3_highs = [max(values(rows, "train/importance_weight_max")) for rows in (sync, train)]
    sync_std, p3_std = [mean(values(rows, "train/importance_weight_std")) for rows in (sync, train)]
    dropped = summary["summary/groups_dropped_stale"]
    dequeued = dropped + summary["summary/groups_consumed"]
    fig.text(0.09, 0.259, "Less waiting and wider importance ratios", fontsize=13, weight="bold", color=INK)
    paragraph(fig, 0.236,
              f"Across 50 step-time records, P3 was {sync_seconds / p3_seconds:.2f}× as fast "
              f"({1 - p3_seconds / sync_seconds:.1%} less time per step). Learner wait fell as "
              "sampling and evaluation overlapped updates, even as mean update time rose. "
              f"Mean importance ratios stayed near 1, with token extremes of [{sync_lows:.3f}, "
              f"{sync_highs:.3f}] in P2b and [{p3_lows:.3f}, {p3_highs:.3f}] in P3. The mean "
              f"per-update ratio standard deviation rose from {sync_std:.4f} to {p3_std:.4f}, "
              f"and gradient norms peaked at {sync_grad:.3f} and {p3_grad:.3f}.")
    paragraph(fig, 0.124,
              f"P3 dropped {dropped} of {dequeued} dequeued groups ({dropped / dequeued:.1%}) "
              "as too stale. Its wider ratios and lower final success are consistent with a cost "
              "from older samples. The observed quality gap applies to the full setup, which "
              "also changed GPU placement and the number of optimizer updates.")
    return fig


def main():
    train, evaluation, summary = read_run(P3)
    sync, sync_evaluation, _ = read_run(P2B)
    with PdfPages(OUTPUT, metadata={"Title": "Part 4.2 — Synchronous vs. Asynchronous GRPO"}) as pdf:
        for build, args in ((learning_page, (train, evaluation, sync, sync_evaluation)),
                            (diagnostics_page, (train, evaluation, summary, sync, sync_evaluation))):
            figure = build(*args)
            pdf.savefig(figure)
            plt.close(figure)
    print(OUTPUT)


if __name__ == "__main__":
    main()
