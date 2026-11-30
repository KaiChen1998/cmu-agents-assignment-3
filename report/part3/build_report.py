"""Build the Part 3 report from the required run logs and saved transcripts."""

import json
import textwrap
from collections import Counter
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).with_name("part3.pdf")
P3 = "p3_number_search_async"
P2B = "p2b_number_search_grpo"
TRANSCRIPTS = ROOT / "runs" / f"{P3}_trajectories"
TOOL_FAILURE_PAGE = 6
TOOL_FAILURE_ROLLOUTS = (("Early", 10, 100, 1), ("Middle", 30, 283, 6), ("Late", 40, 363, 0))
EVAL_STEPS = tuple(range(0, 51, 10))
INK = "#18232F"
MUTED = "#4A5967"
GRID = "#DFE5EB"
RUN_STYLES = (
    ("P3 async GRPO", "#2166A5", "-", "o"),
    ("P2b sync GRPO", "#AF521D", "--", "s"),
)


def read_run(name):
    path = ROOT / "runs" / f"{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    train = sorted((row for row in rows if "train/step_time_s" in row), key=lambda row: row["step"])
    evaluation = sorted((row for row in rows if "eval/success_rate" in row), key=lambda row: row["step"])
    if tuple(row["step"] for row in train) != tuple(range(1, 51)):
        raise ValueError(f"Expected 50 training steps in {path}")
    if tuple(row["step"] for row in evaluation) != EVAL_STEPS:
        raise ValueError(f"Expected six evaluations in {path}")
    return train, evaluation, rows[-1]


def values(rows, key):
    return [row[key] for row in rows if key in row]


def paragraph(fig, y, content):
    fig.text(0.09, y, textwrap.fill(content, width=91), va="top",
             fontsize=10.1, color=INK, linespacing=1.43)


def page(title, page_number, source, *, part="3"):
    fig = plt.figure(figsize=(8.5, 11), facecolor="white")
    fig.text(0.09, 0.947, f"PART {part}  /  NUMBER SEARCH", color=MUTED, fontsize=10, weight="bold")
    fig.text(0.09, 0.904, title, color=INK, fontsize=23, weight="bold")
    fig.add_artist(Line2D([0.09, 0.92], [0.064, 0.064], transform=fig.transFigure,
                          color=GRID, linewidth=0.8))
    fig.text(0.09, 0.042, source, fontsize=8, color=MUTED)
    fig.text(0.92, 0.042, str(page_number), ha="right", fontsize=8, color=MUTED)
    return fig


def run_legend(fig, y):
    handles = [Line2D([], [], color=color, ls=style, lw=1.8, label=label)
               for label, color, style, _ in RUN_STYLES]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.09, y),
               borderaxespad=0, ncols=2, frameon=False, fontsize=9.5)


def plot(ax, rows, sync_rows, key, *, fraction=False):
    evaluation = key.startswith("eval/")
    for dataset, (label, color, style, marker) in zip((rows, sync_rows), RUN_STYLES, strict=True):
        if not any(key in row for row in dataset):
            raise ValueError(f"Missing {key} for {label}")
        ax.plot([row["step"] for row in dataset], [row.get(key, float("nan")) for row in dataset],
                color=color, ls=style, lw=1.55,
                marker=marker if evaluation else ".", ms=4.2 if evaluation else 2.8)
    if fraction:
        ax.set_ylim(-0.035, 1.06)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.set_title(key, loc="left", fontsize=9.5, fontfamily="monospace", color=INK, pad=8)
    ax.set_xlim(-1, 51)
    ax.set_xticks(EVAL_STEPS)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0, pad=5)


def learning_page(train, evaluation, summary, sync, sync_evaluation):
    fig = page("Asynchronous GRPO", 3, f"Source data  •  runs/{P3}.jsonl and runs/{P2B}.jsonl")
    updates = len(train) - sum(row.get("train/skipped", 0) for row in train)
    paragraph(fig, 0.865,
              "P3 used local Qwen3.5-4B with rank-32 LoRA, one GPU for the learner and one "
              "for sampling. Eight workers used eight rollouts per task with maximum staleness 2. "
              f"The learner consumed {summary['summary/groups_consumed']} groups, discarded "
              f"{summary['summary/groups_dropped_stale']} stale groups, and made {updates} updates "
              f"over {summary['summary/train_steps']} training steps.")
    run_legend(fig, 0.799)
    grid = fig.add_gridspec(3, 2, left=0.15, right=0.92, top=0.750, bottom=0.286,
                           hspace=0.56, wspace=0.29)
    metrics = ("train/success_rate", "eval/success_rate", "train/pass@8", "eval/pass@4",
               "train/frac_degenerate_groups", "train/entropy_proxy")
    for index, key in enumerate(metrics):
        ax = fig.add_subplot(grid[index // 2, index % 2])
        rows, sync_rows = (evaluation, sync_evaluation) if key.startswith("eval/") else (train, sync)
        plot(ax, rows, sync_rows, key, fraction=key != "train/entropy_proxy")
        if index >= 4:
            ax.set_xlabel("Training step", fontsize=9, color=MUTED)

    success = "eval/success_rate"
    p2b_pass, p3_pass = [next(row["step"] for row in rows if row["eval/pass@4"] == 1)
                         for rows in (sync_evaluation, evaluation)]
    p2b_deg, p3_deg = [mean(values(rows, "train/frac_degenerate_groups")) for rows in (sync, train)]
    p2b_entropy, p3_entropy = [mean(values(rows[-10:], "train/entropy_proxy")) for rows in (sync, train)]
    p2b_pass8, p3_pass8 = [mean(values(rows[:10], "train/pass@8")) for rows in (sync, train)]
    fig.text(0.09, 0.229, "Learning and batch composition", fontsize=13, weight="bold", color=INK)
    paragraph(fig, 0.205,
              f"At step 20, validation success was {sync_evaluation[2][success]:.1%} for P2b and "
              f"{evaluation[2][success]:.1%} for P3. Both improved over baseline and finished at "
              f"{sync_evaluation[-1][success]:.1%} and {evaluation[-1][success]:.1%}. Validation "
              f"pass@4 first reached 100% at steps {p2b_pass} and {p3_pass}, respectively. P2b’s "
              "training success rose earlier, and it had a higher mean degenerate fraction "
              f"({p2b_deg:.1%} vs. {p3_deg:.1%}). Mean train/pass@8 was {p2b_pass8:.1%} vs. "
              f"{p3_pass8:.1%} in the first ten steps and reached 100% in both runs over the last "
              "ten. The entropy proxy fell in both, ending with a last-ten-step mean of "
              f"{p2b_entropy:.3f} for P2b and {p3_entropy:.3f} for P3 where logged.")
    return fig


def timing_table(ax, sync, asynchronous):
    step = "train/step_time_s"
    wait = "train/learner_wait_s"
    update = "train/update_time_s"
    rows = (
        ("Mean step", mean(values(sync, step)), mean(values(asynchronous, step))),
        ("Median step", median(values(sync, step)), median(values(asynchronous, step))),
        ("Mean learner wait", mean(values(sync, wait)), mean(values(asynchronous, wait))),
        ("Mean update", mean(values(sync, update)), mean(values(asynchronous, update))),
    )
    ax.set_title("Wall-clock timing (seconds)", loc="left", fontsize=10, color=INK, pad=8)
    ax.axis("off")
    table = ax.table(cellText=[(label, f"{p2b:.2f}", f"{p3:.2f}") for label, p2b, p3 in rows],
                     colLabels=("", "P2b sync", "P3 async"), colWidths=(0.48, 0.26, 0.26),
                     cellLoc="right", bbox=(0, 0, 1, 1))
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.6)
        cell.set_facecolor("#F0F4F8" if row == 0 else "white")
        cell.get_text().set_color(INK)
        if col == 0:
            cell.get_text().set_ha("left")


def diagnostics_page(train, sync):
    fig = page("Importance weights and wall-clock time", 4,
               f"Source data  •  runs/{P3}.jsonl and runs/{P2B}.jsonl")
    paragraph(fig, 0.865,
              "Importance weights compare the training and sampling probabilities of each action "
              "token. The gray reference marks a ratio of 1. Gaps mark skipped updates.")
    run_legend(fig, 0.810)
    grid = fig.add_gridspec(3, 2, left=0.15, right=0.92, top=0.756, bottom=0.304,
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
    timing_table(fig.add_subplot(grid[2, 1]), sync, train)

    grad, centers, lows, highs, stds = [values(train, key) for key in keys]
    sync_grad, sync_centers, sync_lows, sync_highs, sync_stds = [values(sync, key) for key in keys]
    sync_time = mean(values(sync, "train/step_time_s"))
    async_time = mean(values(train, "train/step_time_s"))
    sync_updates = len(sync) - sum(values(sync, "train/skipped"))
    async_updates = len(train) - sum(values(train, "train/skipped"))
    fig.text(0.09, 0.242, "Token-level variation and throughput", fontsize=13,
             weight="bold", color=INK)
    paragraph(fig, 0.217,
              f"Mean ratios stayed close to 1 in both runs, spanning [{min(sync_centers):.5f}, "
              f"{max(sync_centers):.5f}] in P2b and [{min(centers):.5f}, {max(centers):.5f}] in P3. "
              f"Token-level extremes widened from [{min(sync_lows):.3f}, {max(sync_highs):.3f}] to "
              f"[{min(lows):.3f}, {max(highs):.3f}], and average per-update standard deviation rose "
              f"from {mean(sync_stds):.4f} to {mean(stds):.4f}. The batch mean hides this additional "
              f"spread. Gradient norms peaked at {max(sync_grad):.3f} "
              f"and {max(grad):.3f}, respectively.")
    paragraph(fig, 0.129,
              f"Across all 50 step-time records, P3 was {sync_time / async_time:.2f}× as fast as "
              f"P2b ({1 - async_time / sync_time:.1%} less time per step). The lower learner wait "
              "is consistent with overlapping sampling and evaluation with updates. P2b and P3 "
              f"also used different GPU placement and completed {sync_updates} and "
              f"{async_updates} updates, respectively.")
    return fig


def rollout_path(step, task_number, rollout):
    return TRANSCRIPTS / f"step_{step:06d}" / f"train_number_search.train.{task_number}_rollout{rollout}.jsonl"


def read_rollout(step, task_number, rollout):
    path = rollout_path(step, task_number, rollout)
    header, *turns = [json.loads(line) for line in path.read_text().splitlines()]
    guesses = []
    for row in turns:
        guess = row["tool_call"]["args"][0]
        feedback = row["env"]
        if "too high" in feedback:
            result = "H"
        elif "too low" in feedback:
            result = "L"
        elif row["reward"] == 1:
            result = "C"
        else:
            raise ValueError(f"Unexpected feedback in {path}")
        guesses.append(f"{guess} {result}")
    return header, guesses


def rollout_page():
    fig = page("How the agent searched", 5, f"Source data  •  runs/{P3}_trajectories/")
    paragraph(fig, 0.865,
              "The three training rollouts below had ten guesses available. H means too high, "
              "L means too low, and C means correct. The recorded policy version comes from the "
              "transcript header for each rollout.")
    examples = (("Early", 10, 106, 1), ("Middle", 25, 241, 2), ("Late", 50, 438, 1))
    for (phase, step, task_number, rollout), y in zip(examples, (0.776, 0.659, 0.542), strict=True):
        header, guesses = read_rollout(step, task_number, rollout)
        bounds = header["info"]
        fig.text(0.09, y, f"{phase}  ·  step {step}  ·  policy version {header['policy_version']}",
                 fontsize=12, weight="bold", color=INK)
        outcome = "solved" if header["reward"] == 1 else "failed"
        fig.text(0.09, y - 0.029,
                 f"{header['task_id']}  ·  rollout {rollout}  ·  "
                 f"[{bounds['low']}, {bounds['high']}]  ·  target {bounds['target']}  ·  {outcome}",
                 fontsize=9.5, color=MUTED)
        fig.text(0.09, y - 0.061, ",  ".join(guesses), fontsize=9.7,
                 fontfamily="monospace", color=INK)
        fig.add_artist(Line2D([0.09, 0.92], [y - 0.084, y - 0.084], transform=fig.transFigure,
                              color=GRID, linewidth=0.8))

    fig.text(0.09, 0.406, "Using feedback to preserve the search interval",
             fontsize=13, weight="bold", color=INK)
    paragraph(fig, 0.379,
              "In the early rollout, 155 was too high and 117 was too low, leaving [118, 154]. "
              "The agent then guessed 93 and spent its remaining turns below 118, wasting six "
              "guesses on ruled-out numbers. Every guess in the middle and late examples stayed "
              "inside the interval implied by earlier replies.")
    fig.text(0.09, 0.252, "Choosing guesses that halve the interval",
             fontsize=13, weight="bold", color=INK)
    paragraph(fig, 0.224,
              "The middle rollout shrank the interval but still made uneven splits. After 645 "
              "was too low and 745 too high, it chose 678 in [646, 744], whose midpoint is 695. "
              "In the late rollout, every guess was the floor or ceiling of the current interval’s "
              "midpoint. For example, 435 being too high left [82, 434], and the next guess was "
              "its midpoint, 258. The midpoint counts across the three examples were 4, 5, and 10.")
    return fig


def tool_failures_by_step():
    counts = {}
    for folder in sorted(TRANSCRIPTS.glob("step_*")):
        step = int(folder.name.removeprefix("step_"))
        stats = counts[step] = Counter()
        for path in folder.glob("train_*.jsonl"):
            stats["rollouts"] += 1
            failed = False
            for line in path.read_text().splitlines()[1:]:
                row = json.loads(line)
                if row.get("stop_reason"):
                    continue
                stats["turns"] += 1
                feedback = row.get("env") or ""
                if feedback.startswith("Could not parse a tool call."):
                    stats["parse"] += 1
                    failed = True
                elif feedback.startswith("Invalid call."):
                    stats["rejected"] += 1
                    failed = True
            stats["affected"] += int(failed)
    return counts


def tool_failure_page():
    fig = page("Tool-call failures and recovery", TOOL_FAILURE_PAGE,
               f"Source data  •  runs/{P3}_trajectories/")
    paragraph(fig, 0.865,
              "Counts cover saved P3 training transcripts at five-step intervals. A failed turn "
              "either lacked a parseable call or contained a parsed call the environment rejected. "
              "The rate uses all recorded environment turns in each window.")
    counts = tool_failures_by_step()
    table_rows = []
    for first, last in ((5, 15), (20, 35), (40, 50)):
        stats = sum((counts[step] for step in range(first, last + 1, 5)), Counter())
        failures = stats["parse"] + stats["rejected"]
        table_rows.append((f"{first}–{last}", f"{stats['affected']} / {stats['rollouts']}",
                           stats["turns"], stats["parse"], stats["rejected"],
                           f"{failures} ({failures / stats['turns']:.2%})"))
    ax = fig.add_axes([0.09, 0.675, 0.83, 0.105])
    ax.axis("off")
    table = ax.table(cellText=table_rows,
                     colLabels=("Saved steps", "Affected / rollouts", "Turns", "Parse failures",
                                "Rejected", "Failed turns"),
                     colWidths=(0.16, 0.22, 0.11, 0.17, 0.13, 0.21), cellLoc="center",
                     bbox=(0, 0, 1, 1))
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.6)
        cell.set_facecolor("#F0F4F8" if row == 0 else "white")
        cell.get_text().set_color(INK)

    descriptions = (
        "On turn 7, the environment rejected guess(500.5) because the argument was a float. "
        "The next call used an integer, 450, outside the feasible interval [501, 504]. "
        "That was the last turn and the rollout failed.",
        "On turn 4, the environment rejected Guess(493) because it expects lowercase guess. "
        "The model retried the same number with guess(493), received “too high,” and then "
        "found the target with guess(474) on turn 6.",
        "The parser rejected guess((254 + 640) // 2) on turn 1. The model retried with the "
        "integer 447, then kept alternating arithmetic expressions with integer retries. "
        "Five of its nine turns failed to parse, including the last turn.",
    )
    cases = zip(TOOL_FAILURE_ROLLOUTS, descriptions, (0.622, 0.490, 0.358), strict=True)
    for page_number, ((phase, step, task_number, rollout), description, y) in enumerate(
        cases, start=TOOL_FAILURE_PAGE + 1,
    ):
        with rollout_path(step, task_number, rollout).open() as transcript:
            header = json.loads(transcript.readline())
        fig.text(0.09, y, f"{phase}  ·  step {step}  ·  policy version {header['policy_version']}",
                 fontsize=12, weight="bold", color=INK)
        outcome = "solved" if header["reward"] == 1 else "failed"
        fig.text(0.09, y - 0.024, f"{header['task_id']}  ·  rollout {rollout}  ·  {outcome}  ·  "
                 f"full trajectory on page {page_number}",
                 fontsize=9.5, color=MUTED)
        paragraph(fig, y - 0.047, description)

    fig.text(0.09, 0.225, "Recovery and recurrence", fontsize=13, weight="bold", color=INK)
    paragraph(fig, 0.198,
              "A useful retry preserves earlier feedback as well as fixing the call. The middle "
              "rollout did both. The late example shows how repeated parse errors spend turns even "
              "when individual retries succeed. Five of the six late failures came from that one "
              "rollout. The 126 rollouts saved at steps 45 and 50 had zero failed calls.")
    return fig


def full_tool_failure_rollout(phase, step, task_number, rollout, page_number):
    source = rollout_path(step, task_number, rollout)
    records = source.read_text().splitlines()
    header = json.loads(records[0])
    fig = page(f"Full trajectory — {phase.lower()}", page_number,
               f"Source data  •  {source.relative_to(ROOT)}")
    fig.text(0.09, 0.861, f"Step {step}  ·  {header['task_id']}  ·  rollout {rollout}  ·  "
             f"policy version {header['policy_version']}", fontsize=10.1, color=MUTED)
    fig.text(0.09, 0.832, "Original JSONL with line wrapping. Blank lines separate records. Turn indices start at 0.",
             fontsize=9.5, color=MUTED)
    wrapper = textwrap.TextWrapper(width=100, expand_tabs=False, replace_whitespace=False,
                                   drop_whitespace=False, break_on_hyphens=False)
    contents = "\n\n".join("\n".join(wrapper.wrap(record)) for record in records)
    fig.text(0.09, 0.793, contents, va="top", fontsize=8.0, fontfamily="monospace",
             color=INK, linespacing=1.25, parse_math=False)
    return fig


def main():
    train, evaluation, summary = read_run(P3)
    sync, sync_evaluation, _ = read_run(P2B)
    with PdfPages(OUTPUT, metadata={"Title": "Part 3 — Asynchronous GRPO on Number Search"}) as pdf:
        for build, args in ((learning_page, (train, evaluation, summary, sync, sync_evaluation)),
                            (diagnostics_page, (train, sync)), (rollout_page, ()),
                            (tool_failure_page, ())):
            figure = build(*args)
            pdf.savefig(figure)
            plt.close(figure)
        for page_number, example in enumerate(TOOL_FAILURE_ROLLOUTS, start=TOOL_FAILURE_PAGE + 1):
            figure = full_tool_failure_rollout(*example, page_number)
            pdf.savefig(figure)
            plt.close(figure)
    print(OUTPUT)


if __name__ == "__main__":
    main()
