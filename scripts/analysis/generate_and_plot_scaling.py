"""Time how long PhantomEnvironments takes to generate fictional Wikipedias of growing size, and plot it.

Each run, one size with one seed, happens in its own process: its peak memory is its own, and a run that runs
out of memory is skipped instead of ending the sweep. Each run appends a line to out__scaling/results.jsonl,
and the plot, assets/scaling.png, shows the mean time per size over the seeds with standard error bars.

Usage, from the repo root:

    # Generate and time each size, then plot
    uv run --with matplotlib --with pandas python scripts/analysis/generate_and_plot_scaling.py \
        --sizes 1e3 1e4 1e5 1e6 1e7 --seeds 1 2 3

    # Plot again from the results, without generating
    uv run --with matplotlib --with pandas python scripts/analysis/generate_and_plot_scaling.py --plot_only
"""

import argparse
import dataclasses
import json
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter

# Articles in English Wikipedia, as of July 2026 (Wikipedia:Statistics)
ENGLISH_WIKIPEDIA_ARTICLES = 7_209_792

# The figure's style: Lato, a white card on a light grey page, and red points
FONT = "Lato"
PAGE, CARD, CARD_EDGE = "#f4f4f4", "#ffffff", "#e2e2e2"
INK, MUTED, AXIS, GRID = "#1f2329", "#6b7280", "#8a8f96", "#dcdee2"
LINE, POINT = "#3a3d42", "#ec4647"


def time_generation(size: int, seed: int, output_dir: Path, num_workers: int) -> dict[str, float]:
    """Generate one environment with the pw preset and time it.

    Args:
        size: Target number of people, and so of articles.
        seed: Seed for the universe and the questions.
        output_dir: Where to write the environment, which is deleted afterwards.
        num_workers: Processes the generator uses.

    Returns:
        The run's size, seed, wall-clock seconds, number of people, workers and peak memory in GB.
    """
    import phantom_envs

    config = dataclasses.replace(
        phantom_envs.PRESETS["pw"], size=size, seed=seed, avoid_loops=True, questions_per_template=200
    )
    start = time.perf_counter()
    env = phantom_envs.generate(output_dir, config, num_workers=num_workers, overwrite=True)
    seconds = time.perf_counter() - start
    # The peak resident memory of this process: in bytes on macOS, in KB on Linux
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_gb = peak / 1e9 if sys.platform == "darwin" else peak / 1e6
    shutil.rmtree(output_dir)
    return {
        "size": size,
        "seed": seed,
        "wall_s": seconds,
        "people": env.manifest["num_people"],
        "num_workers": num_workers,
        "peak_rss_gb": peak_gb,
    }


def sweep(sizes: list[int], seeds: list[int], results: Path, scratch: Path, num_workers: int) -> None:
    """Time every size with every seed, each in a fresh process, and append each run's result to `results`.

    Args:
        sizes: Target numbers of people.
        seeds: Seeds to run each size with.
        results: The JSONL file to append the results to.
        scratch: Where the environments are written while they are timed.
        num_workers: Processes the generator uses.
    """
    results.parent.mkdir(parents=True, exist_ok=True)
    for size in sizes:
        for seed in seeds:
            command = [
                sys.executable,
                __file__,
                "--run_one",
                str(size),
                str(seed),
                str(scratch / f"{size}-{seed}"),
            ]
            run = subprocess.run(
                [*command, "--num_workers", str(num_workers)], capture_output=True, text=True
            )
            if run.returncode != 0:
                # Most often the run ran out of memory: skip it and go on with the sweep
                print(f"size={size} seed={seed} failed with exit code {run.returncode}", file=sys.stderr)
                continue
            line = run.stdout.strip().splitlines()[-1]
            print(line, flush=True)
            with results.open("a") as f:
                f.write(line + "\n")


def duration(seconds: float) -> str:
    """Format a duration in seconds, or in minutes from one minute on."""
    return f"{seconds:.1f} s" if seconds < 60 else f"{seconds / 60:.1f} min"


def plot(results: Path, figure: Path) -> pd.DataFrame:
    """Plot the mean generation time against the number of articles, on log scales.

    Args:
        results: The JSONL file of the sweep's runs.
        figure: The PNG to write.

    Returns:
        Per size: the mean number of people, the mean time, its standard error, and the number of runs.
    """
    runs = pd.read_json(results, lines=True)
    stats = (
        runs.groupby("size")
        .agg(people=("people", "mean"), mean=("wall_s", "mean"), sem=("wall_s", "sem"), n=("wall_s", "size"))
        .reset_index()
    )

    if any(f.name == FONT for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = FONT
    fig = plt.figure(figsize=(11, 5.6), facecolor=PAGE)
    # The card the plot sits on, drawn under it
    fig.patches.append(
        FancyBboxPatch(
            (0.012, 0.022),
            0.976,
            0.956,
            boxstyle="round,pad=0,rounding_size=0.025",
            transform=fig.transFigure,
            facecolor=CARD,
            edgecolor=CARD_EDGE,
            linewidth=1.2,
            mutation_aspect=11 / 5.6,
            zorder=-1,
        )
    )
    ax = fig.add_axes((0.115, 0.17, 0.85, 0.77), facecolor="none")

    # The standard error bars are drawn, though they are usually smaller than the points
    ax.errorbar(
        stats["people"],
        stats["mean"],
        yerr=stats["sem"].fillna(0),
        color=LINE,
        linewidth=2,
        ecolor=LINE,
        elinewidth=1.2,
        capsize=4,
        zorder=2,
    )
    ax.scatter(stats["people"], stats["mean"], s=130, color=POINT, edgecolor="white", linewidth=1.2, zorder=3)
    last = len(stats) - 1
    for i, row in stats.iterrows():
        # Each time above and to the left of its point, and the last one to the right
        offset, align = ((12, 0), ("left", "center")) if i == last else ((-8, 12), ("right", "bottom"))
        ax.annotate(
            duration(row["mean"]),
            (row["people"], row["mean"]),
            xytext=offset,
            textcoords="offset points",
            ha=align[0],
            va=align[1],
            fontsize=17,
            fontweight="bold",
            color=INK,
        )

    ax.axvline(ENGLISH_WIKIPEDIA_ARTICLES, color="#55595f", linewidth=1.6, linestyle=(0, (5, 4)), zorder=1)
    ax.text(
        ENGLISH_WIKIPEDIA_ARTICLES * 0.86,
        7,
        "English Wikipedia\n(7.2M articles,\nJuly 2026)",
        ha="right",
        va="center",
        fontsize=15,
        color=MUTED,
        linespacing=1.2,
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(400, 4e7)
    ax.set_ylim(1, 1800)
    ax.xaxis.set_major_locator(FixedLocator([1e3, 1e4, 1e5, 1e6, 1e7]))
    ax.set_xticklabels(["1K", "10K", "100K", "1M", "10M"])
    ax.yaxis.set_major_locator(FixedLocator([1, 10, 60, 600]))
    ax.set_yticklabels(["1 s", "10 s", "1 min", "10 min"])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_minor_locator(LogLocator(subs=range(2, 10)))
        axis.set_minor_formatter(NullFormatter())
    ax.tick_params(which="both", colors=AXIS, labelcolor=INK, labelsize=15)
    ax.tick_params(which="major", length=6)
    ax.tick_params(which="minor", length=3)
    ax.grid(True, which="major", color=GRID, linestyle=(0, (4, 4)), linewidth=0.9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.set_xlabel("Size of fictional Wikipedia", fontsize=16, color=INK, labelpad=8)
    ax.set_ylabel("Time to generate", fontsize=16, color=INK, labelpad=8)

    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=200, facecolor=PAGE)
    return stats


def main(args: argparse.Namespace) -> None:
    """Time one run, or sweep the sizes and plot, or only plot."""
    if args.run_one:
        size, seed, output_dir = args.run_one
        print(json.dumps(time_generation(int(size), int(seed), Path(output_dir), args.num_workers)))
        return
    if not args.plot_only:
        sweep([int(size) for size in args.sizes], args.seeds, args.results, args.scratch, args.num_workers)
    stats = plot(args.results, args.figure)
    print(stats.to_string(index=False, float_format=lambda value: f"{value:,.2f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--sizes", nargs="+", type=float, default=[1e3, 1e4, 1e5, 1e6, 1e7], help="Target numbers of people."
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[1, 2, 3], help="Seeds to run each size with."
    )
    parser.add_argument("--num_workers", type=int, default=8, help="Processes the generator uses.")
    parser.add_argument(
        "--results", type=Path, default=Path("out__scaling/results.jsonl"), help="The JSONL file of the runs."
    )
    parser.add_argument(
        "--scratch", type=Path, default=Path("/tmp/phantom_scaling"), help="Where environments are written."
    )
    parser.add_argument("--figure", type=Path, default=Path("assets/scaling.png"), help="The PNG to write.")
    parser.add_argument("--plot_only", action="store_true", help="Plot the results without generating.")
    # Used by the sweep to time one run in a fresh process
    parser.add_argument("--run_one", nargs=3, metavar=("SIZE", "SEED", "OUTPUT_DIR"), help=argparse.SUPPRESS)
    main(parser.parse_args())
