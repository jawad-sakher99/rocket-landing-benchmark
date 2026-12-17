"""Compare every controller that has results: a table and one figure in sim/results/.

    python sim/compare.py            from the CSV files of run_monte_carlo.py
    python sim/compare.py --timing   also measure compute time, one process, nothing else running
    python sim/compare.py --model 6dof
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from landing.controllers import CONTROLLERS
from landing.simulator import load_config
from run_monte_carlo import MODELS, SUFFIX, run_episode, wilson

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED = "#191919", "#666666"
COLORS = {"pid": BLUE, "lqr": ORANGE, "convex": AQUA, "rl": YELLOW}
MARKERS = {"pid": "o", "lqr": "s", "convex": "D", "rl": "^"}
RESULTS = Path(__file__).parent / "results"


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def load(suffix):
    """{(controller, scenario): {seed: row}} restricted to seeds every controller has flown."""
    runs = {}
    for name in CONTROLLERS:
        path = RESULTS / f"{name}{suffix}_runs.csv"
        if path.exists():
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    runs.setdefault((name, row["scenario"]), {})[int(row["seed"])] = row
    controllers = list(dict.fromkeys(name for name, _ in runs))
    if not controllers:
        raise SystemExit("No results yet. Run sim/run_monte_carlo.py first.")
    for scenario in {s for _, s in runs}:
        shared = set.intersection(*(set(runs.get((c, scenario), {})) for c in controllers))
        for c in controllers:
            runs[c, scenario] = {seed: runs[c, scenario][seed] for seed in sorted(shared)}
    return controllers, runs


def column(rows, key):
    return np.array([float(row[key]) for row in rows.values()])


def rate(rows):
    wins, n = sum(row["success"] == "True" for row in rows.values()), len(rows)
    low, high = wilson(wins, n)
    return 100 * wins / n, 100 * low, 100 * high


def table(controllers, runs, scenarios):
    lines = ["| Scenario | Runs | " + " | ".join(f"{c.upper()} success %" for c in controllers) + " | "
             + " | ".join(f"{c.upper()} propellant kg" for c in controllers) + " |",
             "|---" * (2 + 2 * len(controllers)) + "|"]
    for s in scenarios:
        cells = [s, str(len(runs[controllers[0], s]))]
        cells += ["{:.1f} [{:.1f}, {:.1f}]".format(*rate(runs[c, s])) for c in controllers]
        # Only runs that every controller landed, so the propellant numbers compare like with like.
        landed = [seed for seed in runs[controllers[0], s]
                  if all(runs[c, s][seed]["success"] == "True" for c in controllers)]
        cells += [f"{np.mean([float(runs[c, s][i]['propellant_used']) for i in landed]):.0f}" if landed else "n/a"
                  for c in controllers]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n\nBrackets: 95% Wilson interval. Propellant: mean over runs all controllers landed.\n"


def figure(controllers, runs, scenarios, config, suffix):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    everything = [s for s in scenarios if len(runs[controllers[0], s]) > 1]
    winds = [s for s in everything if s.startswith("wind_")]
    faults = [s for s in everything if s not in winds]
    offsets = np.linspace(-1, 1, len(controllers)) if len(controllers) > 1 else [0]

    for ax, group, spread in ((axes[0, 0], winds, 0.35), (axes[0, 1], faults, 0.25)):
        for c, offset in zip(controllers, offsets):
            p, low, high = np.array([rate(runs[c, s]) for s in group]).T
            x = (np.array([config["scenarios"][s]["wind_speed"] for s in group]) if group is winds
                 else np.arange(len(group))) + offset * spread
            ax.errorbar(x, p, yerr=np.clip([p - low, high - p], 0, None), color=COLORS[c], marker=MARKERS[c],
                        ms=8, lw=2, ls="-" if group is winds else "", capsize=3, label=c.upper())
            if group is faults:
                for xi, value in zip(x, p):
                    ax.annotate(f"{value:.0f}", (xi, value), (9, 0), textcoords="offset points",
                                va="center", color=INK, fontsize=9)
        ax.set_ylim(-3, 108)
    style(axes[0, 0], "Success rate vs wind", "steady wind (m/s)", "successful landings (%)")
    axes[0, 0].legend(frameon=False, loc="lower left")
    style(axes[0, 1], "Success rate under faults (wind 5 m/s)", "", "successful landings (%)")
    axes[0, 1].set_xticks(range(len(faults)), [f.replace("_", " ") for f in faults])
    axes[0, 1].set_xlim(-0.6, len(faults) - 0.3)

    limit = config["landing_limits"]["vertical_speed"]
    for ax, s in ((axes[1, 0], "wind_5"), (axes[1, 1], "thrust_loss")):
        for c in controllers:
            speeds = np.sort(column(runs[c, s], "vertical_speed"))
            ax.step(speeds, 100 * np.arange(1, len(speeds) + 1) / len(speeds), color=COLORS[c], lw=2,
                    where="post", label=c.upper())
        ax.axvline(limit, color=MUTED, ls="--", lw=1)
        ax.text(limit + 0.06, 4, "limit", color=MUTED)
        ax.set(xlim=(0, 5), ylim=(0, 103))
        ax.legend(frameon=False, loc="lower right")
        style(ax, f"Touchdown speed: {s.replace('_', ' ')}", "vertical speed at touchdown (m/s)",
              "runs at or below this speed (%)")
    fig.tight_layout()
    fig.savefig(RESULTS / f"comparison{suffix}.png", dpi=150)


def timing(controllers, config, model, runs=10):
    """Median step and worst step in milliseconds, in this process, on tuning seeds."""
    lines = ["| Controller | Median step ms | Worst step ms |", "|---|---|---|"]
    for c in controllers:
        flown = [run_episode(100000 + i, c, "wind_5", config, model=model)[0] for i in range(runs + 1)][1:]  # first one compiles
        lines.append(f"| {c.upper()} | {np.median([r['compute_median_us'] for r in flown]) / 1000:.3f} "
                     f"| {max(r['compute_max_us'] for r in flown) / 1000:.1f} |")
    return "\n".join(lines) + f"\n\nThe control period is {1000 / config['sim']['control_hz']:.0f} ms.\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--model", choices=MODELS, default="3dof")
    args = parser.parse_args()
    config = load_config()
    suffix = SUFFIX[args.model]
    controllers, runs = load(suffix)
    scenarios = [s for s in config["scenarios"] if (controllers[0], s) in runs]
    text = table(controllers, runs, scenarios)
    if args.timing:
        text += "\n" + timing(controllers, config, args.model)
    (RESULTS / f"comparison{suffix}.md").write_text(text, encoding="utf-8")
    figure(controllers, runs, scenarios, config, suffix)
    print(text)


if __name__ == "__main__":
    main()
