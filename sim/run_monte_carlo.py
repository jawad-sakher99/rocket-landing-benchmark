"""Run every scenario many times and write a table and figures to sim/results/.

    python sim/run_monte_carlo.py --runs 1000
"""
import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from landing.controllers import CONTROLLERS
from landing.simulator import LandingSim, load_config

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def run_episode(seed, controller_name, scenario, config, keep_path=False):
    sim = LandingSim(config, scenario)
    observation = sim.reset(np.random.default_rng(seed))
    controller = CONTROLLERS[controller_name]()
    controller.reset(config)
    compute, path, done = [], [], False
    while not done:
        start = time.perf_counter()
        command = controller.act(observation, sim.time)
        compute.append(time.perf_counter() - start)
        if keep_path:
            path.append(np.append(sim.time, sim.state))
        observation, done = sim.step(command)
    if keep_path:
        path.append(np.append(sim.time, sim.state))
    result = {"controller": controller_name, "scenario": scenario, "seed": seed, **sim.metrics(),
              "compute_median_us": 1e6 * np.median(compute), "compute_max_us": 1e6 * max(compute)}
    return result, np.array(path)


def wilson(successes, n):
    """95% confidence interval for a success rate; unlike mean ± error it works near 0 and 1."""
    z, p = 1.96, successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(rows):
    def p95(key):
        return np.percentile([r[key] for r in rows], 95)
    n, successes = len(rows), sum(r["success"] for r in rows)
    low, high = wilson(successes, n)
    return {
        "controller": rows[0]["controller"], "scenario": rows[0]["scenario"], "runs": n,
        "success_pct": 100 * successes / n, "ci_low": 100 * low, "ci_high": 100 * high,
        "pos_err_p95_m": p95("position_error"), "v_vert_p95": p95("vertical_speed"),
        "v_horiz_p95": p95("horizontal_speed"), "tilt_p95_deg": p95("tilt_deg"),
        "propellant_mean_kg": np.mean([r["propellant_used"] for r in rows]),
        "glide_violation_pct": 100 * np.mean([r["glide_slope_violated"] for r in rows]),
        "compute_median_us": np.median([r["compute_median_us"] for r in rows]),
    }


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)


def plot(rows, summary, paths, config, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    ax = axes[0, 0]
    for path in paths:
        ax.plot(-path[:, 6], path[:, 3], color=BLUE, lw=0.7, alpha=0.4)
    style(ax, f"Descent profile ({len(paths)} runs, wind 5 m/s)", "descent speed (m/s)", "altitude (m)")

    ax = axes[0, 1]
    burn = paths[0]
    vehicle = config["vehicle"]
    ax.plot(burn[:, 0], np.linalg.norm(burn[:, 8:11], axis=1) / vehicle["thrust_max"] * 100, color=BLUE, lw=2)
    ax.axhline(100 * vehicle["thrust_min"] / vehicle["thrust_max"], color=MUTED, ls="--", lw=1)
    ax.text(burn[-1, 0], 100 * vehicle["thrust_min"] / vehicle["thrust_max"] - 1, "minimum throttle",
            color=MUTED, ha="right", va="top")
    ax.set_ylim(0, 105)
    style(ax, "Throttle in one run", "time (s)", "thrust (% of maximum)")

    ax = axes[1, 0]
    touchdowns = [r for r in rows if r["scenario"] == "wind_5"]
    for ok, color, marker, label in ((True, BLUE, "o", "success"), (False, ORANGE, "x", "failure")):
        group = [r for r in touchdowns if r["success"] == ok]
        ax.scatter([r["x"] for r in group], [r["y"] for r in group], s=14, c=color, marker=marker,
                   alpha=0.6, label=f"{label} ({len(group)})")
    ax.add_patch(plt.Circle((0, 0), config["landing_limits"]["pad_radius"], fill=False, color=MUTED))
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="upper right", framealpha=1, edgecolor="none")
    style(ax, "Touchdown points, wind 5 m/s (circle = pad)", "east (m)", "north (m)")

    ax = axes[1, 1]
    wind = [s for s in summary if s["scenario"].startswith("wind_")]
    speeds = [config["scenarios"][s["scenario"]]["wind_speed"] for s in wind]
    rate = np.array([s["success_pct"] for s in wind])
    errors = np.clip([rate - [s["ci_low"] for s in wind], [s["ci_high"] for s in wind] - rate], 0, None)
    ax.errorbar(speeds, rate, yerr=errors, color=BLUE, marker="o", ms=8, lw=2, capsize=4)
    ax.set_ylim(0, 105)
    style(ax, "Success rate vs wind (95% interval)", "steady wind (m/s)", "successful landings (%)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--controller", choices=CONTROLLERS, default="pid")
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, help="processes; use 1 when compute time matters")
    args = parser.parse_args()

    config = load_config()
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    seeds = range(args.first_seed, args.first_seed + args.runs)
    rows, summary = [], []
    with ProcessPoolExecutor(args.jobs) as pool:
        for scenario in config["scenarios"]:
            # Nominal has no randomness, so one run is the whole distribution.
            chosen = seeds[:1] if config["scenarios"][scenario]["dispersion_scale"] == 0 else seeds
            job = partial(run_episode, controller_name=args.controller, scenario=scenario, config=config)
            batch = [result for result, _ in pool.map(job, chosen, chunksize=10)]
            rows += batch
            summary.append(summarize(batch))
            s = summary[-1]
            print(f"{scenario:14} success {s['success_pct']:5.1f}% [{s['ci_low']:.1f}, {s['ci_high']:.1f}]  "
                  f"pos p95 {s['pos_err_p95_m']:5.2f} m  vz p95 {s['v_vert_p95']:5.2f}  "
                  f"vh p95 {s['v_horiz_p95']:4.2f} m/s  tilt p95 {s['tilt_p95_deg']:4.1f} deg  "
                  f"propellant {s['propellant_mean_kg']:.0f} kg  {s['compute_median_us']:.0f} us/step", flush=True)

    write_csv(out / f"{args.controller}_runs.csv", rows)
    write_csv(out / f"{args.controller}_summary.csv", summary)
    paths = [run_episode(s, args.controller, "wind_5", config, keep_path=True)[1] for s in seeds[:50]]
    plot(rows, summary, paths, config, out / f"{args.controller}.png")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
