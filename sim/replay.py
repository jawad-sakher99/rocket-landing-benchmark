"""See any Monte Carlo run in 3D. Run run_monte_carlo.py first.

    python sim/replay.py --scenario thrust_loss --run 42             one run, live 3D window
    python sim/replay.py --scenario thrust_loss --pick worst         the worst run
    python sim/replay.py --scenario thrust_loss --pick failed        a random failed run
    python sim/replay.py --controller pid convex --run 42            two controllers, same disturbances
    python sim/replay.py --scenario thrust_loss --run 42 --against wind_5   two scenarios
    python sim/replay.py --controller lqr --model 6dof               rigid-body model, shows the tilt
    python sim/replay.py --scenario thrust_loss --overview           all runs in one figure

Drag with the mouse to rotate the live window. Add --save to write a file instead.
"""
import argparse
import csv
import random
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation

from compare import BLUE, INK, MUTED, ORANGE, plt, style
from landing.controllers import CONTROLLERS
from landing.simulator import for_scenario, load_config
from run_monte_carlo import MODELS, SUFFIX, run_episode

HEIGHT = 42  # m, approximate height of a Falcon-9-like first stage
RESULTS = Path(__file__).parent / "results"


def tube(ax, base, top, radius, color, taper=1.0):
    """Draw a cylinder (or a cone when taper is 0) from base to top."""
    angle = np.linspace(0, 2 * np.pi, 13)
    ring = np.array([np.cos(angle), np.sin(angle), np.zeros_like(angle)]) * radius
    ends = np.stack([base[:, None] + ring, top[:, None] + ring * taper], axis=2)
    ax.plot_surface(*ends, color=color, linewidth=0, shade=taper == 1.0)


def draw(ax, path, i, title, color, result, config):
    ax.clear()
    i = min(i, len(path) - 1)
    position, velocity, mass, thrust = path[i, 1:4], path[i, 4:7], path[i, 7], path[i, 8:11]
    vehicle, limits = for_scenario(config, result["scenario"])["vehicle"], config["landing_limits"]

    # The camera zooms in during the descent; the rocket is drawn larger than life when far away.
    view = max(90, 1.25 * position[2] + 60)
    size = max(1.0, view / 350)
    angle = np.linspace(0, 2 * np.pi, 60)
    pad = max(limits["position_error"], view / 40)
    ax.plot(pad * np.cos(angle), pad * np.sin(angle), 0, color=INK, lw=2)
    trail = path[:i + 1][path[:i + 1, 3] <= view]
    ax.plot(trail[:, 1], trail[:, 2], trail[:, 3], color=color, lw=2)

    # The 3-DoF model has no attitude, so its rocket is drawn upright.
    up = path[i, 11:14] if path.shape[1] > 11 else np.array([0.0, 0.0, 1.0])
    tube(ax, position, position + up * HEIGHT * size, 2.5 * size, "#c9ced6")
    throttle = np.linalg.norm(thrust) / vehicle["thrust_max"]
    if throttle > 0.02 and i < len(path) - 1:
        flame = thrust / np.linalg.norm(thrust) * throttle * 40 * size
        tube(ax, position, position - flame, 2 * size, "#ff9500", taper=0.0)

    ax.set(xlim=(-view / 3, view / 3), ylim=(-view / 3, view / 3), zlim=(0, view))
    ax.set_box_aspect((2, 2, 3))
    ax.set_xlabel("east (m)", color=MUTED)
    ax.set_ylabel("north (m)", color=MUTED)
    ax.set_zlabel("altitude (m)", color=MUTED)
    ax.locator_params(nbins=4, axis="x")
    ax.locator_params(nbins=4, axis="y")
    ax.set_title(title, color=INK, fontsize=15, fontweight="bold")
    ax.text2D(-0.18, 0.97, f"time      {path[i, 0]:6.1f} s\naltitude  {position[2]:6.0f} m\n"
              f"descent   {-velocity[2]:6.1f} m/s\nthrottle  {100 * throttle:6.0f} %\n"
              f"fuel left {mass - path[-1, 7] + result['propellant_left']:6.0f} kg"
              + (f"\ntilt      {np.degrees(np.arccos(min(up[2], 1.0))):6.1f} deg" if path.shape[1] > 11 else ""),
              transform=ax.transAxes, family="monospace", fontsize=11, va="top", color=INK)
    if i == len(path) - 1:
        verdict = "LANDED SAFELY" if result["success"] else "FAILED"
        if path.shape[1] > 11:
            limits = {**limits, **config["attitude"]["landing_limits"]}
        # Show the number that decided it: the one furthest past, or closest to, its limit.
        name = max(limits, key=lambda key: result[key] / limits[key])
        unit = "m" if name == "position_error" else "m/s" if "speed" in name else "deg/s" if "rate" in name else "deg"
        ax.text2D(0.5, -0.1, f"{verdict}: {name.replace('_deg', '').replace('_', ' ')} {result[name]:.1f} {unit} "
                  f"(limit {limits[name]} {unit})", transform=ax.transAxes, ha="center",
                  fontsize=13, fontweight="bold", color=INK,
                  bbox={"facecolor": "white", "edgecolor": color, "linewidth": 2.5, "pad": 7})


def recorded_runs(controller, scenario, model):
    """Runs of one controller and scenario from the last Monte Carlo study."""
    path = RESULTS / f"{controller}{SUFFIX[model]}_runs.csv"
    if not path.exists():
        raise SystemExit(f"No results yet. Run sim/run_monte_carlo.py --controller {controller} --model {model} first.")
    with open(path, newline="") as f:
        return [row for row in csv.DictReader(f) if row["scenario"] == scenario]


def pick_run(controller, scenario, how, limits, model):
    rows = recorded_runs(controller, scenario, model)
    if how == "failed":
        rows = [row for row in rows if row["success"] == "False"]
    if not rows:
        raise SystemExit(f"No matching runs for {scenario}.")
    if how == "failed":
        return int(random.choice(rows)["seed"])
    # Worst = furthest past any landing limit.
    return int(max(rows, key=lambda r: max(float(r[name]) / limits[name] for name in limits))["seed"])


def replay(cases, run, config, save, model):
    """`cases` is a list of (controller, scenario), shown side by side with the same seed."""
    runs = [run_episode(run, controller, scenario, config, keep_path=True, model=model) for controller, scenario in cases]
    fig = plt.figure(figsize=(6.4 * len(runs) + 1, 7.2))
    axes = [fig.add_subplot(1, len(runs), k + 1, projection="3d") for k in range(len(runs))]
    fig.subplots_adjust(left=0.2 if len(runs) == 1 else 0.1, right=0.95, bottom=0.13, top=0.93, wspace=0.25)
    for ax in axes:
        ax.view_init(elev=12, azim=-50)
    fps = config["sim"]["control_hz"]  # one path point per control step
    frames = max(len(path) for _, path in runs) + 4 * fps  # hold the verdict for 4 s

    def frame(i):
        for ax, (controller, scenario), (result, path) in zip(axes, cases, runs):
            draw(ax, path, i, f"{controller.upper()}: {scenario}, run {run}", BLUE if result["success"] else ORANGE, result, config)

    if save:
        out = RESULTS / f"replay_{'_vs_'.join('_'.join(case) for case in cases)}_{run}.mp4"
        writer = FFMpegWriter(fps=fps, extra_args=["-pix_fmt", "yuv420p"])
        FuncAnimation(fig, frame, frames=frames).save(out, writer=writer, dpi=100)
        print(f"Saved {out}")
        return
    start = time.perf_counter()
    # Follow the clock, so a slow computer skips frames instead of slowing the landing down.
    animation = FuncAnimation(fig, lambda _: frame(int((time.perf_counter() - start) * fps) % frames),
                              interval=30, cache_frame_data=False)
    plt.show()
    return animation


def overview(controller, scenario, config, save, model):
    seeds = [int(row["seed"]) for row in recorded_runs(controller, scenario, model)]
    job = partial(run_episode, controller_name=controller, scenario=scenario, config=config, keep_path=True,
                  model=model)
    with ProcessPoolExecutor(6) as pool:
        runs = list(pool.map(job, seeds, chunksize=10))

    fig = plt.figure(figsize=(13, 6.5))
    space = fig.add_subplot(1, 2, 1, projection="3d")
    profile = fig.add_subplot(1, 2, 2)
    failures = sum(not result["success"] for result, _ in runs)
    labels = {True: f"success ({len(runs) - failures})", False: f"failure ({failures})"}
    for result, path in runs:
        ok = result["success"]
        look = {"color": BLUE if ok else ORANGE, "lw": 0.6, "alpha": 0.35}
        space.plot(*path[::5, 1:4].T, **look)
        profile.plot(-path[:, 6], path[:, 3], **look)
    for ok, color in ((True, BLUE), (False, ORANGE)):
        profile.plot([], [], color=color, lw=2, label=labels[ok])
    limit = config["landing_limits"]["vertical_speed"]
    profile.axvline(limit, color=MUTED, ls="--", lw=1)
    profile.text(limit + 0.1, 19.5, "touchdown speed limit", color=MUTED, va="top")
    profile.set(xlim=(0, 22), ylim=(0, 20))
    profile.legend(loc="lower right", frameon=False)
    style(profile, "Last 20 metres", "descent speed (m/s)", "altitude (m)")
    space.set(xlabel="east (m)", ylabel="north (m)", zlabel="altitude (m)")
    space.set_title(f"All {len(runs)} trajectories: {controller.upper()}, {scenario}", loc="left", color=INK, fontsize=11)
    space.locator_params(nbins=5)
    space.view_init(elev=12, azim=-50)
    fig.tight_layout()
    if save:
        out = RESULTS / f"overview_{controller}{SUFFIX[model]}_{scenario}.png"
        fig.savefig(out, dpi=150)
        print(f"Saved {out}")
    else:
        plt.show()


def main():
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", choices=config["scenarios"], default="wind_5")
    parser.add_argument("--controller", nargs="+", choices=CONTROLLERS, default=["pid"],
                        help="one, or several to compare side by side")
    what = parser.add_mutually_exclusive_group()
    what.add_argument("--run", type=int, default=0, help="run number (the seed)")
    what.add_argument("--pick", choices=("worst", "failed"))
    what.add_argument("--overview", action="store_true")
    parser.add_argument("--against", choices=config["scenarios"], help="second scenario, same run number")
    parser.add_argument("--save", action="store_true", help="write a file instead of opening a window")
    parser.add_argument("--model", choices=MODELS, default="3dof")
    args = parser.parse_args()
    if args.run < 0:
        parser.error("--run must be 0 or more")

    if not args.save:
        plt.switch_backend("TkAgg")
    if args.overview:
        overview(args.controller[0], args.scenario, config, args.save, args.model)
        return
    run = pick_run(args.controller[0], args.scenario, args.pick, config["landing_limits"], args.model) if args.pick else args.run
    print(f"{args.scenario}, run {run}")
    scenarios = [args.against, args.scenario] if args.against else [args.scenario]
    replay([(c, s) for c in args.controller for s in scenarios], run, config, args.save, args.model)


if __name__ == "__main__":
    main()
