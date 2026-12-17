"""Random search over a controller's settings, with the same budget for every controller.

    python sim/tune.py --controller lqr

Uses seeds from 100000 up only. Seeds 0 to 999 are for reporting.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from landing.controllers import CONTROLLERS
from landing.simulator import load_config
from run_monte_carlo import MODELS, run_episode

SCENARIOS = "wind_0", "wind_10", "wind_20", "thrust_loss", "late_ignition", "min_throttle_57"
SPACE = {
    "pid": {"design_throttle": (0.60, 0.85), "touchdown_speed": (0.6, 1.6), "kp_vertical": (1.0, 4.0),
            "ki_vertical": (0.0, 0.6), "kp_lateral": (0.05, 0.3), "kd_lateral": (0.3, 1.2)},
    "lqr": {"design_throttle": (0.60, 0.85), "touchdown_speed": (0.6, 1.6),
            "vertical_max": {"integral": (0.5, 5.0), "speed": (0.2, 1.0), "command": (3.0, 3.0)},
            "lateral_max": {"integral": (30.0, 200.0), "position": (8.0, 60.0), "speed": (2.0, 10.0),
                            "command": (2.0, 2.0)}},
    "convex": {"throttle_ceiling": (0.68, 0.82), "weak_ceiling": (0.90, 1.0), "final_ceiling": (0.60, 0.75),
               "touchdown_speed": (0.6, 1.4), "kp_vertical": (1.5, 4.0), "kp_lateral": (0.2, 0.6),
               "kd_lateral": (0.6, 1.4)},
}
# The rigid body turns slowly, so 6-DoF also searches gentler sideways feedback. Other ranges are unchanged.
SPACE_6DOF = {
    "pid": {**SPACE["pid"], "kp_lateral": (0.01, 0.3), "kd_lateral": (0.1, 1.2)},
    "lqr": {**SPACE["lqr"], "lateral_max": {"integral": (30.0, 400.0), "position": (8.0, 200.0),
                                            "speed": (2.0, 20.0), "command": (2.0, 2.0)}},
    "convex": {**SPACE["convex"], "kp_lateral": (0.02, 0.6), "kd_lateral": (0.1, 1.4)},
}


def sample(space, rng):
    return {name: sample(bounds, rng) if isinstance(bounds, dict) else round(float(rng.uniform(*bounds)), 3)
            for name, bounds in space.items()}


def fly(job):
    index, settings, controller, scenario, seed, config, model = job
    result, _ = run_episode(seed, controller, scenario, config, settings=settings, model=model)
    return index, scenario, result["success"], result["propellant_used"]


def score(pool, candidates, controller, seeds, config, model):
    """Average success over the scenarios, then least propellant. Best first."""
    jobs = [(i, c, controller, scenario, seed, config, model)
            for (i, c), scenario, seed in product(enumerate(candidates), SCENARIOS, seeds)]
    flown = list(pool.map(fly, jobs, chunksize=4))
    scored = []
    for i, candidate in enumerate(candidates):
        mine = [f for f in flown if f[0] == i]
        by_scenario = {s: round(100 * np.mean([f[2] for f in mine if f[1] == s])) for s in SCENARIOS}
        scored.append((np.mean([f[2] for f in mine]), -np.mean([f[3] for f in mine]), by_scenario, candidate))
    return sorted(scored, key=lambda row: row[:2], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--controller", choices=SPACE, required=True)
    parser.add_argument("--candidates", type=int, default=32)
    parser.add_argument("--model", choices=MODELS, default="3dof")
    parser.add_argument("--jobs", type=int)
    args = parser.parse_args()
    config, rng = load_config(), np.random.default_rng(0)
    # The first candidate is the current setting.
    candidates = [{}] + [sample((SPACE_6DOF if args.model == "6dof" else SPACE)[args.controller], rng) for _ in range(args.candidates - 1)]
    with ProcessPoolExecutor(args.jobs) as pool:
        first = score(pool, candidates, args.controller, range(100000, 100012), config, args.model)
        # A second round on new seeds, so the winner is not just the luckiest of the first.
        final = score(pool, [row[3] for row in first[:5]], args.controller, range(101000, 101040), config, args.model)
    for success, propellant, by_scenario, settings in final:
        print(f"{100 * success:5.1f}%  {-propellant:.0f} kg  {by_scenario}\n       {settings}")


if __name__ == "__main__":
    main()
