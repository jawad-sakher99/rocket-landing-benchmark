# Progress

Living record of the project, so anyone can pick it up. Update it with every change that moves the work forward.

Last updated: 2026-12-18 (6-DoF runs done)

## Goal

An open benchmark for reusable-booster landing. It compares classic control (PID, LQR), optimization
(convex guidance with replanning) and, later, learned control (RL), under the same disturbances and faults.
Every controller flies the same seeds, so results are paired run by run.

## Where things are

| Path | What it is |
|---|---|
| `sim/configs/b1.yaml` | The benchmark booster (Falcon-9 class, public estimates), disturbances, landing limits, scenarios. Every value is labelled with its source. |
| `sim/configs/v1.yaml` | A published Mars landing case, used only to check the convex planner. |
| `sim/landing/simulator.py` | 3-DoF point-mass model: physics, disturbances, faults, metrics. |
| `sim/landing/sixdof.py` | 6-DoF rigid-body model with a gimbaled engine and air forces that depend on tilt. |
| `sim/landing/guidance.py` | Minimum-fuel trajectory planner (lossless convexification, SOCP). |
| `sim/landing/controllers.py` | PID, LQR and convex controllers, with their tuned settings. |
| `sim/tune.py` | Random search with the same budget for every controller, on tuning seeds only. |
| `sim/run_monte_carlo.py` | Flies one controller on every scenario and writes CSVs to `sim/results/`. |
| `sim/compare.py` | Table and figure over the runs every controller has flown. |
| `sim/replay.py` | 3D view of any run, controllers side by side, or all runs at once. |
| `sim/test_*.py` | 20 tests: physics, planner against the published case, 6-DoF physics. |
| `docs/comparison.png` | The 3-DoF comparison figure. |
| `firmware/` | Minimal ESP32 project (builds, not used yet). |

How to run everything is in the README.

## Rules that keep the comparison fair

- Seed `i` gives every controller the same disturbances.
- Seeds 0 to 999 are for reporting only. Tuning uses seeds from 100000 up.
- Each controller gets 32 random candidates on 12 seeds and 6 scenarios. The best 5 then fly 40 new seeds,
  and the highest mean success wins.
- The landing limits (10 m, 2 m/s down, 1 m/s sideways) were fixed before any controller flew. Never relax them.
- Controllers know the nominal vehicle only, not the dispersions, the wind or the fault.

## Done

1. 3-DoF simulator with dispersions, wind, sensor noise and three faults (15% thrust loss, 0.5 s late
   ignition, 57% minimum throttle).
2. Convex planner checked against the published Mars case: 398.9 kg against 399.4 kg. This needs
   `alpha = 5.086e-4`, not the printed 4.53e-4. The difference matches the 27 degree engine cant of the same
   lander in an earlier paper; that cause is our inference. Out-of-reach case: 382 m miss against 404 m.
3. PID, LQR and convex controllers, tuned with the same budget, then 1,000 runs per scenario each.
4. 3D replay of any run, any controller, either model.
5. First 6-DoF model with physics tests, and a shared steering layer that accounts for the sideways air force.

## 3-DoF results (same 1,000 runs for each controller)

| Scenario | PID | LQR | Convex |
|---|---|---|---|
| Wind 0 m/s | 94.4% | 97.1% | 89.4% |
| Wind 5 m/s | 94.3% | 96.6% | 89.3% |
| Wind 10 m/s | 93.4% | 94.7% | 89.4% |
| Wind 15 m/s | 91.7% | 90.7% | 89.4% |
| Wind 20 m/s | 89.7% | 82.1% | 87.8% |
| 15% thrust loss | 83.5% | 62.6% | 97.9% |
| Late ignition | 89.9% | 96.3% | 81.9% |
| 57% minimum throttle | 0.9% | 87.5% | 92.6% |
| Propellant (wind 5, runs all landed) | 4296 kg | 3669 kg | 3647 kg |
| Worst compute step (period is 50 ms) | 0.5 ms | 1.0 ms | 216 ms |

Figure: `docs/comparison.png`. 95% intervals are in `sim/results/comparison.md` after running `compare.py`.

What it shows:
- No controller wins everywhere. Convex is best under faults, LQR in light wind.
- Lighting early survives a weak engine; lighting late survives a high minimum throttle. The tuned PID
  chose the first and loses the 57% minimum-throttle case.
- Convex wind failures are almost all touchdowns at 2.0 to 2.4 m/s. Its tuned setting traded that for
  fault tolerance. It was not re-tuned, to keep the budgets equal.
- Convex's worst step is 216 ms, while it decides when to light the engine. Real hardware would need a
  faster solver or a precomputed answer.

## 6-DoF findings so far

- Controllers built for a point mass do not land the rigid body unchanged.
- While falling fast, leaning the rocket makes a sideways air force larger than the sideways thrust, and in
  the opposite direction. Steering by tilt reverses above about 185 m/s. The rocket takes about 2 s to swing
  to the other side, so sideways speed builds up before it can brake.
- The normal force slope (3 per radian) and center of pressure (3 m) are our assumptions and need sources
  before any 6-DoF result is published.

- Tuning with the same budget does not rescue the 3-DoF controllers on the rigid body. Best mean success
  over the six tuning scenarios: PID 7%, LQR 16% (its 3-DoF settings won), convex 0.4%. Results per
  candidate: `sim/results/tune_6dof_*.txt`. The settings are stored in `SIXDOF` in `controllers.py`.
- Main failure: too much sideways speed at touchdown. The commands assume the thrust can point anywhere at
  once, but the rocket turns at most 10 degrees per second, so late sideways corrections overshoot.

## 6-DoF results (same 1,000 runs, controllers built for 3-DoF)

| Scenario | PID | LQR | Convex |
|---|---|---|---|
| Nominal | 100% | 100% | 0% |
| Wind 0 m/s | 12.3% | 35.8% | 0.1% |
| Wind 5 m/s | 9.4% | 27.2% | 0% |
| Wind 10 m/s | 6.6% | 2.3% | 0% |
| Wind 15 m/s | 1.6% | 0% | 0% |
| Wind 20 m/s | 0.2% | 0% | 0% |
| 15% thrust loss | 19.2% | 9.1% | 0% |
| Late ignition | 5.1% | 22.5% | 0% |
| 57% minimum throttle | 3.6% | 18.4% | 0% |

Figure: `docs/comparison_6dof.png`. In almost every failure the 95th percentile sideways speed at touchdown is
12 to 23 m/s against the 1 m/s limit. Convex misses even the undisturbed case by plenty: its plan uses the full
tilt cone until the last moment, which the slow-turning rocket cannot follow. The gap between 3-DoF and 6-DoF
is the main result so far: a point-mass benchmark overstates every controller.

## In progress

- Nothing running.

## Next

1. Controllers that know the rocket turns slowly: a tilt-rate limit in the convex plan, and lag-aware gains for PID and LQR.
2. Source the aerodynamic numbers.
3. RL controller through `sim/landing/gym_env.py` (RTX 2050, 4 GB).
4. Not built yet: shared state estimator (EKF), sensor latency, GNSS dropout and bias, gimbal faults.
