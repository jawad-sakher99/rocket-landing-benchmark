# Status, paused 2026-12-13

Done: 3-DoF simulator, PID, LQR and convex controllers, tuning of all three, 3D replay, first 6-DoF model,
and 1,000 runs per scenario for PID and LQR.

Not done: the convex study. It was stopped after two scenarios and must start again from the beginning,
because runs are only written at the end. First look: 89.0% [86.9, 90.8] in `wind_0`, with a 95th
percentile touchdown speed of 2.10 m/s against the 2 m/s limit.

## Resume here

```powershell
.\.venv\Scripts\python.exe sim\run_monte_carlo.py --controller convex --runs 1000 --jobs 8
.\.venv\Scripts\python.exe sim\compare.py --timing
```

Then: give 6-DoF guidance that knows the sideways air force, source its aerodynamic numbers, and add RL.

## PID against LQR, same disturbances

| Scenario | Runs | PID success % | LQR success % | PID propellant kg | LQR propellant kg |
|---|---|---|---|---|---|
| nominal | 1 | 100.0 [20.7, 100.0] | 100.0 [20.7, 100.0] | 4286 | 3646 |
| wind_0 | 1000 | 94.4 [92.8, 95.7] | 97.1 [95.9, 98.0] | 4276 | 3650 |
| wind_5 | 1000 | 94.3 [92.7, 95.6] | 96.6 [95.3, 97.6] | 4279 | 3653 |
| wind_10 | 1000 | 93.4 [91.7, 94.8] | 94.7 [93.1, 95.9] | 4281 | 3656 |
| wind_15 | 1000 | 91.7 [89.8, 93.3] | 90.7 [88.7, 92.3] | 4280 | 3655 |
| wind_20 | 1000 | 89.7 [87.7, 91.4] | 82.1 [79.6, 84.4] | 4281 | 3659 |
| thrust_loss | 1000 | 83.5 [81.1, 85.7] | 62.6 [59.6, 65.5] | 4207 | 3627 |
| late_ignition | 1000 | 89.9 [87.9, 91.6] | 96.3 [94.9, 97.3] | 4238 | 3644 |
| min_throttle_57 | 1000 | 0.9 [0.5, 1.7] | 87.5 [85.3, 89.4] | 4743 | 4102 |

Brackets: 95% Wilson interval. Propellant: mean over runs all controllers landed.
