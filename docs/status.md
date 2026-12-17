# Status, 2026-12-17

Done: 3-DoF simulator, PID, LQR and convex controllers, tuning of all three, 3D replay, first 6-DoF model,
and 1,000 runs per scenario for PID and LQR.

Not donAll three controllers have flown the same 1,000 runs per scenario. Figure: `comparison.png`.

Convex wind failures are almost all touchdowns between 2.0 and 2.4 m/s against the 2 m/s limit. Its tuned
setting aims for 1.18 m/s with soft speed correction, which helped in the fault scenarios. It was not
re-tuned, so every controller had the same tuning budget.

Convex's worst control step takes 216 ms, more than the 50 ms control period. It happens while the
optimizer decides when to light the engine. On flight hardware this would need a faster solver or an
answer computed ahead of time.

me here

Next: 6-DoF guidance that knows the sideways air force, sources for its aerodynamic numbers, then RL.

## Results, same disturbances for all three

| Scenario | Runs | PID success % | LQR success % | CONVEX success % | PID propellant kg | LQR propellant kg | CONVEX propellant kg |
|---|---|---|---|---|---|---|---|
| nominal | 1 | 100.0 [20.7, 100.0] | 100.0 [20.7, 100.0] | 100.0 [20.7, 100.0] | 4286 | 3646 | 3595 |
| wind_0 | 1000 | 94.4 [92.8, 95.7] | 97.1 [95.9, 98.0] | 89.4 [87.3, 91.2] | 4290 | 3663 | 3640 |
| wind_5 | 1000 | 94.3 [92.7, 95.6] | 96.6 [95.3, 97.6] | 89.3 [87.2, 91.1] | 4296 | 3669 | 3647 |
| wind_10 | 1000 | 93.4 [91.7, 94.8] | 94.7 [93.1, 95.9] | 89.4 [87.3, 91.2] | 4297 | 3670 | 3648 |
| wind_15 | 1000 | 91.7 [89.8, 93.3] | 90.7 [88.7, 92.3] | 89.4 [87.3, 91.2] | 4295 | 3669 | 3648 |
| wind_20 | 1000 | 89.7 [87.7, 91.4] | 82.1 [79.6, 84.4] | 87.8 [85.6, 89.7] | 4297 | 3674 | 3659 |
| thrust_loss | 1000 | 83.5 [81.1, 85.7] | 62.6 [59.6, 65.5] | 97.9 [96.8, 98.6] | 4207 | 3627 | 3649 |
| late_ignition | 1000 | 89.9 [87.9, 91.6] | 96.3 [94.9, 97.3] | 81.9 [79.4, 84.2] | 4255 | 3658 | 3596 |
| min_throttle_57 | 1000 | 0.9 [0.5, 1.7] | 87.5 [85.3, 89.4] | 92.6 [90.8, 94.1] | 4743 | 4102 | 4158 |

Brackets: 95% Wilson interval. Propellant: mean over runs all controllers landed.

| Controller | Median step ms | Worst step ms |
|---|---|---|
| PID | 0.052 | 0.5 |
| LQR | 0.086 | 1.0 |
| CONVEX | 0.135 | 216.1 |

The control period is 50 ms.
