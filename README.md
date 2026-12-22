# Rocket landing benchmark

An open benchmark for reusable-booster landing. PID, LQR and convex guidance fly the same simulated
booster under the same disturbances and faults, 1,000 runs per scenario. A learned (RL) controller is planned.

![Success rate against wind and under faults, and touchdown speed, for PID, LQR and convex](docs/comparison.png)

Successful landings in the 3-DoF model:

| Scenario | PID | LQR | Convex |
|---|---|---|---|
| Wind 5 m/s | 94.3% | **96.6%** | 89.3% |
| Wind 20 m/s | **89.7%** | 82.1% | 87.8% |
| 15% thrust loss | 83.5% | 62.6% | **97.9%** |
| 57% minimum throttle | 0.9% | 87.5% | **92.6%** |

No controller wins everywhere. These are point-mass results: the same controllers do not yet land the
6-DoF rigid body reliably. All results and findings are in [PROGRESS.md](PROGRESS.md).

| Folder | What goes in it |
|---|---|
| `sim/` | Python simulation and guidance prototypes |
| `firmware/` | ESP32 code (PlatformIO project) |
| `paper/` | Paper drafts and figures |
| `docs/` | Notes and references |

## Python

```powershell
# from the repository root, after setting up the environment (see Python environment below)
.\.venv\Scripts\python.exe sim\smoke_test.py
```

## Landing simulator (stage 1, 3-DoF)

```powershell
.\.venv\Scripts\python.exe sim\run_monte_carlo.py --controller lqr --runs 1000
.\.venv\Scripts\python.exe sim\compare.py --timing
.\.venv\Scripts\python.exe sim\replay.py --controller pid convex --scenario thrust_loss --run 42
.\.venv\Scripts\python.exe -m unittest discover -s sim
```

- `sim/configs/b1.yaml`: the benchmark booster, disturbances, landing limits and scenarios. Every value says where it comes from.
- `sim/configs/v1.yaml`: a published Mars landing, used only to check the convex planner.
- `sim/landing/simulator.py`: physics, disturbances, faults and metrics.
- `sim/landing/guidance.py`: minimum-fuel trajectory planner (lossless convexification).
- `sim/landing/controllers.py`: PID, LQR and convex. Add a class and list it in `CONTROLLERS`.
- `sim/landing/sixdof.py`: the rigid-body model, see below.
- `sim/landing/gym_env.py`: Gymnasium wrapper for RL.
- `sim/tune.py`: random search with the same budget for every controller.
- `sim/compare.py`: table and figure over the runs every controller has flown.
- `sim/replay.py`: live 3D view of any run, two controllers side by side, or all runs at once (`--help`). `--save` needs `ffmpeg`.
- Results go to `sim/results/`.

### Rules that keep the comparison fair

- Seed `i` gives every controller the same disturbances.
- Seeds 0 to 999 are for reporting only. Tuning uses seeds from 100000 up.
- Each controller got 32 random candidates on 12 seeds and 6 scenarios, then the best 5 flew 40 new seeds.
  The winner has the highest mean success over those scenarios.
- The landing limits were fixed before any controller flew, and are never relaxed.
- Controllers know the nominal vehicle, and the 57% minimum throttle when the scenario has it. They are
  not told the dispersions, the wind or the fault. Convex estimates the delivered thrust in flight; PID and LQR
  only have their integral terms.

### Assumptions and findings

- The vehicle is a Falcon-9-class booster built from public estimates, not SpaceX data.
- Planner check: 398.9 kg against the published 399.4 kg. This needs `alpha = 5.086e-4`, not the 4.53e-4
  printed in the paper. The difference matches the 27 degree engine cant of the same lander in an earlier
  paper; that cause is our inference. In the out-of-reach case we miss by 382 m against 404 m.
- Minimum thrust exceeds the rocket's weight, so stopping above the pad means climbing away.
- Early ignition survives a weak engine, late ignition survives a high minimum throttle. One fixed
  setting cannot do both well, so the tuned PID gives up the 57% minimum-throttle scenario.

Known limits: a point mass has no attitude dynamics, so wind results here are optimistic.
Not built yet: the shared EKF, sensor latency, and sensor or gimbal faults.

## 6-DoF model (stage 2, started)

`sim/landing/sixdof.py` turns the rocket into a rigid body with a gimbaled engine and air forces that
depend on its tilt. Controllers still command a thrust vector and a shared inner loop points the rocket.
View it with `replay.py --model 6dof`. `test_sixdof.py` checks the physics.

The 3-DoF controllers do not land it yet, and that is expected. While falling fast, leaning the rocket
makes a sideways air force larger than the sideways thrust and in the opposite direction. With the
assumed normal force slope of 3 per radian and 70% thrust, steering reverses above about 185 m/s.
Guidance for this stage must know about that force. The slope and the center of pressure are our
assumptions and need a source before any 6-DoF result is published.

## Python environment

In VS Code, open this folder and pick `.venv` with "Python: Select Interpreter".
To rebuild the environment (Python 3.12):

```powershell
uv venv --python 3.12 --seed .venv
uv pip install --python .venv\Scripts\python.exe --only-binary :all: -r requirements.txt
```

## ESP32

Open `firmware/` in VS Code and use the PlatformIO buttons, or:

```powershell
& "$HOME\.platformio\penv\Scripts\pio.exe" run -d firmware -t upload
```

PyBullet is left out: it has no prebuilt package for Python 3.12 on Windows. MuJoCo does its job.
