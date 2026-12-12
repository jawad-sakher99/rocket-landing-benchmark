# Rocket

An open benchmark for reusable-booster landing. It compares classic (PID/LQR), optimization
(convex guidance + MPC) and learned (RL) controllers under identical disturbances and faults.
Spec and reading list: https://claude.ai/artifact/PKTbt3Ak4vX4WEjuNHFBGa

| Folder | What goes in it |
|---|---|
| `sim/` | Python simulation and guidance prototypes |
| `firmware/` | ESP32 code (PlatformIO project) |
| `paper/` | Paper drafts and figures |
| `docs/` | Notes and references |

## Python

```powershell
cd $HOME\Desktop\Rocket
.\.venv\Scripts\python.exe sim\smoke_test.py
```

## Landing simulator (stage 1, 3-DoF)

```powershell
.\.venv\Scripts\python.exe sim\run_monte_carlo.py --runs 1000
.\.venv\Scripts\python.exe sim\replay.py --scenario thrust_loss --pick worst
.\.venv\Scripts\python.exe -m unittest discover -s sim
```

- `sim/config.yaml`: vehicle, disturbances, landing limits and scenarios. Many values are labelled assumptions.
- `sim/landing/simulator.py`: physics, disturbances, faults and metrics.
- `sim/landing/controllers.py`: the controller interface and the PID baseline. Add a class and list it in `CONTROLLERS`.
- `sim/landing/gym_env.py`: Gymnasium wrapper for RL.
- `sim/replay.py`: live 3D view of any run, or all runs at once (`--help` lists the options). `--save` needs `ffmpeg` for video.
- Results go to `sim/results/`.

Seed `i` gives every controller the same disturbances. Seeds 0 to 999 are for reporting only;
tune controllers on seeds from 100000 up.

Known limits: a point mass has no attitude dynamics, so wind results here are optimistic.
Not built yet: 6-DoF, the shared EKF, sensor latency, and sensor or gimbal faults.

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
