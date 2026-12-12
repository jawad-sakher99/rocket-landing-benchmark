"""Checks that the toolchain works: cvxpy landing solve, MuJoCo, RocketCEA, plot.

Toy 2D point-mass landing with constant mass. Not the paper's guidance law.
"""
from pathlib import Path

import cvxpy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import serial
from rocketcea.cea_obj import CEA_Obj

# --- Convex landing: states are [x, z], controls are thrust acceleration (m/s^2)
N, dt = 40, 0.25
g = np.array([0.0, -9.81])
r, v = cp.Variable((N + 1, 2)), cp.Variable((N + 1, 2))
u, s = cp.Variable((N, 2)), cp.Variable(N)
constraints = [
    r[0] == [60, 200], v[0] == [-5, -20],
    r[N] == 0, v[N] == 0,
    r[:, 1] >= 0,
    cp.norm(u, axis=1) <= s,
    s <= 25,
]
for k in range(N):
    constraints += [
        v[k + 1] == v[k] + dt * (u[k] + g),
        r[k + 1] == r[k] + dt * v[k] + 0.5 * dt**2 * (u[k] + g),
    ]
problem = cp.Problem(cp.Minimize(dt * cp.sum(s)), constraints)
problem.solve()
assert problem.status == cp.OPTIMAL, problem.status
assert np.allclose(r.value[-1], 0, atol=1e-3) and np.allclose(v.value[-1], 0, atol=1e-3)
print(f"cvxpy     OK  solver={problem.solver_stats.solver_name} delta-v={problem.value:.1f} m/s")

# --- MuJoCo: a body in free fall for 1 s must drop g/2 metres
model = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><body pos="0 0 10"><freejoint/>'
    '<geom type="cylinder" size="0.05 0.5" mass="1"/></body></worldbody></mujoco>'
)
data = mujoco.MjData(model)
while data.time < 1.0:
    mujoco.mj_step(model, data)
assert abs((10 - data.qpos[2]) - 9.81 / 2) < 0.05
print(f"mujoco    OK  v{mujoco.__version__}")

# --- RocketCEA: LOX/RP-1 vacuum Isp at Pc=1000 psia, O/F=2.5, area ratio 16
isp = CEA_Obj(oxName="LOX", fuelName="RP-1").get_Isp(Pc=1000, MR=2.5, eps=16)
assert 300 < isp < 380, isp
print(f"rocketcea OK  LOX/RP-1 ideal vacuum Isp={isp:.0f} s")
print(f"pyserial  OK  v{serial.__version__}")

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
a.plot(r.value[:, 0], r.value[:, 1], marker=".")
a.set(title="Landing trajectory", xlabel="x (m)", ylabel="altitude (m)")
b.step(np.arange(N) * dt, np.linalg.norm(u.value, axis=1), where="post")
b.set(title="Thrust acceleration", xlabel="time (s)", ylabel="m/s²")
for ax in (a, b):
    ax.grid(alpha=0.3)
fig.tight_layout()
out = Path(__file__).with_name("smoke_test.png")
fig.savefig(out, dpi=150)
print(f"matplotlib OK  {out}")
