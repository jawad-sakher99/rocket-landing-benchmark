"""Powered-descent trajectory optimization by lossless convexification.

Follows Açıkmeşe & Ploen (2007) and Blackmore, Açıkmeşe & Scharf (2010): with u = T/m,
sigma >= |u| and z = ln(m / starting mass), the minimum-thrust constraint becomes convex and
each solve is a second-order cone program for a fixed flight time. The flight time is found by
a line search. Internally lengths are in units of 100 m, so the solver sees numbers of similar size.

Landing targets are soft with large penalties, so an impossible landing still returns the
least bad trajectory instead of an error.
"""
import warnings
from dataclasses import dataclass

import cvxpy as cp
import numpy as np
from scipy.optimize import minimize_scalar

UNIT = 100.0  # m
# `solve` checks the status itself and drops such solutions.
warnings.filterwarnings("ignore", message="Solution may be inaccurate")


@dataclass
class Plan:
    duration: float
    position: np.ndarray      # (N, 3) m
    velocity: np.ndarray      # (N, 3) m/s
    acceleration: np.ndarray  # (N, 3) m/s^2, thrust / mass
    mass: np.ndarray          # (N,) kg
    slack: np.ndarray         # (N,) sigma, equals |acceleration| when the relaxation is tight
    cost: float

    @property
    def propellant(self):
        return self.mass[0] - self.mass[-1]


class LandingPlanner:
    # Penalties per 100 m of miss, 100 m/s of touchdown speed error and 100 m of glide-slope
    # violation. All are far above their worth in propellant, so propellant only breaks ties. A soft
    # touchdown and the glide slope come before hitting the pad, as in Blackmore et al.
    MISS, SPEED, GLIDE = 1.0, 30.0, 30.0
    RESERVE = 1.0  # per 100 m/s^2 above the planning ceiling

    def __init__(self, thrust_min, thrust_max, alpha, dry_mass, glide_slope_deg,
                 max_tilt_deg=90, gravity=9.80665, nodes=30, pad_radius=0.0):
        self.thrust_min, self.thrust_max = thrust_min, thrust_max
        self.alpha, self.dry_mass, self.gravity, self.nodes = alpha, dry_mass, gravity, nodes
        n = nodes
        r, v, u = cp.Variable((n, 3)), cp.Variable((n, 3)), cp.Variable((n, 3))
        z, sigma = cp.Variable(n), cp.Variable(n)
        miss, speed, glide = cp.Variable(2), cp.Variable(3), cp.Variable(nonneg=True)
        borrowed = cp.Variable(nonneg=True)
        self.variables = r, v, u, z, sigma

        # Everything that changes between solves is a parameter, so cvxpy compiles only once.
        self.r0, self.v0, self.v_final = cp.Parameter(3), cp.Parameter(3), cp.Parameter(3)
        self.dt, self.dt2 = cp.Parameter(nonneg=True), cp.Parameter(nonneg=True)
        self.drift_v, self.drift_r = cp.Parameter((n - 1, 3)), cp.Parameter((n - 1, 3))
        self.low_gain, self.low_offset = cp.Parameter(n, nonneg=True), cp.Parameter(n)
        self.low_const, self.low_slope = cp.Parameter(n), cp.Parameter(n, nonneg=True)
        self.high_const, self.high_slope = cp.Parameter(n), cp.Parameter(n, nonneg=True)
        self.z_min, self.reserve = cp.Parameter(n), cp.Parameter(nonneg=True)

        # The cone sits at the touchdown point, which is not the target when that is out of reach.
        distance = cp.norm(r[:, :2] - cp.outer(np.ones(n), miss), axis=1)
        constraints = [
            r[0] == self.r0, v[0] == self.v0, z[0] == 0,
            r[n - 1, 2] == 0, r[n - 1, :2] == miss, v[n - 1] == self.v_final + speed,
            # Exact integration of an acceleration that is linear between nodes.
            v[1:] == v[:-1] + self.dt / 2 * (u[:-1] + u[1:]) + self.drift_v,
            r[1:] == r[:-1] + self.dt * v[:-1] + self.dt2 / 6 * (2 * u[:-1] + u[1:]) + self.drift_r,
            z[1:] == z[:-1] - alpha * UNIT / 2 * self.dt * (sigma[:-1] + sigma[1:]),
            cp.norm(u, axis=1) <= sigma,
            u[:, 2] >= np.cos(np.radians(max_tilt_deg)) * sigma,
            # thrust_min / m <= sigma <= thrust_max / m, expanded around the lightest possible mass.
            self.low_const - cp.multiply(self.low_slope, z)
            + cp.square(cp.multiply(self.low_gain, z) - self.low_offset) <= sigma,
            # A minimum-fuel plan rides its ceiling, so without this a small disturbance leaves the
            # next replan with no solution.
            sigma <= self.high_const - cp.multiply(self.high_slope, z) + borrowed, borrowed <= self.reserve,
            z >= self.z_min,
            r[:, 2] >= 0,
            np.tan(np.radians(glide_slope_deg)) * (distance - pad_radius / UNIT) <= r[:, 2] + glide,
        ]
        cost = -z[n - 1] + self.MISS * cp.norm(miss) + self.SPEED * cp.norm(speed) + self.GLIDE * glide
        cost += self.RESERVE * borrowed
        self.problem = cp.Problem(cp.Minimize(cost), constraints)
        assert self.problem.is_dpp()

    def solve(self, position, velocity, mass, duration, v_final=(0, 0, 0), acceleration=None,
              ceiling=None, floor=None):
        """Optimal plan for a fixed flight time, or None if the solver fails.

        `acceleration` is the known non-thrust acceleration at the nodes besides gravity (drag).
        `ceiling(time_to_go)` and `floor(time_to_go)` multiply the maximum and minimum thrust.
        The ceiling is soft: thrust up to the true maximum at the highest ceiling is available at a cost.
        """
        n = self.nodes
        dt = duration / (n - 1)
        a = np.zeros((n, 3)) if acceleration is None else np.array(acceleration, dtype=float)
        a[:, 2] -= self.gravity
        a /= UNIT
        self.r0.value, self.v0.value = np.asarray(position) / UNIT, np.asarray(velocity) / UNIT
        self.v_final.value = np.asarray(v_final) / UNIT
        self.dt.value, self.dt2.value = dt, dt**2
        self.drift_v.value = dt / 2 * (a[:-1] + a[1:])
        self.drift_r.value = dt**2 / 6 * (2 * a[:-1] + a[1:])

        time = np.linspace(0, duration, n)
        lightest = np.log(np.maximum(mass - self.alpha * self.thrust_max * time, self.dry_mass) / mass)
        low = self.thrust_min / (mass * UNIT) * np.exp(-lightest)
        high = self.thrust_max / (mass * UNIT) * np.exp(-lightest)
        if floor is not None:
            low = low * floor(duration - time)
        self.reserve.value = 0.0
        if ceiling is not None:
            fraction = ceiling(duration - time)
            self.reserve.value = max(0.0, np.min(high) * (1 - np.max(fraction)))
            high = np.maximum(high * fraction, 1.05 * low)
        self.low_const.value, self.low_slope.value = low * (1 + lightest), low
        self.low_gain.value, self.low_offset.value = np.sqrt(low / 2), np.sqrt(low / 2) * lightest
        self.high_const.value, self.high_slope.value = high * (1 + lightest), high
        self.z_min.value = lightest

        try:
            self.problem.solve(solver=cp.CLARABEL)
        except cp.SolverError:
            return None
        if self.problem.status != cp.OPTIMAL:
            return None
        r, v, u, z, sigma = (x.value for x in self.variables)
        return Plan(duration, r * UNIT, v * UNIT, u * UNIT, mass * np.exp(z), sigma * UNIT, self.problem.value)

    def search(self, position, velocity, mass, shortest, longest, tolerance, **options):
        """Best plan over flight times in [shortest, longest]."""
        best = [None]

        def cost(duration):
            plan = self.solve(position, velocity, mass, duration, **options)
            if plan is None:
                return 1e6
            if best[0] is None or plan.cost < best[0].cost:
                best[0] = plan
            return plan.cost

        minimize_scalar(cost, bounds=(shortest, longest), method="bounded", options={"xatol": tolerance})
        return best[0]
