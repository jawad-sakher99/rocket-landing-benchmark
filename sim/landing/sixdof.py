"""6-DoF version of the simulator: the rocket is a rigid body steered by a gimbaled engine.

Controllers are unchanged. They still command a thrust vector; a shared inner loop points the
rocket along it, so the comparison stays about guidance. The state keeps position, velocity and
mass in the 3-DoF order, then adds attitude.

shortcut: one center of mass and inertia for the whole burn, no roll disturbance, and no fins or
cold-gas control before ignition; add them before publishing 6-DoF results.
"""
import numpy as np

from landing.simulator import G0, GRAVITY, M, R, V, LandingSim

Q, W, F, D = slice(7, 11), slice(11, 14), 14, slice(15, 17)  # quaternion (w, x, y, z), body rate, thrust, gimbal
UP = np.array([0.0, 0.0, 1.0])


def rotation(q):
    """Body-to-world rotation matrix of a unit quaternion."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class LandingSim6(LandingSim):
    attitude_bandwidth, attitude_damping = 1.5, 0.9  # rad/s and ratio of the shared inner loop

    def reset(self, rng):
        super().reset(rng)  # same draws as the 3-DoF run with this seed, then the new ones
        a, scale = self.config["attitude"], self.scenario["dispersion_scale"]
        self.attitude = a
        lateral = a["inertia"] * (1 + scale * a["inertia_dispersion"] * rng.uniform(-1, 1))
        self.inertia = np.array([lateral, lateral, a["roll_inertia"]])
        self.arm = a["engine_to_cg"] + scale * a["engine_to_cg_dispersion"] * rng.uniform(-1, 1)
        tilt = np.radians(scale * a["initial_tilt_deg"] * rng.uniform(-1, 1, 2)) / 2
        state = np.zeros(17)
        state[:7] = self.state[:7]
        state[Q] = np.array([1.0, *tilt, 0.0]) / np.linalg.norm([1.0, *tilt])
        self.state = state
        return self.observe()

    def _rk4(self, y, target, wind):
        y = super()._rk4(y, target, wind)
        y[Q] /= np.linalg.norm(y[Q])
        return y

    def gimbal_command(self, state, direction):
        """Inner loop: gimbal angles that turn the rocket towards a world direction."""
        error = np.cross(UP, rotation(state[Q]).T @ direction)[:2]  # body frame, about sin(angle)
        rate_limit = np.radians(self.attitude["max_rate_deg"])
        rate = error * self.attitude_bandwidth / (2 * self.attitude_damping)
        rate *= min(1.0, rate_limit / max(np.linalg.norm(rate), 1e-9))
        acceleration = 2 * self.attitude_damping * self.attitude_bandwidth * (rate - state[W][:2])
        torque = self.attitude["inertia"] * acceleration
        # Torque of the thrust F (dx, dy, 1) at (0, 0, -arm) is arm F (dy, -dx).
        gimbal = np.array([-torque[1], torque[0]]) / (self.attitude["engine_to_cg"] * max(state[F], 1.0))
        limit = np.radians(self.attitude["gimbal_max_deg"])
        return gimbal * min(1.0, limit / max(np.linalg.norm(gimbal), 1e-9))

    def derivative(self, state, target, wind):
        a, v = self.attitude, self.vehicle
        to_world = rotation(state[Q])
        rate, gimbal = state[W], state[D]
        thrust = state[F] * self.thrust_scale if state[M] > self.dry_mass else 0.0
        pointing = np.append(gimbal + self.misalignment, 1.0)
        engine = thrust * pointing / np.linalg.norm(pointing)

        air = to_world.T @ (state[V] - wind)  # body frame
        pressure_area = 0.5 * 1.225 * np.exp(-state[R][2] / 8500) * np.linalg.norm(air)
        # Drag as in 3-DoF, plus a sideways force that grows with the angle of attack.
        side = -pressure_area * v["drag_area"] * a["normal_force_slope"] * np.append(air[:2], 0.0)
        force = engine + side - pressure_area * self.drag_area * air
        torque = (np.cross([0.0, 0.0, -self.arm], engine) + np.cross([0.0, 0.0, a["center_of_pressure"]], side))

        command = np.linalg.norm(target)
        out = np.empty(17)
        out[R] = state[V]
        out[V] = to_world @ force / state[M] + GRAVITY
        out[M] = -thrust / (self.isp * G0)
        w, x, y, z = state[Q]
        p, q, r = rate
        out[Q] = 0.5 * np.array([-x * p - y * q - z * r, w * p + y * r - z * q,
                                 w * q - x * r + z * p, w * r + x * q - y * p])
        out[W] = (torque - np.cross(rate, self.inertia * rate)) / self.inertia
        out[F] = (command - state[F]) / v["thrust_lag"]
        wanted = self.gimbal_command(state, target / command) if command > 0 else np.zeros(2)
        speed = (wanted - gimbal) / a["gimbal_lag"]
        out[D] = speed * min(1.0, np.radians(a["gimbal_rate_deg"]) / max(np.linalg.norm(speed), 1e-9))
        return out

    def view(self):
        """State in the 3-DoF layout, with the thrust vector in world axes, then the rocket's axis."""
        s, to_world = self.state, rotation(self.state[Q])
        pointing = np.append(s[D], 1.0)
        thrust = s[F] * to_world @ pointing / np.linalg.norm(pointing)
        return np.concatenate([s[:7], thrust, to_world @ UP])

    def metrics(self):
        result = super().metrics()
        result["tilt_deg"] = np.degrees(np.arccos(np.clip(rotation(self.state[Q])[2, 2], -1, 1)))
        result["rate_deg"] = np.degrees(np.linalg.norm(self.state[W]))
        limits = self.attitude["landing_limits"]
        result["success"] = bool(result["success"] and all(result[key] <= limits[key] for key in limits))
        return result
