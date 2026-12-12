"""3-DoF powered-landing simulator.

The controller commands a thrust vector in newtons. A zero command keeps the engine
off; the first non-zero command lights it, and it then burns until touchdown or until
propellant runs out. Thrust direction stands in for vehicle attitude.

For 6-DoF, extend the state and replace `derivative` and `limit_command`; the episode
loop, disturbances and metrics stay.
"""
from pathlib import Path

import numpy as np
import yaml

G0 = 9.80665
GRAVITY = np.array([0.0, 0.0, -G0])
R, V, M, T = slice(0, 3), slice(3, 6), 6, slice(7, 10)  # state layout


def load_config(name="b1"):
    path = Path(__file__).parents[1] / "configs" / f"{name}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def for_scenario(config, scenario):
    """Config with the scenario's vehicle overrides applied; this is what controllers get."""
    return {**config, "vehicle": {**config["vehicle"], **config["scenarios"][scenario].get("vehicle", {})}}


def limit_command(command, vehicle):
    """Clamp a non-zero thrust command to the throttle range and the pointing cone."""
    magnitude = np.linalg.norm(command)
    direction = command / magnitude
    max_tilt = np.radians(vehicle["max_tilt_deg"])
    if direction[2] < np.cos(max_tilt):
        horizontal = np.linalg.norm(direction[:2])
        if horizontal > 0:
            direction = np.append(direction[:2] / horizontal * np.sin(max_tilt), np.cos(max_tilt))
        else:
            direction = np.array([0.0, 0.0, 1.0])
    return direction * np.clip(magnitude, vehicle["thrust_min"], vehicle["thrust_max"])


class LandingSim:
    def __init__(self, config, scenario):
        config = for_scenario(config, scenario)
        self.config = config
        self.scenario = config["scenarios"][scenario]
        self.vehicle = config["vehicle"]
        self.dt = 1 / config["sim"]["physics_hz"]
        self.substeps = config["sim"]["physics_hz"] // config["sim"]["control_hz"]

    def reset(self, rng):
        """Draw everything random about this run. Same seed, same run, for any controller."""
        self.rng = rng
        c, v = self.config, self.vehicle
        spread, scale = c["dispersions"], self.scenario["dispersion_scale"]

        def draw(name, size=None):
            return scale * np.asarray(spread[name]) * rng.uniform(-1, 1, size)

        self.state = np.zeros(10)
        self.state[R] = c["initial"]["position"] + draw("position", 3)
        self.state[V] = c["initial"]["velocity"] + draw("velocity", 3)
        self.dry_mass = v["dry_mass"] * (1 + draw("dry_mass"))
        self.start_mass = self.dry_mass + v["propellant"] * (1 + draw("propellant"))
        self.state[M] = self.start_mass
        self.thrust_scale = (1 + draw("thrust_scale")) * (1 - self.scenario.get("thrust_loss", 0))
        self.isp = v["isp"] * (1 + draw("isp_scale"))
        self.drag_area = v["drag_coefficient"] * v["drag_area"] * (1 + draw("drag_coefficient"))
        self.misalignment = np.radians(draw("misalignment_deg", 2))
        self.mass_bias = 1 + draw("mass_estimate")
        self.sensor_sigma = scale * np.array(c["sensors"]["position"] + c["sensors"]["velocity"])
        heading = rng.uniform(0, 2 * np.pi)
        speed = self.scenario["wind_speed"]
        self.steady_wind = speed * np.array([np.cos(heading), np.sin(heading), 0.0])
        self.gust_sigma = c["wind"]["gust_fraction"] * speed
        self.gust = self.gust_sigma * rng.standard_normal(2)

        self.time = 0.0
        self.ignition_time = None
        self.glide_slope_violated = False
        self.landed = False
        return self.observe()

    def observe(self):
        """Measured position, velocity and mass.

        shortcut: raw noisy measurements without latency, IMU or the shared EKF; add them
        before GNSS-dropout and sensor-bias faults.
        """
        noise = self.sensor_sigma * self.rng.standard_normal(6)
        return np.append(self.state[:6] + noise, self.state[M] * self.mass_bias)

    def step(self, command):
        """Advance one control period. Returns (observation, done)."""
        command = np.asarray(command, dtype=float)
        if not np.all(np.isfinite(command)) or command.shape != (3,):
            raise ValueError(f"command must be 3 finite numbers, got {command}")
        if self.ignition_time is None and np.any(command):
            self.ignition_time = self.time + self.scenario.get("ignition_delay", 0)
        # An engine that is already lit cannot shut down: a zero command means minimum thrust.
        target = limit_command(command if np.any(command) else np.array([0.0, 0.0, 1.0]), self.vehicle)

        for _ in range(self.substeps):
            # A finished run still consumes its noise draws, so runs stay paired across controllers.
            gust_noise = self.rng.standard_normal(2)
            if self.landed:
                continue
            wind = self._wind(gust_noise)
            lit = self.ignition_time is not None and self.time >= self.ignition_time - 1e-9
            before = self.state
            self.state = self._rk4(before, target if lit else np.zeros(3), wind)
            self.time += self.dt
            self._check_ground(before)
            self._check_glide_slope()
        return self.observe(), self.landed or self.time >= self.config["sim"]["max_time"]

    def _wind(self, noise):
        # shortcut: first-order Dryden form on both horizontal axes and wind constant with
        # altitude; use the full MIL-F-8785C model before publishing wind results.
        airspeed = np.linalg.norm(self.state[V] - self.steady_wind)
        keep = np.exp(-airspeed * self.dt / self.config["wind"]["gust_length"])
        self.gust = keep * self.gust + self.gust_sigma * np.sqrt(1 - keep**2) * noise
        return self.steady_wind + np.append(self.gust, 0.0)

    def derivative(self, state, target, wind):
        thrust = state[T] * self.thrust_scale if state[M] > self.dry_mass else np.zeros(3)
        tilt_x, tilt_y = self.misalignment
        force = thrust + np.array([tilt_x * thrust[2], tilt_y * thrust[2],
                                   -tilt_x * thrust[0] - tilt_y * thrust[1]])
        air_velocity = state[V] - wind
        density = 1.225 * np.exp(-state[2] / 8500)
        drag = -0.5 * density * self.drag_area * np.linalg.norm(air_velocity) * air_velocity

        out = np.empty(10)
        out[R] = state[V]
        out[V] = (force + drag) / state[M] + GRAVITY
        out[M] = -np.linalg.norm(thrust) / (self.isp * G0)
        out[T] = (target - state[T]) / self.vehicle["thrust_lag"]
        return out

    def _rk4(self, y, target, wind):
        h = self.dt
        k1 = self.derivative(y, target, wind)
        k2 = self.derivative(y + h / 2 * k1, target, wind)
        k3 = self.derivative(y + h / 2 * k2, target, wind)
        k4 = self.derivative(y + h * k3, target, wind)
        return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def _check_ground(self, before):
        if self.state[2] <= 0:
            fraction = before[2] / (before[2] - self.state[2])
            self.state = before + fraction * (self.state - before)
            self.time -= (1 - fraction) * self.dt
            self.landed = True

    def _check_glide_slope(self):
        allowed = (self.config["landing_limits"]["position_error"]
                   + self.state[2] / np.tan(np.radians(self.config["glide_slope_deg"])))
        if np.linalg.norm(self.state[:2]) > allowed:
            self.glide_slope_violated = True

    def view(self):
        """What gets recorded: position, velocity, mass, thrust vector."""
        return self.state

    def metrics(self):
        s = self.state
        thrust = np.linalg.norm(s[T])
        result = {
            "touched_down": self.landed,
            "x": s[0], "y": s[1],
            "position_error": np.linalg.norm(s[:2]),
            "vertical_speed": abs(s[5]),
            "horizontal_speed": np.linalg.norm(s[3:5]),
            "tilt_deg": np.degrees(np.arccos(np.clip(s[9] / thrust, -1, 1))) if thrust > 0 else 0.0,
            "propellant_used": self.start_mass - s[M],
            "propellant_left": s[M] - self.dry_mass,
            "glide_slope_violated": self.glide_slope_violated,
            "flight_time": self.time,
        }
        limits = self.config["landing_limits"]
        result["success"] = bool(self.landed and all(result[key] <= limits[key] for key in limits))
        return result
