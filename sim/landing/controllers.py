"""Controllers share one interface:

reset(config)                  start a new run
act(observation, t) -> command thrust vector in newtons, [0, 0, 0] = engine off

The observation is [x, y, z, vx, vy, vz, mass]. The runner times `act`, so every
controller's compute cost is measured the same way. All controllers know the nominal
vehicle, and none of them is told the dispersions, the wind or the fault.
"""
from functools import lru_cache

import numpy as np
from scipy.linalg import solve_discrete_are

from landing.guidance import LandingPlanner
from landing.simulator import G0


class ProfileController:
    """Coast, light the engine once, then follow a descent-speed-versus-altitude profile.

    Subclasses provide `reference` and the two feedback laws.
    """

    def reset(self, config):
        self.vehicle = config["vehicle"]
        self.dt = 1 / config["sim"]["control_hz"]
        self.burning = self.saturated = False
        self.integral = 0.0

    def drag(self, altitude, velocity, mass):
        """Nominal drag acceleration in still air."""
        area = self.vehicle["drag_area"] * self.vehicle["drag_coefficient"]
        return -0.5 * 1.225 * np.exp(-altitude / 8500) * area * np.linalg.norm(velocity) * velocity / mass

    def should_ignite(self, position, velocity, mass, t):
        # Thrust builds up over the lag, so decide on where the rocket will be by then.
        altitude = position[2] + velocity[2] * self.vehicle["thrust_lag"]
        return velocity[2] <= self.reference(max(altitude, 0.0))[0]

    def act(self, observation, t):
        position, velocity, mass = observation[:3], observation[3:6], observation[6]
        position = np.append(position[:2], max(position[2], 0.0))
        if not self.burning:
            if not self.should_ignite(position, velocity, mass, t):
                return np.zeros(3)
            self.burning = True

        target, feedforward = self.reference(position[2])
        error = target - velocity[2]
        if not self.saturated:  # no windup while the engine is at a limit
            self.integral = np.clip(self.integral + error * self.dt, -self.integral_limit, self.integral_limit)
        # Drag fades during the burn; without this term the integral lags behind it.
        vertical = feedforward + self.vertical_feedback(error) - self.drag(position[2], velocity, mass)[2] + G0
        return self.shape(vertical, self.lateral(position, velocity), mass)

    integral_limit = 10.0  # m

    def shape(self, vertical, lateral, mass):
        """Thrust vector that keeps the vertical part when the request leaves the pointing cone."""
        up = np.clip(mass * vertical, self.vehicle["thrust_min"], self.vehicle["thrust_max"])
        self.saturated = up != mass * vertical
        sideways = mass * lateral
        limit = up * np.tan(np.radians(self.vehicle["max_tilt_deg"]))
        return np.append(sideways * min(1.0, limit / max(np.linalg.norm(sideways), 1e-9)), up)


class PIDController(ProfileController):
    """PID around a constant-deceleration profile. Settings come from tune.py."""

    design_throttle = 0.637  # fraction of max thrust the profile needs; the rest is margin
    # Too slow and the rocket stops above the pad, then climbs: minimum thrust exceeds its weight.
    touchdown_speed = 1.573  # m/s
    kp_vertical, ki_vertical = 3.67, 0.493
    kp_lateral, kd_lateral = 0.17, 0.509

    def reference(self, altitude):
        mass = self.vehicle["dry_mass"] + self.vehicle["propellant"]
        deceleration = self.design_throttle * self.vehicle["thrust_max"] / mass - G0
        return -np.sqrt(self.touchdown_speed**2 + 2 * deceleration * altitude), deceleration

    def vertical_feedback(self, error):
        return self.kp_vertical * error + self.ki_vertical * self.integral

    def lateral(self, position, velocity):
        return -self.kp_lateral * position[:2] - self.kd_lateral * velocity[:2]


def lqr_gain(A, B, Q, R, dt):
    """Discrete LQR gain for x' = Ax + Bu, using a fine Euler step."""
    Ad, Bd = np.eye(len(A)) + A * dt, B * dt
    P = solve_discrete_are(Ad, Bd, Q * dt, R * dt)
    return np.linalg.solve(R * dt + Bd.T @ P @ Bd, Bd.T @ P @ Ad)[0]


class LQRController(PIDController):
    """Same profile as the PID, but the gains come from a Riccati equation that models the
    thrust lag, and the lateral loop has an integral state for steady wind and misalignment."""

    design_throttle, touchdown_speed = 0.834, 1.416
    # Bryson's rule: one over the largest acceptable value, squared. Values come from tune.py.
    vertical_max = {"integral": 0.512, "speed": 0.886, "command": 3.0}
    lateral_max = {"integral": 154.0, "position": 17.1, "speed": 8.9, "command": 2.0}
    integrate_within = 10.0  # m

    def reset(self, config):
        super().reset(config)
        lag, dt = self.vehicle["thrust_lag"], self.dt
        q = {k: 1 / v**2 for k, v in self.vertical_max.items()}
        # States: integral of speed error, speed error, acceleration delivered so far.
        A = np.array([[0, 1, 0], [0, 0, -1], [0, 0, -1 / lag]])
        self.vertical_gain = lqr_gain(A, np.array([[0], [0], [1 / lag]]),
                                      np.diag([q["integral"], q["speed"], 0]), np.array([[q["command"]]]), dt)
        q = {k: 1 / v**2 for k, v in self.lateral_max.items()}
        # States: integral of position, position, speed, acceleration delivered so far.
        A = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, -1 / lag]])
        self.lateral_gain = lqr_gain(A, np.array([[0], [0], [0], [1 / lag]]),
                                     np.diag([q["integral"], q["position"], q["speed"], 0]),
                                     np.array([[q["command"]]]), dt)
        self.delivered_vertical, self.delivered_lateral = 0.0, np.zeros(2)
        self.lateral_integral = np.zeros(2)

    def vertical_feedback(self, error):
        command = -self.vertical_gain @ [self.integral, error, self.delivered_vertical]
        self.delivered_vertical += self.dt / self.vehicle["thrust_lag"] * (command - self.delivered_vertical)
        return command

    def lateral(self, position, velocity):
        k = self.lateral_gain
        command = -(k[0] * self.lateral_integral + k[1] * position[:2] + k[2] * velocity[:2]
                    + k[3] * self.delivered_lateral)
        limit = (self.reference(0.0)[1] + G0) * np.tan(np.radians(self.vehicle["max_tilt_deg"]))
        # The integral removes small steady errors; during the large initial correction it would wind up.
        if np.linalg.norm(position[:2]) < self.integrate_within and np.linalg.norm(command) < limit:
            self.lateral_integral = self.lateral_integral + position[:2] * self.dt
        if np.linalg.norm(command) > limit:
            command = command * limit / np.linalg.norm(command)
        self.delivered_lateral = self.delivered_lateral + self.dt / self.vehicle["thrust_lag"] * (
            command - self.delivered_lateral)
        return command


@lru_cache
def shared_planner(**settings):
    return LandingPlanner(**settings)


class ConvexController(ProfileController):
    """Replans the minimum-fuel landing during the burn and tracks the latest plan.

    The plan is followed by altitude, not by time, because at touchdown only the speed at a
    given height matters. The delivered thrust is estimated from the measured velocity
    change, so the planner works with the engine it has, not the one in the data sheet.
    Settings come from tune.py.
    """

    replan_period = 0.5      # s
    ignition_period = 0.2    # s between ignition decisions while coasting
    stop_replanning = 2.0    # s before touchdown
    # Plans use at most this fraction of the data-sheet thrust, so the burn starts early enough to
    # survive a weak engine. A weak engine may then use up to `weak_ceiling` of what it has left.
    throttle_ceiling, weak_ceiling = 0.705, 0.939
    # The last seconds stay between these multiples of maximum and minimum thrust. At minimum
    # thrust the rocket could not descend any faster, so a small error would make it climb away.
    final_ceiling, final_floor = 0.609, 1.25
    final_phase = 1.5, 3.0   # s before touchdown: final band reached, ramp starts
    touchdown_speed = 1.181  # m/s
    kp_vertical, ki_vertical = 1.719, 0.3
    kp_lateral, kd_lateral = 0.358, 1.299

    def reset(self, config):
        super().reset(config)
        v = self.vehicle
        self.planner = shared_planner(
            thrust_min=v["thrust_min"], thrust_max=v["thrust_max"], alpha=1 / (v["isp"] * G0),
            dry_mass=v["dry_mass"], glide_slope_deg=config["glide_slope_deg"],
            max_tilt_deg=v["max_tilt_deg"], nodes=20, pad_radius=config["landing_limits"]["position_error"])
        self.plan = None
        self.next_time = 0.0
        self.ignition_window = None
        self.effectiveness = 1.0   # delivered / commanded thrust
        self.expected = np.zeros(3)  # lagged command, N
        self.window = []

    def make_plan(self, position, velocity, mass, shortest, longest, tolerance):
        v, planner = self.vehicle, self.planner
        planner.thrust_min = v["thrust_min"] * self.effectiveness
        planner.thrust_max = v["thrust_max"] * self.effectiveness
        planner.dry_mass = mass - v["propellant"]  # the planner needs a bound, not the true dry mass
        # Drag depends on the trajectory, so use the last plan, or a straight line to start with.
        s = np.linspace(0, 1, planner.nodes)
        if self.plan is None:
            z, vel = position[2] * (1 - s) ** 2, np.outer(1 - s, velocity)
        else:
            progress = np.linspace(min(self.plan_age / self.plan.duration, 0.95), 1, planner.nodes)
            z = np.interp(progress, s, self.plan.position[:, 2])
            vel = np.stack([np.interp(progress, s, self.plan.velocity[:, i]) for i in range(3)], axis=1)
        drag = np.array([self.drag(h, w, mass) for h, w in zip(z, vel)])
        ceiling = min(self.throttle_ceiling / self.effectiveness, self.weak_ceiling)
        return planner.search(position, velocity, mass, shortest, longest, tolerance,
                              v_final=(0, 0, -self.touchdown_speed), acceleration=drag,
                              ceiling=lambda to_go: np.interp(to_go, self.final_phase,
                                                              (self.final_ceiling, ceiling)),
                              floor=lambda to_go: np.interp(to_go, self.final_phase, (self.final_floor, 1.0)))

    def adopt(self, plan, t):
        self.plan, self.plan_start = plan, t
        self.integral = 0.0  # the new plan starts from the measured state
        # Dense samples along the plan, so it can be looked up by altitude.
        nodes = np.linspace(0, plan.duration, len(plan.mass))
        times = np.linspace(0, plan.duration, 20 * len(nodes))
        self.table = {name: np.stack([np.interp(times, nodes, getattr(plan, name)[:, i]) for i in range(3)], 1)
                      for name in ("velocity", "acceleration")}
        step = times[1]
        average = (self.table["velocity"][1:] + self.table["velocity"][:-1]) / 2
        path = plan.position[0] + np.vstack([np.zeros(3), np.cumsum(average * step, axis=0)])
        path += np.outer(times / plan.duration, plan.position[-1] - path[-1])
        self.table["position"] = path

    def look_up(self, altitude):
        # Altitude falls along the plan; make it strictly ordered for the search.
        heights = np.minimum.accumulate(self.table["position"][:, 2])[::-1]
        i = len(heights) - 1 - min(np.searchsorted(heights, altitude), len(heights) - 1)
        return {name: values[i] for name, values in self.table.items()}

    def reference(self, altitude):
        self.point = point = self.look_up(altitude)
        # Thrust follows the command after a lag, so ask now for what the plan needs by then.
        ahead = max(altitude + point["velocity"][2] * self.vehicle["thrust_lag"], 0.0)
        self.ahead = self.look_up(ahead)["acceleration"]
        net = self.ahead[2] - G0 + self.drag(altitude, point["velocity"], self.mass)[2]
        return point["velocity"][2], net

    def should_ignite(self, position, velocity, mass, t):
        if t < self.next_time - 1e-9:
            return False
        self.next_time = t + self.ignition_period
        # Skip the optimizer while a drag-free vertical stop would need less than 80% of the height.
        v = self.vehicle
        strongest = self.throttle_ceiling * v["thrust_max"] / mass - G0
        if velocity[2] ** 2 / (2 * strongest) < 0.8 * position[2]:
            return False

        def after(delay):
            a = self.drag(position[2], velocity, mass) - [0, 0, G0]
            return position + velocity * delay + a * delay**2 / 2, velocity + a * delay
        estimate = 2 * position[2] / abs(velocity[2])
        window = self.ignition_window or (0.6 * estimate, 1.6 * estimate)
        plans = [self.make_plan(*after(v["thrust_lag"] + wait), mass, *window, 0.2)
                 for wait in (0, self.ignition_period)]
        if plans[0] is not None:  # the best flight time changes slowly between checks
            self.ignition_window = plans[0].duration - 1, plans[0].duration + 1
        if plans[0] is None or (plans[1] is not None and plans[1].cost < plans[0].cost):
            return False
        self.plan_age = 0.0
        self.adopt(plans[0], t)
        self.next_time = t + self.replan_period
        return True

    plan_age = 0.0

    def act(self, observation, t):
        position, velocity, self.mass = observation[:3], observation[3:6], observation[6]
        if self.burning:
            self.estimate_thrust(position, velocity, t)
            self.plan_age = t - self.plan_start
            remaining = self.plan.duration - self.plan_age
            if t >= self.next_time - 1e-9 and remaining > self.stop_replanning and position[2] > 0:
                plan = self.make_plan(position, velocity, self.mass, remaining - 1, remaining + 1, 0.1)
                # Keep the old plan when the new one gives up the soft touchdown.
                if plan is not None and abs(plan.velocity[-1, 2] + self.touchdown_speed) < 0.3:
                    self.adopt(plan, t)
                self.next_time = t + self.replan_period
        command = super().act(observation, t)
        if self.burning:
            # Ask for more when the engine delivers less, within its limits.
            magnitude = np.linalg.norm(command)
            command = command / magnitude * np.clip(magnitude / self.effectiveness,
                                                    self.vehicle["thrust_min"], self.vehicle["thrust_max"])
            self.expected = self.expected + (1 - np.exp(-self.dt / self.vehicle["thrust_lag"])) * (
                command - self.expected)
        return command

    def estimate_thrust(self, position, velocity, t):
        """Compare the measured velocity change over half a second with the commanded thrust."""
        pull = self.drag(max(position[2], 0), velocity, self.mass)[2] - G0
        self.window.append((velocity[2], self.expected[2] / self.mass, pull))
        if len(self.window) <= round(0.5 / self.dt):
            return
        start = self.window.pop(0)
        thrust = sum(w[1] for w in self.window) * self.dt
        rest = (start[2] + pull) / 2 * self.dt * len(self.window)
        measured = velocity[2] - start[0] - rest
        if measured > 0.5 * thrust > 0:  # skip the time before a late engine has lit
            ratio = np.clip(measured / thrust, 0.6, 1.1)
            self.effectiveness += 0.1 * (ratio - self.effectiveness)

    def vertical_feedback(self, error):
        return self.kp_vertical * error + self.ki_vertical * self.integral

    def lateral(self, position, velocity):
        point = self.point
        return (self.ahead[:2] + self.kp_lateral * (point["position"][:2] - position[:2])
                + self.kd_lateral * (point["velocity"][:2] - velocity[:2]))


CONTROLLERS = {"pid": PIDController, "lqr": LQRController, "convex": ConvexController}

# Settings from `tune.py --model 6dof`, used in place of the class values on the rigid-body model.
# Best of 32 candidates; on tuning seeds they land only 7%, 16% and 0.4% of 6-DoF runs (see PROGRESS.md).
SIXDOF = {
    "pid": {"design_throttle": 0.754, "touchdown_speed": 0.984, "kp_vertical": 3.992, "ki_vertical": 0.589,
            "kp_lateral": 0.209, "kd_lateral": 0.816},
    "lqr": {},  # the 3-DoF settings won the 6-DoF search too
    "convex": {"throttle_ceiling": 0.794, "weak_ceiling": 0.967, "final_ceiling": 0.744, "touchdown_speed": 1.341,
               "kp_vertical": 3.371, "kp_lateral": 0.519, "kd_lateral": 0.421},
}
