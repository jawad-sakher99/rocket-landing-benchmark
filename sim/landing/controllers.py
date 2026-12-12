"""Controllers share one interface:

reset(config)                  start a new run
act(observation, t) -> command thrust vector in newtons, [0, 0, 0] = engine off

The observation is [x, y, z, vx, vy, vz, mass]. The runner times `act`, so every
controller's compute cost is measured the same way.
"""
import numpy as np

from landing.simulator import G0


class PIDController:
    """Coast, light the engine once, then track a constant-deceleration speed profile."""

    design_throttle = 0.7  # fraction of max thrust the profile needs; the rest is margin
    # Too slow and the rocket stops above the pad, then climbs: minimum thrust exceeds its weight.
    touchdown_speed = 2.1  # m/s
    kp_vertical, ki_vertical = 1.5, 0.3
    kp_lateral, kd_lateral = 0.12, 0.6

    def reset(self, config):
        self.vehicle = config["vehicle"]
        self.dt = 1 / config["sim"]["control_hz"]
        self.drag_area = self.vehicle["drag_coefficient"] * np.pi * self.vehicle["diameter"] ** 2 / 4
        self.burning = False
        self.integral = 0.0

    def act(self, observation, t):
        position, velocity, mass = observation[:3], observation[3:6], observation[6]
        altitude, speed_down = max(position[2], 0.0), -velocity[2]

        if not self.burning:
            self.deceleration = self.design_throttle * self.vehicle["thrust_max"] / mass - G0
            stopping = (speed_down**2 - self.touchdown_speed**2) / (2 * self.deceleration)
            if altitude - speed_down * self.vehicle["thrust_lag"] > stopping:
                return np.zeros(3)
            self.burning = True

        target = -np.sqrt(self.touchdown_speed**2 + 2 * self.deceleration * altitude)
        error = target - velocity[2]
        self.integral = np.clip(self.integral + error * self.dt, -10, 10)
        # Drag fades during the burn; without this term the integral lags behind it.
        drag = 0.5 * 1.225 * np.exp(-altitude / 8500) * self.drag_area * speed_down**2 / mass
        vertical = (self.deceleration - drag
                    + self.kp_vertical * error + self.ki_vertical * self.integral)
        lateral = -self.kp_lateral * position[:2] - self.kd_lateral * velocity[:2]

        up = max(mass * (vertical + G0), self.vehicle["thrust_min"])
        sideways = mass * lateral
        # Keep the vertical part when the request is outside the pointing cone.
        limit = up * np.tan(np.radians(self.vehicle["max_tilt_deg"]))
        sideways *= min(1.0, limit / max(np.linalg.norm(sideways), 1e-9))
        return np.append(sideways, up)


CONTROLLERS = {"pid": PIDController}
