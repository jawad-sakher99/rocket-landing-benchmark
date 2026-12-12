"""Physics checks of the rigid-body model."""
import unittest

import numpy as np

from landing.simulator import R, V, LandingSim, load_config
from landing.sixdof import D, F, Q, W, LandingSim6, rotation

CONFIG = load_config()


def start(cls=LandingSim6, horizontal=True):
    sim = cls(CONFIG, "nominal")
    sim.reset(np.random.default_rng(0))
    if not horizontal:
        sim.state[0:2] = sim.state[3:5] = 0
    return sim


class SixDofTest(unittest.TestCase):
    def test_vertical_flight_matches_3dof(self):
        full, point = start(horizontal=False), start(LandingSim, horizontal=False)
        for _ in range(100):
            full.step(np.array([0, 0, 6e5])), point.step(np.array([0, 0, 6e5]))
        np.testing.assert_allclose(full.state[:7], point.state[:7], rtol=1e-9, atol=1e-6)

    def test_free_spin_conserves_angular_momentum(self):
        sim = start(horizontal=False)
        sim.drag_area, sim.attitude = 0, {**sim.attitude, "normal_force_slope": 0}
        sim.inertia = np.array([3.0e6, 3.5e6, 1.0e6])
        sim.state[W] = [0.2, -0.1, 0.3]
        before = rotation(sim.state[Q]) @ (sim.inertia * sim.state[W])
        for _ in range(100):
            sim.step(np.zeros(3))
        np.testing.assert_allclose(rotation(sim.state[Q]) @ (sim.inertia * sim.state[W]), before, rtol=1e-5)

    def test_gimbal_torque(self):
        """Thrust F at angle d, at arm L below the center of mass, turns the body at L F sin(d) / I."""
        sim = start(horizontal=False)
        sim.state[V] = 0
        sim.state[F], sim.state[D] = 5e5, [0.05, 0.0]
        rates = sim.derivative(sim.state, np.zeros(3), np.zeros(3))[W]
        np.testing.assert_allclose(rates, [0, -15 * 5e5 * np.sin(np.arctan(0.05)) / 3.5e6, 0], rtol=1e-9)

    def test_inner_loop_reaches_the_commanded_direction(self):
        sim = start(horizontal=False)
        sim.state[R], sim.state[V] = [0, 0, 5000], 0
        wanted = np.array([np.sin(0.1), 0, np.cos(0.1)])
        for _ in range(160):
            sim.step(4e5 * wanted)
        angle = np.degrees(np.arccos(rotation(sim.state[Q])[:, 2] @ wanted))
        self.assertLess(angle, 1.0)
        self.assertGreater(sim.state[0], 0)  # leaning east pushes the rocket east

    def test_falls_stably_engine_first(self):
        sim = start(horizontal=False)
        sim.state[Q] = [np.cos(0.05), 0, np.sin(0.05), 0]  # 5.7 degrees
        worst = 0
        for _ in range(140):
            sim.step(np.zeros(3))
            worst = max(worst, np.arccos(rotation(sim.state[Q])[2, 2]))
        self.assertLess(worst, 0.15)

    def test_same_disturbances_as_3dof(self):
        a, b = LandingSim6(CONFIG, "wind_10"), LandingSim(CONFIG, "wind_10")
        a.reset(np.random.default_rng(5)), b.reset(np.random.default_rng(5))
        np.testing.assert_array_equal(a.state[:7], b.state[:7])
        np.testing.assert_array_equal(a.steady_wind, b.steady_wind)


if __name__ == "__main__":
    unittest.main()
