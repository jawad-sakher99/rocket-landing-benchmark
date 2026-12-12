"""Run with: python -m unittest discover -s sim"""
import unittest

import numpy as np
from gymnasium.utils.env_checker import check_env

from landing.gym_env import LandingEnv
from landing.simulator import G0, M, T, V, LandingSim, limit_command, load_config
from run_monte_carlo import run_episode, wilson

CONFIG = load_config()


def flown(scenario, commands, seed=1):
    sim = LandingSim(CONFIG, scenario)
    sim.reset(np.random.default_rng(seed))
    observations = [sim.step(c)[0] for c in commands]
    return sim, observations


class LandingTest(unittest.TestCase):
    def test_vacuum_free_fall_matches_the_formula(self):
        sim = LandingSim(CONFIG, "nominal")
        sim.reset(np.random.default_rng(0))
        sim.drag_area = 0
        for _ in range(100):
            sim.step(np.zeros(3))
        t = 100 / CONFIG["sim"]["control_hz"]
        self.assertAlmostEqual(sim.state[2], 2000 - 150 * t - G0 * t**2 / 2, places=6)
        self.assertEqual(sim.state[M], sim.start_mass)

    def test_burn_matches_the_rocket_equation(self):
        sim = LandingSim(CONFIG, "nominal")
        sim.reset(np.random.default_rng(0))
        sim.drag_area = 0
        sim.state[T] = [0, 0, 854000]
        for _ in range(100):
            sim.step(np.array([0, 0, 854000.0]))
        expected = sim.isp * G0 * np.log(sim.start_mass / sim.state[M]) - G0 * sim.time
        self.assertAlmostEqual(sim.state[V][2] + 150, expected, places=4)

    def test_command_limits(self):
        v = CONFIG["vehicle"]
        for command in ([0, 0, 1], [1e9, 0, 0], [0, 0, -5], [3e5, -3e5, 4e5]):
            out = limit_command(np.array(command, float), v)
            self.assertGreaterEqual(np.linalg.norm(out), v["thrust_min"] - 1e-6)
            self.assertLessEqual(np.linalg.norm(out), v["thrust_max"] + 1e-6)
            self.assertGreaterEqual(out[2] / np.linalg.norm(out), np.cos(np.radians(v["max_tilt_deg"])) - 1e-9)

    def test_lit_engine_cannot_shut_down(self):
        sim, _ = flown("nominal", [np.array([0, 0, 8e5])] + [np.zeros(3)] * 100)
        self.assertAlmostEqual(np.linalg.norm(sim.state[T]), CONFIG["vehicle"]["thrust_min"], delta=1)

    def test_faults(self):
        full = np.array([0, 0, 8e5])
        late, _ = flown("late_ignition", [full] * 19)
        self.assertEqual(late.state[M], late.start_mass)
        late.step(full), late.step(full)
        self.assertLess(late.state[M], late.start_mass)
        healthy, _ = flown("wind_5", [full])
        weak, _ = flown("thrust_loss", [full])
        self.assertAlmostEqual(weak.thrust_scale, 0.85 * healthy.thrust_scale)

    def test_disturbances_do_not_depend_on_the_controller(self):
        a, _ = flown("wind_10", [np.zeros(3)] * 20)
        b, _ = flown("wind_10", [np.array([2e5, 0, 7e5])] * 20)
        self.assertEqual(a.rng.bit_generator.state, b.rng.bit_generator.state)
        np.testing.assert_array_equal(a.steady_wind, b.steady_wind)

    def test_same_seed_same_result(self):
        a, _ = run_episode(7, "pid", "wind_10", CONFIG)
        b, _ = run_episode(7, "pid", "wind_10", CONFIG)
        for key in a:
            if not key.startswith("compute"):
                self.assertEqual(a[key], b[key], key)

    def test_pid_lands_the_nominal_case(self):
        result, _ = run_episode(0, "pid", "nominal", CONFIG)
        self.assertTrue(result["success"], result)

    def test_crash_is_a_failure(self):
        sim, _ = flown("nominal", [np.zeros(3)] * 400)
        self.assertTrue(sim.landed)
        self.assertFalse(sim.metrics()["success"])

    def test_gymnasium_api(self):
        check_env(LandingEnv(), skip_render_check=True)

    def test_wilson(self):
        low, high = wilson(1000, 1000)
        self.assertAlmostEqual(low, 0.9962, places=3)
        self.assertEqual(high, 1.0)


if __name__ == "__main__":
    unittest.main()
