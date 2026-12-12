"""Check the convex planner against the published Mars landing in configs/v1.yaml."""
import unittest

import numpy as np

from landing.guidance import LandingPlanner
from landing.simulator import load_config
from run_monte_carlo import run_episode

V1 = load_config("v1")
VEHICLE = V1["vehicle"]
WET, DRY = VEHICLE["wet_mass"], VEHICLE["dry_mass"]


def land(case, dry_mass):
    planner = LandingPlanner(VEHICLE["thrust_min"], VEHICLE["thrust_max"], VEHICLE["alpha"], dry_mass,
                             V1["glide_slope_deg"], gravity=V1["gravity"], nodes=V1["nodes"])
    return planner.search(V1["position"], V1[case]["velocity"], WET, 40, 120, 0.05)


class GuidanceTest(unittest.TestCase):
    def test_reachable_case_matches_the_paper(self):
        plan, paper = land("case_1", DRY), V1["case_1"]
        self.assertAlmostEqual(plan.propellant, paper["propellant"], delta=0.005 * paper["propellant"])
        self.assertAlmostEqual(plan.duration, paper["flight_time"], delta=1)
        # Lossless: the slack equals the thrust, so the true minimum-thrust limit holds.
        np.testing.assert_allclose(np.linalg.norm(plan.acceleration, axis=1), plan.slack, rtol=1e-3)
        thrust = plan.slack * plan.mass
        self.assertGreater(thrust.min(), 0.999 * VEHICLE["thrust_min"])
        self.assertLess(thrust.max(), 1.001 * VEHICLE["thrust_max"])

    def test_unreachable_case_lands_softly_as_close_as_it_can(self):
        paper = V1["case_2"]
        enough = land("case_2", dry_mass=1300)
        self.assertAlmostEqual(enough.propellant, paper["propellant_needed"], delta=2)
        short = land("case_2", DRY)
        self.assertLess(np.linalg.norm(short.velocity[-1]), 0.01)
        # Our result is 382 m against 404 m in the paper.
        self.assertAlmostEqual(np.hypot(*short.position[-1, :2]), paper["miss"], delta=0.07 * paper["miss"])

    def test_controllers_land_the_nominal_booster_case(self):
        for name in ("pid", "lqr", "convex"):
            with self.subTest(name):
                self.assertTrue(run_episode(0, name, "nominal", load_config())[0]["success"])


if __name__ == "__main__":
    unittest.main()
