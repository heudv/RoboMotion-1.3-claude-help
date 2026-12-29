import math
import unittest

import numpy as np

from robomotion import arm, grasp, planner
from robomotion.env import OBS_DIM, WalkEnv
from robomotion.evaluate import evaluate
from robomotion.mission import Mission
from robomotion.physics import HIPS, leg_angles, leg_points
from robomotion.policy import Policy, no_correction


class Kinematics(unittest.TestCase):
    def test_leg_inverse_and_forward_agree(self):
        feet = HIPS[None] + np.array([0.05, 0.03, -0.3])
        np.testing.assert_allclose(leg_points(leg_angles(feet))[1], feet, atol=1e-9)

    def test_arm_reaches_target(self):
        for target in ([0.4, 0.1, -0.2], [0.3, -0.15, 0.0], arm.PARK):
            np.testing.assert_allclose(arm.points(arm.inverse(target))[2], target, atol=1e-9)

    def test_arm_rejects_far_target(self):
        self.assertIsNone(arm.inverse([2.0, 0.0, 0.0]))


class Physics(unittest.TestCase):
    def test_stands_still_without_drifting(self):
        env = WalkEnv(1)
        for _ in range(250):
            env.step(np.zeros((1, 12)))
        self.assertLess(np.linalg.norm(env.sim.pos[0, :2]), 0.02)
        self.assertAlmostEqual(env.sim.height()[0], 0.32, delta=0.02)

    def test_falls_without_legs_on_the_ground(self):
        env = WalkEnv(1)
        env.sim.pos[0, 2] = 2.0
        for _ in range(10):
            env.step(np.zeros((1, 12)))
        self.assertLess(env.sim.vel[0, 2], -1.0)

    def test_no_ground_contact_no_forward_motion(self):
        env = WalkEnv(1)
        env.sim.pos[0, 2] = 5.0
        env.command[:] = (0.8, 0.0)
        for _ in range(25):
            env.step(np.zeros((1, 12)))
        self.assertLess(abs(env.sim.pos[0, 0]), 1e-3)


class Walking(unittest.TestCase):
    def test_observation_size(self):
        self.assertEqual(WalkEnv(3).observe().shape, (3, OBS_DIM))

    def test_learned_policy_walks_and_follows_speed(self):
        standing, speed_error, turn_error = evaluate(Policy(), "bumps", (0.6, 0.0), robots=16)
        self.assertEqual(standing, 1.0)
        self.assertLess(speed_error, 0.12)
        self.assertLess(turn_error, 0.25)

    def test_learning_helps(self):
        task = dict(terrain="bumps", command=(0.8, 0.0), robots=32)
        self.assertLess(evaluate(Policy(), **task)[1], evaluate(no_correction, **task)[1])


class Grasping(unittest.TestCase):
    def test_each_rule_helps(self):
        simple = grasp.success_rate(1500, looks=1, attempts=1, adjust=False)
        full = grasp.success_rate(1500)
        self.assertGreater(full, simple + 0.15)


class Planning(unittest.TestCase):
    def test_path_goes_around_obstacle(self):
        obstacles = [(1.0, 0.0, 0.2)]
        path = planner.plan((0, 0), (2, 0), obstacles)
        self.assertGreater(len(path), 2)
        for a, b in zip(path, path[1:]):
            self.assertTrue(planner.line_free(a, b, obstacles))

    def test_no_path_into_closed_ring(self):
        ring = [(2 + 0.7 * math.cos(a), 0.7 * math.sin(a), 0.2) for a in np.linspace(0, 2 * math.pi, 16)]
        self.assertIsNone(planner.plan((0, 0), (2, 0), ring))


class FullMission(unittest.TestCase):
    def test_delivers_everything(self):
        mission = Mission(seed=3)
        result = mission.run()
        self.assertFalse(result["fell"])
        self.assertEqual(result["delivered"], result["objects"])
        self.assertGreater(len(mission.frames), 100)


if __name__ == "__main__":
    unittest.main()
