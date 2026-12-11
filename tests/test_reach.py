import os
import unittest

import numpy as np

from reach.robot import HOME, LOWER, UPPER, clamp, expert, fk, observation
from reach.rollout import Case, rollout


class KinematicsTests(unittest.TestCase):
    def test_analytic_jacobian(self):
        rng = np.random.default_rng(642)
        for _ in range(12):
            q = HOME + rng.uniform(-0.25, 0.25, 7)
            eps = 1e-6
            expected = np.column_stack([
                (fk(q + d) - fk(q - d)) / (2 * eps) for d in np.eye(7) * eps
            ])
            np.testing.assert_allclose(fk(q, jac=True)[1], expected, atol=1e-8)

    def test_action_dimensions_and_speed(self):
        target = np.array([0.55, 0.12, 0.46])
        x = observation(HOME, np.zeros(7), fk(HOME), target)
        self.assertEqual(x.shape, (17,))
        self.assertEqual(expert(x).shape, (7,))
        self.assertLessEqual(np.max(np.abs(expert(x))), 0.5)
        self.assertTrue(np.all(clamp(np.ones(7)) == 0.5))
        with self.assertRaises(ValueError):
            clamp(np.repeat(np.nan, 7))


class HoldTests(unittest.TestCase):
    class Toy:
        def __init__(self, hit=None):
            self.hit = hit

        def reset(self, start, target):
            self.k = 0
            return np.asarray(start), np.zeros(7), np.array([0.10, 0., 0.]), False, False

        def step(self, action):
            self.k += 1
            return HOME, np.zeros(7), np.array([0.01, 0., 0.]), self.hit == self.k, False

    def test_hold_requires_half_a_second_after_entering(self):
        case = Case("test", HOME.tolist(), [0., 0., 0.])
        run = rollout(self.Toy(), case, lambda _: np.zeros(7))
        self.assertEqual(run.outcome, "success")
        self.assertEqual(run.steps, 11)

    def test_contact_beats_success_at_same_step(self):
        case = Case("test", HOME.tolist(), [0., 0., 0.])
        run = rollout(self.Toy(hit=11), case, lambda _: np.zeros(7))
        self.assertEqual(run.outcome, "collision")


class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.getenv("PANDA_TEST_BACKEND") == "gazebo":
            from reach.gazebo_env import GazeboEnv
            cls.env = GazeboEnv()
        else:
            from reach.bullet_env import BulletEnv
            cls.env = BulletEnv()

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls.env, "close"):
            cls.env.close()

    def test_reset_and_velocity_actuation(self):
        target = [0.51, 0.08, 0.45]
        q, dq, tip, contact, limit = self.env.reset(HOME, target)
        np.testing.assert_allclose(q, HOME, atol=0.003)
        np.testing.assert_allclose(tip, fk(q), atol=0.001)
        self.assertFalse(contact or limit)
        q1, _, tip1, _, _ = self.env.step(np.array([0.4, 0, 0, 0, 0, 0, 0]))
        self.assertAlmostEqual(q1[0] - q[0], 0.02, delta=0.005)
        self.assertGreater(np.linalg.norm(tip1 - tip), 0.001)

    def test_expert_reaches_and_reset_repeats(self):
        case = Case("test", HOME.tolist(), [0.52, -0.1, 0.43])
        a = rollout(self.env, case, expert)
        b = rollout(self.env, case, expert)
        self.assertEqual(a.outcome, "success")
        self.assertEqual(b.outcome, "success")
        np.testing.assert_allclose(a.xyz, b.xyz, atol=0.002)

    def test_physics_contact_in_folded_configurations(self):
        rng = np.random.default_rng(642)
        for _ in range(150):
            q = rng.uniform(LOWER + 0.02, UPPER - 0.02)
            if self.env.reset(q, [0.5, 0, 0.4])[3]:
                return
        self.fail("Simulator never flagged a contact in folded poses.")


if __name__ == "__main__":
    unittest.main()
