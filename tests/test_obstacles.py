import json
import unittest

import numpy as np

from reach.obstacles import REACH_WEIGHTS, Scene, SphereWorld, predict, reach_motor, waypoint_policy
from reach.robot import ROOT
from reach.rollout import Case, rollout


class ObstacleTests(unittest.TestCase):
    def test_saved_policies_and_obstacle_removal(self):
        data = ROOT / "results_obstacles"
        raw = next(s for s in json.loads((data / "scenes.json").read_text())
                   if s["case"]["name"] == "test-001")
        scene = Scene(Case(**raw["case"]), raw["center"], raw["radius"])
        with np.load(REACH_WEIGHTS) as w:
            motor = reach_motor(w)
        with np.load(data / "waypoints.npz") as w:
            waypoint = predict(w, scene)
        env = SphereWorld()
        try:
            env.place(scene)
            self.assertEqual(rollout(env, scene.case, motor).outcome, "collision")
            route = waypoint_policy(motor, np.array(scene.case.target), waypoint)
            self.assertEqual(rollout(env, scene.case, route).outcome, "success")
            env.place(None)
            self.assertEqual(rollout(env, scene.case, motor).outcome, "success")
        finally:
            env.close()

