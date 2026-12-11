"""Run the saved motor and waypoint policies in a fresh PyBullet simulation."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .obstacles import (
    REACH_WEIGHTS,
    Scene,
    SphereWorld,
    predict,
    reach_motor,
    sample_scene,
    waypoint_policy,
)
from .robot import DT, ROOT
from .rollout import Case, rollout


class Viewer(SphereWorld):
    def __init__(self, scene, gui):
        super().__init__(gui=gui)
        self.gui = gui
        if gui:
            self.p.configureDebugVisualizer(self.p.COV_ENABLE_GUI, 0, physicsClientId=self.client)
            self.p.resetDebugVisualizerCamera(1.48, 98, -12, [.2, 0, .49], physicsClientId=self.client)
            self.add_marker(scene.case.target, .019, [0.1, .8, .3, 1])
            self.tip_marker = self.add_marker([0, 0, -2], .012, [1, .5, 0, 1])

    def add_marker(self, position, radius, color):
        p = self.p
        visual = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=radius,
            rgbaColor=color,
            physicsClientId=self.client,
        )
        return p.createMultiBody(0, -1, visual, position, physicsClientId=self.client)

    def show_tip(self, state):
        if self.gui:
            self.p.resetBasePositionAndOrientation(
                self.tip_marker, state[2], [0, 0, 0, 1], physicsClientId=self.client)

    def reset(self, q, target):
        state = super().reset(q, target)
        self.show_tip(state)
        if self.gui:
            time.sleep(.8)
        return state

    def step(self, action):
        state = super().step(action)
        self.show_tip(state)
        if self.gui:
            time.sleep(DT * 1.5)
        return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    # test-000 shows wrist contact.
    group.add_argument("--case", default="test-001", help="Case from the saved evaluation suite")
    group.add_argument("--seed", type=int, help="Draw a new scene with this seed")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--results", type=Path, default=ROOT / "results_obstacles")
    args = parser.parse_args()
    if args.seed is None:
        data = json.loads((args.results / "scenes.json").read_text())
        raw = next((s for s in data if s["case"]["name"] == args.case), None)
        if raw is None:
            parser.error("Unknown case. See results_obstacles/scenes.json.")
        scene = Scene(Case(**raw["case"]), raw["center"], raw["radius"])
    else:
        scene = sample_scene(np.random.default_rng(args.seed), f"seed-{args.seed}")

    with np.load(REACH_WEIGHTS) as w:
        motor = reach_motor(w)
    with np.load(args.results / "waypoints.npz") as w:
        waypoint = predict(w, scene)

    gui = not args.headless
    env = Viewer(scene, gui)
    try:
        for label, sphere, detour in (
            ("Open reach", False, False),
            ("Blocked reach", True, False),
            ("Learned detour", True, True),
        ):
            env.place(scene if sphere else None)
            if gui:
                env.p.removeAllUserDebugItems(physicsClientId=env.client)
                env.p.addUserDebugText(label, [.35, 0, .95], [0.12, .16, .22],
                                       textSize=1.5, physicsClientId=env.client)
                if sphere:
                    env.p.changeVisualShape(env.obstacle, -1, rgbaColor=[.9, .13, .1, 1],
                                            physicsClientId=env.client)
            policy = waypoint_policy(motor, np.asarray(scene.case.target), waypoint) if detour else motor
            run = rollout(env, scene.case, policy)
            print(f"{scene.case.name} | {label}: {run.outcome}, {run.steps*DT:.2f} s, "
                  f"final distance {100*run.errors[-1]:.2f} cm", flush=True)
            if gui:
                env.p.addUserDebugText(run.outcome.upper(), [.35, 0, .86], [.1, .2, .2],
                                       textSize=1.4, physicsClientId=env.client)
                time.sleep(2)
    finally:
        env.close()


if __name__ == "__main__":
    main()

