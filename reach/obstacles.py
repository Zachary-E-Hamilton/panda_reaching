"""Train and evaluate a waypoint policy on lateral reaches past a solid sphere.

Run from the project root: python -m reach.obstacles --out runs/obstacles
"""

import argparse
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from .bullet_env import BulletEnv
from .learning import policy_from
from .robot import HOME, ROOT, fk
from .rollout import Case, rollout


REACH_WEIGHTS = ROOT / "results_refined/models/mlp_350_642.npz"


@dataclass
class Scene:
    case: Case
    center: list
    radius: float


def sample_scene(rng, name):
    direction = rng.choice([-1, 1])
    q = HOME + rng.uniform(-0.065, 0.065, 7)
    q[0] += direction * rng.uniform(0.43, 0.57)
    start = fk(q)
    goal = start + rng.uniform([-0.025, 0, -0.045], [0.025, 0, 0.005])
    goal[1] = -direction * rng.uniform(0.16, 0.22)
    center = start + rng.uniform(0.38, 0.62) * (goal - start)
    center += rng.uniform([-0.016, 0, -0.035], [0.016, 0, 0.015])

    return Scene(
        Case(name, q.tolist(), goal.tolist()),
        center.tolist(),
        float(rng.uniform(0.025, 0.045)),
    )


class SphereWorld(BulletEnv):
    def __init__(self, gui=False):
        super().__init__(gui=gui)
        self.obstacle = None
        self.shapes = {}

    def place(self, scene, extra_radius=0):
        if self.obstacle is not None:
            self.p.removeBody(self.obstacle, physicsClientId=self.client)
            self.obstacle = None
        if scene is None:
            return
        radius = scene.radius + extra_radius
        if radius not in self.shapes:
            self.shapes[radius] = self.p.createCollisionShape(
                self.p.GEOM_SPHERE, radius=radius, physicsClientId=self.client)
        self.obstacle = self.p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=self.shapes[radius],
            basePosition=scene.center, physicsClientId=self.client)


def waypoint_policy(motor, goal, waypoint):
    following = True

    def act(obs):
        nonlocal following
        p = goal - obs[14:]
        if following and np.linalg.norm(waypoint - p) < 0.025:
            following = False
        if following:
            obs = obs.copy()
            obs[14:] = waypoint - p
        return motor(obs)

    return act


def reach_motor(weights):
    """Impose the expert's zero command at zero error on the learned motor."""
    network = policy_from(weights)

    def act(obs):
        anchor = obs.copy()
        anchor[14:] = 0
        return network(obs) - network(anchor)

    return act


def features(scene):
    start = fk(scene.case.start)
    goal = np.array(scene.case.target)
    return np.r_[start, goal, scene.center, scene.radius]


def collect(env, motor, count, seed):
    rng = np.random.default_rng(seed)
    rows = []
    attempts = 0
    lifts = (0.065, 0.09, 0.12, 0.155, 0.19)

    while len(rows) < count and attempts < count * 8:
        scene = sample_scene(rng, f"train-{attempts:04d}")
        attempts += 1
        # Add clearance during the search.
        env.place(scene, extra_radius=0.012)

        for lift in lifts:
            waypoint = np.array(scene.center) + [0, 0, lift + scene.radius]
            policy = waypoint_policy(motor, np.asarray(scene.case.target), waypoint)
            run = rollout(env, scene.case, policy)
            if run.outcome == "success":
                rows.append(dict(
                    scene=asdict(scene),
                    waypoint=waypoint.tolist(),
                    features=features(scene).tolist(),
                    steps=run.steps,
                ))
                break
    if len(rows) != count:
        raise RuntimeError(f"Collected {len(rows)}/{count} demonstrations in {attempts} attempts")
    return rows, attempts


def fit_waypoints(rows):
    x = np.array([row["features"] for row in rows])
    y = np.array([row["waypoint"] for row in rows])
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 0.001)
    z = np.column_stack(((x - mean) / scale, np.ones(len(x))))

    penalty = 0.05 * np.eye(z.shape[1])
    penalty[-1, -1] = 0  # Leave the intercept unpenalized.
    coef = np.linalg.solve(z.T @ z + penalty, z.T @ y)
    return dict(mean=mean, scale=scale, coef=coef)


def predict(weights, scene):
    return np.r_[(features(scene) - weights["mean"]) / weights["scale"], 1] @ weights["coef"]


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def evaluate(env, scenes, motor, route, out):
    rows, traces = [], {}
    for scene in scenes:
        goal = np.array(scene.case.target)
        for name in ("open_reach", "blocked_reach", "learned_detour"):
            env.place(None if name == "open_reach" else scene)
            policy = motor
            if name == "learned_detour":
                policy = waypoint_policy(motor, goal, predict(route, scene))
            run = rollout(env, scene.case, policy)
            key = f"{scene.case.name}__{name}"
            traces[key + "__q"] = run.joints
            traces[key + "__xyz"] = run.xyz
            rows.append(dict(case=scene.case.name, policy=name, **run.row()))

    with (out / "trials.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out / "traces.npz", **traces)

    summary = {}
    for name in ("open_reach", "blocked_reach", "learned_detour"):
        group = [r for r in rows if r["policy"] == name]
        successes = [r for r in group if r["success"]]
        summary[name] = dict(
            trials=len(group),
            successes=len(successes),
            collisions=sum(r["collision"] for r in group),
            timeouts=sum(r["outcome"] == "timeout" for r in group),
            joint_limits=sum(r["outcome"] == "joint_limit" for r in group),
            median_success_s=(
                float(np.median([r["duration_s"] for r in successes]))
                if successes else None
            ),
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=120)
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--train-seed", type=int, default=81234)
    parser.add_argument("--test-seed", type=int, default=91823)
    args = parser.parse_args()
    if args.train < 12 or args.test < 1 or args.train_seed == args.test_seed:
        parser.error("Use at least 12 training and 1 test scene, and distinct seeds.")
    args.out.mkdir(parents=True, exist_ok=False)
    env = SphereWorld()
    try:
        with np.load(REACH_WEIGHTS) as weights:
            motor = reach_motor(weights)
        examples, attempts = collect(env, motor, args.train, args.train_seed)
        save_json(args.out / "demonstrations.json", examples)
        route = fit_waypoints(examples)
        np.savez(args.out / "waypoints.npz", **route)
        rng = np.random.default_rng(args.test_seed)
        scenes = [sample_scene(rng, f"test-{i:03d}") for i in range(args.test)]
        save_json(args.out / "scenes.json", [asdict(s) for s in scenes])
        summary = evaluate(env, scenes, motor, route, args.out)
        summary["training"] = dict(accepted=len(examples), attempted=attempts,
                                   train_seed=args.train_seed, test_seed=args.test_seed,
                                   motor=str(REACH_WEIGHTS.relative_to(ROOT)))
        save_json(args.out / "summary.json", summary)
        print(json.dumps(summary, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()

