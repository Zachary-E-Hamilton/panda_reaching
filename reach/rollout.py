from dataclasses import dataclass

import numpy as np

from .robot import DT, DWELL_S, HORIZON, RADIUS, clamp, observation


@dataclass(frozen=True)
class Case:
    name: str
    start: list
    target: list


@dataclass
class Run:
    outcome: str
    steps: int
    xyz: np.ndarray
    joints: np.ndarray
    errors: np.ndarray
    observations: np.ndarray
    actions: np.ndarray

    def row(self):
        return {
            "outcome": self.outcome,
            "success": int(self.outcome == "success"),
            "collision": int(self.outcome == "collision"),
            "initial_error_m": float(self.errors[0]),
            "final_error_m": float(self.errors[-1]),
            "min_error_m": float(self.errors.min()),
            "duration_s": self.steps * DT,
        }


def rollout(env, case, policy, record_actions=False):
    target = np.asarray(case.target)
    q, dq, p, contact, limited = env.reset(case.start, target)
    xyz, joints = [p], [q]
    errors = [np.linalg.norm(target - p)]
    obs, actions = [], []

    # A start in range counts from step 0.
    inside_since = 0 if errors[0] <= RADIUS else None
    reason = "collision" if contact else "joint_limit" if limited else "timeout"
    if not (contact or limited):
        for k in range(1, HORIZON + 1):
            x = observation(q, dq, p, target)
            u = clamp(policy(x))
            if record_actions:
                obs.append(x)
                actions.append(u)
            q, dq, p, contact, limited = env.step(u)
            error = np.linalg.norm(target - p)
            xyz.append(p)
            joints.append(q)
            errors.append(error)
            if contact or limited:
                reason = "collision" if contact else "joint_limit"
                break

            if error > RADIUS:
                inside_since = None
            elif inside_since is None:
                inside_since = k
            elif (k - inside_since) * DT >= DWELL_S:
                reason = "success"
                break
    return Run(
        reason,
        len(errors) - 1,
        np.stack(xyz),
        np.stack(joints),
        np.array(errors),
        np.asarray(obs, dtype=np.float32).reshape(-1, 17),
        np.asarray(actions, dtype=np.float32).reshape(-1, 7),
    )
