from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "franka_panda"
URDF = ASSETS / "panda.urdf"
JOINT_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))
LINK_NAMES = tuple(f"panda_link{i}" for i in range(9))
HOME = np.array([0.0, -0.60, 0.0, -2.10, 0.0, 1.65, 0.65])
START_WIDTH = np.array([0.60, 0.42, 0.46, 0.42, 0.50, 0.40, 0.55])

POLICY_HZ = 20
PHYSICS_HZ = 240
SUBSTEPS = PHYSICS_HZ // POLICY_HZ
DT = 1 / POLICY_HZ
MAX_SPEED = 0.5

RADIUS = 0.02
DWELL_S = 0.5
HORIZON = 100


def vec(values):
    return np.fromstring(values, sep=" ")


def rpy(angles):
    a, b, c = angles
    sa, sb, sc = np.sin(angles)
    ca, cb, cc = np.cos(angles)
    return np.array([
        [cc * cb, cc * sb * sa - sc * ca, cc * sb * ca + sc * sa],
        [sc * cb, sc * sb * sa + cc * ca, sc * sb * ca - cc * sa],
        [-sb, cb * sa, cb * ca],
    ])


def urdf_root():
    return ET.parse(URDF).getroot()


def chain_description():
    robot = urdf_root()
    names = (*JOINT_NAMES, "panda_joint8")
    joints = [robot.find(f"./joint[@name='{name}']") for name in names]
    offsets = np.stack([vec(j.find("origin").get("xyz")) for j in joints])
    rotations = np.stack([rpy(vec(j.find("origin").get("rpy"))) for j in joints])
    axes = [vec(j.find("axis").get("xyz")) for j in joints[:7]]
    if any(not np.allclose(axis, [0, 0, 1]) for axis in axes):
        raise ValueError("This chain expects local z-axis revolute joints.")
    lo = [float(j.find("safety_controller").get("soft_lower_limit")) for j in joints[:7]]
    hi = [float(j.find("safety_controller").get("soft_upper_limit")) for j in joints[:7]]
    return offsets, rotations, np.array(lo), np.array(hi)


OFFSETS, ROTATIONS, LOWER, UPPER = chain_description()


def fk(q, jac=False):
    """Flange position; optionally the translational Jacobian from z_i x (p-o_i)."""
    rot = np.eye(3)
    p = np.zeros(3)
    origins = np.empty((7, 3))
    axes = np.empty((7, 3))
    for i, (c, s) in enumerate(zip(np.cos(q), np.sin(q))):
        p += rot @ OFFSETS[i]
        rot = rot @ ROTATIONS[i]
        origins[i] = p
        axes[i] = rot[:, 2]
        x, y = rot[:, 0].copy(), rot[:, 1].copy()
        rot[:, 0], rot[:, 1] = c * x + s * y, -s * x + c * y
    p += rot @ OFFSETS[7]
    return (p, np.cross(axes, p - origins).T) if jac else p


def observation(q, dq, p, target):
    return np.concatenate((q, dq, target - p))


def clamp(action):
    action = np.asarray(action, dtype=float)
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError("A policy must return seven finite joint velocities.")
    return np.clip(action, -MAX_SPEED, MAX_SPEED)


def at_limit(q):
    return bool(np.any(q <= LOWER + 1e-4) or np.any(q >= UPPER - 1e-4))


def expert(obs):
    """Damped least squares with proportional Cartesian error feedback."""
    _, j = fk(obs[:7], jac=True)
    gain = 2.5
    damping = 0.035

    # Damping helps near singular poses.
    u = j.T @ np.linalg.solve(
        j @ j.T + damping**2 * np.eye(3),
        gain * obs[14:],
    )

    # Scale together to preserve direction.
    return u / max(1.0, np.max(np.abs(u)) / MAX_SPEED)
