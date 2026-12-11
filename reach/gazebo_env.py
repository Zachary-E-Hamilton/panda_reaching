"""Synchronous Gazebo Harmonic environment. No wall-clock sleeps in rollouts."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .robot import HOME, JOINT_NAMES, LINK_NAMES, SUBSTEPS, at_limit, clamp, fk
from .world import write_world


class GazeboEnv:
    name = "Gazebo Harmonic (gz-sim 8, DART)"

    def __init__(self):
        from gz.math7 import Pose3d
        from gz.sim8 import Joint, Link, Model, TestFixture, World, world_entity
        try:
            from ._contacts import enable_contacts, has_contact
        except ImportError as err:
            raise RuntimeError("Build the contact helper with: pixi run build-contacts") from err

        self._tmp = TemporaryDirectory(prefix="panda_world_")
        path = Path(self._tmp.name) / "reaching.sdf"
        write_world(path)
        self._fixture = TestFixture(str(path))
        self._joints = None
        self._remaining = 0
        self._command = np.zeros(7)
        self._reset = HOME.copy()
        self._target = np.array([0.45, 0.0, 0.45])
        self._contact = False
        self._readings = None
        self._dt = None

        def pre(info, ecm):
            if self._joints is None:
                world = World(world_entity(ecm))
                arm = Model(world.model_by_name(ecm, "panda"))
                self._marker = Model(world.model_by_name(ecm, "goal"))
                self._joints = [Joint(arm.joint_by_name(ecm, name)) for name in JOINT_NAMES]
                self._flange = Link(arm.link_by_name(ecm, LINK_NAMES[-1]))
                if not self._flange.valid(ecm) or not all(j.valid(ecm) for j in self._joints):
                    raise RuntimeError("Gazebo did not load all Panda joints and the flange.")
                links = [Link(arm.link_by_name(ecm, name)) for name in LINK_NAMES[1:8]]
                self._collisions = [entity for link in links for entity in link.collisions(ecm)]
                if len(self._collisions) != 7:
                    raise RuntimeError("Expected one collision mesh per moving link.")
                enable_contacts(ecm, self._collisions)
                for j in self._joints:
                    j.enable_position_check(ecm)
                    j.enable_velocity_check(ecm)
            if self._reset is not None:
                for j, p in zip(self._joints, self._reset):
                    j.reset_position(ecm, [float(p)])
                    j.reset_velocity(ecm, [0.0])
                self._marker.set_world_pose_cmd(ecm, Pose3d(*self._target, 0., 0., 0.))
                self._reset = None
            for j, a in zip(self._joints, self._command):
                j.set_velocity(ecm, [float(a)])

        def post(info, ecm):
            if info.paused:
                return
            self._remaining -= 1
            self._contact = self._contact or has_contact(ecm, self._collisions)
            if self._remaining == 0:
                q = np.array([j.position(ecm)[0] for j in self._joints])
                dq = np.array([j.velocity(ecm)[0] for j in self._joints])
                p = self._flange.world_pose(ecm).pos()
                self._readings = (q, dq, np.array([p.x(), p.y(), p.z()]))
                self._dt = info.dt.total_seconds()

        self._fixture.on_pre_update(pre)
        self._fixture.on_post_update(post)
        self._fixture.finalize()
        self._server = self._fixture.server()

    def _advance(self, steps):
        self._remaining = steps
        self._readings = None
        self._contact = False
        if not self._server.run(True, steps, False) or self._readings is None:
            raise RuntimeError("Gazebo did not return the requested physics steps.")
        q, dq, p = self._readings
        if not np.isfinite(np.r_[q, dq, p]).all():
            raise RuntimeError("Gazebo returned non-finite robot state.")
        return q, dq, p, self._contact, at_limit(q)

    def reset(self, q, target):
        self._reset = np.asarray(q, dtype=float)
        self._target = np.asarray(target, dtype=float)
        self._command = np.zeros(7)
        state = self._advance(2)
        if not state[3] and np.max(np.abs(state[0] - q)) > 0.003:
            raise RuntimeError("Gazebo failed to reset to the requested joint angles.")
        if np.linalg.norm(state[2] - fk(state[0])) > 0.001:
            raise RuntimeError("Gazebo flange pose disagrees with the URDF kinematic chain.")
        return state

    def step(self, action):
        self._command = clamp(action)
        return self._advance(SUBSTEPS)
