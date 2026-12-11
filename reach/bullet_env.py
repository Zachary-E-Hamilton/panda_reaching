"""Headless PyBullet physics backend using the same Panda URDF and task contract."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .robot import JOINT_NAMES, LINK_NAMES, PHYSICS_HZ, SUBSTEPS, at_limit, clamp, fk, urdf_root
from .world import write_replay_urdf


class BulletEnv:
    name = "PyBullet 3.2.7 (DIRECT, Bullet physics)"

    def __init__(self, gui=False):
        import pybullet as p

        self.p = p
        self.client = p.connect(p.GUI, options="--opengl2") if gui else p.connect(p.DIRECT)
        if self.client < 0:
            raise RuntimeError("Could not start the PyBullet client.")
        self._dt = 1 / PHYSICS_HZ
        p.setPhysicsEngineParameter(
            fixedTimeStep=self._dt, numSolverIterations=50, deterministicOverlappingPairs=1,
            physicsClientId=self.client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        floor_shape = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=self.client)
        self.floor = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=floor_shape, basePosition=[0, 0, -0.004],
            physicsClientId=self.client)
        flags = (p.URDF_USE_INERTIA_FROM_FILE | p.URDF_USE_SELF_COLLISION
                 | p.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT)
        with TemporaryDirectory(prefix="panda_bullet_") as tmp:
            urdf = Path(tmp) / "panda_arm.urdf"
            write_replay_urdf(urdf)
            self.arm = p.loadURDF(str(urdf), useFixedBase=True, flags=flags, physicsClientId=self.client)
        names = {}
        for i in range(p.getNumJoints(self.arm, physicsClientId=self.client)):
            joint = p.getJointInfo(self.arm, i, physicsClientId=self.client)
            names[joint[1].decode()] = i
            if joint[12].decode() == LINK_NAMES[-1]:
                self.flange = i
        self.joints = [names[name] for name in JOINT_NAMES]
        src = urdf_root()
        self.forces = [float(src.find(f"./joint[@name='{n}']/limit").get("effort"))
                       for n in JOINT_NAMES]
        self._zeros = [0.0] * len(self.joints)

    def close(self):
        if self.p.isConnected(self.client):
            self.p.disconnect(self.client)

    def _command(self, action):
        self.p.setJointMotorControlArray(
            self.arm, self.joints, self.p.VELOCITY_CONTROL,
            targetVelocities=action, forces=self.forces, physicsClientId=self.client)

    def _contact(self):
        for c in self.p.getContactPoints(bodyA=self.arm, physicsClientId=self.client):
            if c[2] == self.floor and c[3] == -1:
                continue  # Allow base-floor contact.
            if c[8] <= 0 or c[9] > 0:
                return True
        return False

    def _state(self, contact):
        states = self.p.getJointStates(self.arm, self.joints, physicsClientId=self.client)
        q = np.array([s[0] for s in states])
        dq = np.array([s[1] for s in states])
        tip = np.array(self.p.getLinkState(
            self.arm, self.flange, computeForwardKinematics=True, physicsClientId=self.client)[4])
        return q, dq, tip, contact, at_limit(q)

    def reset(self, q, target):
        del target  # The target is visual only.
        for joint, angle in zip(self.joints, q):
            self.p.resetJointState(
                self.arm, joint, targetValue=float(angle), targetVelocity=0, physicsClientId=self.client)
        self._command(self._zeros)
        self.p.performCollisionDetection(physicsClientId=self.client)
        state = self._state(self._contact())
        if np.linalg.norm(state[2] - fk(state[0])) > 1e-5:
            raise RuntimeError("PyBullet flange pose disagrees with the URDF kinematic chain.")
        return state

    def step(self, action):
        self._command(clamp(action).tolist())
        contact = False
        for _ in range(SUBSTEPS):
            self.p.stepSimulation(physicsClientId=self.client)
            contact = contact or self._contact()
        return self._state(contact)
