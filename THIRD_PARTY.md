# Robot description and references

The files under assets/franka_panda are from the pybullet_data/franka_panda
directory in Bullet's PyBullet 3.2.7 distribution. The original asset license
is preserved in assets/franka_panda/LICENSE.txt (Apache 2.0).

Upstream URDF and meshes:
https://github.com/bulletphysics/bullet3/tree/master/examples/pybullet/gym/pybullet_data/franka_panda

At runtime the project derives a fixed-base, arm-only robot from this URDF. It
removes the hand and fingers, measures position at the link8 flange, and uses
the URDF's soft joint limits as hard simulator limits. It does not include
physical-robot control code. The generated SDF uses the same joint origins,
axes, arm meshes, and link inertias, with a small positive flange inertia for
SDFormat. The URDF file and meshes distributed here are unchanged.

Franka Panda joint limits:
https://github.com/frankarobotics/franka_ros/blob/develop/franka_description/robots/panda/joint_limits.yaml

Gazebo Sim 8 Python interface:
https://gazebosim.org/api/sim/8/python_interfaces.html

Related work:

- Mandlekar et al. (2022), What Matters in Learning from Offline Human
  Demonstrations for Robot Manipulation.
  https://proceedings.mlr.press/v164/mandlekar22a.html
- Jang et al. (2022), BC-Z: Zero-Shot Task Generalization with Robotic Imitation
  Learning. https://proceedings.mlr.press/v164/jang22a.html
