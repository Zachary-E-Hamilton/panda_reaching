# Learning Robot Arm Reaching and Obstacle Avoidance from Demonstrations

MSML642 final project | Zachary Hamilton

## Run the final demonstration

On this Windows desktop, double-click **Watch trained Panda.cmd**. A PyBullet
window runs the saved policies on the same start and target three times. The
orange flange reaches the green target in open space, hits a red sphere on a
direct reach, then follows a learned waypoint over it. The default example is
held-out case `test-001`. For the 12-second classroom demo, open
[Panda Gazebo obstacle avoidance.mp4](Panda%20Gazebo%20obstacle%20avoidance.mp4).
Gazebo Harmonic replays the saved motion from a successful PyBullet trial.
The arm lifts over the red sphere and settles at the green target.

In a Python environment with NumPy and PyBullet, run any of these from the project root:

~~~bash
python -m reach.watch
python -m reach.watch --seed 5432
python -m reach.watch --case test-000 --headless
python -m reach.obstacles --out runs/obstacles
python -m reach.obstacle_demo --results runs/obstacles --out runs/obstacle_replay
~~~

The first three commands run the saved models in fresh physics simulations.
The fourth collects demonstrations, fits a new waypoint model, and evaluates it.
The fifth renders the recorded traces and needs Pillow and either FFmpeg on PATH
or the Python package `imageio-ffmpeg`. Choose a new output directory per run.
The Windows launcher uses Ubuntu 22.04 in WSL with WSLg. Set up the
`.venv` below or use a WSL Python installation with NumPy and PyBullet.
The MP4 plays directly in Windows.

## Final obstacle experiment

The low-level motor is the existing velocity-masked neural network trained on
350 expert demonstrations (seed 642). All three conditions use the same
zero-error correction, subtracting the network's command at zero target offset.
For obstacle training, a teacher tries increasing waypoint heights above a
sphere enlarged by 1.2 cm. The frozen motor must complete the full rollout
before its waypoint can be a label. There were 120 successful demonstrations
from 126 sampled scenes. Ridge regression learns a 3D waypoint from the
starting flange position, target, sphere center, and radius. At inference the
motor switches from its predicted waypoint to the target within 2.5 cm.

| Condition on 100 matched test scenes | Successful reaches | Collisions | Median time among successes |
| --- | ---: | ---: | ---: |
| Open space, direct reach | 100 | 0 | 1.85 s |
| Sphere, direct reach | 0 | 100 | — |
| Sphere, learned waypoint | 98 | 2 | 2.45 s |

Every scene starts with new joint angles and a lateral target. The single
stationary sphere has a known center and a radius sampled from 2.5–4.5 cm.
Both blocked conditions use identical geometry. Every run has 5 s to hold the
flange within 2 cm for 0.5 s. Any full-arm collision or joint-limit violation
ends the run. Replaying the failures showed link 7 touching the sphere in
`test-000` at 1.50 s and `test-010` at 1.15 s. The results measure one
waypoint fit and one frozen motor on this family of simulated obstacles.

`results_obstacles/` contains demonstration labels, the fitted waypoint
weights, all test scenes, all 300 trial records, joint and flange trajectories,
and the summary.

## Original reaching experiment

This project trains a simulated seven-joint Franka Panda arm to reach new
Cartesian targets. It compares a damped Jacobian expert, a least-squares
controller, and a small neural network trained on expert commands.

## Read this first

PyBullet 3.2.7 ran the measured experiments. Gazebo Harmonic rendered the
recorded detour for the demo video. The included Gazebo backend uses the
Gazebo Python stepping interface. Its closed-loop benchmark remains unverified.

## Main result

With 350 training demonstrations, the velocity-masked network completed
497/500 in-workspace trials (99.4%) and 237/250 held-out region trials (94.8%)
across five seeds. The Jacobian expert reached all 150 final cases. The two
linear baselines ranged from 23-41% in-workspace and 14-26% in the held-out
region. The original all-input neural network finished none of the fresh
trials. The saved trial data includes errors, times, contact outcomes, and runs
with smaller training sets.

## What's included

- `Panda Gazebo obstacle avoidance.mp4`: Gazebo replay of a successful held-out detour.
- `reach/`: simulator interfaces, FK/Jacobian, expert, dataset, model training,
  rollout evaluation, figures, and replay.
- `results/`: original experiment with all 17 features active. The plain MLP
  failed in closed loop despite low held-out action error.
- `results_refined/`: velocity-masking ablation and fresh test suites.
  Contains trained models, fit histories, exact
  cases, individual trials, contact/failure labels, plots, and a freeze manifest.
- `tests/`: kinematics, action cap, hold logic, contact detection, actuator
  motion, and simulator reset tests.
- `assets/`: original Panda URDF/meshes and license; see THIRD_PARTY.md.

## Reproduce the verified experiment

Run from the extracted project directory on Linux/WSL with Python 3.11. The
replay also needs FFmpeg on PATH. CPU PyTorch is sufficient.

~~~bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install --index https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

python -m unittest discover -s tests -v
python -m reach.experiment --quick --out runs/quick
python -m reach.experiment --out runs/plain
python -m reach.refine --source runs/plain --out runs/refined
python -m reach.plots --out runs/refined
python -m reach.verify --plain runs/plain --out runs/refined
python -m reach.demo --out runs/refined --video runs/replay.mp4
~~~

The quick mode tests the pipeline, not performance. The full runs take
several minutes each on a CPU. Run the training and testing stages separately
with `--stage collect/train/evaluate` for the plain experiment and
`--stage prepare/train/evaluate` for the refined one. Both workflows refuse to
overwrite completed held-out results. Run `python -m reach.plots --out
results_refined` to regenerate figures from the included CSV without rerunning
simulation. The report source is `reach/report.py`; rendering it requires
the Liberation Sans system fonts (e.g. the fonts-liberation package).

## What the experiment tests

Each observation contains seven joint positions, seven joint velocities,
and the 3D target error. The expert uses damped least squares and the MLP
uses two 128-unit hidden layers and Adam with action MSE. Every controller
uses the same velocity cap, 20 Hz control loop, and 240 Hz physics.

There are 500 successful demonstration episodes (350 train / 75 validation /
75 test). Training sizes are nested at 50, 150, and 350; each MLP size uses
five initialization/batch-order seeds. Checkpoint choice uses 12 separate
validation rollouts, not the test set. The final suites contain 100 new
in-workspace pairs and 50 from a reserved target region. A reach must stay
within 2 cm for 0.5 s, within 5 s, without a collision or limit failure.
Contact is checked on physics substeps; the hold is checked at 20 Hz.

The raw MLP did not generalize to closed-loop rollouts. The expert's velocity
command depends on joint angles and target error, not joint velocities.
The refined models zero the seven velocity channels after normalization,
leaving ten active inputs, while keeping the original 17-value interface and
model width. The same mask is evaluated on a linear baseline. The original
models are kept, and the refined comparison is on freshly drawn test cases
that do not overlap the initial benchmark. The learner never calls the
expert while rolling out.

## Gazebo Harmonic route (local runtime not verified here)

On Linux x86-64 with Pixi, a C++17 compiler, and local Gazebo transport working:

~~~bash
pixi install
pixi run python -m pip install -r requirements.txt
pixi run python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'
pixi run build-contacts
PANDA_TEST_BACKEND=gazebo pixi run smoke
pixi run experiment --backend gazebo --quick --out runs/gazebo_quick
~~~

Only after those tests pass, rerun the full experiment with
`pixi run experiment --backend gazebo --out runs/gazebo_plain` and the
refinement with `pixi run python -m reach.refine --source runs/gazebo_plain
--out runs/gazebo_refined`. Those are new experiments. They will not
reproduce the exact Bullet numbers because actuator and contact models differ.
