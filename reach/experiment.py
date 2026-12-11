"""Collect demonstrations, train on fixed splits, then run the held-out benchmark."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import monotonic

import numpy as np
import torch

from .dataset import collect, read_cases, rows_for, write_json
from .learning import fit_linear, fit_mlp, policy_from
from .robot import DWELL_S, MAX_SPEED, PHYSICS_HZ, POLICY_HZ, RADIUS, URDF, expert
from .rollout import rollout


def config(quick):
    if quick:
        return {
            "episodes": [12, 4, 4],
            "suites": [4, 8, 4],
            "sizes": [4, 8, 12],
            "seeds": [642],
            "epochs": 8,
            "check_every": 4,
        }

    return {
        "episodes": [350, 75, 75],
        "suites": [12, 100, 50],
        "sizes": [50, 150, 350],
        "seeds": [642, 643, 644, 645, 646],
        "epochs": 60,
        "check_every": 10,
    }


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def csv_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(out, cfg, env, velocity_mode="raw"):
    data = read_npz(out / "demonstrations.npz")
    train_ids = np.flatnonzero(data["split"] == "train")
    # Keep subsets fixed across seeds.
    np.random.default_rng(64228).shuffle(train_ids)

    xv, yv = rows_for(data, np.flatnonzero(data["split"] == "val"))
    val_cases = read_cases(out)["validation"]
    models_dir = out / "models"
    models_dir.mkdir(exist_ok=True)
    max_size = cfg["sizes"][-1]
    full_x, full_y = rows_for(data, train_ids[:max_size])
    np.savez_compressed(models_dir / "linear.npz", **fit_linear(full_x, full_y))
    models = [
        {"id": "expert", "kind": "expert", "demos": 0, "seed": -1, "file": None},
        {"id": "linear", "kind": "linear", "demos": max_size, "seed": -1,
         "file": "models/linear.npz"},
    ]
    for size in cfg["sizes"]:
        x, y = rows_for(data, train_ids[:size])
        for seed in cfg["seeds"]:
            name = f"mlp_{size}_{seed}"
            metadata = models_dir / f"{name}.json"
            dest = models_dir / f"{name}.npz"
            if not (metadata.exists() and dest.exists()):
                t0 = monotonic()
                w, epoch, history = fit_mlp(
                    x, y, xv, yv, env, val_cases, seed,
                    cfg["epochs"], cfg["check_every"],
                    velocity_mode=velocity_mode,
                )
                np.savez_compressed(dest, **w)
                write_json(metadata, {
                    "selected_epoch": epoch,
                    "velocity_mode": velocity_mode,
                    "history": history,
                })
                selected = next(r for r in history if r["epoch"] == epoch)
                print(f"{name}: epoch {epoch}, validation "
                      f"{selected['val_successes']}/{selected['val_trials']}, "
                      f"{monotonic() - t0:.1f} s", flush=True)
            models.append({"id": name, "kind": "mlp", "demos": size, "seed": seed,
                           "file": f"models/{name}.npz"})
    write_json(out / "models.json", {"training_episode_order": train_ids.tolist(), "models": models})


def get_policy(out, item):
    return expert if item["kind"] == "expert" else policy_from(read_npz(out / item["file"]))


def evaluate(out, cfg, env):
    suites = read_cases(out)
    models = read_json(out / "models.json")["models"]
    data = read_npz(out / "demonstrations.npz")
    xt, yt = rows_for(data, np.flatnonzero(data["split"] == "test"))
    rows, traces, action_test = [], {}, []
    # Pick trace cases before evaluation.
    trace_cases = {"main-000", "ood-000"}
    show = {"expert", "linear", "linear_mask", f"mlp_{cfg['sizes'][-1]}_{cfg['seeds'][0]}",
            f"raw_mlp_{cfg['sizes'][-1]}_{cfg['seeds'][0]}"}
    for item in models:
        start = monotonic()
        policy = get_policy(out, item)
        if item["kind"] != "expert":
            mse = float(np.mean((np.clip(policy(xt), -MAX_SPEED, MAX_SPEED) - yt)**2))
            action_test.append({"model": item["id"], "test_action_mse_rad2_s2": mse})
        tally = []
        for suite in ("main", "ood"):
            successes = 0
            for case in suites[suite]:
                run = rollout(env, case, policy)
                row = run.row()
                rows.append({"suite": suite, "case": case.name, "model": item["id"],
                             "kind": item["kind"], "demos": item["demos"], "seed": item["seed"],
                             **row})
                successes += row["success"]
                if item["id"] in show and case.name in trace_cases:
                    key = f"{case.name}__{item['id']}"
                    traces[f"{key}__xyz"] = run.xyz
                    traces[f"{key}__q"] = run.joints
            tally.append(f"{suite} {successes}/{len(suites[suite])}")
        print(f"{item['id']}: {', '.join(tally)} ({monotonic() - start:.1f} s)", flush=True)

    csv_rows(out / "trials.csv", rows)
    csv_rows(out / "action_test.csv", action_test)
    np.savez_compressed(out / "traces.npz", **traces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/full"))
    parser.add_argument("--stage", choices=("all", "collect", "train", "evaluate"), default="all")
    parser.add_argument("--quick", action="store_true", help="Small integration run; not a benchmark")
    parser.add_argument("--backend", choices=("bullet", "gazebo"), default="bullet")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = config(args.quick)
    settings = {"configuration": cfg, "quick": args.quick, "backend": args.backend,
                "physics_hz": PHYSICS_HZ,
                "policy_hz": POLICY_HZ, "velocity_cap_rad_s": MAX_SPEED, "radius_m": RADIUS,
                "dwell_s": DWELL_S, "model_urdf_sha256": sha256(URDF.read_bytes()).hexdigest()}
    if args.stage in ("all", "collect"):
        if (out / "collection.json").exists():
            parser.error("This directory already has demonstrations. Choose a new --out.")
        write_json(out / "settings.json", settings)
    elif not (out / "settings.json").exists() or read_json(out / "settings.json") != settings:
        parser.error("Collect this experiment first. Use the same --out and --quick setting.")
    if args.stage in ("all", "evaluate") and (out / "trials.csv").exists():
        parser.error("Held-out results already exist. Use a fresh experiment directory.")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.backend == "gazebo":
        from .gazebo_env import GazeboEnv
        env = GazeboEnv()
    else:
        from .bullet_env import BulletEnv
        env = BulletEnv()
    start = monotonic()
    if args.stage in ("all", "collect"):
        collect(env, out, cfg["episodes"], cfg["suites"])
        write_json(out / "runtime.json", {"engine": env.name, "python": platform.python_version(),
                   "numpy": np.__version__, "torch": torch.__version__,
                   "measured_physics_step_s": env._dt})
    if args.stage in ("all", "train"):
        train(out, cfg, env)
    if args.stage in ("all", "evaluate"):
        evaluate(out, cfg, env)
    if hasattr(env, "close"):
        env.close()
    print(f"{args.stage} finished in {monotonic() - start:.1f} s: {out}", flush=True)


if __name__ == "__main__":
    main()
