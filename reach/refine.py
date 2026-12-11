"""Train the velocity-masked ablation, then evaluate on new, untouched cases."""

import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from .dataset import DATA_SEED, make_suite, read_cases, rows_for, write_json
from .experiment import evaluate, read_json, read_npz, train
from .learning import fit_linear


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare(source, out, env, settings):
    if (out / "settings.json").exists():
        raise ValueError("Follow-up already prepared. Choose a new --out.")
    if not (source / "trials.csv").exists():
        raise ValueError("Run the full plain benchmark before the follow-up.")
    copyfile(source / "demonstrations.npz", out / "demonstrations.npz")
    copyfile(source / "collection.json", out / "collection.json")
    copyfile(source / "runtime.json", out / "runtime.json")
    prior = read_cases(source)
    cfg = settings["configuration"]
    seeds = {"main": DATA_SEED + 120, "ood": DATA_SEED + 121}
    suites = {"validation": prior["validation"]}
    for label, n in zip(("main", "ood"), cfg["suites"][1:]):
        suites[label], rejects = make_suite(env, n, label, seeds[label], ood=label == "ood")
        print(f"Fresh {label} suite: {n} cases, {rejects} invalid starts", flush=True)

    data = read_npz(source / "demonstrations.npz")
    for field, key in (("start", "start"), ("target", "target")):
        seen = {tuple(np.round(v, 6)) for v in data[key]}
        seen.update(tuple(np.round(getattr(case, field), 6))
                    for group in prior.values() for case in group)
        for label in ("main", "ood"):
            for case in suites[label]:
                item = tuple(np.round(getattr(case, field), 6))
                if item in seen:
                    raise RuntimeError("Follow-up overlaps a previous start/target.")
                seen.add(item)
    write_json(out / "cases.json", {label: [asdict(c) for c in group]
                                  for label, group in suites.items()})
    write_json(out / "settings.json", {
        **settings, "variant": "mask_joint_velocities", "fresh_test_case_seeds": seeds,
        "dataset_sha256": digest(out / "demonstrations.npz"),
    })


def train_refined(source, out, cfg, env):
    if (out / "frozen.json").exists():
        raise ValueError("Checkpoints have been frozen already. Use --stage evaluate.")
    train(out, cfg, env, velocity_mode="mask")
    manifest = read_json(out / "models.json")
    order, models = manifest["training_episode_order"], manifest["models"]
    count = cfg["sizes"][-1]
    x, y = rows_for(read_npz(out / "demonstrations.npz"), order[:count])
    lin = "models/linear_mask.npz"
    np.savez_compressed(out / lin, **fit_linear(x, y, mask_velocity=True))
    models.insert(2, {"id": "linear_mask", "kind": "linear_mask", "demos": count,
                      "seed": -1, "file": lin})
    for seed in cfg["seeds"]:
        old = f"mlp_{count}_{seed}"
        name = f"raw_{old}"
        target = f"models/{name}.npz"
        copyfile(source / "models" / f"{old}.npz", out / target)
        models.append({"id": name, "kind": "raw_mlp", "demos": count, "seed": seed, "file": target})
    write_json(out / "models.json", manifest)
    files = ["settings.json", "cases.json", "demonstrations.npz", "models.json"]
    files += [m["file"] for m in models if m["file"]]
    write_json(out / "frozen.json", {name: digest(out / name) for name in files})
    print("Frozen all checkpoints and the independent test cases.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results_refined"))
    parser.add_argument("--stage", choices=("all", "prepare", "train", "evaluate"), default="all")
    args = parser.parse_args()
    out, source = args.out.resolve(), args.source.resolve()
    if out == source:
        parser.error("Use separate source and follow-up directories.")
    settings = read_json(source / "settings.json")
    cfg = settings["configuration"]
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if settings["backend"] == "gazebo":
        from .gazebo_env import GazeboEnv
        env = GazeboEnv()
    else:
        from .bullet_env import BulletEnv
        env = BulletEnv()
    if args.stage in ("all", "prepare"):
        prepare(source, out, env, settings)
    frozen_settings = read_json(out / "settings.json")
    if any(settings[k] != frozen_settings[k] for k in settings):
        raise ValueError("Source and follow-up settings disagree.")
    if args.stage in ("all", "train"):
        train_refined(source, out, cfg, env)
    if args.stage in ("all", "evaluate"):
        if (out / "trials.csv").exists():
            parser.error("Follow-up results already exist. Do not reuse final test cases for tuning.")
        for name, expected in read_json(out / "frozen.json").items():
            if digest(out / name) != expected:
                raise RuntimeError(f"{name} changed after the experiment was frozen.")
        evaluate(out, cfg, env)
    if hasattr(env, "close"):
        env.close()
    print(f"{args.stage} finished: {out}", flush=True)


if __name__ == "__main__":
    main()
