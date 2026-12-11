"""Episode-level data collection. The final cases are drawn without running a policy."""

from dataclasses import asdict
import json

import numpy as np

from .robot import HOME, START_WIDTH, expert, fk
from .rollout import Case, rollout


DATA_SEED = 64219
# Target bounds in base-frame metres.
MAIN_LOW = [0.36, -0.21, 0.32]
MAIN_HIGH = [0.62, 0.20, 0.63]
OOD_LOW = [0.36, 0.22, 0.32]
OOD_HIGH = [0.57, 0.33, 0.59]


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def propose(rng, name, ood=False):
    low, high = (OOD_LOW, OOD_HIGH) if ood else (MAIN_LOW, MAIN_HIGH)
    while True:
        q = HOME + rng.uniform(-1, 1, size=7) * START_WIDTH
        target = rng.uniform(low, high)
        if np.linalg.norm(fk(q) - target) >= 0.08:
            return Case(name, q.tolist(), target.tolist())


def make_suite(env, n, suite, seed, ood=False):
    rng = np.random.default_rng(seed)
    cases, invalid = [], 0
    while len(cases) < n:
        case = propose(rng, f"{suite}-{len(cases):03d}", ood)
        _, _, _, contact, limited = env.reset(case.start, case.target)
        if contact or limited:
            invalid += 1
            if invalid > 10 * n:
                raise RuntimeError(f"Could not sample valid starting states for {suite}.")
        else:
            cases.append(case)
    return cases, invalid


def collect(env, out, counts, suite_sizes):
    shots, commands, offsets, cases, split = [], [], [0], [], []
    rejected = {}
    for ix, (label, n) in enumerate(zip(("train", "val", "test"), counts)):
        rng = np.random.default_rng(DATA_SEED + ix)
        fail = {}
        accepted = 0
        while accepted < n:
            case = propose(rng, f"demo-{label}-{accepted:03d}")
            run = rollout(env, case, expert, record_actions=True)
            if run.outcome != "success":
                fail[run.outcome] = fail.get(run.outcome, 0) + 1
                if sum(fail.values()) > 5 * n:
                    raise RuntimeError(f"Expert rejected too many {label} candidates: {fail}")
                continue
            cases.append(case)
            split.append(label)
            shots.append(run.observations)
            commands.append(run.actions)
            offsets.append(offsets[-1] + len(run.actions))
            accepted += 1
            if accepted % 50 == 0 or accepted == n:
                print(f"{label}: {accepted}/{n} demonstrations accepted; rejected={fail}", flush=True)
        rejected[label] = fail

    suites = {}
    init_rejections = {}
    for ix, (suite, n) in enumerate(zip(("validation", "main", "ood"), suite_sizes)):
        group, n_invalid = make_suite(env, n, suite, DATA_SEED + 20 + ix, ood=(suite == "ood"))
        suites[suite] = group
        init_rejections[suite] = n_invalid
    all_cases = cases + [c for group in suites.values() for c in group]
    for field in ("start", "target"):
        if len({tuple(np.round(getattr(c, field), 6)) for c in all_cases}) != len(all_cases):
            raise RuntimeError(f"Duplicate {field} found across datasets.")

    # Offsets mark episode boundaries.
    np.savez_compressed(
        out / "demonstrations.npz",
        x=np.concatenate(shots),
        y=np.concatenate(commands),
        offsets=np.asarray(offsets),
        split=np.asarray(split),
        start=np.asarray([c.start for c in cases]),
        target=np.asarray([c.target for c in cases]),
    )
    write_json(out / "cases.json", {key: [asdict(c) for c in group] for key, group in suites.items()})
    write_json(out / "collection.json", {
        "simulator": env.name, "data_seed": DATA_SEED,
        "episodes": dict(zip(("train", "val", "test"), counts)), "steps": offsets[-1],
        "expert_rejections": rejected, "suite_start_rejections": init_rejections,
        "main_box_m": [MAIN_LOW, MAIN_HIGH], "ood_box_m": [OOD_LOW, OOD_HIGH],
    })


def read_cases(out):
    raw = json.loads((out / "cases.json").read_text(encoding="utf-8"))
    return {label: [Case(**c) for c in group] for label, group in raw.items()}


def rows_for(data, episodes):
    offsets = data["offsets"]
    ids = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in episodes])
    return data["x"][ids], data["y"][ids]
