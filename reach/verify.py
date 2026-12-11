"""Audit the archived runs without retraining or running the simulator."""

import argparse
from pathlib import Path

import numpy as np

from .dataset import read_cases, rows_for
from .experiment import read_json, read_npz
from .learning import normalizer
from .plots import summarize
from .refine import digest
from .robot import DT, MAX_SPEED, RADIUS, expert


def audit(plain, refined):
    cfg = read_json(refined / "settings.json")["configuration"]
    data = read_npz(refined / "demonstrations.npz")
    x, y = data["x"], data["y"]
    np.testing.assert_equal(x.shape, (len(y), 17))
    np.testing.assert_equal(y.shape[1], 7)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert np.max(np.abs(y)) <= MAX_SPEED
    assert data["offsets"][0] == 0 and data["offsets"][-1] == len(x)
    assert np.all(np.diff(data["offsets"]) > 0)
    assert [int(np.sum(data["split"] == split)) for split in ("train", "val", "test")] == cfg["episodes"]
    for ix in np.linspace(0, len(x) - 1, 80, dtype=int):
        np.testing.assert_allclose(y[ix], expert(x[ix]), atol=1e-6)
    print(f"Verified split sizes, action labels, and limits: {len(data['split'])} episodes / {len(x)} steps.")
    assert digest(plain / "demonstrations.npz") == digest(refined / "demonstrations.npz")
    assert all(digest(refined / k) == h for k, h in read_json(refined / "frozen.json").items())

    p, r = read_cases(plain), read_cases(refined)
    for field in ("start", "target"):
        all_values = list(data[field])
        all_values += [getattr(c, field) for group in p.values() for c in group]
        all_values += [getattr(c, field) for key in ("main", "ood") for c in r[key]]
        assert len({tuple(np.round(v, 6)) for v in all_values}) == len(all_values)
    assert all(c.target[1] >= 0.22 for c in r["ood"])
    assert all(point[1] <= 0.20 for point in data["target"])
    print("Verified both test suites are disjoint from demonstrations and prior cases.")

    manifest = read_json(refined / "models.json")
    order = manifest["training_episode_order"]
    assert set(order) == set(np.flatnonzero(data["split"] == "train"))
    normalizers = {n: normalizer(rows_for(data, order[:n])[0]) for n in cfg["sizes"]}
    for item in manifest["models"]:
        if item["file"]:
            a = read_npz(refined / item["file"])
            np.testing.assert_allclose(a["mean"], normalizers[item["demos"]][0], atol=1e-6)
            np.testing.assert_allclose(a["scale"], normalizers[item["demos"]][1], atol=1e-6)
            assert bool(a.get("mask_velocity", False)) == (item["kind"] in ("mlp", "linear_mask"))
    print("Verified frozen model hashes and training-only normalization.")

    total = 0
    for root, cases in ((plain, p), (refined, r)):
        _, rows = summarize(root)
        lookup = {(row["case"], row["model"]): row for row in rows}
        targets = {c.name: c.target for group in cases.values() for c in group}
        tracks = read_npz(root / "traces.npz")
        for key, xyz in tracks.items():
            if not key.endswith("__xyz"):
                continue
            case, model, _ = key.split("__")
            trial = lookup[case, model]
            error = np.linalg.norm(xyz - targets[case], axis=1)
            assert abs(error[-1] - trial["final_error_m"]) < 1e-9
            assert abs((len(xyz) - 1) * DT - trial["duration_s"]) < 1e-9
            if trial["success"]:
                assert len(error) >= 11 and np.all(error[-11:] <= RADIUS)
        total += len(rows)
        print(f"{root.name}: {len(rows)} matched rollout rows, replay traces agree with logs.")
    print(f"Audit passed across {total} saved rollouts.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plain", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("results_refined"))
    a = p.parse_args()
    audit(a.plain, a.out)
