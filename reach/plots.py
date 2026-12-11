"""Validate, summarize, and plot the saved benchmark. Does not run physics."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .dataset import read_cases, write_json
from .experiment import read_json, read_npz
from .robot import DT, RADIUS


BLUE = "#007b83"
AMBER = "#b36019"
DARK = "#465365"
COLORS = {"expert": DARK, "linear": AMBER, "mlp": BLUE}
SUITES = {"main": "New targets in training workspace", "ood": "Held-out target region"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.labelcolor": "#243142", "text.color": "#243142",
    "figure.facecolor": "white", "axes.titleweight": "bold",
})


def summarize(out):
    with (out / "trials.csv").open(newline="", encoding="utf-8") as f:
        raw = list(csv.DictReader(f))
    models = read_json(out / "models.json")["models"]
    cases = read_cases(out)
    by_model = defaultdict(list)
    for row in raw:
        for key in ("success", "collision", "demos", "seed"):
            row[key] = int(row[key])
        for key in ("initial_error_m", "final_error_m", "min_error_m", "duration_s"):
            row[key] = float(row[key])
        if not (0 <= row["duration_s"] <= 5.0 and row["final_error_m"] >= 0
                and row["success"] == int(row["outcome"] == "success")
                and row["collision"] == int(row["outcome"] == "collision")
                and (not row["success"] or row["final_error_m"] <= RADIUS)):
            raise ValueError("Inconsistent rollout outcome.")
        by_model[row["suite"], row["model"]].append(row)
    groups = defaultdict(list)
    for suite in SUITES:
        expected = sorted(c.name for c in cases[suite])
        for model in models:
            rows = by_model[suite, model["id"]]
            if sorted(row["case"] for row in rows) != expected:
                raise ValueError("Each controller must be evaluated on the same fixed cases.")
            groups[suite, model["kind"], model["demos"]].append(rows)
    if sum(len(v) for v in by_model.values()) != sum(
            len(cases[suite]) * len(models) for suite in SUITES):
        raise ValueError("Unexpected trial rows.")

    metrics = []
    for (suite, kind, demos), runs in groups.items():
        rates, errors, times, contacts = [], [], [], []
        outcomes = Counter()
        for rows in runs:
            rates.append(100 * np.mean([r["success"] for r in rows]))
            contacts.append(100 * np.mean([r["collision"] for r in rows]))
            errors.append(100 * np.mean([r["final_error_m"] for r in rows]))
            ok = [r["duration_s"] for r in rows if r["success"]]
            if ok:
                times.append(np.mean(ok))
            outcomes.update(r["outcome"] for r in rows)
        metrics.append({
            "suite": suite, "kind": kind, "demos": demos,
            "n_cases": len(runs[0]), "runs": len(runs), "total_trials": sum(map(len, runs)),
            "success_pct": float(np.mean(rates)), "success_by_seed_pct": [float(v) for v in rates],
            "success_sd_pct": float(np.std(rates, ddof=1)) if len(rates) > 1 else None,
            "final_error_cm": float(np.mean(errors)),
            "final_error_sd_cm": float(np.std(errors, ddof=1)) if len(errors) > 1 else None,
            "time_success_s": float(np.mean(times)) if times else None,
            "collision_pct": float(np.mean(contacts)), "outcomes": dict(outcomes),
        })
    return metrics, raw


def success_plot(out, metrics):
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.65), sharey=True)
    for ax, suite in zip(axs, SUITES):
        rows = [r for r in metrics if r["suite"] == suite]
        mlp = sorted((r for r in rows if r["kind"] == "mlp"), key=lambda r: r["demos"])
        masked = any(r["kind"] == "linear_mask" for r in rows)
        linear_kind = "linear_mask" if masked else "linear"
        linear_name = "Linear, masked (350 demos)" if masked else "Linear (full data)"
        for kind, text, ls in (("expert", "Jacobian expert", "--"), (linear_kind, linear_name, ":")):
            row = next(r for r in rows if r["kind"] == kind)
            ax.axhline(row["success_pct"], color=COLORS.get(kind, AMBER), ls=ls, label=text, lw=1.55)
        x = [r["demos"] for r in mlp]
        y = [r["success_pct"] for r in mlp]
        sd = [r["success_sd_pct"] or 0 for r in mlp]
        ax.errorbar(x, y, yerr=sd, capsize=4,
                    label="Neural, masked" if masked else "Neural, unmasked", color=BLUE,
                    marker="o", lw=2)
        ax.set(title=SUITES[suite], xlabel="Training demonstrations", xticks=x, ylim=(-3, 107))
        ax.margins(x=0.12)
        ax.grid(axis="y", color="#dce2e9", alpha=0.75)
        for xi, yi, sdi in zip(x, y, sd):
            offset = -17 if yi + sdi > 89 else 8
            ax.annotate(f"{yi:.1f}%", (xi, yi), xytext=(0, offset), textcoords="offset points",
                        ha="center", color=BLUE, fontsize=9, fontweight="bold")
    axs[0].set_ylabel("Reach success (%)")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.015))
    fig.tight_layout(rect=(0.01, 0.10, 0.99, 1))
    fig.savefig(out / "success_by_demos.png", dpi=180)
    plt.close(fig)


def traces_plot(out):
    cases = read_cases(out)
    traces = read_npz(out / "traces.npz")
    cfg = read_json(out / "settings.json")["configuration"]
    mlp_id = f"mlp_{cfg['sizes'][-1]}_{cfg['seeds'][0]}"
    fig, axs = plt.subplots(2, 2, figsize=(9.4, 5.9), gridspec_kw={"height_ratios": [1.15, 1]})
    for i, (suite, label) in enumerate(SUITES.items()):
        case = cases[suite][0]
        goal = np.array(case.target)
        ax, err_ax = axs[:, i]
        lin = "linear_mask" if f"{case.name}__linear_mask__xyz" in traces else "linear"
        for model, kind, name, ls in (("expert", "expert", "Jacobian expert", "--"),
                                      (lin, "linear", "Linear, masked" if lin.endswith("mask") else "Linear", ":"),
                                      (mlp_id, "mlp", "Neural, masked" if lin.endswith("mask") else "Neural", "-")):
            path = traces[f"{case.name}__{model}__xyz"]
            error = np.linalg.norm(path - goal, axis=1) * 100
            ax.plot(path[:, 0], path[:, 1], ls, color=COLORS[kind], lw=2, label=name)
            ax.scatter(path[-1, 0], path[-1, 1], marker="o", s=20, color=COLORS[kind])
            err_ax.plot(np.arange(len(path)) * DT, error, ls, color=COLORS[kind], lw=2)
        ax.scatter(goal[0], goal[1], marker="*", s=130, color="#2c8b44", zorder=5)
        ax.scatter(path[0, 0], path[0, 1], marker="s", s=36, facecolors="none",
                   edgecolors="#111827", zorder=5)
        ax.set(title=f"{label}\n{case.name}", xlabel="Base-frame x (m)", ylabel="Base-frame y (m)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.2)
        err_ax.axhline(RADIUS * 100, color="#2c8b44", lw=1, ls="--")
        err_ax.set(xlabel="Simulation time (s)", ylabel="3D error (cm)", xlim=(0, 5))
        err_ax.grid(alpha=0.2)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0.01, 0.08, 0.99, 1))
    fig.savefig(out / "matched_trajectories.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    metrics, raw = summarize(args.out)
    write_json(args.out / "summary.json", {"metrics": metrics, "total_trials": len(raw)})
    success_plot(args.out, metrics)
    traces_plot(args.out)
    print(f"Checked and summarized {len(raw)} matched rollouts.", flush=True)


if __name__ == "__main__":
    main()
