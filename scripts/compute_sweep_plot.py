#!/usr/bin/env python
"""Summarise and plot a compute-cost sweep (scripts/compute_sweep.py): success vs compute scale k per controller.

    python scripts/compute_sweep_plot.py results/sweep --out docs/figures/compute_sweep.png

Expects <root>/<controller tag>/k<K>/results.csv (the sbatch layout; tags reactive, st_rrt, hybrid, and the (D)
checkpoint's path for the policy). Prints, per controller and k: successes, collisions, timeouts, drops, median
time to grasp, rejected commands, and the paired change against k = 1 (scenes won / lost, exact sign test).
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import pandas as pd

LABELS = {"reactive": "(A) reactive QP", "st_rrt": "(B) space-time RRT", "hybrid": "(C) trajectory opt."}
ORDER = ["reactive", "st_rrt", "hybrid"]


def label(tag: str) -> str:
    return LABELS.get(tag, "(D) PPO policy")


def sign_test(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    lo = min(w, l)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(lo + 1)) / 2 ** n)


def load(root: Path) -> pd.DataFrame:
    frames = []
    for csv in sorted(root.glob("*/k*/results.csv")):
        m = re.fullmatch(r"k([0-9.]+)", csv.parent.name)
        if not m:
            continue
        df = pd.read_csv(csv)
        df["tag"], df["k"] = csv.parent.parent.name, float(m.group(1))
        frames.append(df)
    if not frames:
        raise SystemExit(f"no results under {root}")
    return pd.concat(frames, ignore_index=True)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (tag, k), g in df.groupby(["tag", "k"]):
        base = df[(df.tag == tag) & (df.k == 1.0)].set_index("scenario")["outcome"] if ((df.tag == tag) & (df.k == 1.0)).any() else None
        w = l = 0
        if base is not None and k != 1.0:
            cur = g.set_index("scenario")["outcome"]
            common = cur.index.intersection(base.index)
            w = int(((cur[common] == "success") & (base[common] != "success")).sum())
            l = int(((cur[common] != "success") & (base[common] == "success")).sum())
        n = len(g)
        rows.append({
            "controller": label(tag), "k": k, "n": n,
            "success": int((g.outcome == "success").sum()), "collision": int((g.outcome == "collision").sum()),
            "timeout": int((g.outcome == "timeout").sum()), "dropped": int((g.outcome == "dropped").sum()),
            "t_grasp_med": g.loc[g.outcome == "success", "t_grasp"].median(),
            "rejected": int(g["n_rejected_commands"].sum()), "compute_ms": g["compute_mean_ms"].mean(),
            "vs_k1": f"+{w}/-{l} p={sign_test(w, l):.2f}" if k != 1.0 else "",
        })
    out = pd.DataFrame(rows)
    out["order"] = out["controller"].map({label(t): i for i, t in enumerate(ORDER)}).fillna(3)
    return out.sort_values(["order", "k"]).drop(columns="order")


def plot(summary: pd.DataFrame, out: Path, n_scenes: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True)
    styles = {"(A) reactive QP": ("tab:orange", "s"), "(B) space-time RRT": ("tab:blue", "o"),
              "(C) trajectory opt.": ("tab:green", "^"), "(D) PPO policy": ("tab:red", "D")}
    for ctrl, g in summary.groupby("controller", sort=False):
        g = g.sort_values("k")
        c, m = styles.get(ctrl, ("k", "x"))
        axes[0].plot(g.k, 100 * g.success / g.n, marker=m, color=c, label=ctrl)
        axes[1].plot(g.k, 100 * g.collision / g.n, marker=m, color=c, label=ctrl)
    ks = sorted(summary.k.unique())
    for ax, title in zip(axes, ["success (%)", "collisions (%)"]):
        ax.set_xscale("symlog", linthresh=0.5)
        ax.set_xticks(ks)
        ax.set_xticklabels([("free" if k == 0 else f"{k:g}") for k in ks])
        ax.set_xlabel("compute cost k (x wall time charged to the clock)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylim(0, 100)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"Held-out set ({n_scenes} scenes): outcome vs compute cost", fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"figure: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--out", default=None, help="figure path (default: <root>/compute_sweep.png)")
    args = ap.parse_args()
    root = Path(args.root)
    df = load(root)
    summary = summarise(df)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    plot(summary, Path(args.out) if args.out else root / "compute_sweep.png", int(df.groupby(["tag", "k"]).size().max()))


if __name__ == "__main__":
    main()
