#!/usr/bin/env python
"""Summarise and plot a compute-cost sweep (scripts/compute_sweep.py): success vs compute scale k per controller.

    python scripts/compute_sweep_plot.py results/sweep --out docs/figures/compute_sweep.png

Expects <root>/<controller tag>/[r<i>/]k<K>/results.csv (the sbatch layout; r<i> = repeat i, none = repeat 0; tags
reactive, st_rrt, hybrid, and the (D) checkpoint's path for the policy). Prints, per controller and k: successes per
repeat (mean, s.d.), collisions, timeouts, drops, median time to grasp, rejected commands, and the paired change
against k = 1 of the same repeat (scenes won / lost pooled over repeats, exact sign test).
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
    if tag in LABELS:
        return LABELS[tag]
    return "(D+A) shielded policy" if tag.startswith("rlshield") else "(D) PPO policy"


def sign_test(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    lo = min(w, l)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(lo + 1)) / 2 ** n)


def load(root: Path) -> pd.DataFrame:
    """<tag>/k<K>/results.csv (repeat 0) and <tag>/r<i>/k<K>/results.csv (repeat i)."""
    frames = []
    for csv in sorted(root.glob("*/[ke]*/results.csv")) + sorted(root.glob("*/r*/[ke]*/results.csv")):
        m = re.fullmatch(r"(?:k([0-9.]+))?_?(?:e([0-9.]+))?", csv.parent.name)
        if not m:
            continue
        df = pd.read_csv(csv)
        up = csv.parent.parent
        rep = re.fullmatch(r"r(\d+)", up.name)
        df["tag"] = up.parent.name if rep else up.name
        df["rep"] = int(rep.group(1)) if rep else 0
        if df["rep"].iloc[0] >= 100:  # parameter studies / other scene sets, not part of the sweeps
            continue
        df["k"] = float(m.group(1)) if m.group(1) else 1.0
        df["eps"] = float(m.group(2)) if m.group(2) else 0.0
        frames.append(df)
    if not frames:
        raise SystemExit(f"no results under {root}")
    return pd.concat(frames, ignore_index=True)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Per controller and k, pooled over repeats: successes per repeat (mean, sd over repeats), outcome shares,
    and the paired change against k = 1 of the same repeat (scenes won / lost, pooled over repeats, sign test)."""
    rows = []
    for (tag, k, eps), g in df.groupby(["tag", "k", "eps"]):
        reps = sorted(g.rep.unique())
        per_rep = g.groupby("rep")["outcome"].apply(lambda o: int((o == "success").sum()))
        w = l = 0
        if (k, eps) != (1.0, 0.0):
            for r in reps:
                b = df[(df.tag == tag) & (df.k == 1.0) & (df.eps == 0.0) & (df.rep == r)]
                if b.empty:
                    continue
                base, cur = b.set_index("scenario")["outcome"], g[g.rep == r].set_index("scenario")["outcome"]
                common = cur.index.intersection(base.index)
                w += int(((cur[common] == "success") & (base[common] != "success")).sum())
                l += int(((cur[common] != "success") & (base[common] == "success")).sum())
        n = len(g)
        rows.append({
            "controller": label(tag), "k": k, "eps": eps, "reps": len(reps), "n_scenes": int(g.groupby("rep").size().max()),
            "success": per_rep.mean(), "success_sd": per_rep.std(ddof=1) if len(reps) > 1 else float("nan"),
            "collision": (g.outcome == "collision").sum() / len(reps), "timeout": (g.outcome == "timeout").sum() / len(reps),
            "dropped": (g.outcome == "dropped").sum() / len(reps),
            "t_grasp_med": g.loc[g.outcome == "success", "t_grasp"].median(),
            "rejected": g["n_rejected_commands"].sum() / len(reps), "compute_ms": g["compute_mean_ms"].mean(),
            "vs_ref": f"+{w}/-{l} p={sign_test(w, l):.3f}" if (k, eps) != (1.0, 0.0) else "",
        })
    out = pd.DataFrame(rows)
    out["order"] = out["controller"].map({label(t): i for i, t in enumerate(ORDER)}).fillna(3)
    return out.sort_values(["order", "eps", "k"]).drop(columns="order")


STYLES = {"(A) reactive QP": ("tab:orange", "s"), "(B) space-time RRT": ("tab:blue", "o"),
          "(C) trajectory opt.": ("tab:green", "^"), "(D) PPO policy": ("tab:red", "D"),
    "(D+A) shielded policy": ("tab:purple", "P"),
}


def plot(summary: pd.DataFrame, out: Path, n_scenes: int, x: str = "k") -> None:
    """Success and collisions against `x` ("k": compute cost at eps = 0; "eps": prediction error at k = 1)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = summary[summary.eps == 0.0] if x == "k" else summary[summary.k == 1.0]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True)
    for ctrl, g in summary.groupby("controller", sort=False):
        g = g.sort_values(x)
        c, m = STYLES.get(ctrl, ("k", "x"))
        n = g.n_scenes
        axes[0].errorbar(g[x], 100 * g.success / n, yerr=100 * g.success_sd.fillna(0) / n, marker=m, color=c, label=ctrl, capsize=2)
        axes[1].plot(g[x], 100 * g.collision / n, marker=m, color=c, label=ctrl)
    xs = sorted(summary[x].unique())
    for ax, title in zip(axes, ["success (%)", "collisions (%)"]):
        if x == "k":
            ax.set_xscale("symlog", linthresh=0.5)
            ax.set_xlabel("latency scale k (compute time x k elapses on the simulated clock)")
        else:
            ax.set_xscale("symlog", linthresh=0.02)
            ax.set_xlabel("prediction error eps (s.d. of every moving body's speed factor)")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{v:g}" for v in xs])
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].set_ylim(0, 100)
    axes[0].legend(fontsize=8, loc="lower left")
    reps = int(summary.reps.max())
    what = "latency scale" if x == "k" else "prediction error"
    fig.suptitle(f"Held-out set ({n_scenes} scenes): outcome vs {what}"
                 + (f" (mean and s.d. over {reps} repeats)" if reps > 1 else ""), fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"figure: {out}")

def regime_plot(summary: pd.DataFrame, out: Path, n_scenes: int) -> None:
    """Regime map: for every (compute cost k, prediction error eps) cell measured for all controllers, the best
    controller (cell colour + letter), its mean success and its margin over the runner-up."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    n_ctrl = summary.controller.nunique()
    cells = {}
    for (k, eps), g in summary.groupby(["k", "eps"]):
        if g.controller.nunique() < n_ctrl:
            continue
        g = g.sort_values("success", ascending=False)
        cells[(k, eps)] = (g.iloc[0], g.iloc[1])
    # keep the grid proper: levels measured along only one axis (the single-variable sweeps) are left to the curves
    ks = sorted({k for k, _ in cells if len({e for kk, e in cells if kk == k}) > 1})
    es = sorted({e for _, e in cells if len({k for k, ee in cells if ee == e}) > 1})
    cells = {(k, e): v for (k, e), v in cells.items() if k in ks and e in es}
    fig, ax = plt.subplots(figsize=(1.6 * len(ks) + 1.2, 1.1 * len(es) + 1.2))
    for i, eps in enumerate(es):
        for j, k in enumerate(ks):
            if (k, eps) not in cells:
                continue
            best, second = cells[(k, eps)]
            c, _ = STYLES.get(best.controller, ("k", "x"))
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=to_rgba(c, 0.35), edgecolor="white", lw=2))
            ax.text(j + 0.5, i + 0.5, f"{best.controller.split()[0]} {100 * best.success / n_scenes:.0f}%\n"
                    f"+{100 * (best.success - second.success) / n_scenes:.0f} vs {second.controller.split()[0]}",
                    ha="center", va="center", fontsize=8)
    ax.set_xlim(0, len(ks)); ax.set_ylim(0, len(es))
    ax.set_xticks([j + 0.5 for j in range(len(ks))])
    ax.set_xticklabels([f"{k:g}" for k in ks])
    ax.set_yticks([i + 0.5 for i in range(len(es))])
    ax.set_yticklabels([("exact" if e == 0 else f"{e:g}") for e in es])
    ax.set_xlabel("latency scale k (compute time x k elapses on the simulated clock)")
    ax.set_ylabel("prediction error eps")
    ax.set_title(f"Best controller per regime (held-out set, {n_scenes} scenes, mean of repeats)", fontsize=10)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"figure: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--out", default=None, help="figure path (default: <root>/<x>_sweep.png)")
    ap.add_argument("--x", default="k", choices=["k", "eps"], help="x axis of the figure (the other variable at its reference)")
    ap.add_argument("--table", default=None, help="write the summary table to this CSV")
    ap.add_argument("--regime", default=None, help="write the regime-map figure (best controller per (k, eps) cell) here")
    args = ap.parse_args()
    root = Path(args.root)
    df = load(root)
    summary = summarise(df)
    pd.set_option("display.width", 220)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if args.table:
        summary.round(2).to_csv(args.table, index=False)
    if summary.eps.nunique() > 1 and summary.k.nunique() > 1:  # the compute x prediction grid: who wins where
        print("\nregime map (mean successes; best controller per cell):")
        for eps in sorted(summary.eps.unique()):
            cells = []
            for k in sorted(summary.k.unique()):
                sub = summary[(summary.eps == eps) & (summary.k == k)]
                if len(sub):
                    best = sub.loc[sub.success.idxmax()]
                    cells.append(f"k={k:g}: {best.controller.split()[0]} {best.success:.1f}")
            print(f"  eps={eps:g}: " + " | ".join(cells))
    plot(summary, Path(args.out) if args.out else root / f"{args.x}_sweep.png", int(summary.n_scenes.max()), args.x)
    if args.regime:
        regime_plot(summary, Path(args.regime), int(summary.n_scenes.max()))


if __name__ == "__main__":
    main()
