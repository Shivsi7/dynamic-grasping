#!/usr/bin/env python
"""Fig. of the thinking-delay test (docs/figures/delay.pdf) and the scene-level intervals quoted in the paper.
Ten repeats per point: results/sweep/<controller>/k<k> is repeat 0, r1..r9/k<k> the others; shield: r0..r9."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "font.size": 8})
PPO = "_home_shivamsi_dyngrasp_rl_policies_ppo_b1300"
DIR = {"A": "reactive", "B": "st_rrt", "C": "hybrid", "D": PPO, "S": "rlshield_" + PPO}
KS = [0, .5, 1, 2, 4, 8]
def reps(c, k):
    d = R / "results/sweep" / DIR[c]; fs = [d / (f"r{i}/k{k:g}/results.csv") for i in range(10)]
    if c != "S": fs[0] = d / f"k{k:g}/results.csv"
    x = pd.concat([pd.read_csv(f).set_index("scenario").outcome.eq("success") for f in fs], axis=1)
    assert x.shape == (80, 10), (c, k, x.shape); return x
def ci(a, b):
    z = (a.mean(axis=1) - b.mean(axis=1)).values; rng = np.random.default_rng(0)
    bs = 80 * z[rng.integers(0, 80, (10000, 80))].mean(1); return z.sum().round(1), np.percentile(bs, [2.5, 97.5]).round(1)
if __name__ == "__main__":
    X = {(c, k): reps(c, k) for c in DIR for k in KS}
    for k in KS:
        for a, b in ("CD", "BA", "DA", "DB", "SD", "CB"): print(f"k={k:g} {a}-{b}", *ci(X[a, k], X[b, k]))
    for c in DIR: print(c, [round(X[c, k].sum().mean(), 1) for k in KS])
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    for c, n, col, mk in (("A", "(A) reactive QP", "#d9822b", "s"), ("B", "(B) space-time RRT", "#2f6fb0", "o"), ("C", "(C) trajectory opt.", "#2a7f62", "^"), ("D", "(D) PPO", "#b5362c", "D")):
        m = np.array([X[c, k].sum().mean() for k in KS]) / .8; s = np.array([X[c, k].sum().std() for k in KS]) / .8
        ax.errorbar(range(6), m, s, color=col, marker=mk, ms=3.5, lw=1.4, capsize=2, label=n)
    ax.set_xticks(range(6), ["0", "0.5", "1", "2", "4", "8"]); ax.set_ylim(0, 100); ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
    ax.set_xlabel(r"thinking-delay scale $k$"); ax.set_ylabel("scenes solved (%)"); ax.legend(frameon=False, fontsize=7, loc="lower left")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout(pad=.4); fig.savefig(R / "docs/figures/delay.pdf"); fig.savefig("/tmp/delay.png", dpi=200)
