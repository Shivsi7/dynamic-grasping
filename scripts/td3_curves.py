#!/usr/bin/env python
"""Learning curves of (D) fine-tuning runs: validation success vs environment steps, and the training diagnostics.

    python scripts/td3_curves.py results/td3_runs/*            # local copies of run directories
    python scripts/td3_curves.py ~/dyngrasp_rl/rl2/td3v2_*     # on the cluster
    python scripts/td3_curves.py RUNS... --out results/td3_curves.png --baseline 0.86

Each run directory needs val.jsonl (one line per validation: steps, success, collision, dropped, timeout) and
metrics.jsonl (one line per log interval).  Prints a table (success at each validation, the best, steps to reach
--target, and the critic/actor diagnostics around the actor release) and writes a two-panel figure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def load(run: Path):
    val = pd.DataFrame([json.loads(l) for l in (run / "val.jsonl").read_text().splitlines()]) if (run / "val.jsonl").exists() else pd.DataFrame()
    met = pd.DataFrame([json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]) if (run / "metrics.jsonl").exists() else pd.DataFrame()
    return val, met


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="results/td3_curves.png")
    ap.add_argument("--baseline", type=float, default=None, help="starting policy's validation success (horizontal line)")
    ap.add_argument("--target", type=float, default=0.86, help="success level for 'steps to reach'")
    args = ap.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    rows = []
    for r in args.runs:
        run = Path(r)
        val, met = load(run)
        name = run.name
        if len(val):
            axes[0].plot(val["steps"] / 1e6, val["success"], "o-", label=name)
            axes[0].plot(val["steps"] / 1e6, val["collision"], "x:", color=axes[0].lines[-1].get_color(), alpha=0.6)
            reached = val[val["success"] >= args.target]
            rows.append({
                "run": name, "validations": len(val), "last_steps": int(val["steps"].iloc[-1]),
                "success@0": val["success"].iloc[0], "min_success": val["success"].min(),
                "min_at": int(val.loc[val["success"].idxmin(), "steps"]), "best": val["success"].max(),
                "best_at": int(val.loc[val["success"].idxmax(), "steps"]), "last": val["success"].iloc[-1],
                f"steps_to_{args.target}": int(reached["steps"].iloc[1]) if len(reached) > 1 else None,  # beyond step 0
            })
        if len(met) and "q_mean" in met:
            axes[1].plot(met["steps"] / 1e6, met["q_mean"], "-", label=f"{name} q_mean")
            axes[1].plot(met["steps"] / 1e6, met["target_mean"], ":", color=axes[1].lines[-1].get_color(), alpha=0.7)
            if "dev_bc" in met:
                axes[2].plot(met["steps"] / 1e6, met["dev_bc"], "-", label=f"{name} dev_bc")
            if "success" in met:
                axes[2].plot(met["steps"] / 1e6, met["success"] / 10, "--", color=axes[2].lines[-1].get_color(), alpha=0.5, label=f"{name} online success / 10")
    if args.baseline is not None:
        axes[0].axhline(args.baseline, color="k", lw=0.8, ls="--", label="starting policy")
    axes[0].set(xlabel="environment steps (M)", ylabel="validation rate", title="validation: success (o), collision (x)", ylim=(0, 1))
    axes[1].set(xlabel="environment steps (M)", title="critic: q_mean (solid), target_mean (dotted)")
    axes[2].set(xlabel="environment steps (M)", title="actor drift from start (dev_bc), online success/10")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"figure: {args.out}")


if __name__ == "__main__":
    main()
