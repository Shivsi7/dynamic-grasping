#!/usr/bin/env python
"""Compute cost as an independent variable: evaluate one controller at a compute scale k on a scenario set.

    python scripts/compute_sweep.py st_rrt 2 --scenarios scenarios/heldout_mixed_s5000.yaml --workers 8 \
        --rerun-failures --out results/sweep/st_rrt/k2
    python scripts/compute_sweep.py rl:runs/ppo/best 0 --scenarios ... --out results/sweep/ppo/k0

k multiplies every controller's measured compute time before it is charged against the simulated clock (the
harness's compute_scale): a command computed in w s of wall time takes effect k*w s later. k = 1 is this machine
in real time; k = 0 is the usual benchmark assumption that computation is free (latency "none": the same
computation, delivered instantly). The planners budget their search in wall time and plan from where the arm
will be when the budget ends, so they are told about the slowdown (wall_scale = 1/k), each adapting as its
architecture allows: (B), a receding-horizon replanner, keeps its 0.5 s cycle and searches 1/k of the wall time
per plan; (C), a one-shot planner whose SNOPT solves cannot be shortened, keeps its search and starts planning
k times earlier (plan_budget = 2k s), so its plan arrives k times later. Both still receive their plans when they
expect them. (A) and (D) finish within their period at k = 1 and simply fall behind as k grows.

--eps makes the prediction imperfect (dyngrasp.world.PredictedWorldModel): every moving body is forecast at a
speed off by a factor 1 + N(0, eps), drawn per scene and --pred-seed, anchored at the present (exact now, error
growing with the horizon); the simulation runs the true scene. --eps and k combine for the compute x prediction grid.

Protocol as the 214-scene evaluations (eval_rl.py): `--workers` episodes in parallel, then with --rerun-failures
every non-success alone, and that result counts. Writes <out>/results.csv (one EpisodeResult row per scene plus
set, controller, scale, host and CPU model) and, with --rerun-failures, results_parallel.csv (the first pass).
Measured latency is wall time: keep workers x processes per episode at or below the physical cores ((C) uses
1 + 4 processes per episode).
"""

from __future__ import annotations

import argparse
import os
import platform
import socket
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("HEADLESS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from dyngrasp.scenario import load_scenario_set

CONTROLLERS = ("reactive", "st_rrt", "hybrid")  # or rl:<checkpoint dir>


def make_controller(name: str, scale: float):
    """A fresh controller for compute scale `scale` (k). Planners get wall_scale = 1/k (k > 0)."""
    ws = 1.0 / scale if scale > 0 else 1.0
    if name == "reactive":
        from dyngrasp.reactive import ReactiveQPController
        return ReactiveQPController()
    if name == "st_rrt":
        from dyngrasp.planning.config import STRRTConfig
        from dyngrasp.planning.controller import SpaceTimeRRTController
        return SpaceTimeRRTController(STRRTConfig(wall_scale=ws))
    if name == "hybrid":
        from dyngrasp.hybrid import HybridController
        # one-shot planner: the same search, started k times earlier (its plan arrives k times later)
        return HybridController(wall_scale=ws, plan_budget=2.0 * max(scale, 1.0),
                                n_workers=int(os.environ.get("HYBRID_WORKERS", 4)))  # (env var: tests on small machines)
    if name.startswith("rl:"):
        from dyngrasp.rl.controller import RLController
        return RLController(name[3:])
    if name.startswith("rlshield:"):  # (D) behind (A)'s velocity-damper filter
        from dyngrasp.rl.shield import ShieldedRLController
        return ShieldedRLController(name[9:])
    raise ValueError(f"unknown controller {name!r}")


def cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def run_one(name: str, scale: float, spec_dict: dict, eps: float = 0.0, pred_seed: int = 0) -> dict:
    from dyngrasp.harness import run_episode
    from dyngrasp.scenario import ScenarioSpec

    spec = ScenarioSpec.from_dict(spec_dict)
    ctrl = make_controller(name, scale)
    pred = {"eps": eps, "seed": pred_seed} if eps > 0 else None  # imperfect prediction (PredictedWorldModel)
    if scale > 0:
        r = run_episode(spec, ctrl, keep_log=False, latency="measured", compute_scale=scale, prediction=pred)
    else:
        r = run_episode(spec, ctrl, keep_log=False, latency="none", prediction=pred)
    return {**r.row(), "controller": name, "scale": scale, "eps": eps, "pred_seed": pred_seed,
            "host": socket.gethostname(), "cpu": cpu_model()}


def run_all(name: str, scale: float, specs: list, sets: dict, workers: int, csv: Path, eps: float = 0.0, pred_seed: int = 0) -> list:
    rows = []
    if csv.exists():  # resume (a requeued job): keep the scenes already evaluated in this pass
        rows = pd.read_csv(csv).to_dict("records")
        done = {r["scenario"] for r in rows}
        specs = [s for s in specs if s.name not in done]
        print(f"resuming {csv.name}: {len(done)} scenes done, {len(specs)} to go", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(run_one, name, scale, s.to_dict(), eps, pred_seed) for s in specs]
        for k, f in enumerate(as_completed(futs), 1):
            row = f.result()
            rows.append({**row, "set": sets[row["scenario"]]})
            print(f"[{k}/{len(specs)}] {row['scenario']:>40s}: {row['outcome']:9s} compute mean/max "
                  f"{row['compute_mean_ms']:.2f}/{row['compute_max_ms']:.1f} ms ({row['sim_wall_s']:.0f} s wall)", flush=True)
            pd.DataFrame(rows).to_csv(csv, index=False)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("controller", help=" | ".join(CONTROLLERS) + " | rl:<checkpoint dir>")
    ap.add_argument("scale", type=float, help="compute scale k (0: computation is free)")
    ap.add_argument("--scenarios", nargs="+", required=True, help="scenario set YAML file(s)")
    ap.add_argument("--names", nargs="*", help="only these scenes")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eps", type=float, default=0.0, help="prediction error: s.d. of the per-body speed factor (0: exact)")
    ap.add_argument("--pred-seed", type=int, default=0, help="seed of the per-scene prediction error (e.g. the repeat)")
    ap.add_argument("--rerun-failures", action="store_true", help="then rerun every non-success alone; that result counts")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.scale < 0:
        ap.error("scale must be >= 0")

    sets = {s.name: Path(f).stem for f in args.scenarios for s in load_scenario_set(f)}
    specs = [s for f in args.scenarios for s in load_scenario_set(f)]
    if args.names:
        specs = [s for s in specs if s.name in set(args.names)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = args.controller
    if name.startswith("rl:"):
        name = "rl:" + str(Path(name[3:]).resolve())
    print(f"{name} at compute scale {args.scale}, prediction error {args.eps} (seed {args.pred_seed}): {len(specs)} scenes, "
          f"{args.workers} in parallel, on {cpu_model()}", flush=True)
    rows = run_all(name, args.scale, specs, sets, args.workers, out / ("results_parallel.csv" if args.rerun_failures else "results.csv"),
                   args.eps, args.pred_seed)
    if args.rerun_failures:
        again = [s for s in specs if s.name in {r["scenario"] for r in rows if r["outcome"] != "success"}]
        print(f"rerunning {len(again)} non-successes one at a time", flush=True)
        if (out / "results_serial.csv").exists() and not again:  # (resumed with the parallel pass complete)
            again = [s for s in specs if s.name in set(pd.read_csv(out / "results_serial.csv")["scenario"])]
        rows2 = run_all(name, args.scale, again, sets, 1, out / "results_serial.csv", args.eps, args.pred_seed)
        redone = {r["scenario"] for r in rows2}
        rows = [r for r in rows if r["scenario"] not in redone] + rows2
        pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    df = pd.DataFrame(rows)
    print(pd.crosstab(df["set"], df["outcome"], margins=True).to_string())
    print(f"success {int((df['outcome'] == 'success').sum())}/{len(df)}; compute mean {df['compute_mean_ms'].mean():.2f} ms; "
          f"rejected commands {int(df['n_rejected_commands'].sum())}", flush=True)


if __name__ == "__main__":
    main()
