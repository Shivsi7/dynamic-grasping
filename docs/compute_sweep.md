# Compute cost as an independent variable (RQ2)

*2026-11-30. Scripts: `scripts/compute_sweep.py`, `scripts/orcd/compute_sweep.sbatch`, `scripts/compute_sweep_plot.py`.
Data: `docs/report/data/compute_sweep_summary.csv` (per-episode rows on ORCD under `~/dyngrasp_rl/sweep/`).
Figure: `docs/figures/compute_sweep.png`.*

## Question and hypothesis

How does each architecture's success depend on the cost of computation? The harness charges a controller's
measured compute time against the simulated clock (a command computed in *w* s of wall time takes effect *w* s
later). The independent variable **k** multiplies that charge: a command takes effect *k·w* s later. k = 1 is the
evaluation machine in real time, k = 0 is the assumption of the usual benchmark (the same computation, delivered
instantly), k > 1 models slower hardware or a faster world. Pre-stated prediction: the deliberative methods (B)
and (C) lose success monotonically as k grows and gain at k = 0; the reactive controller (A) and the learned policy
(D) are flat; the ranking inverts between k = 1 and k = 4.

**How the planners are told about the slowdown.** Both budget their search in wall time and plan from where the arm
will be when the budget ends, so a planner that did not know its hardware would have every plan rejected as late.
Each adapts in the way its architecture allows (`wall_scale = 1/k`): (B), a receding-horizon replanner, keeps its
0.5 s cycle and searches 1/k of the wall time per plan; (C), a one-shot optimizer whose SNOPT solves cannot be
shortened, keeps its search and starts planning k times earlier (`plan_budget = 2k` s), so its plan arrives k
times later. (A) and (D) are unchanged: they finish within their control period at k = 1 and fall behind as k grows.

## Protocol

The 80 held-out scenes (`heldout_mixed_s5000`), the 214-scene protocol (episodes in parallel, then every
non-success rerun alone; that result counts), six levels k ∈ {0, 0.5, 1, 2, 4, 8}, **10 repeats** of every
(controller, k): 240 runs of 80 scenes. One job per (controller, repeat) runs all six levels on one node. The
jobs ran on ORCD's preemptable partition, i.e. on a mix of node types (AMD EPYC 7542 to 9575F, Xeon 8462Y+/6767P;
recorded per episode), so the spread over repeats includes hardware variation as well as the planners' random
search and wall-time jitter. The k = 1 column is therefore "cluster real time", slower per core than the Apple
laptops of the paper's Table I ((B) 56.7 vs 63, (C) 66.1 vs 72, (A) 52 vs 52, (D) 62 vs 62 on the same scenes):
cluster k = 1 corresponds to roughly laptop k ≈ 1.5-2 for the planners.

## Result

Successes out of 80, mean (s.d.) over 10 repeats; paired per scene against k = 1 of the same repeat, pooled
(scenes won / lost, exact sign test):

| k | (A) reactive QP | (B) space-time RRT | (C) trajectory opt. | (D) PPO policy |
|---|---|---|---|---|
| 0 (free) | 51.0 (0.0) | 63.9 (0.3)  +83/−11 | **71.6** (1.0)  +58/−3 | 65.0 (0.0)  +30/−0 |
| 0.5 | 52.0 (0.0) | 61.2 (1.9)  +49/−4 | **71.3** (1.1)  +52/−0 | 62.0 (0.0) |
| 1 | 52.0 (0.0) | 56.7 (3.4) | **66.1** (1.7) | 62.0 (0.0) |
| 2 | 52.2 (0.4) | 44.9 (7.6)  +1/−119 | 59.3 (3.1)  +28/−96 | **62.0** (0.0) |
| 4 | 53.9 (1.0) | 28.9 (10.3)  +0/−278 | 20.7 (0.5)  +11/−465 | **61.9** (0.3) |
| 8 | 52.2 (1.0) | 8.4 (8.9)  +0/−483 | 2.7 (0.5)  +0/−634 | **60.9** (1.2) |

All paired changes of (B), (C) and (D) at k = 0 and of (B), (C) at k ≥ 2 have p < 0.001; (A) and (D) change by at
most two scenes between k = 0.5 and k = 4. Collisions: (B) 0-1 % up to k = 1, 5-11 % from k = 2 (plans arrive
after the obstacle), (C) 2-5 % → 6-9 %, (D) a constant 19 %, (A) 4-6 %.

**Ranking by k.** k ≤ 1: (C) > (D) > (B) > (A). k = 2: (D) > (C) > (A) > (B). k ≥ 4: (D) > (A) > (B) > (C). The
inversion predicted between k = 1 and k = 4 happens between 1 and 2 for (C) vs (D) and between 2 and 4 for the
reactive controller vs both planners. The one-shot optimizer (C), the best method when compute is free, is the
worst at k ≥ 4: it has to start planning 2k s ahead, which for k ≥ 4 is before the object is in reach, so its
plans arrive too late to grasp (timeouts 53 and 70 of 80). (B) degrades more gradually but with a very large
spread between repeats (s.d. 8-10 scenes at k = 2-4): with 1/k of the search per plan, whether a plan is found
in time is close to a coin flip. (D) loses nothing until k = 8, where its 1 ms decision at a 100 ms period
finally falls behind (−13 scenes, p = 0.007).

**What the standard benchmark assumption is worth.** From k = 1 to k = 0 (compute free), (B) gains 7 scenes,
(C) 5.5 and (D) 3; the planners' advantage over the policy at k = 0 (+7 for (C)) is +4 at k = 1 and −3 at k = 2.
A comparison of planners against a learned policy that does not charge for compute overstates the planners by
about the margin that separates them on this benchmark.

## Caveats

* k scales the *delivery* of the same computation; it does not change what the planners would do with more or
  less search in other ways (e.g. (B) could also plan further ahead, (C) could use looser tolerances). The two
  adaptations above are the natural ones but are design choices, and are stated.
* The cluster's k = 1 is not the paper's k = 1 (slower cores): the curves are comparable with each other, and with
  Table I only up to a shift of the k axis of about 1.5-2 for the planners.
* 80 scenes, one scene set; the policy was trained on the same scene *generator* (not these scenes).

## Suggested text for the paper (results, RQ2)

> Charging computation against the clock is not a detail of the protocol: it decides the ranking. We scale every
> controller's measured compute time by k before charging it (k = 0: the usual assumption that planning is free),
> telling the planners about the slowdown so that their plans still arrive when they expect them. Over ten repeats
> of the 80 held-out scenes (Fig. X), the trajectory optimizer (C) is the best method when compute is free (71.6
> of 80) and the worst when it costs four times real time (20.7), the space-time planner (B) falls from 63.9 to
> 28.9, while the reactive controller and the learned policy do not move (51-54 and 61-65). The ranking inverts
> between k = 1 and k = 2: on hardware half as fast as ours, or a world twice as fast, the distilled policy
> overtakes the optimizer it was distilled from. A benchmark that does not charge for compute overstates the
> planners by about the margin that separates them from the policy at real time.

# Fine-tuning seeds, N = 10 per mechanism (supports RQ1, learned policy)

Same configuration as rounds 2-3 (`docs/td3.md`), 10 seeds per arm (2 existing + 8 new, `td3_seeds10.plan`),
each stopped at 760k steps = the first validation (500k) after the actor's release at 400k. Validation success on
the 50 fixed scenes (PPO b=1300: 0.86):

| arm | 500k validation, mean (s.d.) | collapsed (< 0.60) |
|---|---|---|
| TD3+BC, max-Q actor | 0.160 (0.052); range 0.04-0.22 | 10 / 10 |
| AWR, in-data actor | 0.902 (0.018); range 0.88-0.92 | 0 / 10 |

Fisher exact test on the collapse counts: p = 1.1 × 10⁻⁵. Every max-Q seed collapses to 0.04-0.22 at the
release and recovers only to 0.30-0.56 by 750k; every AWR seed is at or above the PPO starting point from the
first validation on. Together with the final evaluations (AWR 195/214 vs PPO 193/214, paired p = 0.69): in-data
fine-tuning is the only off-policy update that does not destroy the on-policy-trained policy, and it preserves
rather than improves it.
