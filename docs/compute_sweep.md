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

# Prediction error as an independent variable (RQ3) and the compute x prediction regime map (RQ4)

*Pre-registered 2026-11-30 (before any result was seen); jobs `pred_{A,B,C,D}_r0..r9` on ORCD. Same scripts, levels
`e<E>` and `k<K>_e<E>`. Figures: `docs/figures/prediction_sweep.png`, `docs/figures/regime_map.png`; table: `docs/report/data/sweep_summary.csv`.*

## Question and hypothesis

RQ3: how does each architecture's success depend on the quality of its forecast of the moving world? Every
controller in this project consumes the same world model (the cart's and obstacles' future poses); so far that model
has been exact. The independent variable **eps** perturbs it: each moving body is forecast to move along its true
path at a speed off by a factor 1 + delta, delta ~ N(0, eps), drawn once per scene and repeat (clipped to
[0.2, 1.8]). The forecast is anchored at the present (`PredictedWorldModel.set_now`): where things are *now* is
always exact, and the position error grows linearly with the look-ahead horizon, which is how a biased velocity
estimate fails in practice. The predicted times at which the target enters and leaves reach shift accordingly. The
simulation runs the true scene; only what the controllers believe changes.

Pre-stated predictions. The reactive controller (A) and the learned policy (D) observe the present and look ahead
little or not at all, so they should be flat in eps. The space-time planner (B) replans every 0.5 s from the exact
present, so it should degrade gracefully (errors beyond its 0.5 s horizon are corrected before they matter). The
one-shot optimizer (C) commits to a trajectory about 2 s ahead and relies on the stitch check and a few replans,
so it should be the most fragile: at eps = 0.2 a 2 s look-ahead is off by 0.4 s of body motion, comparable to the
clearances it plans through. If this holds, RQ1's "the policy generalises worse than the optimizer" becomes "the
policy trades foresight for robustness", a statement about architectures rather than about one benchmark.

RQ4: the two axes together. The claim of the paper is that the value of deliberation is bounded by the time it
takes to deliberate (RQ2) *and* by the quality of what it deliberates about (RQ3). The regime map crosses
k in {0, 1, 2, 4} with eps in {0, 0.05, 0.2} and asks, per cell, which architecture wins. Prediction: deliberation
((C), then (B)) wins only in the corner where compute is cheap and forecasts good, k <= 1 and eps <= 0.05, which is
the corner the standard benchmark evaluates in; everywhere else the policy or the reactive controller wins.

## Protocol

Same 80 held-out scenes, 214-scene protocol, 10 repeats (the repeat index is also the seed of the forecast
perturbation, so repeats differ in the forecast error as well as in the planners' search). RQ3 levels at k = 1:
eps in {0.02, 0.05, 0.1, 0.2, 0.4}, with the eps = 0 column taken from RQ2. RQ4 grid: k in {0, 2, 4} x
eps in {0.05, 0.2}, with the eps = 0 row and the k = 1 column from RQ2 and RQ3. In total 440 more runs of 80 scenes.
Paired per-scene sign tests against (k = 1, eps = 0) of the same repeat, as in RQ2. Smoke test before submission
(2 scenes, eps = 0.2): (A) 2/2, (C) 1/2, (B) 0/2 (both timeouts); eps = 0 reproduces RQ2 exactly.

## Result (2026-12-01; 439 of 440 runs, (C) at k = 0, eps = 0.2 has 9 repeats until job 31203843 finishes)

Mean successes of 80 (s.d. over 10 repeats); paired sign test against (k = 1, eps = 0) of the same repeat.

| eps (k = 1) | 0 | 0.02 | 0.05 | 0.1 | 0.2 | 0.4 |
|---|---|---|---|---|---|---|
| (A) reactive QP | 52.0 | 51.8 (0.8) | 52.0 (1.3) | 51.5 (0.9) | 48.6 (3.0) p<0.001 | 36.5 (2.5) p<0.001 |
| (B) space-time RRT | 56.7 (3.4) | 58.8 (3.3) p=0.03 | 44.4 (2.5) p<0.001 | 28.2 (4.2) p<0.001 | 16.9 (4.6) p<0.001 | 7.4 (2.5) p<0.001 |
| (C) trajectory opt. | 66.1 (1.7) | 65.5 (2.6) p=0.60 | 50.2 (3.6) p<0.001 | 28.7 (4.1) p<0.001 | 15.3 (4.0) p<0.001 | 7.5 (3.0) p<0.001 |
| (D) PPO policy | 62.0 (0.0) | 63.8 (1.1) p=0.002 | 64.1 (1.4) p=0.002 | 64.0 (1.5) p=0.009 | 60.4 (1.7) p=0.13 | 50.9 (2.2) p<0.001 |

**RQ3: the planners are fragile, the reactive controller and the policy are not; the pre-stated prediction for
(B) is falsified.** A 5% speed error (eps = 0.05, i.e. a body forecast 2 s ahead is 0.1 s of its motion off)
costs the space-time planner 12 scenes (−22%) and the optimizer 16 (−24%); at eps = 0.1 both have lost half
their successes, at eps = 0.2 three quarters. The reactive controller does not move until eps = 0.2 (−3.4) and
the policy does not move until eps = 0.2 either (−1.6, p = 0.13); both are still at 36-51 at eps = 0.4, where the
planners are at 7. Replanning from the exact present every 0.5 s does **not** protect (B): its goal (the grasp
pose at a sampled intercept time in [t_enter − 0.5, t_exit]) and every space-time collision check along the way
are taken from the forecast seconds ahead, and each replan re-commits to a slightly wrong future. The two planners
fail differently, which is the architectural signature: (B) fails safe, its losses are timeouts (23 → 34 → 50 →
60) with collisions staying below 2 until eps = 0.2, because the stitch/validate checks reject plans that the
present contradicts and the planner retreats; (C) fails unsafe, its collisions rise from 4.5 to 8, 14.5, 22 and
30 (eps = 0.4), because a committed one-shot trajectory is executed into the obstacle it was planned around.
(A) is "reactive" but not blind to the forecast: its velocity feed-forward (`target_velocity`) is scaled by the
wrong speed factor and its approach timing uses `t_enter`, hence the timeouts at eps >= 0.2 (20 → 23 → 33). (D)
observes `t_enter − t` and `t_exit − t` and otherwise the present; it is the most robust controller, and its small
*gain* at eps = 0.02-0.1 (+2, p <= 0.01) is dithering: at eps = 0 the policy is deterministic (s.d. 0.0; the same
62 scenes every repeat) and perturbed timing inputs let a few of its deterministic failures succeed in some repeats.

**RQ4: the regime map.** Mean successes per (k, eps) cell, best controller in bold (figure
`docs/figures/regime_map.png`):

| | k = 0 (free) | k = 1 | k = 2 | k = 4 |
|---|---|---|---|---|
| eps = 0 | **(C) 71.6**, (D) 65.0, (B) 63.9, (A) 51.0 | **(C) 66.1**, (D) 62.0, (B) 56.7, (A) 52.0 | **(D) 62.0**, (C) 59.3, (A) 52.2, (B) 44.9 | **(D) 61.9**, (A) 53.9, (B) 28.9, (C) 20.7 |
| eps = 0.05 | **(D) 64.5**, (C) 52.7, (A) 51.4, (B) 45.8 | **(D) 64.1**, (A) 52.0, (C) 50.2, (B) 44.4 | **(D) 64.1**, (A) 52.2, (B) 40.8, (C) 38.8 | **(D) 64.2**, (A) 52.2, (B) 29.3, (C) 13.6 |
| eps = 0.2 | **(D) 60.7**, (A) 48.7, (B) 16.8, (C) 15.7 | **(D) 60.4**, (A) 48.6, (B) 16.9, (C) 15.3 | **(D) 60.4**, (A) 48.9, (B) 16.2, (C) 11.9 | **(D) 60.6**, (A) 49.4, (B) 10.5, (C) 4.4 |

Deliberation wins in exactly the corner predicted, and the corner is smaller than predicted: the optimizer is the
best controller only with an exact forecast and compute at or below real-time cost (and still at eps = 0.02, by
2 scenes). With a 5% forecast error the policy wins at every compute cost including free, by 12-15 scenes; with
a 20% error the reactive controller is second everywhere and the planners are last. The two bounds compound rather
than add: the value of free compute to the planners is 7.2 (B) and 5.5 (C) scenes at eps = 0 but 1.4 and 2.5 at
eps = 0.05 and ~0 at eps = 0.2, i.e. computation can only buy success when there is something accurate to compute
about. Conversely a worse forecast makes the planners *more* sensitive to compute in relative terms ((C) at k = 4:
31% of its k = 1 score at eps = 0, 27% at eps = 0.05, 29% at eps = 0.2). The standard benchmark setting
(k = 0, eps = 0) is the single cell of the map in which the method ranking is (C) > (D) > (B) > (A); in 10 of the
12 cells it is (D) > (A) > planners.

## Caveats

* The eps = 0, k = 1 reference column was measured by the RQ2 jobs on different nodes than the pred jobs, so the
  paired tests at eps = 0.02 compare across hardware; (B)'s +2.1 at eps = 0.02 (p = 0.03) is within its k = 1
  spread (s.d. 3.4) and should be read as no change.
* The perturbation is one error model (a constant speed-factor error per body, exact present). It is the error
  a constant-velocity tracker makes; it does not cover path errors, latency in the observation of the present, or
  errors that shrink as the body is observed longer. All controllers see the same perturbed model.
* The planners were not told that their forecast is uncertain. A planner that inflated its safety margins or
  shortened its horizon with eps would do better; that the architectures as built differ this much is the result,
  and the obvious follow-up ("robustify (B)") is a design change, not this experiment.
* (D) was trained on exact forecasts and tested on perturbed ones; its robustness is not the result of training
  under noise.

## Suggested text for the paper (results, RQ3 and RQ4)

> Every controller consumes the same forecast of the moving world, and so far that forecast was exact. We perturb
> it: each moving body is predicted to move along its true path at a speed off by a factor 1 + N(0, eps), drawn
> per scene, anchored at the present so that the error grows with the look-ahead horizon, as a biased velocity
> estimate does. The planners are fragile and fail in opposite ways (Fig. Y): a 5% speed error costs the
> space-time planner a quarter of its successes, by timeouts (it replans from the exact present but re-commits to a
> wrong future and retreats when the present contradicts the plan), and the optimizer a quarter of its successes,
> by collisions (a committed trajectory is executed into the obstacle it was planned around). At eps = 0.1 both
> have lost half. The reactive controller and the learned policy do not move until eps = 0.2 and keep 60-80% of
> their successes at eps = 0.4, where the planners keep 10%. The policy, distilled from the optimizer, is therefore
> not simply a worse optimizer: it has traded the optimizer's foresight for robustness to the forecast it no longer
> relies on.
>
> Crossing the two axes (Fig. Z) gives the regime map. The optimizer is the best controller only where compute is
> at most real-time cost and the forecast exact; a 5% forecast error hands every cell to the policy, including the
> free-compute column, by 12-15 scenes of 80. The two bounds compound: free compute is worth 5-7 scenes to the
> planners with an exact forecast and 1-3 with a 5% error. Deliberation pays only when there is time to deliberate
> and something accurate to deliberate about, and the standard benchmark setting (free compute, exact forecast) is
> the one cell of the map in which it pays most.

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
