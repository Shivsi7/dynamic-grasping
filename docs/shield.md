# (D+A) The policy behind a velocity-damper shield

*2026-12-02. Code: `dyngrasp/rl/shield.py` (`ShieldedRLController`); `rlshield:<ckpt>` in `scripts/compute_sweep.py`,
`--shield` in `scripts/eval_rl.py`, `scripts/orcd/eval_rl.sbatch` for the 214-scene protocol. Tuning set:
`scenarios/tune_mixed_s7000.yaml`.*

## Why

The fine-tuning study (`docs/td3.md`) ended with a diagnosis: the policy's remaining failures are collisions on
obstacle layouts unlike its training ones (15 of its 18 held-out failures), and no off-policy update moves it, because
the policy tolerates action changes of only about 0.02 and the critic's action gradient is noise at that scale. The
structural fix for a collision problem is a collision constraint. The policy keeps deciding; a filter keeps it out of
the obstacles' way.

## What

Every policy step (0.1 s) the policy proposes the joint velocity its command should reach by the end of the step
(`rl/actions.py`). The shield replaces it by the nearest velocity that satisfies (A)'s velocity-damper constraints
(`reactive.py`) against the world as predicted over the next `horizon` seconds:

    min_{v, s}  |v - v_policy|^2 + 1e2 sum(s) + 1e3 |s|^2
    s.t.        a_i^T v + s_i >= -xi (phi_i - d_i) + vn_i      for every robot-world pair i closer than 25 cm
                |v - v_0| <= a_max dt,  |v| <= v_max,  damped joint limits,  s >= 0

The constraint set is the one (A) uses, built from the same `CollisionWorld` rows (signed distance `phi_i`, normal
times Jacobian `a_i`, the world point's normal velocity `vn_i`) at the current configuration and the predicted world
at t, t + h/2 and t + h. The acceleration and velocity bounds make the filtered step one the action processor executes
unchanged, so the policy's own velocity ramp, joint-limit handling and gripper command are untouched. Gripper-object
pairs are not constrained (the same exception (A) has), so the shield never stops the grasp. OSQP solves the QP in
a few milliseconds (a filtered decision: median 4.0 ms, p99 9.3 ms); the shield's wall time is measured like every controller's. The policy was trained without the
shield and is run behind it only at evaluation.

## Choosing the clearance and rate (not on the held-out set)

(A)'s own settings (clearance 4 cm, approach rate 2/s) remove every collision but turn most of them into timeouts:
the policy's learned paths pass a median 3.3 cm from obstacles, so a 4 cm damper fights it everywhere. The
clearance `d`, rate `xi` and horizon `h` were therefore chosen on a separate tuning set, 80 scenes from the held-out
generator (`scripts/stress_planner.mixed_set`, the function that made `heldout_mixed_s5000`) at seed 7000, run on the
cluster at real time with the 214-scene protocol. Rule: most successes, ties broken by fewest collisions.

| setting (d, xi, h) | success | collision | timeout | dropped |
|---|---|---|---|---|
| plain policy | 65 | 15 | 0 | 0 |
| 3 cm, 3/s, 0.2 s | 65 | 1 | 12 | 2 |
| **2 cm, 4/s, 0.2 s** | **71** | **2** | 7 | 0 |
| 1.5 cm, 5/s, 0.15 s | 70 | 1 | 9 | 0 |
| 1 cm, 6/s, 0.1 s | 71 | 3 | 6 | 0 |

Every setting keeps all 65 of the plain policy's successes except the 3 cm one. The default is 2 cm, 4/s, 0.2 s.
The held-out set was run with three of these settings before the tuning set existed, including the chosen one (`results/sweep/rlshield_*/r101-103`);
those runs are kept as a diagnostic and were not used for the choice.

## Result

**214 scenes** (`eval_shield`, one run on a cluster node): 193 successes, 2 collisions, 14 timeouts, 5 drops. Plain policy:
193 / 17 / 1 / 3. By set, shield: dev 17/20, grids 112/114, held-out 64/80.

**Held-out set, ten repeats** (`shsw_r0..9`, mean successes of 80; delay scale k, exact predictions):

| k | 0 | 0.5 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|---|
| plain policy | 65.0 | 62.0 | 62.0 | 62.0 | 61.9 | 60.9 |
| shield | 67.0 | 65.0 | 65.0 | 64.4 | 61.1 | 50.2 |

At k = 1 the shield has 2 collisions (plain 15), 10 timeouts (1) and 3 drops (2). The +3 successes have a 95% bootstrap
interval over scenes of -1 to 8. At k = 8 the shield is 10.7 scenes behind the plain policy (4.4 to 17.4); it drops the
object in 16.5 scenes against 3.0. The cause was not isolated.

Not analysed here: the second-scene-set check of (A), (B), (C) on the tuning set (`tune2_*`, finished on the cluster).
