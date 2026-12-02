# (D) TD3+BC fine-tuning

Off-policy fine-tuning of the learned policy, the first item of the RL report's future work. It reuses the
fine-tuning stack (`dyngrasp/rl/agent.py`, `finetune.py`, `vecenv.py`, `scripts/finetune_rl.py`,
`scripts/orcd/ft.sbatch`) with `ft.td3=True`; everything else (environments, demos, validation, checkpoints,
remote workers, evaluation) is unchanged.

## Why TD3+BC, and why not TD3 from scratch

TD3 from scratch cannot work here: terminal rewards, episodes of 50–150 policy steps, and a 1 ms physics
simulation at 50–150 ms per environment step. What the project has is a strong policy (PPO b=1300, 193/214) and
4.4M expert transitions from (C). The question an off-policy method can answer is how many environment steps it
needs to improve on that policy, against PPO's 42.7M steps. The method for that regime is TD3+BC (Fujimoto &
Gu 2021: a deterministic actor regularised towards the data, the Q term normalised by its scale) with RLPD-style
batches (Ball et al. 2023: half demonstrations, half online, LayerNorm critics).

Lessons from the SAC fine-tuning attempt (commit history) baked into the defaults:

* 1-step critics were flat against Monte-Carlo returns (correlation 0.31; 0.93 with 3-step rows): `ft.n_step=3`.
* The BC actor's learned noise head reached std e^2 on some states (stochastic BC 5/48 vs deterministic 41/48):
  TD3 ignores the head and explores with a fixed, decaying, clipped Gaussian in action space.
* Entropy in the target made ending episodes look good: TD3 has no entropy term at all.
* The evaluation policy is deterministic (u = mean) for every (D) variant, so TD3's actor is what is evaluated.

## The update (`agent.py`, `td3=True`)

* Critic: `y = r + gamma^n (1 - done) min_{i in subset} Q'_i(s', a')`, `a' = clip(tanh(mean(s')) + clip(N(0, 0.2), ±0.5), ±1)`
  (target policy smoothing). Two LayerNorm critics (`n_critics=2`, `critic_subset=2`), Polyak `tau`.
* Actor (every `actor_delay` critic updates, with the target networks): `-mean_i Q_i(s, tanh(mean(s))) / mean|Q|`
  (`q_norm`) `+ bc_policy_weight MSE(tanh(mean(s)), tanh(mean_0(s)))` on every row `+ bc_weight MSE(tanh(mean(s)), a_demo)` on
  demonstration rows. `mean_0` is the frozen starting policy.
* Acting: `clip(tanh(mean(s)) + N(0, sigma_t), ±1)`, `sigma_t` from `td3_explore_std` to `td3_explore_final` over
  `td3_explore_steps` environment steps.
* Warm-up: the first `warmup_steps` are collected by the starting policy (plus noise) with the critics learning alone.

## Recommended configuration

```
ft.td3=True ft.actor_delay=2 ft.q_norm=True ft.n_step=3 ft.n_critics=2 ft.critic_subset=2
ft.bc_policy_weight=0.5 ft.bc_weight=0.5 ft.demo_fraction=0.5
ft.td3_explore_std=0.03 ft.td3_explore_final=0.01 ft.td3_explore_steps=2000000 ft.td3_target_noise=0.06 ft.td3_noise_clip=0.15
ft.lr_actor=3e-5 ft.lr_critic=3e-4 ft.tau=0.005 ft.warmup_steps=100000 ft.utd=0.5
ft.bc_checkpoint=<the PPO b=1300 policy directory> ft.demos=<make_rl_demos.py transitions>
```

* Start from the PPO policy (its `actor.npz` has the same arrays; its log_std head is a constant, unused here). A run
  from the BC policy is the cleaner comparison with the SAC attempt; do both if there is time.
* `bc_policy_weight` is the knob that trades improvement against safety: too high and nothing moves, zero and the
  critics' extrapolation drives the policy off the data (the TD3+BC paper's whole point). Start at 0.5 and read
  `dev_bc` (mean squared drift from the starting policy) in `metrics.jsonl`; the validation success tells whether
  the drift pays.
* Actor learning rate low (3e-5): the starting policy is already good; most of the first million steps are the
  critics catching up. Watch `q_mean` / `target_mean` for divergence and `critic_loss` for a plateau.
* Exploration and target-smoothing noise are calibrated, not TD3's defaults (0.1 / 0.2 / 0.5 assume an action
  scale where 0.1 is harmless). `scripts/noise_sweep.py` on the PPO policy, 24 validation scenes: success 0.83 at
  σ=0, 0.83 / 0.88 / 0.79 at 0.01 / 0.02 / 0.03, 0.58 at 0.05, 0.17 at 0.1. So σ starts at 0.03 and decays to 0.01;
  the target noise keeps TD3's 2x ratio (0.06) with its 5x clip (0.15).
* `utd` 0.5 and `updates_per_call` 16 keep the GPU learner ahead of ~50 CPU environments; raise `utd` if
  `updates_per_s` is far above `steps_per_s`.

## Running on ORCD

One line per run in a plan file (`scripts/orcd/td3.plan` is a template), then as for SAC fine-tuning:

```
CODE_DIR=<checkout> sbatch -c 36 --gres=gpu:a100:1 scripts/orcd/ft.sbatch scripts/orcd/td3.plan
sbatch -c 50 scripts/orcd/env_workers.sbatch ~/dyngrasp_rl/rl2/td3_ppo:48      # remote environments, as needed
```

Validation runs every `val_every` steps on the 50 validation scenes (deterministic policy, measured latency); the
best lands in `~/dyngrasp_rl/rl2/<run>/best/`. Final numbers like every other method: `scripts/eval_rl.py` on the
214 scenes with the rerun-failures protocol, plus `scripts/bc_bigeval.py` for the Train-500 check used to pick PPO's
checkpoint. Report: success / collision / timeout / dropped per set, compute per decision, and environment steps to
the best validation, next to PPO's 42.7M.

## Ablations worth one run each

1. Starting policy: PPO b=1300 vs BC.
2. `bc_policy_weight` 0 / 0.5 / 2 (does the anchor matter, and how much is it holding back?).
3. `n_step` 1 vs 3 (the flat-critic finding, now under TD3).
4. `demo_fraction` 0 vs 0.5 (are the (C) transitions still useful once the policy is better than BC?).

## Hypotheses, stated before the results

Written 2026-11-27, before the first validation past warm-up. Each names the measurement that decides it.

* **H1 (sample efficiency).** TD3+BC from the PPO b=1300 policy reaches PPO's validation success (0.86 on the 50
  validation scenes under post-success grading) within 2M environment steps and exceeds it within 5M; PPO needed
  42.7M steps from the BC policy. Measurement: validation success vs environment steps (`val.jsonl`), steps to
  reach 0.86 and 0.90, at least 3 seeds, mean and 95% CI.
* **H2 (the anchor).** Without the anchor (`bc_policy_weight=0`) validation success first drops below the starting
  policy's (critic extrapolation off the data) before recovering, if it recovers; with the anchor it does not drop
  below 0.80 at any validation. Measurement: the minimum validation success over the first 1M steps, both runs.
* **H3 (where the gains are).** Improvements over PPO come mostly on the held-out mix (where 15 of PPO's 18
  failures were collisions) and show as fewer collisions rather than fewer timeouts. Measurement: outcome counts
  per scene family (dev / grids / held-out) and per failure type, on the 214 scenes, TD3 vs PPO.
* **H4 (bootstrapping horizon).** 1-step critics under TD3 again correlate poorly with Monte-Carlo returns and the
  1-step run learns slower than 3-step. Measurement: `rl_diag_q.py`-style correlation and validation curves.
* **H5 (demonstrations).** Demonstrations in the batch (`demo_fraction=0.5`) speed up the first 1M steps and do
  not hold the policy back afterwards. Measurement: validation curves for `demo_fraction` 0 vs 0.5.

* **H6 (added 2026-11-28 after round 2; the cause of the collapse).** The collapse at the actor's release is
  caused by the TD3 actor maximising the critic over actions outside the data, where the critic extrapolates,
  not by too short a warm-up or too weak an anchor. Prediction: an actor update that cannot exploit
  extrapolation does not collapse: (a) advantage-weighted regression on in-batch actions with state-value
  critics (AWR), (b) a TD3 actor against critics penalised on out-of-data actions and calibrated by Monte-Carlo
  returns (Cal-QL), (c) a residual actor whose action change is bounded (residual_scale 0.1). Measurement: the
  minimum validation success over the first 1M steps after release, against round 2's 0.12-0.20.

Checkpoint selection uses the Train-500 fresh scenes, never the 214 test scenes.

## Observations log

* **2026-11-27, first 7 min on a GPU before preemption** (`td3_ppo`, `td3_ppo_anchor0`, 136k steps each):
  validation at step 0 (the PPO policy itself, post-success grading, fixed 1 ms latency): success 0.86,
  collision 0.14. Throughput ~375 env steps/s per run with 64 environments, ~190 updates/s per run on a shared
  GPU (utd 0.5 just kept up). **Exploration noise σ = 0.1 collapsed the online data**: episodes during warm-up
  succeeded 7–8.5% with 60% collisions (cart 53, obstacle 64, floor 3 of the last 200), i.e. the buffer was
  filling with failures of a policy the critics will never be asked to follow. Decision: hold the job, measure
  success vs σ (`scripts/noise_sweep.py`) and restart fresh with a σ that keeps most of the success. PPO's own
  learned σ was 0.02–0.04 in pre-tanh units, the scale to expect.
* **2026-11-28, noise sweep** (`noise_sweep.py`, PPO b=1300, 24 validation scenes, 1 ms latency, post-success):
  success 0.833 / 0.833 / 0.875 / 0.792 / 0.583 / 0.167 at σ = 0 / 0.01 / 0.02 / 0.03 / 0.05 / 0.1 (collisions
  0.17 / 0.13 / 0.08 / 0.13 / 0.21 / 0.50). Decision: σ 0.03 → 0.01, target noise 0.06, clip 0.15; the two σ=0.1
  runs archived as `rl2/old_sigma0.1_*` and both plan lines restarted fresh.
* **2026-11-28, pilot round (`td3_ppo` anchor 0.5, `td3_ppo_anchor0`), 0.89M steps each on one L40S, 16 local
  environments (the remote workers were never submitted: a watcher failed silently).** Validation success
  (50 scenes): 0.86 at step 0 (PPO), then 0.44 / 0.24 at 250k, 0.52 / 0.46 at 500k, 0.56 / 0.54 at 750k
  (anchored / unanchored). Mechanism in the metrics: the actor is released at 100k steps; by 175k `q_mean` had
  jumped from ~0.2 to 0.65 (overestimation by a critic with 100k steps of training), online success fell from
  ~0.8 (warm-up) to 0.15, then both decayed back as the critic corrected (q_mean ~0.05 by 800k). H2 confirmed in
  direction (the anchor halves the collapse) but 0.5 is too weak to prevent it. Two design errors found:
  (1) `bc_weight=0.5` imitates the (C) demonstrations, which pulls the PPO policy back toward behaviour cloning
  (PPO is already better than that); (2) the warm-up is far too short for the critic. Also the node was
  oversubscribed by other jobs (load 580 on 64 cores) and both runs stalled at ~0.89M steps.
  **Round 2** (`td3v2_*`): `bc_weight=0`, `warmup_steps=400k`, anchors 0.5 and 2.0, seeds 1-2 of the 0.5 anchor,
  ablations n_step=1 and demo_fraction=0, CPU hedge; the job script now submits its own remote workers
  (`WORKERS=N` on the plan line).  Curves: `scripts/td3_curves.py`, figure `docs/figures/td3_pilot_curves.png`:
  q_mean spikes from ~0.2 to 2.0-2.4 within 30k steps of the actor's release and online success falls from 0.8 to
  0.1 at the same moment; both decay back over the next 400k steps.
* **2026-11-28, round 2** (`td3v2_a05`, `td3v2_a2`, CPU replicate `td3v2_cpu`; `bc_weight=0`, 400k warm-up,
  anchors 0.5 / 2.0): **the collapse reproduces.** Validation 0.86 through the warm-up (250k), then 0.18 / 0.12 /
  0.20 at 500k (the first validation after the release at 400k), recovering to 0.58 / 0.64 / 0.52 by 3.4M / 3.4M /
  1.25M steps. The Q spike is identical in shape to the pilot's, just moved to the release step
  (`docs/figures/td3_round2_curves.png`). The anchor-2.0 actor drifted only a third as far (dev_bc 0.009 vs
  0.027) and still collapsed: the damage is not the distance moved but the direction, towards actions the critic
  overvalues. Neither a 4x longer warm-up nor a 4x stronger anchor changed the outcome, which rules out H2's
  remedies and motivates H6. Round 3 (`td3v3_*`) changes the mechanism, one per run: AWR, Cal-QL, residual.
* **2026-11-29, round 3: H6 confirmed** (`docs/figures/td3_round3_curves.png`). Everything as `td3v2_a05` but the
  actor mechanism: **AWR** (`td3v3_awr`, GPU, and `td3v3_awr_cpu`, CPU replicate) does not collapse: validation
  0.86 -> 0.88-0.94 from the first validation after release and stays there (17 validations to 4.2M steps; best
  0.94 at 2.25M; collisions 0.14 -> ~0.08-0.10); online success on the training mix 0.80 -> 0.89. The actor
  barely moves (dev_bc 0.0005) and q_mean stays flat at ~0.4: no spike. The two controls collapse like TD3:
  **Cal-QL** critic + TD3 actor 0.34 at release, 0.28 at 1.25M (q_mean driven negative by the penalty, the actor
  still exploits what is left); **residual** actor (change bounded to 0.1) 0.34 at release. Round 2's plain TD3+BC
  plateaued at 0.48-0.58 through 5.8M steps. Conclusion: the collapse is the max-Q actor update itself; neither a
  longer warm-up, a stronger anchor, a pessimistic critic nor a bounded drift prevents it, while an update that
  only re-weights actions in the data (AWR) improves the policy from the first validation on. Caveats: 50-scene
  validations (+-0.07); the claim rests on the Train-500 selection and the 214-scene protocol (running).
  Cancelled: `td3v2main` (plateau documented) and `td3v3res` (collapse clear); queued: AWR seeds 1-2.
* **2026-11-30, final evaluations of the AWR fine-tuning (H1): null.** Checkpoint selection as pre-registered, on
  500 fresh training-mix scenes (`bc_bigeval.py`, the same scenes for every policy; `results/td3_runs/eval/`):
  PPO b=1300 0.902, AWR at 1M / 2M / 2.25M (= `best`) / 3M / 3.5M / 4M steps 0.896 / 0.890 / 0.894 / 0.898 /
  0.898 / 0.896; collisions 0.088 vs 0.088-0.092. Paired per scene, every AWR checkpoint is indistinguishable from
  PPO (e.g. `best`: 9 scenes won, 13 lost, sign test p = 0.52). The 214-scene protocol (`eval_rl.py
  --rerun-failures`, measured latency, PPO re-run on the same cluster nodes for a paired comparison):
  **AWR `best` 195/214 vs PPO 193/214** (dev 18/18, grids 113/113, held-out 64 vs 62; collisions 18 vs 17);
  paired: AWR wins 4 scenes, PPO wins 2, p = 0.69. Conclusion: AWR fine-tuning is the only off-policy update
  that does not destroy the PPO policy (H6), but after 4M steps it has not improved it either; the 0.86 -> 0.94
  validation gain was selection on the 50 fixed validation scenes (+-0.07 noise) and does not transfer. H1 is
  rejected at this budget. For the report: TD3-style fine-tuning of an on-policy-trained policy collapses under
  every safeguard tried; in-data (AWR) fine-tuning is stable but matches, not beats, PPO on fresh scenes.
* **2026-11-30, N = 10 seeds per mechanism** (`td3_seeds10.plan`, 16 CPU jobs, 1-3 h each): at the first
  validation after the release (500k) the max-Q (TD3+BC) actor is at 0.16 ± 0.05 in **10 of 10** seeds
  (range 0.04-0.22; 0.30-0.56 at 750k), the AWR actor at 0.90 ± 0.02 in **10 of 10** (range 0.88-0.92).
  Fisher exact on collapse (< 0.6): p = 1.1e-5. Logs in `results/td3_runs/td3n_*/val.jsonl`. Write-up with the
  compute sweep: `docs/compute_sweep.md`.
* **2026-12-01, round 4 pre-registration (`td3_fix.plan`, 30 CPU jobs, written before any result).** Question: can the
  max-Q collapse be prevented without giving up the max-Q update (AWR gives it up, and gains nothing)? Three arms,
  one change each from the collapsing `td3n_td3_*` configuration, 10 seeds each, 760k steps (release at 400k,
  validations at 500k and 750k): **ens** (10 critics, min over a random pair: REDQ/RLPD's remedy for
  overestimation of out-of-data actions), **a10** (anchor 10 instead of 0.5: the actor cannot leave the
  starting policy's noise tolerance, since drift of RMS 0.1 is what σ = 0.1 noise does to success, 0.17 in the noise
  sweep, and anchor 2.0 still allowed RMS 0.095), **ensa2** (both, moderate). Predictions: ens reduces the collapse
  (500k success 0.3-0.6) but does not remove it in most seeds, because the direction of the actor's gradient, not
  the critic's level, is the problem; a10 does not collapse (≥ 0.8 at 500k in ≥ 8/10 seeds) and does not improve
  either; ensa2 in between. Decision rule: an arm "prevents the collapse" if ≤ 1/10 seeds fall below 0.6 at both
  500k and 750k (Fisher against 10/10, p < 0.001). Whatever the outcome, 760k steps cannot show an improvement over
  PPO (AWR's apparent gains at 2M were selection noise); a stable arm would need the Train-500 and 214-scene protocol
  after a longer run, which is not possible before the report deadline.
* **2026-12-02, round 4 result: no arm prevents the collapse** (28 of 30 runs finished; `results/td3_runs/td3f_*/val.jsonl`).
  Validation success at the first check after the release (500k), 10 seeds unless noted: **ens** (10 critics)
  0.23 ± 0.05 (9 seeds; 9/9 below 0.6), the same collapse as 2 critics (0.16 ± 0.05); **a10** (anchor 10)
  0.56 ± 0.04 (9 seeds; 7/9 below 0.6, max 0.62), i.e. the twenty-fold anchor halves the drop and no seed returns
  near the starting 0.86; **ensa2** 0.37 ± 0.03 (10/10 below 0.6). At 750k all three arms sit at 0.55-0.59,
  the same plateau as round 2. Decision rule (≤ 1/10 seeds below 0.6): none met. Conclusion: the max-Q actor update
  cannot be made safe on this policy by ensembling the critic or by restraining the actor; the only stable update
  (AWR) does not improve the policy. The policy was improved structurally instead (`dyngrasp/rl/shield.py`).
