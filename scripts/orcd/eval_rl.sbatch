#!/bin/bash
# (D) or (D+A) on the 214 fixed scenes with the full protocol (8 in parallel, then every non-success alone), as the
# other controllers were run (scripts/eval_rl.py).  CPU job on whichever partition starts first.
#   CODE_DIR=<checkout> [SHIELD=1 SHIELD_D=.. SHIELD_XI=.. SHIELD_H=..] sbatch -J eval_x eval_rl.sbatch CKPT OUT [SCENARIOS...]
# CKPT: a checkpoint directory (actor.npz, config.yaml); OUT: results directory (results.csv, decision_ms.npz).
# Default scenarios: dev_v0, preset_grids, heldout_mixed_s5000 (the 214).  SHIELD=1 runs the policy behind (A)'s
# velocity-damper filter (dyngrasp/rl/shield.py; SHIELD_D/XI/H override its clearance, approach rate, horizon).
#SBATCH -p mit_normal,mit_preemptable
#SBATCH -c 16
#SBATCH --mem-per-cpu=2G
#SBATCH -t 04:00:00
#SBATCH -o /home/%u/dyngrasp_rl/runs/.slurm/%x_%j.out
CKPT=${1:?usage: eval_rl.sbatch CKPT OUT [SCENARIOS...]}; OUT=${2:?OUT}; shift 2
SCEN=${*:-scenarios/dev_v0.yaml scenarios/preset_grids.yaml scenarios/heldout_mixed_s5000.yaml}
CODE_DIR=${CODE_DIR:-$HOME/dyngrasp_rl/repo_rl}
echo "== $(date) job $SLURM_JOB_ID on $(hostname) ($(grep -m1 "model name" /proc/cpuinfo | cut -d: -f2)), $SLURM_CPUS_PER_TASK CPUs"
echo "== shield=${SHIELD:-0} D=${SHIELD_D:-} XI=${SHIELD_XI:-} H=${SHIELD_H:-}"
module load apptainer/1.5.2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HEADLESS=1 PYTHONPATH=$CODE_DIR
cd "$CODE_DIR" || exit 1
FLAG=; [ "${SHIELD:-0}" = 1 ] && FLAG=--shield
# shellcheck disable=SC2086
apptainer exec "$HOME/dyngrasp_rl/dyngrasp_rl.sif" python scripts/eval_rl.py "$CKPT" --scenarios $SCEN --workers 8 \
  --rerun-failures $FLAG --out "$OUT"
RC=$?
echo "== $(date) exit $RC"; [ $RC -eq 0 ] && echo "$(hostname)" > "$OUT/DONE"
exit $RC
