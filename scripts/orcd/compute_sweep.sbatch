#!/bin/bash
# Compute cost as an independent variable (scripts/compute_sweep.py): one controller at one compute scale k on the
# held-out set, CPU on mit_normal, the 214-scene protocol (parallel pass, then every non-success alone).
#   CODE_DIR=<checkout> sbatch [-c CPUS] -J sweep_<ctrl>_k<k> compute_sweep.sbatch CONTROLLER K [WORKERS] [SCENARIOS...]
# CONTROLLER: reactive | st_rrt | hybrid | rl:<checkpoint dir>.  Results: ~/dyngrasp_rl/sweep/<ctrl>/k<K>/results.csv
# (C) runs 1 + 4 processes per episode: give it CPUS >= 5 x WORKERS.  Log: ~/dyngrasp_rl/runs/.slurm/<name>_<job>.out
#SBATCH -p mit_normal
#SBATCH -c 10
#SBATCH --mem-per-cpu=4G
#SBATCH -t 03:00:00
#SBATCH --requeue
#SBATCH -o /home/%u/dyngrasp_rl/runs/.slurm/%x_%j.out
CTRL=${1:?usage: compute_sweep.sbatch CONTROLLER K [WORKERS] [SCENARIOS...]}; K=${2:?K}; WORKERS=${3:-8}; shift 3 2>/dev/null || shift $#
SCEN=${*:-scenarios/heldout_mixed_s5000.yaml}
CODE_DIR=${CODE_DIR:-$HOME/dyngrasp_rl/repo_rl}
TAG=${CTRL//[:\/]/_}; TAG=${TAG#rl_}; OUT=$HOME/dyngrasp_rl/sweep/$TAG/k$K
echo "== $(date) job $SLURM_JOB_ID on $(hostname), $SLURM_CPUS_PER_TASK CPUs, code $CODE_DIR"
echo "== $CTRL k=$K workers=$WORKERS scenes: $SCEN -> $OUT"
grep -m1 "model name" /proc/cpuinfo
module load apptainer/1.5.2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HEADLESS=1 PYTHONPATH=$CODE_DIR
cd "$CODE_DIR" || exit 1
# shellcheck disable=SC2086
apptainer exec "$HOME/dyngrasp_rl/dyngrasp_rl.sif" python scripts/compute_sweep.py "$CTRL" "$K" --scenarios $SCEN \
  --workers "$WORKERS" --rerun-failures --out "$OUT"
RC=$?; echo "== $(date) exit $RC"; exit $RC
