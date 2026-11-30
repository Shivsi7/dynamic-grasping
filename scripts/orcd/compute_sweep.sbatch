#!/bin/bash
# Compute cost as an independent variable (scripts/compute_sweep.py): one controller at compute scales K1,K2,... on
# the held-out set, one level after another on the same node (measured latency is wall time: one node per curve),
# the 214-scene protocol (parallel pass, then every non-success alone). CPU job; whichever partition starts first.
#   CODE_DIR=<checkout> sbatch [-c CPUS] -J sweep_<ctrl> compute_sweep.sbatch CONTROLLER K1,K2,... [WORKERS] [SCENARIOS...]
# CONTROLLER: reactive | st_rrt | hybrid | rl:<checkpoint dir>.  Results: ~/dyngrasp_rl/sweep/<ctrl>/k<K>/results.csv
# (REP=i in the environment: repeat i, results in ~/dyngrasp_rl/sweep/<ctrl>/r<i>/k<K>/; measured latency is wall time, so
# repeats differ, and the planners' random search differs: 10 repeats give the run-to-run spread of every point).
# (C) runs 1 + 4 processes per episode: give it CPUS >= 5 x WORKERS.  Preempted/requeued jobs resume (DONE levels
# are skipped, a half-done pass continues).  Log: ~/dyngrasp_rl/runs/.slurm/<name>_<job>.out
#SBATCH -p mit_normal,mit_preemptable
#SBATCH -c 42
#SBATCH --mem-per-cpu=2G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH -o /home/%u/dyngrasp_rl/runs/.slurm/%x_%j.out
CTRL=${1:?usage: compute_sweep.sbatch CONTROLLER K1,K2,... [WORKERS] [SCENARIOS...]}; KS=${2:?K list}; WORKERS=${3:-8}
shift 3 2>/dev/null || shift $#
SCEN=${*:-scenarios/heldout_mixed_s5000.yaml}
CODE_DIR=${CODE_DIR:-$HOME/dyngrasp_rl/repo_rl}
TAG=${CTRL//[:\/]/_}; TAG=${TAG#rl_}
REPDIR=${REP:+/r$REP}  # REP=i (env): repeat i of the sweep -> sweep/<ctrl>/r<i>/k<K> (unset: sweep/<ctrl>/k<K>, repeat 0)
echo "== $(date) job $SLURM_JOB_ID on $(hostname) ($SLURM_JOB_PARTITION), $SLURM_CPUS_PER_TASK CPUs, restart ${SLURM_RESTART_COUNT:-0}, code $CODE_DIR"
echo "== $CTRL k in {${KS//,/ }} workers=$WORKERS scenes: $SCEN"
grep -m1 "model name" /proc/cpuinfo
module load apptainer/1.5.2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HEADLESS=1 PYTHONPATH=$CODE_DIR
cd "$CODE_DIR" || exit 1
FAIL=0
for K in ${KS//,/ }; do
  OUT=$HOME/dyngrasp_rl/sweep/$TAG$REPDIR/k$K
  if [ -e "$OUT/DONE" ]; then echo "== k=$K done ($(cat "$OUT/DONE"))"; continue; fi
  echo "== $(date) k=$K -> $OUT"
  # shellcheck disable=SC2086
  apptainer exec "$HOME/dyngrasp_rl/dyngrasp_rl.sif" python scripts/compute_sweep.py "$CTRL" "$K" --scenarios $SCEN \
    --workers "$WORKERS" --rerun-failures --out "$OUT"
  RC=$?; echo "== $(date) k=$K exit $RC"
  if [ $RC -eq 0 ]; then echo "$(hostname) $(grep -m1 "model name" /proc/cpuinfo | cut -d: -f2)" > "$OUT/DONE"; else FAIL=1; fi
done
echo "== $(date) all levels finished (fail=$FAIL)"; exit $FAIL
