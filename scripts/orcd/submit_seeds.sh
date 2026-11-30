#!/bin/bash
# One CPU fine-tuning job per plan line (so the seeds run in parallel), on whichever partition starts first.
#   CODE_DIR=<checkout> scripts/orcd/submit_seeds.sh PLAN [HOURS]
PLAN=${1:?usage: submit_seeds.sh PLAN [HOURS]}; HOURS=${2:-8}
CODE_DIR=${CODE_DIR:-$HOME/dyngrasp_rl/repo_rl}
mkdir -p "$HOME/dyngrasp_rl/rl2/.plans"
EXCL=$(sinfo -h -p mit_preemptable -o %N | tr "," "\n" | grep -- "-c1" | paste -sd,)  # (the -c1 nodes do not mount /orcd/scratch)
grep -v "^\s*#" "$PLAN" | grep -v "^\s*$" | while read -r NAME ARGS; do
  ONE=$HOME/dyngrasp_rl/rl2/.plans/$NAME.plan; echo "$NAME $ARGS" > "$ONE"
  [ -e "$HOME/dyngrasp_rl/rl2/$NAME/DONE" ] && { echo "$NAME: done"; continue; }
  if [ -n "$(squeue -h -u "$USER" -n "$NAME" -o %i)" ]; then echo "$NAME: already queued"; continue; fi
  CODE_DIR=$CODE_DIR sbatch --parsable -J "$NAME" -p mit_normal,mit_preemptable --exclude="$EXCL" -c 48 -t "$HOURS:00:00" "$CODE_DIR/scripts/orcd/ft_cpu.sbatch" "$ONE" | sed "s/^/$NAME: job /"
done
