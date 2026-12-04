#!/bin/bash
#SBATCH --job-name=pzprof
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-2
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v3/pzprof_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v3/pzprof_%A_%a.err
# SU(2) STEP PROFILE (USER 12-03 "make sure we are able to expand the basis in SU(2) efficiently";
# pzval 18435369: SU(2) BUG2 23x U(1) at L = 12, TDVP2 only 6.7x). pzprof 18435945 found 94% of the SU(2)
# step in sqlite3_step: LurCGT reads its symbol databases from $HOME/.LurCGT_sqlite (LURCGT_RUN_MODE unset =
# "local"), and env.sh's HOME is on Lustre, shared by every SU(2) job. A/B on th-cl-hua:
#   0  SU(2), LurCGT local mode (Lustre databases, as every job so far)
#   1  SU(2), LurCGT server mode: the databases copied to a node-local job directory on first open
#   2  U(1) (no symbol databases), the reference
# One BUG2 step (relaxed ceiling, Lanczos), power law alpha 2, L = 12, profiled after 4 warm steps, then the
# same steps timed without the profiler. Timed across jobs -> th-cl-hua only (--constraint=x86-64-v3
# --exclude=<every non-hua node> at submission), -t 1.
# Compliance (cluster_compliance.md re-read 12-04): (1) cluster; (2) test run = pzprof 18435945 (same
# script); (3) 7 days; (4) 4G: pzprof MaxRSS read before; (5) -c 1, -t 1; (6) small; (7) 1 node;
# (8) $SCRATCH paper-v3 (+ node-local scratch for the LurCGT copies, removed at exit); (9) seffx + oom + EXIT.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v3/env.sh
banner; cd $NEW; task=$SLURM_ARRAY_TASK_ID; O=$D/heisenberg/profile_ab; mkdir -p $O
case $task in
0) symmetry=SU2; label=SU2_lustre ;;
1) symmetry=SU2; label=SU2_nodelocal
   NODE_DIR=${TMPDIR:-/tmp}/lurcgt_${SLURM_JOB_ID}_${task}
   [ -d /scratch-local ] && [ -w /scratch-local ] && NODE_DIR=/scratch-local/$USER/lurcgt_${SLURM_JOB_ID}_${task}
   mkdir -p $NODE_DIR/local $NODE_DIR/global; trap 'rm -rf $NODE_DIR' EXIT
   export LURCGT_RUN_MODE=server LURCGT_LOCALDB_DIR_NODE=$NODE_DIR/local LURCGT_GLOBALDB_DIR_NODE=$NODE_DIR/global
   echo "NODE-LOCAL $NODE_DIR $(df -h $NODE_DIR | tail -1)" ;;
2) symmetry=U1; label=U1 ;;
esac
s=$(date +%s)
env PD_SYMMETRY=$symmetry /usr/bin/time -v -o $O/rss_$label.txt timeout -k 60 86400 julia -t 1 --startup-file=no --project=. paper/qmb/su2_step_profile.jl > $O/profile_$label.txt 2>&1; rc=$?
echo "EXIT-pzprof_$label=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_$label.txt)K"
grep -E "^PROFILE|^STEP-TIMERS|^UNPROFILED|^LURCGT" $O/profile_$label.txt
[ $rc -eq 0 ] || tail -30 $O/profile_$label.txt
echo ALL-DONE; exit $rc
