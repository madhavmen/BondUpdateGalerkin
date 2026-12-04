#!/bin/bash
# 12-01 (run cluster-side over `ssh lmu-hpc bash -s`, after the .sbatch files are synced into $D):
# switch every not-yet-started paper job to the 4bf9405 tree and rebuild the serial timing chain.
#   - src_4bf9405 = src (20d333e + paper patches) + ad1baa3 (tests) + 4bf9405 (Krylov second pass);
#     built by copy + overlay of the four changed files, diff -rq against src = exactly those four.
#   - jobs already running (pf3acc 6/7/8, pf4ordc 1-3) sourced env.sh at start and keep the 20d333e tree.
#   - the chain was cancelled from pf2wp down (18368248-51: their snapshots carried the PX/PH_OBS bug);
#     pf1c 18368247 and pf6 18368347 were held so nothing timed could start on the old tree meanwhile.
set -u
D=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1; cd $D
NEWTREE=$D/src_4bf9405
[ -s $NEWTREE/Manifest.toml ] || { echo "ABORT: Manifest missing in $NEWTREE"; exit 1; }
{ cat $D/commit.txt
  echo "12-01 tree src_4bf9405: the above + ad1baa3 (tests: trajectory refusal asks for the sequential stage; block-sum pass-through) + 4bf9405 (Telum sum type-identity checks, typed block sum, Hermitian Krylov-weight shift; hov14sum: stiff heat BUG2 1.5-1.7x faster, same defaults); every job from pp2stage on"
} > $NEWTREE/commit.txt
cp env.sh env_20d333e.sh
sed -i "s|^NEW=\$D/src\$|NEW=\$D/src_4bf9405|; s|^export PAPER_COMMIT=.*|export PAPER_COMMIT=\"4bf9405+paper-wip+missfix\"|; s|cat \$D/commit.txt; }|cat \$NEW/commit.txt 2>/dev/null \|\| cat \$D/commit.txt; }|" env.sh
grep -q 'NEW=$D/src_4bf9405' env.sh && grep -q 'cat $NEW/commit.txt' env.sh || { echo "ABORT: env.sh edit did not apply"; cp env_20d333e.sh env.sh; exit 1; }
for f in p2_stage_4bf9405 fig7_vortex_validation timing_t2_xx_workprecision timing_t3_heat_crossover timing_t4_heat_grid; do
    [ -s $D/$f.sbatch ] && ! grep -q $'\r' $D/$f.sbatch || { echo "ABORT: $f.sbatch missing or CRLF"; cp env_20d333e.sh env.sh; exit 1; }
done
log() { echo "$(date '+%F %T') $*" >> jobs.txt; echo "$*"; }
stage=$(sbatch --parsable p2_stage_4bf9405.sbatch) || { cp env_20d333e.sh env.sh; exit 1; }
log "$stage pp2stage precompile src_4bf9405 (both flavours) + full suite, gate = only the two 3af2bd1 MPDO failures; env.sh NEW -> src_4bf9405"
for job in 18368247 18368244 18368245; do scontrol update jobid=$job dependency=afterok:$stage; done
scontrol release 18368247
log "18368247 pf1c / 18368244 pf1ab / 18368245 pf4amp: dependency -> afterok:$stage (pf1ab/pf4amp were never-satisfied on the pp1fix suite, whose 3 non-MPDO failures were stale tests fixed by ad1baa3); pf1c released"
validation=$(sbatch --parsable --dependency=afterok:$stage fig7_vortex_validation.sbatch)
log "$validation pf7val resubmit (PW_OBS 0.5 -> 1; 18368346 failed on it) afterok:$stage"
workprecision=$(sbatch --parsable --dependency=afterany:18368247 timing_t2_xx_workprecision.sbatch)
log "$workprecision pf2wp TIMING resubmit (XXZ PX_OBS 0.5 -> 1) afterany:18368247"
crossover=$(sbatch --parsable --dependency=afterany:$workprecision timing_t3_heat_crossover.sbatch)
log "$crossover pf45 TIMING resubmit (PH/PC_OBS 0.25 -> 0.5) afterany:$workprecision"
grid_small=$(sbatch --parsable --dependency=afterany:$crossover timing_t4_heat_grid.sbatch)
log "$grid_small pf5grid TIMING resubmit N 32..512 (PH/PC_OBS 0.25 -> 0.5) afterany:$crossover"
grid_large=$(sbatch --parsable --dependency=afterany:$grid_small --array=5-6%1 --mem=32G timing_t4_heat_grid.sbatch)
log "$grid_large pf5grid TIMING resubmit N 1024/2048 at 32G afterany:$grid_small"
scontrol update jobid=18368347 dependency=afterany:$grid_large,afterok:18368345; scontrol release 18368347
log "18368347 pf6 TIMING: dependency -> afterany:$grid_large,afterok:18368345; released"
squeue -u $USER -h -o "%.12i %.9j %.8T %R" | grep -E "pf|pp"
