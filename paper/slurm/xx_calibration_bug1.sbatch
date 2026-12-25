#!/bin/bash
#SBATCH --job-name=pxcal1
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-14
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v5/pxcal1_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v5/pxcal1_%A_%a.err
# USER 12-23: "compare BUG1, 2siteTDVP and 1siteCBETDVP, so it is a fair comparison for the global
# error" -- BUG1 is globally O(h^2) like both TDVPs. Its thresholds are calibrated on exactly the grid
# and problem of xx_calibration_three_methods.sbatch (pxcal, whose bug2 / tdvp1cbe / tdvp2 tasks keep
# running), so the four error-vs-wall fronts are read side by side by paper/analysis/xx_calibration.py.
# Problem: XX domain wall, U(1), L = 30, h = 0.05, T = 30, maxdim 40 / 80 / 120 (one process per task),
# E_z against the exact free-fermion magnetisation at every t = 0.5 k.
# Grid: tol_trunc {1e-6,1e-8,1e-10,1e-12,1e-14} x tol_basis {1e-6,1e-8,1e-10}, root 1e-12.
# Timing: th-cl-hua only (--exclude of every other small node generated from sinfo on the sbatch line),
# -t 1, in parallel (USER 12-01).
# Compliance (cluster_compliance.md re-read 12-23): (1) cluster, timing; (2) test runs = p5suite 18905907,
# pxsmoke 18906686 (same driver, bug path); (3) 7 days; (4) 12G (cold image recompile 9.33G, 18440912;
# 12-16 rule); (5) -c 1, julia -t 1, OMP 1; (6) small, 15 tasks; (7) 1 node; (8) $SCRATCH paper-v5;
# (9) seffx + oom + EXIT greps per task.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v5/env.sh
banner; cd $NEW; J="julia -t 1 --startup-file=no --project=."
[ "$NEW" = "$D/src" ] || { echo "GATE-FAILED wrong tree $NEW"; exit 2; }
[ -s Manifest.toml ] || { echo "GATE-FAILED Manifest missing"; exit 2; }
task=$SLURM_ARRAY_TASK_ID
truncations=(1e-6 1e-8 1e-10 1e-12 1e-14); bases=(1e-6 1e-8 1e-10)
trunc=${truncations[$((task / 3))]}; basis=${bases[$((task % 3))]}
label=bug1_tr${trunc}_tb${basis}
O=$D/xxcal/$label; mkdir -p $O; s=$(date +%s)
env PX_METHODS=bug1 PX_TOL_TRUNC=$trunc PX_TOL_BASIS=$basis PX_TOL_ROOT=1e-12 \
    PX_OUT=$O PX_L=30 PX_STATE=dw PX_SYMMETRY=U1 PX_T=30 PX_OBS=0.5 PX_HS=0.05 PX_MAXDIM=40,80,120 PX_SEEDS=1 \
    /usr/bin/time -v -o $O/rss.txt timeout -k 60 518400 $J paper/qmb/xx_dynamics.jl > $O/log.txt 2>&1; rc=$?
echo "EXIT-pxcal1_$label=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss.txt)K"
grep -E "^ARM|WARMUP-FAILED" $O/log.txt | cut -c1-200; [ $rc -eq 0 ] || tail -30 $O/log.txt
echo ALL-DONE; exit $rc
