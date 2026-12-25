#!/bin/bash
#SBATCH --job-name=pxcal
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-34
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v5/pxcal_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v5/pxcal_%A_%a.err
# USER 12-23 fair three-method comparison: the truncation (and CBE basis) thresholds of BUG2, one-site
# CBE-TDVP and two-site TDVP calibrated separately, because BUG2 truncates once per step and both TDVPs
# at every bond of every sweep, so one raw threshold means different things. Each method's best setting
# per maximal bond dimension is read off its error-vs-wall front (BUG-Julia calibration practice).
# Problem: XX domain wall, U(1), L = 30, h = 0.05, T = 30, maxdim 40 / 80 / 120 (one process per task,
# the three maxdims in sequence); E_z against the exact free-fermion magnetisation at every t = 0.5 k.
# Grid (truncation x basis):
#   tasks  0-14  bug2      tol_trunc {1e-6,1e-8,1e-10,1e-12,1e-14} x tol_basis {1e-6,1e-8,1e-10}, root 1e-12
#   tasks 15-29  tdvp1cbe  weight_tol (per cut) same 5 x CBE tol_basis same 3, Lanczos conv 1e-12
#   tasks 30-34  tdvp2     weight_tol (per cut) same 5, Lanczos conv 1e-12
# Timing: th-cl-hua only (USER 12-02: identical Xeon E5-2680 v4; the --exclude of every other small node
# is passed on the sbatch line, generated from sinfo), -t 1, run in parallel (USER 12-01).
# Compliance (cluster_compliance.md re-read 12-23): (1) cluster, timing; (2) test runs = p5suite 18905907
# (the CBE-TDVP tests) and pf2wp (same driver, L 32-128, D 256); (3) 7 days; (4) 12G: L = 30 at D 120
# holds < 0.1 GB of state (pf2wp L 64 D 256 MaxRSS < 4G) but a cold image recompile peaks at 9.33G
# (18440912) and the shared depot evicts .ji (12-16 rule: paper jobs >= 12G); (5) -c 1, julia -t 1,
# OMP 1; (6) small, 35 tasks x 1 CPU / 12G; (7) 1 node; (8) $SCRATCH paper-v5; (9) seffx + oom + EXIT
# greps per task.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v5/env.sh
banner; cd $NEW; J="julia -t 1 --startup-file=no --project=."
[ "$NEW" = "$D/src" ] || { echo "GATE-FAILED wrong tree $NEW"; exit 2; }
[ -s Manifest.toml ] || { echo "GATE-FAILED Manifest missing"; exit 2; }
task=$SLURM_ARRAY_TASK_ID
truncations=(1e-6 1e-8 1e-10 1e-12 1e-14); bases=(1e-6 1e-8 1e-10)
if [ $task -lt 15 ]; then
    trunc=${truncations[$((task / 3))]}; basis=${bases[$((task % 3))]}
    label=bug2_tr${trunc}_tb${basis}; tols="PX_METHODS=bug2 PX_TOL_TRUNC=$trunc PX_TOL_BASIS=$basis PX_TOL_ROOT=1e-12"
elif [ $task -lt 30 ]; then
    index=$((task - 15)); trunc=${truncations[$((index / 3))]}; basis=${bases[$((index % 3))]}
    label=tdvp1cbe_tr${trunc}_tb${basis}; tols="PX_METHODS=tdvp1cbe PX_TDVP1_TRUNC=$trunc PX_TDVP1_BASIS=$basis"
else
    trunc=${truncations[$((task - 30))]}
    label=tdvp2_tr${trunc}; tols="PX_METHODS=tdvp2 PX_TDVP_TRUNC=$trunc"
fi
O=$D/xxcal/$label; mkdir -p $O; s=$(date +%s)
env $tols PX_OUT=$O PX_L=30 PX_STATE=dw PX_SYMMETRY=U1 PX_T=30 PX_OBS=0.5 PX_HS=0.05 PX_MAXDIM=40,80,120 \
    PX_TDVP_CONV=1e-12 PX_SEEDS=1 \
    /usr/bin/time -v -o $O/rss.txt timeout -k 60 518400 $J paper/qmb/xx_dynamics.jl > $O/log.txt 2>&1; rc=$?
echo "EXIT-pxcal_$label=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss.txt)K"
grep -E "^ARM|WARMUP-FAILED" $O/log.txt | cut -c1-200; [ $rc -eq 0 ] || tail -30 $O/log.txt
echo ALL-DONE; exit $rc
