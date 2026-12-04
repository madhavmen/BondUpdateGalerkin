#!/bin/bash
#SBATCH --job-name=pf1c
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-1%1
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf1c_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf1c_%A_%a.err
# FIG 1(c) TIMING (plan §3.3, factorial ablation at matched error): ONE timing task at a time (%1, and
# chained afterany behind/ahead of the other timing jobs), one CPU class (x86-64-v4), -t 1, warmed
# (every driver warms each arm on a short run first; walls exclude compilation).
# Arms: A fixed_both, B fixed_krylov, C fixed_cbe_sequential, D sequential, E default; controls exact_dd
# (complete DD probe) and rank_tail (former single-sketch default). Each at a tolerance ladder tol_basis
# 1e-4 / 1e-6 / 1e-8 (tol_trunc = tol_basis x 1e-2, root 1e-12 / 1e-13) so the matched-error cost is
# read off the error-vs-wall curves, not one point.
#   0  XX domain wall N = 32, U(1), T = 5, h = 0.1 / 0.05, BUG 2 / 4
#   1  2D heat 2^7 x 2^7, nu = 0.1 (Lambda h ~ 80 at h = 0.025), T = 0.5, h = 0.05 / 0.025, BUG 2 / 4
# Compliance (re-read 12-01 from git HEAD:cluster_compliance.md): (1) cluster, timing; (2) test runs =
# pf2abl (variants through xx_dynamics), pp1smoke heat_variants (variants through heat2d); (3) 7 days;
# (4) 4G: pf2abl 1.15G, pp1smoke heat 1.09G, pf4ordc N = 256 1.86G; exact_dd at N = 32 adds the
# complete DD probe (d^2 D^2 columns per bond, D <= 256: ~0.3G) -> 4G; (5) -c 1, -t 1; (6) small;
# (7) 1 node; (8) $SCRATCH paper-v1; (9) seffx + oom + EXIT greps per task.
# 12-02 USER: timing on th-cl-hua ONLY (27 identical Intel Xeon E5-2680 v4): constraint x86-64-v3 + every non-hua node of small excluded (scontrol update of the queued jobs; the v4 pool was Priority-blocked).
# 12-03 USER RERUN (paper-v2, tree 4afeebf + missfix): timed comparisons are BUG1/2 vs two-site TDVP (same
# integration order); BUG3/4 only show the order scaling (accuracy jobs). Krylov recurrence per problem:
# XX Lanczos, heat Arnoldi, GP Arnoldi (ranked, residual-integral stop; paper/common/bug_options.jl).
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/env.sh
banner; cd $NEW; J="julia -t 1 --startup-file=no --project=."
task=$SLURM_ARRAY_TASK_ID; O=$D/timing/fig1c/task$task; mkdir -p $O; fail=0
variants=fixed_both,fixed_krylov,fixed_cbe_sequential,sequential,default,exact_dd,rank_tail
run() {   # label, driver, then ENV assignments
    local label=$1 driver=$2; shift 2; local s=$(date +%s)
    env "$@" /usr/bin/time -v -o $O/rss_$label.txt timeout -k 60 518400 $J $driver > $O/log_$label.txt 2>&1; local rc=$?
    echo "EXIT-$label=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_$label.txt)K"; grep -E "^ARM|WARMUP-FAILED" $O/log_$label.txt | cut -c1-150
    [ $rc -eq 0 ] || { fail=1; tail -30 $O/log_$label.txt; }
}
for tol in 1e-4 1e-6 1e-8; do
    trunc=$(awk -v value=$tol 'BEGIN { printf "%g", value * 1e-2 }')
    case $task in
    0) run xx_tb$tol paper/qmb/xx_dynamics.jl PX_OUT=$O/xx_tb$tol PX_L=32 PX_STATE=dw PX_SYMMETRY=U1 PX_T=5 PX_OBS=0.5 \
           PX_HS=0.1,0.05 PX_METHODS=bug1,bug2 PX_VARIANTS=$variants PX_TOL_BASIS=$tol PX_TOL_TRUNC=$trunc PX_TOL_ROOT=1e-13 ;;
    1) run heat_tb$tol paper/qtts/heat2d.jl PH_OUT=$O/heat_tb$tol PH_BITS=7 PH_NUS=0.1 PH_T=1 PH_OBS=1 PH_TOL_SCALING=fixed \
           PH_HS=0.5,0.2,0.1 PH_METHODS=bug1,bug2 PH_VARIANTS=$variants PH_TOL_BASIS=$tol PH_TOL_TRUNC=$trunc ;;
    esac
done
echo "EXIT-pf1c_$task=$fail"; echo ALL-DONE; exit $fail
