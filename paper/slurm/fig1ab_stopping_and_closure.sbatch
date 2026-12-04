#!/bin/bash
#SBATCH --job-name=pf1ab
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-7
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf1ab_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf1ab_%A_%a.err
# FIG 1(a), 1(b) and the §4.2 closure validation (Fig 2 supplement), ACCURACY ONLY (costs inside a
# task are per-bond counts and seconds of ONE process, used only as ratios).
#   0  Fig 1(a) CBE stop, XX domain wall L = 16, U(1), t = 0.1 (near product) / 1 / 3 (entangled)
#   1  Fig 1(a) CBE stop, XXZ Delta = 1 domain wall L = 16
#   2  Fig 1(a) CBE stop, XX Neel L = 16 (extensive entanglement)
#   3  Fig 1(b) Krylov stop: XX L = 12, heat 2^5 x 2^5 nu 0.01, damped GP 2^4 x 2^4 gamma 0.1 / 1
#   4-7 §4.2 closure. The frames must be RANK-LIMITED by tol_basis, not by the Hilbert space: at
#      L = 6 (pp1smoke 18366366) the frames spanned the whole root space (8 x 8) and every delta_j was
#      1e-16 identically. So L = 10 / 12 (root space 32 x 32 / 64 x 64) and a tol_basis ladder:
#   4  XX L = 10, tol_basis 1e-4 / 1e-6 / 1e-8, p = 1-4, h = 0.2 ... 0.0125, default and checked
#   5  XX L = 12, tol_basis 1e-4 / 1e-6
#   6  XXZ Delta = 1 L = 10, tol_basis 1e-4 / 1e-6
#   7  XX L = 10 at FIXED tolerances 1e-4 / 1e-6 (no order scaling: the tolerance-limited control)
# Compliance (re-read before submission): (1) cluster; (2) test run = pp1smoke + pp1fix (same drivers,
# tiny; the closure at L = 8 tol_basis 1e-4); (3) 7 days; (4) 4G: pp1smoke stages <= 1.6G; L = 12
# dense H 4096^2 complex = 268 MB plus its eigendecomposition workspace (~1 GB); (5) -c 1, -t 1;
# (6) small; (7) 1 node; (8) $SCRATCH paper-v1; (9) seffx + oom + EXIT greps per task.
# 12-03 USER RERUN (paper-v2, tree 4afeebf + missfix): timed comparisons are BUG1/2 vs two-site TDVP (same
# integration order); BUG3/4 only show the order scaling (accuracy jobs). Krylov recurrence per problem:
# XX Lanczos, heat Arnoldi, GP Arnoldi (ranked, residual-integral stop; paper/common/bug_options.jl).
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/env.sh
banner; cd $NEW; J="julia -t 1 --startup-file=no --project=."
task=$SLURM_ARRAY_TASK_ID; O=$D/fig1ab/task$task; mkdir -p $O; fail=0
run() {   # label, driver, then ENV assignments; logs to $O/<label>
    local label=$1 driver=$2; shift 2; local s=$(date +%s); mkdir -p $O/$label
    env "$@" /usr/bin/time -v -o $O/$label/rss.txt timeout -k 60 518400 $J $driver > $O/$label/log.txt 2>&1; local rc=$?
    echo "EXIT-$label=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/$label/rss.txt)K"
    grep -E "DONE$|frames_ok=false|FAILED" $O/$label/log.txt | head -20
    [ $rc -eq 0 ] || { fail=1; tail -30 $O/$label/log.txt; }
}
closure=paper/qmb/closure_validation.jl
case $task in
0) run cbe paper/qmb/cbe_stopping.jl PB_OUT=$O/cbe PB_L=16 PB_DELTA=0 PB_STATE=dw ;;
1) run cbe paper/qmb/cbe_stopping.jl PB_OUT=$O/cbe PB_L=16 PB_DELTA=1 PB_STATE=dw ;;
2) run cbe paper/qmb/cbe_stopping.jl PB_OUT=$O/cbe PB_L=16 PB_DELTA=0 PB_STATE=neel ;;
3) run krylov paper/qmb/krylov_stopping.jl PK_OUT=$O/krylov PK_XX_L=12 PK_HEAT_BITS=5 PK_DGPE_BITS=4 PK_DGPE_GAMMAS=0.1,1 ;;
4) for tol in 1e-4 1e-6 1e-8; do run closure_tb$tol $closure PV_OUT=$O/closure_tb$tol PV_L=10 PV_DELTA=0 PV_TOL_BASIS=$tol; done ;;
5) for tol in 1e-4 1e-6; do run closure_tb$tol $closure PV_OUT=$O/closure_tb$tol PV_L=12 PV_DELTA=0 PV_TOL_BASIS=$tol; done ;;
6) for tol in 1e-4 1e-6; do run closure_tb$tol $closure PV_OUT=$O/closure_tb$tol PV_L=10 PV_DELTA=1 PV_TOL_BASIS=$tol; done ;;
7) for tol in 1e-4 1e-6; do run closure_tb$tol $closure PV_OUT=$O/closure_tb$tol PV_L=10 PV_DELTA=0 PV_TOL_BASIS=$tol PV_TOL_SCALING=fixed; done ;;
esac
echo "EXIT-pf1ab_$task=$fail"; echo ALL-DONE; exit $fail
