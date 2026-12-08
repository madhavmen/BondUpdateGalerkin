#!/bin/bash
#SBATCH --job-name=pf3acc
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-8
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf3acc_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf3acc_%A_%a.err
# FIGS 2-3 SUPPLEMENT and §4.1 / §4.4 scans, ACCURACY ONLY (walls not compared across tasks):
#   0  rank ceilings (§4.1): XX DW N = 64, T = 5, h = 0.1, BUG 2 / 4 + TDVP2, maxdim 32 ... 512
#   1  working cap policy: default per-bond ceiling vs relaxed_cap, N = 64, T = 5, h = 0.2 / 0.1, p = 1-4
#   2  basis tolerance 1e-3 ... 1e-9 at tight truncation / root (independent checks), N = 32, h = 0.1, p = 2 / 4
#   3  truncation tolerance 1e-4 ... 1e-12 at tight basis, N = 32, h = 0.1, p = 2 / 4
#   4  symmetry on / off at matched settings, N = 12, T = 2: U(1) then none in ONE job (same node):
#      identical physics, zero forbidden-sector weight, storage and the in-job time ratio
#   5  seed robustness of the randomised CBE: N = 32, h = 0.1, p = 2 / 4, seeds 1-5, default (rank_tail removed 12-04)
#   6  XXZ order test (§4.4), Delta = 0.5 / 1 / 2, domain wall, N = 12 (sector ED), tiers A / B
#   7  XXZ order test, N = 16
#   8  XXZ Delta = 1, N = 32 against the converged TDVP2 reference (E_z, its error estimate recorded),
#      h = 0.2 ... 0.025, BUG 1-4 + TDVP2 (rank-precision; the timed version is in pf2wp)
#   9  XXZ Delta = 1, N = 64 (plan §4.4 "then N = 32, 64"; USER 12-02 larger sizes): converged TDVP2
#      reference at dt 0.005 / 0.0025 and chi 512 (the N = 32 reference's dt 0.01 / 0.005 estimate,
#      9.6e-7, left only BUG1 resolved). Submitted alone: --array=9 --mem=8G (chi 512 at N = 64 is
#      ~0.5G of state + environments; N = 32 / chi 256 peaked at 1.3G; over-requested once)
# Compliance (re-read before submission): (1) cluster; (2) test runs = pf2order (class), pp1smoke
# (XXZ converged reference, L = 18); (3) 7 days; (4) 3G: pf2order / pf2abl MaxRSS 1.15-1.18G, maxdim
# 512 at N = 64 adds ~0.5G of tensors; re-sized from the first finished task. Task 7 (N = 16 sector ED,
# dense 12870^2 Float64 = 1.3G, eigen copy + vectors + dsyevr workspace ~5G) OOM'd at 3.5G in 18368259_7
# -> resubmitted alone with --array=7 --mem=8G; (5) -c 1, -t 1; (6) small;
# (7) 1 node; (8) $SCRATCH paper-v1; (9) seffx + oom + EXIT greps per task.
# 12-03 USER RERUN (paper-v2, tree 4afeebf + missfix): timed comparisons are BUG1/2 vs two-site TDVP (same
# integration order); BUG3/4 only show the order scaling (accuracy jobs). Krylov recurrence per problem:
# XX Lanczos, heat Arnoldi, GP Arnoldi (ranked, residual-integral stop; paper/common/bug_options.jl).
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/env.sh
banner; cd $NEW; J="julia -t 1 --startup-file=no --project=."
task=$SLURM_ARRAY_TASK_ID; O=$D/fig3acc/task$task; mkdir -p $O; fail=0
run() {   # label, then ENV assignments; runs xx_dynamics into $O/<label>
    local label=$1; shift; local s=$(date +%s)
    env PX_OUT=$O/$label "$@" /usr/bin/time -v -o $O/rss_$label.txt timeout -k 60 518400 $J paper/qmb/xx_dynamics.jl > $O/log_$label.txt 2>&1; local rc=$?
    echo "EXIT-$label=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_$label.txt)K"; grep -E "^ARM|^REFERENCE|WARMUP-FAILED" $O/log_$label.txt | cut -c1-140
    [ $rc -eq 0 ] || { fail=1; tail -30 $O/log_$label.txt; }
}
common="PX_STATE=dw PX_SYMMETRY=U1 PX_TOL_BASIS=1e-6 PX_TOL_TRUNC=1e-8 PX_TOL_ROOT=1e-12 PX_TDVP_CONV=1e-12"
case $task in
0) run ceilings $common PX_L=64 PX_T=5 PX_OBS=0.5 PX_HS=0.1 PX_METHODS=bug1,bug2,tdvp2 PX_MAXDIM=32,64,128,256,512 ;;
1) run caps $common PX_L=64 PX_T=5 PX_OBS=0.4 PX_HS=0.2,0.1 PX_METHODS=bug1,bug2,bug3,bug4 PX_VARIANTS=default,relaxed_cap ;;
2) for tol in 1e-3 1e-4 1e-5 1e-6 1e-7 1e-8 1e-9; do
       run basis$tol PX_STATE=dw PX_SYMMETRY=U1 PX_TOL_BASIS=$tol PX_TOL_TRUNC=1e-12 PX_TOL_ROOT=1e-13 PX_L=32 PX_T=5 PX_OBS=0.5 PX_HS=0.1 PX_METHODS=bug1,bug2
   done ;;
3) for tol in 1e-4 1e-6 1e-8 1e-10 1e-12; do
       run trunc$tol PX_STATE=dw PX_SYMMETRY=U1 PX_TOL_BASIS=1e-9 PX_TOL_TRUNC=$tol PX_TOL_ROOT=1e-13 PX_TDVP_TRUNC=$tol PX_L=32 PX_T=5 PX_OBS=0.5 PX_HS=0.1 PX_METHODS=bug1,bug2,tdvp2
   done ;;
4) for symmetry in U1 none; do
       run symmetry_$symmetry PX_STATE=dw PX_SYMMETRY=$symmetry PX_TOL_BASIS=1e-8 PX_TOL_TRUNC=1e-10 PX_TOL_ROOT=1e-13 PX_L=12 PX_T=2 PX_OBS=0.4 PX_HS=0.1,0.05 PX_METHODS=bug1,bug2,bug3,bug4,tdvp2
   done ;;
5) run seeds $common PX_L=32 PX_T=5 PX_OBS=0.5 PX_HS=0.1 PX_METHODS=bug1,bug2 PX_SEEDS=1,2,3,4,5 PX_VARIANTS=default ;;
6|7) length=$([ $task -eq 6 ] && echo 12 || echo 16)
   for delta in 0.5 1 2; do for tier in A B; do
       [ $tier = A ] && tols="PX_TOL_BASIS=1e-6 PX_TOL_TRUNC=1e-8 PX_TOL_ROOT=1e-12" || tols="PX_TOL_BASIS=1e-8 PX_TOL_TRUNC=1e-10 PX_TOL_ROOT=1e-13"
       run xxz_D${delta}_L${length}_$tier $tols PX_STATE=dw PX_SYMMETRY=U1 PX_DELTA=$delta PX_L=$length PX_T=2 PX_OBS=0.4 PX_HS=0.2,0.1,0.05,0.025,0.0125,0.00625 PX_METHODS=bug1,bug2,bug3,bug4,tdvp2 PX_TOL_SCALING=order PX_MAXDIM=256 PX_TDVP_CONV=1e-12
   done; done ;;
8) run xxz_D1_L32 $common PX_DELTA=1 PX_L=32 PX_T=5 PX_OBS=0.2 PX_HS=0.2,0.1,0.05,0.025 PX_METHODS=bug1,bug2,bug3,bug4,tdvp2 PX_REF_DT=0.01 PX_REF_MAXDIM=256 ;;
9) run xxz_D1_L64 $common PX_DELTA=1 PX_L=64 PX_T=5 PX_OBS=0.2 PX_HS=0.2,0.1,0.05,0.025 PX_METHODS=bug1,bug2,bug3,bug4,tdvp2 PX_REF_DT=0.005 PX_REF_MAXDIM=512 ;;
esac
echo "EXIT-pf3acc_$task=$fail"; echo ALL-DONE; exit $fail
