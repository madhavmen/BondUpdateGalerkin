#!/bin/bash
#SBATCH --job-name=pf2wp
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-4%1
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf2wp_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf2wp_%A_%a.err
# FIG 2(b,c) and FIG 3 TIMING (plan §4.1, §4.3, §7): XX / XXZ work-precision and rank-precision, BUG 1-4
# against TDVP2, warmed, ONE timing task at a time (%1, chained afterany), x86-64-v4, -t 1.
# Tolerance tiers (each BUG arm at all three, TDVP2 truncation matched per tier, conv 1e-12):
#   A  tol_basis 1e-4 / tol_trunc 1e-6 / root 1e-12     B  1e-6 / 1e-8 / 1e-12     C  1e-8 / 1e-10 / 1e-13
#   0  XX DW N = 32,  T = 5,  h = 0.5 ... 0.03125, tiers A-C; tier B with seeds 1-3 (randomised CBE spread)
#   1  XX DW N = 64,  T = 5,  same ladder and tiers
#   2  XX DW N = 128, T = 5,  same ladder, tiers A-B (C exceeds maxdim 256 at this N)
#   3  XX DW N = 64,  T = 10 (longer light cone, larger ranks), tiers A-B
#   4  XXZ DW N = 32, Delta = 0.5 / 1 / 2, T = 5, h = 0.2 ... 0.025, tier B, against the converged TDVP2
#      reference (dt 0.01, maxdim 256; its error estimate recorded per run)
# Exact references: XX by free fermions at every N; XXZ above the sector limit by the converged TDVP2.
# Compliance (re-read 12-01 from git HEAD:cluster_compliance.md): (1) cluster, timing; (2) test runs =
# pf2order (L 12/16 class), pp1smoke xxz_converged (L = 18), pf3acc ceilings when finished; (3) 7 days;
# (4) 4G: pf2order MaxRSS 1.16-1.18G at L <= 16; N = 128 at maxdim 256 holds 128 x 2 x 256^2 complex =
# 268 MB of state plus environments x ~3 -> 4G; (5) -c 1, -t 1; (6) small; (7) 1 node; (8) $SCRATCH
# paper-v1; (9) seffx + oom + EXIT greps per task.
# 12-01 FIX (resubmitted): the XXZ task's PX_OBS 0.5 -> 1 (0.5 is not a multiple of h = 0.2; xx_dynamics.jl refuses it).
# 12-02 USER: timing on th-cl-hua ONLY (27 identical Intel Xeon E5-2680 v4): constraint x86-64-v3 + every non-hua node of small excluded (scontrol update of the queued jobs; the v4 pool was Priority-blocked).
# 12-03 USER RERUN (paper-v2, tree 4afeebf + missfix): timed comparisons are BUG1/2 vs two-site TDVP (same
# integration order); BUG3/4 only show the order scaling (accuracy jobs). Krylov recurrence per problem:
# XX Lanczos, heat Arnoldi, GP Arnoldi (ranked, residual-integral stop; paper/common/bug_options.jl).
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/env.sh
banner; cd $NEW; J="julia -t 1 --startup-file=no --project=."
task=$SLURM_ARRAY_TASK_ID; O=$D/timing/fig2wp/task$task; mkdir -p $O; fail=0
run() {   # label, then ENV assignments; xx_dynamics into $O/<label>
    local label=$1; shift; local s=$(date +%s)
    env PX_OUT=$O/$label "$@" /usr/bin/time -v -o $O/rss_$label.txt timeout -k 60 518400 $J paper/qmb/xx_dynamics.jl > $O/log_$label.txt 2>&1; local rc=$?
    echo "EXIT-$label=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_$label.txt)K"; grep -E "^ARM|^REFERENCE|WARMUP-FAILED" $O/log_$label.txt | cut -c1-150
    [ $rc -eq 0 ] || { fail=1; tail -30 $O/log_$label.txt; }
}
tier() {  # tier letter -> its tolerance assignments
    case $1 in
    A) echo "PX_TOL_BASIS=1e-4 PX_TOL_TRUNC=1e-6 PX_TDVP_TRUNC=1e-6 PX_TOL_ROOT=1e-12" ;;
    B) echo "PX_TOL_BASIS=1e-6 PX_TOL_TRUNC=1e-8 PX_TDVP_TRUNC=1e-8 PX_TOL_ROOT=1e-12" ;;
    C) echo "PX_TOL_BASIS=1e-8 PX_TOL_TRUNC=1e-10 PX_TDVP_TRUNC=1e-10 PX_TOL_ROOT=1e-13" ;;
    esac
}
ladder=0.5,0.25,0.125,0.0625,0.03125,0.015625
common="PX_STATE=dw PX_SYMMETRY=U1 PX_METHODS=bug1,bug2,tdvp2 PX_TDVP_CONV=1e-12 PX_MAXDIM=256"
case $task in
0) for t in A B C; do seeds=1; [ $t = B ] && seeds=1,2,3
       run xx_N32_T5_$t $common $(tier $t) PX_L=32 PX_T=5 PX_OBS=0.5 PX_HS=$ladder PX_SEEDS=$seeds; done ;;
1) for t in A B C; do run xx_N64_T5_$t $common $(tier $t) PX_L=64 PX_T=5 PX_OBS=0.5 PX_HS=$ladder; done ;;
2) for t in A B; do run xx_N128_T5_$t $common $(tier $t) PX_L=128 PX_T=5 PX_OBS=0.5 PX_HS=$ladder; done ;;
3) for t in A B; do run xx_N64_T10_$t $common $(tier $t) PX_L=64 PX_T=10 PX_OBS=0.5 PX_HS=$ladder; done ;;
4) for delta in 0.5 1 2; do
       run xxz_D${delta}_N32 $common $(tier B) PX_DELTA=$delta PX_L=32 PX_T=5 PX_OBS=1 PX_HS=0.2,0.1,0.05,0.025 PX_REF_DT=0.01 PX_REF_MAXDIM=256
   done ;;
esac
echo "EXIT-pf2wp_$task=$fail"; echo ALL-DONE; exit $fail
