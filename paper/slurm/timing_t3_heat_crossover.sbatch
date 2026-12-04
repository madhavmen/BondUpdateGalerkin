#!/bin/bash
#SBATCH --job-name=pf45
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-17%1
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf45_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf45_%A_%a.err
# FIG 4(c,d) and FIG 5(a) TIMING (plan §5.1 dissipation scan, §5.2 item 4, §5.3): the 2D heat equation,
# T = 1, multiscale start, N = 64 / 128 / 256 x nu = 0 (identity sanity only) / 1e-4 / 1e-3 / 1e-2 / 0.1 / 1
# (task = 6 x grid index + nu index), warmed, ONE timing task at a time (%1, chained afterany),
# x86-64-v4, -t 1. BUG p = 1-4 at h = 0.5 ... 2^-8, TDVP2 at the same ladder, extended to 2^-13 for
# nu >= 1e-2 (Lambda h down to ~16 at N = 256, nu = 1) so both have successful points; tolerances
# tol_basis 1e-8 / tol_trunc 1e-10 (order-scaled by qtt_bug_step!), TDVP2 truncation / local
# exponential 1e-12 (pf4ordc's settings); every classical CN realisation (exact FFT, CN FFT / sparse /
# CG / dense <= 4096 unknowns, backward Euler, Radau IIA) at the BUG ladder. h_max at a target error,
# matched-error speedups and the crossover band are read from these tables (analysis/), with the
# observed backward amplification in heat2d's steps.csv.
# Compliance (re-read 12-01 from git HEAD:cluster_compliance.md): (1) cluster, timing; (2) test runs =
# pf4order (N <= 128) / pf4ordc (N = 256, 512); (3) 7 days; (4) 3G: pf4ordc MaxRSS 1.86G (QTT, N = 256)
# / 1.30G (classical); (5) -c 1, -t 1; (6) small; (7) 1 node; (8) $SCRATCH paper-v1; (9) seffx + oom +
# EXIT greps per task.
# 12-01 FIX (resubmitted): PH_OBS / PC_OBS 0.25 -> 0.5 (0.25 is not a multiple of h = 0.5; heat2d.jl refuses it).
# 12-02 USER: timing on th-cl-hua ONLY (27 identical Intel Xeon E5-2680 v4): constraint x86-64-v3 + every non-hua node of small excluded (scontrol update of the queued jobs; the v4 pool was Priority-blocked).
# 12-03 USER RERUN (paper-v2, tree 4afeebf + missfix): timed comparisons are BUG1/2 vs two-site TDVP (same
# integration order); BUG3/4 only show the order scaling (accuracy jobs). Krylov recurrence per problem:
# XX Lanczos, heat Arnoldi, GP Arnoldi (ranked, residual-integral stop; paper/common/bug_options.jl).
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/env.sh
banner; cd $NEW; J="julia -t 1 --startup-file=no --project=."
# 12-03 USER (heat): BUG steps h = 0.5 / 0.25 / 0.2 / 0.1 only, TDVP2 at the same h and down its ladder
# (matched error where it is unstable at large h); BUG tolerances FIXED in h (PH_TOL_SCALING=fixed) like
# TDVP2's; default chain candidates (USER chose 'Fixed tolerances only'); OBS 1 so that h = 0.2 fits.
# 12-03 USER: + nu = 10 and N = 512 (task = 7 x grid index + nu index, 28 tasks)
grids=(6 7 8 9); nus=(0 1e-4 1e-3 1e-2 0.1 1 10)
bits=${grids[$((SLURM_ARRAY_TASK_ID / 7))]}; nu=${nus[$((SLURM_ARRAY_TASK_ID % 7))]}
O=$D/timing/fig45/N$((2**bits))_nu$nu; mkdir -p $O; fail=0
BUG_HS=0.5,0.25,0.2,0.1
TDVP_HS=$BUG_HS,0.05,0.025,0.0125,0.00625,0.003125
case $nu in 1e-2|0.1|1|10) TDVP_HS=$TDVP_HS,0.0015625,0.00078125,0.000390625,0.0001953125 ;; esac
CLASSICAL_HS=$TDVP_HS
[ $nu = 0 ] && { BUG_HS=0.5,0.25; TDVP_HS=0.5,0.25; CLASSICAL_HS=0.5,0.25; }     # the identity: a sanity row, not a scan
s=$(date +%s)
env PH_OUT=$O/qtt PH_BITS=$bits PH_NUS=$nu PH_INIT=multiscale PH_T=1 PH_OBS=1 PH_TOL_SCALING=fixed PH_HS=$BUG_HS PH_TDVP_HS=$TDVP_HS \
    PH_METHODS=bug1,bug2,tdvp2 PH_TOL_BASIS=1e-8 PH_TOL_TRUNC=1e-10 PH_TDVP_TRUNC=1e-12 PH_TDVP_KRYLOV=1e-12 \
    PH_MAXDIM=128 /usr/bin/time -v -o $O/rss_qtt.txt timeout -k 60 518400 $J paper/qtts/heat2d.jl > $O/log_qtt.txt 2>&1; rc=$?
echo "EXIT-qtt=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_qtt.txt)K"; grep -E "^GRID|^ARM|^WARMUP" $O/log_qtt.txt | cut -c1-150
[ $rc -eq 0 ] || { fail=1; tail -30 $O/log_qtt.txt; }
s=$(date +%s)
env JULIA_LOAD_PATH="@:$PAPERENV:@stdlib" PC_OUT=$O/classical PC_BITS=$bits PC_NUS=$nu PC_INIT=multiscale PC_T=1 \
    PC_OBS=1 PC_HS=$CLASSICAL_HS /usr/bin/time -v -o $O/rss_classical.txt timeout -k 60 86400 $J paper/classical/heat_classical.jl > $O/log_classical.txt 2>&1; rc=$?
echo "EXIT-classical=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_classical.txt)K"; grep -E "^ARM" $O/log_classical.txt | cut -c1-150
[ $rc -eq 0 ] || { fail=1; tail -30 $O/log_classical.txt; }
echo "EXIT-pf45_$SLURM_ARRAY_TASK_ID=$fail"; echo ALL-DONE; exit $fail
