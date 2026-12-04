#!/bin/bash
#SBATCH --job-name=pf5grid
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-4%1
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf5grid_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf5grid_%A_%a.err
# FIG 5(b,c) TIMING (plan §5.1 grid scaling, §5.3): wall time and peak memory versus M = N^2 at a fixed
# target error, 2D heat nu = 0.01, T = 1, multiscale start (the same physical field at every N; its
# QTT fit error recorded), N = 2^(5 + task): tasks 0-4 = N 32 ... 512 at 4G, and tasks 5-6 = N 1024 /
# 2048 submitted SEPARATELY with `sbatch --array=5-6%1 --mem=32G` (unmeasured: a 4M-unknown sparse LU
# is ~10 GB of fill; over-requested once, re-sized from its seffx). Warmed, ONE timing task at a time
# (%1, chained afterany), x86-64-v4, -t 1. BUG 2 / 4 at h = 0.1 ... 0.0125 and TDVP2 at h = 0.1 ...
# 2^-12 (Lambda = 8 nu / dx^2 grows 4x per level); the error-vs-wall curves are interpolated to the
# target error in analysis/. Classical: every realisation, ONE PROCESS PER METHOD from N = 1024 so a
# resource failure (dense CN refuses M > 4096 itself; a sparse LU or Radau OOM) is recorded for that
# method only and the others are still measured. QTT walls are reported with and without the dense
# output reconstruction (heat2d's t_output).
# Compliance (re-read 12-01 from git HEAD:cluster_compliance.md): (1) cluster, timing; (2) test runs =
# pf4order / pf4ordc (N <= 512, same drivers); (3) 7 days; (4) 4G for N <= 512 (pf4ordc N = 512 to be
# read before submission), 32G for N >= 1024 (above); (5) -c 1, -t 1; (6) small; (7) 1 node;
# (8) $SCRATCH paper-v1; (9) seffx + oom + EXIT greps per task.
# 12-02 USER larger sizes (plan §5.1 "then larger powers of two if affordable"): tasks 7 / 8 = N 4096 /
# 8192 (16.8M / 67M points), submitted as `--array=7 --mem=32G` and `--array=8 --mem=64G` (unmeasured,
# over-requested once: a dense complex field is 0.27 / 1.07 GB, the exact reference and the QTT output
# reconstruction hold a few; sparse LU / Radau at these M are expected to exceed it and are recorded as
# that method's resource failure, one process per method).
# 12-01 FIX (resubmitted): PH_OBS / PC_OBS 0.25 -> 0.5 (0.25 is not a multiple of h = 0.1; heat2d.jl refuses it).
# 12-02 USER: timing on th-cl-hua ONLY (27 identical Intel Xeon E5-2680 v4): constraint x86-64-v3 + every non-hua node of small excluded (scontrol update of the queued jobs; the v4 pool was Priority-blocked).
# 12-03 USER RERUN (paper-v2, tree 4afeebf + missfix): timed comparisons are BUG1/2 vs two-site TDVP (same
# integration order); BUG3/4 only show the order scaling (accuracy jobs). Krylov recurrence per problem:
# XX Lanczos, heat Arnoldi, GP Arnoldi (ranked, residual-integral stop; paper/common/bug_options.jl).
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/env.sh
banner; cd $NEW; J="julia -t 1 --startup-file=no --project=."
bits=$((5 + SLURM_ARRAY_TASK_ID)); O=$D/timing/fig5grid/N$((2**bits)); mkdir -p $O; fail=0
# 12-03 USER (heat): BUG steps h = 0.5 / 0.25 / 0.2 / 0.1 only, TDVP2 at the same h and down its ladder
# (matched error where it is unstable at large h); BUG tolerances FIXED in h (PH_TOL_SCALING=fixed) like
# TDVP2's; default chain candidates (USER chose 'Fixed tolerances only'); OBS 1 so that h = 0.2 fits.
# 12-04: PF5_PARTS (all | qtt | classical, default all) runs one part alone. N = 8192 (L = 26 sites) failed in
# the QTT setup (pf5grid 18419205_8: qtt_site_permutation refuses L > 24); heat_problem.jl now reshapes the
# grid field for the identity (grouped, lsb_first) ordering, and the QTT part is rerun alone with
# PF5_PARTS=qtt while that task's classical part finishes.
# 12-04 USER ("submit the larger memory requirements"; "we need to see a walltime advantage for going to
# larger N grids over the dense CN computation"): PF5_PARTS=dense runs dense CN alone with PC_DENSE_MAX = M,
# so N = 128 / 256 are measured instead of refused. heat_classical.jl keeps exactly two dense M x M matrices
# (2 x 2.1 GB at N = 128, 2 x 34 GB at N = 256); N = 512 (2 x 550 GB) stays a recorded memory failure.
# Submitted as `--array=1 --mem=8G` (N = 64 test: errors must equal the v2 cn_dense run), then
# `--array=2 --mem=12G` and `--array=3 --mem=90G` (unmeasured, over-requested once; one-thread dense LU of
# M = 65536 is ~2 h per step size, 10 step sizes -> PF5_CLASSICAL_TIMEOUT 6 days).
PARTS=${PF5_PARTS:-all}
CLASSICAL_TIMEOUT=${PF5_CLASSICAL_TIMEOUT:-172800}
BUG_HS=0.5,0.25,0.2,0.1
TDVP_HS=$BUG_HS,0.05,0.025,0.0125,0.00625,0.003125,0.0015625,0.00078125,0.000390625,0.0001953125
CLASSICAL_HS=$BUG_HS,0.05,0.025,0.0125,0.00625,0.003125,0.0015625
if [ $PARTS != classical ] && [ $PARTS != dense ]; then
s=$(date +%s)
env PH_OUT=$O/qtt PH_BITS=$bits PH_NUS=0.01 PH_INIT=multiscale PH_T=1 PH_OBS=1 PH_TOL_SCALING=fixed PH_HS=$BUG_HS PH_TDVP_HS=$TDVP_HS \
    PH_METHODS=bug1,bug2,tdvp2 PH_TOL_BASIS=1e-8 PH_TOL_TRUNC=1e-10 PH_TDVP_TRUNC=1e-12 PH_TDVP_KRYLOV=1e-12 PH_MAXDIM=128 \
    /usr/bin/time -v -o $O/rss_qtt.txt timeout -k 60 518400 $J paper/qtts/heat2d.jl > $O/log_qtt.txt 2>&1; rc=$?
echo "EXIT-qtt=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_qtt.txt)K"; grep -E "^GRID|^ARM|^WARMUP" $O/log_qtt.txt | cut -c1-150
[ $rc -eq 0 ] || { fail=1; tail -30 $O/log_qtt.txt; }
fi
classical() {   # label, PC_METHODS; one process
    local label=$1 methods=$2; local s=$(date +%s)
    env JULIA_LOAD_PATH="@:$PAPERENV:@stdlib" PC_OUT=$O/$label PC_BITS=$bits PC_NUS=0.01 PC_INIT=multiscale PC_T=1 PC_OBS=1 \
        PC_HS=$CLASSICAL_HS PC_METHODS=$methods /usr/bin/time -v -o $O/rss_$label.txt timeout -k 60 $CLASSICAL_TIMEOUT $J paper/classical/heat_classical.jl > $O/log_$label.txt 2>&1; local rc=$?
    echo "EXIT-$label=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_$label.txt)K"; grep -E "^ARM" $O/log_$label.txt | cut -c1-150
    # a classical resource failure is a recorded result (plan: mark resource failures), not a job failure
    [ $rc -eq 0 ] || { echo "CLASSICAL-RESOURCE-FAILURE $label rc=$rc"; tail -5 $O/log_$label.txt; }
}
if [ $PARTS = qtt ]; then
    :   # the classical part runs elsewhere (see PF5_PARTS above)
elif [ $PARTS = dense ]; then
    export PC_DENSE_MAX=$(( 4 ** bits ))   # M = N^2: no refusal at this grid
    classical classical_cn_dense cn_dense
elif [ $bits -lt 10 ]; then
    classical classical exact_fft,cn_fft,cn_sparse,cn_cg,cn_dense,be_sparse,radau5_sparse
else
    for method in exact_fft cn_fft cn_cg cn_sparse be_sparse radau5_sparse; do classical classical_$method $method; done
fi
echo "EXIT-pf5grid_N$((2**bits))=$fail"; echo ALL-DONE; exit $fail
