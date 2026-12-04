#!/bin/bash
#SBATCH --job-name=pf4amp
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-2
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf4amp_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf4amp_%A_%a.err
# FIG 4(b) and plan §5.2 items 1-3, ACCURACY ONLY: TDVP2's backward-stage amplification on the 2D heat
# equation, per task one grid N = 64 / 128 / 256 (bits 6 / 7 / 8), nu = 1e-3 / 1e-2 / 0.1 / 1, Lambda h =
# 0.5 ... 500, start times t0 = 0 (multiscale field) and 0.05 (smoothed): the operator amplification
# exp(h lambda_max(-F_1) / 2) (dense up to 1500 unknowns, else a Lanczos Ritz ESTIMATE, flagged), the
# observed vector amplification and the envelope exp(h Lambda / 2); the perturbation test (3 seeds,
# eps = 1e-6) through one TDVP2 step, one BUG2 step and the exact propagator at N <= 128 (bits <= 7).
# Item 4 (h_max, step counts at fixed error) is read from the heat2d runs (pf4ordc, pf45).
# Compliance (re-read 12-01 from git HEAD:cluster_compliance.md): (1) cluster; (2) test runs = pp1smoke
# (bits 5) + pp1fix (the perturbation test after the _projection_miss patch); (3) 7 days; (4) 3G:
# pp1smoke amplification MaxRSS 1.10G; bits 8 adds dense local matrices <= 1500^2 complex = 36 MB and
# a 2^16 dense field for the exact propagator; (5) -c 1, -t 1; (6) small, 3 tasks; (7) 1 node;
# (8) $SCRATCH paper-v1; (9) seffx + oom + EXIT greps per task.
# 12-02 FIX: tasks 0/1 (N = 64 / 128) died at Lambda h = 500 in 18368245 (the diagnostic TDVP2 half-sweep's
# state overflowed -> NaN in exp); heat_amplification.jl now rescales the centre after each backward substep
# (exact for the linear heat flow) and records an overflowing perturbation step as Inf. Resubmitted --array=0,1.
# 12-03 USER RERUN (paper-v2, tree 4afeebf + missfix): timed comparisons are BUG1/2 vs two-site TDVP (same
# integration order); BUG3/4 only show the order scaling (accuracy jobs). Krylov recurrence per problem:
# XX Lanczos, heat Arnoldi, GP Arnoldi (ranked, residual-integral stop; paper/common/bug_options.jl).
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/env.sh
bits=$((6 + SLURM_ARRAY_TASK_ID)); O=$D/fig4b/N$((2**bits)); mkdir -p $O; banner; cd $NEW
J="julia -t 1 --startup-file=no --project=."
s=$(date +%s)
env PA_OUT=$O PA_BITS=$bits PA_NUS=0.001,0.01,0.1,1 PA_LAMBDA_H=0.5,1,2,5,10,20,50,100,200,500 PA_TIMES=0,0.05 \
    PA_SEEDS=3 PA_PERTURB_MAXBITS=7 /usr/bin/time -v -o $O/rss.txt timeout -k 60 518400 $J paper/qtts/heat_amplification.jl > $O/log.txt 2>&1; rc=$?
echo "EXIT-pf4amp_N$((2**bits))=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss.txt)K"
grep -E "^STAGES|DONE$" $O/log.txt | tail -12; [ $rc -eq 0 ] || tail -30 $O/log.txt
echo ALL-DONE; exit $rc
