#!/bin/bash
#SBATCH --job-name=pf7val
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-2
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf7val_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf7val_%A_%a.err
# FIG 7(b) small-grid nonlinear order validation (plan §6.3 "32^2, 64^2 with reference refinement"),
# ACCURACY ONLY. Box 16 (healing length 1 at g = mu = 1: dx = 0.5 at 2^5 marginal, 0.25 at 2^6
# resolved; paddle width 1, edge 0.5), relaxed start (imaginary time 2, shared by every gamma of a
# task: one process, one cached start), T = 6 (paddle stop 16 / 4.5 = 3.56, ramp-down to 5.56: the
# clean order fit uses t <= 3 before the switching, the t = 6 snapshot is post-drive), h = 0.2 ...
# 0.0125, RK4 reference dt 1e-3 with its half-step check, integrated energy-balance ledgers.
#   0  2^5 x 2^5, gamma 0.1 / 1        1  2^6 x 2^6, gamma 0.1 / 1
#   2  2^6 x 2^6, gamma 0 (conservative under driving) plus the 4th-order Yoshida split step, which
#      is excluded from the damped tasks (its negative substeps amplify damped modes by exp(|c| h gamma k^2))
# Methods: BUG 2-4, BUG2 frozen density (§6.1 ablation), TDVP2 lagged / midpoint / CF4, split-dissipation TDVP, Strang split step, CN
# Newton (sparse LU) and CN Newton-GMRES.
# Compliance (re-read 12-01 from git HEAD:cluster_compliance.md): (1) cluster; (2) test run = pp1smoke
# shedding (2^5, T = 1, every method class); (3) 7 days; (4) 4G: pp1smoke shedding MaxRSS 1.57G at 2^5;
# 2^6 quadruples the dense fields and the CN sparse LU (8192 real unknowns) -> over-requested once,
# re-sized from this job's seffx; (5) -c 1, -t 1; (6) small, 3 tasks; (7) 1 node; (8) $SCRATCH
# paper-v1; (9) seffx + oom + EXIT greps per task.
# 12-01 FIX: PW_OBS 0.5 -> 1 (18368346 failed in 25-38 s on every task: 0.5 is not a multiple of h = 0.2).
# 12-03 USER RERUN (paper-v2, tree 4afeebf + missfix): timed comparisons are BUG1/2 vs two-site TDVP (same
# integration order); BUG3/4 only show the order scaling (accuracy jobs). Krylov recurrence per problem:
# XX Lanczos, heat Arnoldi, GP Arnoldi (ranked, residual-integral stop; paper/common/bug_options.jl).
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/env.sh
JF="env JULIA_LOAD_PATH=@:$PAPERENV:@stdlib julia -t 1 --startup-file=no --project=."
methods=bug2,bug3,bug4,bug2_frozen,tdvp2_lagged,tdvp2_mid,tdvp2_cf4,split_tdvp,split_step,cn_newton,cn_newton_gmres
cases=("5 0.1,1 $methods" "6 0.1,1 $methods" "6 0 $methods,split_step4")
set -- ${cases[$SLURM_ARRAY_TASK_ID]}; bits=$1; gammas=$2; task_methods=$3
O=$D/fig7val/N$((2**bits))_gamma$gammas; mkdir -p $O; banner; cd $NEW
s=$(date +%s)
env PW_OUT=$O PW_BITS=$bits PW_BOX=16 PW_GAMMAS=$gammas PW_T=6 PW_OBS=1 PW_HS=0.2,0.1,0.05,0.025,0.0125 \
    PW_METHODS=$task_methods PW_MAP_METHODS=bug2,tdvp2_mid,split_step PW_MAP_H=0.05 PW_RELAX=2 PW_REF_DT=1e-3 \
    /usr/bin/time -v -o $O/rss.txt timeout -k 60 518400 $JF paper/qtts/vortex_shedding.jl > $O/log.txt 2>&1; rc=$?
echo "EXIT-pf7val_$SLURM_ARRAY_TASK_ID=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss.txt)K"
grep -E "^ARM|^REFERENCE|WARMUP-FAILED|DONE$" $O/log.txt | cut -c1-160 | tail -60; [ $rc -eq 0 ] || tail -30 $O/log.txt
echo ALL-DONE; exit $rc
