#!/bin/bash
#SBATCH --job-name=pf6
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-3%1
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf6_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf6_%A_%a.err
# FIG 6 (plan §6.2): the conservative traveling bright soliton (gamma = 0, g = -1, a = v = 1, x0 = -8,
# box [-32, 32), y-uniform 2^2 embedding: a quasi-1D sanity test), T = 16, Nx = 256 / 512 / 1024 / 2048
# (task 0-3; the spatial / continuum error against the analytic soliton per Nx), h = 0.2 ... 0.00625;
# temporal error against an RK4 reference of the SAME semidiscrete problem (dt 1e-4). Methods: BUG 2-4, BUG2 with
# the density frozen at t_n (§6.1 ablation),
# consistent TDVP2 (midpoint, CF4), lagged-density TDVP2 (ablation), full-grid Strang and Yoshida split
# step, CN Newton (sparse LU) and CN Newton-GMRES; mass / energy / momentum / centre / peak / width /
# phase observables per snapshot (gpe_soliton.jl). Warmed, ONE timing task at a time (%1, chained
# afterany), x86-64-v4, -t 1. Accuracy and timing from the same runs.
# Compliance (re-read 12-01 from git HEAD:cluster_compliance.md): (1) cluster, timing; (2) test runs =
# pp0b / pp0c / pp1smoke soliton_methods (Nx = 128-256, every method); (3) 7 days; (4) 3G: pp1smoke
# soliton MaxRSS 1.34G, pp0c 1.2-1.6G; Nx = 2048 x 4 fields are 8192 points (negligible); (5) -c 1,
# -t 1; (6) small; (7) 1 node; (8) $SCRATCH paper-v1; (9) seffx + oom + EXIT greps per task.
# 12-02 USER: timing on th-cl-hua ONLY (27 identical Intel Xeon E5-2680 v4): constraint x86-64-v3 + every non-hua node of small excluded (scontrol update of the queued jobs; the v4 pool was Priority-blocked).
# 12-03 USER RERUN (paper-v2, tree 4afeebf + missfix): timed comparisons are BUG1/2 vs two-site TDVP (same
# integration order); BUG3/4 only show the order scaling (accuracy jobs). Krylov recurrence per problem:
# XX Lanczos, heat Arnoldi, GP Arnoldi (ranked, residual-integral stop; paper/common/bug_options.jl).
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/env.sh
banner; cd $NEW; JF="env JULIA_LOAD_PATH=@:$PAPERENV:@stdlib julia -t 1 --startup-file=no --project=."
bits=$((8 + SLURM_ARRAY_TASK_ID)); O=$D/timing/fig6/Nx$((2**bits)); mkdir -p $O
s=$(date +%s)
env PS_OUT=$O PS_BITS_X=$bits PS_BITS_Y=2 PS_T=16 PS_OBS=2 PS_HS=0.2,0.1,0.05,0.025,0.0125,0.00625 PS_REF_DT=1e-4 \
    PS_METHODS=bug2,bug2_frozen,tdvp2_mid,tdvp2_lagged,split_step,cn_newton,cn_newton_gmres \
    PS_TOL_BASIS=1e-8 PS_TOL_TRUNC=1e-10 PS_TOL_STAGE=1e-11 PS_TDVP_TRUNC=1e-10 PS_TDVP_KRYLOV=1e-12 PS_MAXDIM=128 \
    /usr/bin/time -v -o $O/rss.txt timeout -k 60 518400 $JF paper/qtts/gpe_soliton.jl > $O/log.txt 2>&1; rc=$?
echo "EXIT-pf6_Nx$((2**bits))=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss.txt)K"
grep -E "^ARM|^REFERENCE|WARMUP-FAILED|DONE$" $O/log.txt | cut -c1-150 | tail -80; [ $rc -eq 0 ] || tail -30 $O/log.txt
echo ALL-DONE; exit $rc
