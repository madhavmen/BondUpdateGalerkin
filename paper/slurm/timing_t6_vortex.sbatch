#!/bin/bash
#SBATCH --job-name=pf7
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-12
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf7_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf7_%A_%a.err
# FIG 7(a,c,d) (plan §6.3-6.4): moving-paddle vortex shedding, box 64, the fixture's paddle (height 10,
# speed 1.5, stop 64 / 4.5 = 14.2, ramp-down to 16.2), T = 24 (past the ramp-down: post-drive decay),
# observations every 2, relaxed start shared by EVERY task of a grid (one cache, relaxation rank cap
# 128, so the maxdim scan and every gamma start from the same field). Warmed, ONE timing task at a time
# (%1, chained afterany), x86-64-v4, -t 1; accuracy against the RK4 reference (dt 1e-3) and the
# integrated grand-canonical balance ledger from the same runs.
#   0-8   2^7 x 2^7, gamma = 0 / 0.005 / 0.01 / 0.025 / 0.05 / 0.1 / 0.2 / 0.5 / 1 (damping crossover)
#   9-11  2^8 x 2^8 (the fixture's grid), gamma = 0 / 0.1 / 1
#   12    2^8, gamma = 0.1, maxdim 64 / 256 / 512 (128 is task 10): BUG 2 / 4 and TDVP2 midpoint
#   13-15 2^9 x 2^9, gamma = 0 / 0.1 / 1;  16-18 2^10 x 2^10, gamma = 0 / 0.1 / 1 (USER 12-02 larger sizes;
#         h = 0.2 / 0.1 / 0.05; RK4 reference dt 1e-3 at 2^9, 5e-4 at 2^10: the FD kinetic edge 4/dx^2 =
#         1024 there puts |lambda dt| at 1.45 for gamma = 1 at 1e-3, inside RK4's ~2.8 but with little
#         accuracy margin on the stiff modes). Submitted in two waves per grid (13, 16 build the start
#         caches), --mem 8G (2^9) / 16G (2^10): unmeasured (pf7val 2^6 peaked at 1.7G; a 2^10 complex
#         field is 16 MB, the CN-GMRES Krylov basis and the reference snapshots dominate), over-requested once.
# Methods: BUG 2-4, BUG2 frozen density (§6.1), TDVP2 midpoint (consistent) / lagged (ablation), split-dissipation TDVP, full-grid
# Strang split step and CN Newton-GMRES (the scalable nonlinear implicit baseline), h = 0.2 / 0.1 / 0.05
# (2^8 adds 0.025). SCOPE: 9 gammas x 2 grids x every method x the full ladder is months of serial
# timing; this is the plan's crossover at 2^7 with the 2^8 grid at three gammas. A refinement around
# the measured crossing is a follow-up submission (plan: "refine near crossing").
# Compliance (re-read 12-01 from git HEAD:cluster_compliance.md): (1) cluster, timing; (2) test runs =
# pp1smoke shedding (2^5) and pf7val (2^5 / 2^6, every method) -- submitted only after pf7val's seffx;
# (3) 7 days; (4) 4G: pp1smoke shedding 1.57G at 2^5, re-sized from pf7val (2^6) before submission;
# (5) -c 1, -t 1; (6) small; (7) 1 node; (8) $SCRATCH paper-v1; (9) seffx + oom + EXIT greps per task.
# 12-01 USER "run them in parallel either way": submitted without %1 and before pf7val's seffx, in two waves --
# --array=0,9 first (builds the shared relaxed start of each grid), then --array=1-8,10-12 afterok:it, so
# every task still starts from the SAME cached field. Timing tasks now run CONCURRENTLY: method ratios
# inside a task are same-node; walls across tasks may carry node/contention spread (node in the banner).
# 12-02 USER: timing on th-cl-hua ONLY (27 identical Intel Xeon E5-2680 v4): constraint x86-64-v3 + every non-hua node of small excluded (scontrol update of the queued jobs; the v4 pool was Priority-blocked).
# 12-03 USER RERUN (paper-v2, tree 4afeebf + missfix): timed comparisons are BUG1/2 vs two-site TDVP (same
# integration order); BUG3/4 only show the order scaling (accuracy jobs). Krylov recurrence per problem:
# XX Lanczos, heat Arnoldi, GP Arnoldi (ranked, residual-integral stop; paper/common/bug_options.jl).
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/env.sh
banner; cd $NEW; JF="env JULIA_LOAD_PATH=@:$PAPERENV:@stdlib julia -t 1 --startup-file=no --project=."
task=$SLURM_ARRAY_TASK_ID; CACHE=$D/timing/fig7/start_cache; fail=0
methods=bug2,bug2_frozen,tdvp2_mid,tdvp2_lagged,split_tdvp,split_step,cn_newton_gmres
gammas=(0 0.005 0.01 0.025 0.05 0.1 0.2 0.5 1); large_gammas=(0 0.1 1)
run() {   # label, bits, gamma, maxdim, methods, step sizes[, reference step]
    local label=$1 bits=$2 gamma=$3 maxdim=$4 arms=$5 steps=$6 reference_step=${7:-1e-3}; local O=$D/timing/fig7/$label; mkdir -p $O; local s=$(date +%s)
    env PW_OUT=$O PW_START_CACHE=$CACHE PW_RELAX_MAXDIM=128 PW_BITS=$bits PW_BOX=64 PW_GAMMAS=$gamma PW_T=24 PW_OBS=2 \
        PW_HS=$steps PW_METHODS=$arms PW_MAXDIM=$maxdim PW_MAP_METHODS=bug2,tdvp2_mid,split_step PW_MAP_H=0.1 PW_REF_DT=$reference_step \
        /usr/bin/time -v -o $O/rss.txt timeout -k 60 518400 $JF paper/qtts/vortex_shedding.jl > $O/log.txt 2>&1; local rc=$?
    echo "EXIT-$label=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss.txt)K"
    grep -E "^ARM|^REFERENCE|WARMUP-FAILED|DONE$" $O/log.txt | cut -c1-150 | tail -40; [ $rc -eq 0 ] || { fail=1; tail -30 $O/log.txt; }
}
if [ $task -le 8 ]; then
    run N128_gamma${gammas[$task]} 7 ${gammas[$task]} 128 $methods 0.2,0.1,0.05
elif [ $task -le 11 ]; then
    gamma=${large_gammas[$((task - 9))]}; run N256_gamma$gamma 8 $gamma 128 $methods 0.2,0.1,0.05,0.025
elif [ $task -eq 12 ]; then
    for maxdim in 64 256 512; do run N256_gamma0.1_chi$maxdim 8 0.1 $maxdim bug2,tdvp2_mid 0.1,0.05; done
else
    # 13-15: 2^9, 16-18: 2^10, gamma = 0 / 0.1 / 1 (plan §6.3 production "512^2, 1024^2 where affordable")
    bits=$((9 + (task - 13) / 3)); gamma=${large_gammas[$(((task - 13) % 3))]}
    reference_step=$([ $bits -ge 10 ] && echo 5e-4 || echo 1e-3)
    run N$((2**bits))_gamma$gamma $bits $gamma 128 $methods 0.2,0.1,0.05 $reference_step
fi
echo "EXIT-pf7_$task=$fail"; echo ALL-DONE; exit $fail
