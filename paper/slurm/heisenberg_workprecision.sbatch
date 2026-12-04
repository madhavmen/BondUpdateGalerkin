#!/bin/bash
#SBATCH --job-name=pzwp
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-7
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v3/pzwp_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v3/pzwp_%A_%a.err
# HEISENBERG WORK-PRECISION (USER 12-03, the XX timing analogue): BUG1 / BUG2 against two-site TDVP (the
# same integration order; USER 12-03), SU(2) cut-and-join quench, h = 0.5 ... 0.015625, three tolerance
# tiers (A 1e-4 / 1e-6, B 1e-6 / 1e-8, C 1e-8 / 1e-10 for basis / truncation, TDVP2's truncation = BUG's),
# so error-vs-wall curves and the crossover are read off, not one point. SU(2) arms warmed by a full
# untimed pass (PZ_WARMUP=full: the per-process sector caches), U(1) by 2 steps at L = 8.
# SU(2) vs U(1) (USER: "make sure we are able to expand the basis in SU(2) efficiently"): tasks 5-6 run the
# same quench under U(1), default AND relaxed_cap (the default per-bond ceiling starves U(1) at the D = 1
# cut, pzval 18422027; under SU(2) it starves BUG1/2 too, pzval 18423326 -> every task runs both), so the SU(2) saving is measured against U(1)'s best setting, not a starved one.
#   0  SU(2) nn L = 32, T = 5          1  SU(2) nn L = 64, T = 5        7  SU(2) nn L = 64, T = 10
#   2  SU(2) power law alpha 1.5, L = 32, T = 5   3  alpha 2   4  alpha 3
#   5  U(1) nn L = 32, T = 5 (default, relaxed_cap)   6  U(1) power law alpha 2, L = 32 (default, relaxed_cap)
# TIMING: th-cl-hua only (USER 12-02; submitted with --constraint=x86-64-v3 --exclude=<every non-hua node>),
# in parallel (USER 12-01), -t 1. Compliance (cluster_compliance.md re-read 12-03): (1) cluster, timing;
# (2) test runs = pzval 18435369 (same driver, every model, L 12) and pzprof 18436159 (node-local LurCGT);
# (3) 7 days; (4) MaxRSS 1.5-1.7G at L = 12 -> 6G for L = 32 (tasks 0, 2-6), 12G for L = 64 (tasks 1, 7),
# over-requested once (submitted 18436571 / 18436572 with --mem); LurCGT symbol databases node-local via
# env.sh (pzprof 18436159: SU(2) step 0.914 s against ~7.9 s on Lustre); (5) -c 1,
# julia -t 1; (6) small; (7) 1 node; (8) $SCRATCH paper-v3/heisenberg; (9) seffx + oom + EXIT greps per task.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v3/env.sh
banner; cd $NEW; J="julia -t 1 --startup-file=no --project=."
task=$SLURM_ARRAY_TASK_ID; O=$D/heisenberg/workprecision/task$task; mkdir -p $O; fail=0
run() {   # label, then ENV assignments; heisenberg_dynamics into $O/<label>
    local label=$1; shift; local s=$(date +%s)
    env PZ_OUT=$O/$label "$@" /usr/bin/time -v -o $O/rss_$label.txt timeout -k 60 518400 $J paper/qmb/heisenberg_dynamics.jl > $O/log_$label.txt 2>&1; local rc=$?
    echo "EXIT-$label=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_$label.txt)K"; grep -E "^ARM|^REFERENCE|^ED-CHECK|WARMUP-FAILED" $O/log_$label.txt | cut -c1-170
    [ $rc -eq 0 ] || { fail=1; tail -30 $O/log_$label.txt; }
}
# tolerance tiers basis/trunc/tdvp_trunc/root, all in ONE process per task (PZ_TIERS): the start and the
# Richardson reference are built once and shared by every tier
TIERS_ABC="1e-4/1e-6/1e-6/1e-12;1e-6/1e-8/1e-8/1e-12;1e-8/1e-10/1e-10/1e-13"
TIERS_AB="1e-4/1e-6/1e-6/1e-12;1e-6/1e-8/1e-8/1e-12"
ladder=0.5,0.25,0.125,0.0625,0.03125,0.015625
common="PZ_METHODS=bug1,bug2,tdvp2 PZ_TDVP_CONV=1e-12 PZ_MAXDIM=256 PZ_REF_DT=0.00625 PZ_REF_MAXDIM=512 PZ_OBS=0.5 PZ_VARIANTS=default,relaxed_cap PZ_HS=$ladder"
case $task in
0) run su2_nn_L32 $common PZ_TIERS=$TIERS_ABC PZ_SYMMETRY=SU2 PZ_MODEL=nn PZ_L=32 PZ_T=5 ;;
1) run su2_nn_L64 $common PZ_TIERS=$TIERS_AB PZ_SYMMETRY=SU2 PZ_MODEL=nn PZ_L=64 PZ_T=5 ;;
2|3|4) alphas=(1.5 2 3); alpha=${alphas[$((task - 2))]}
   run su2_pl_a${alpha}_L32 $common PZ_TIERS=$TIERS_ABC PZ_SYMMETRY=SU2 PZ_MODEL=power_law PZ_ALPHAS=$alpha PZ_L=32 PZ_T=5 ;;
5) run u1_nn_L32 $common PZ_TIERS=$TIERS_ABC PZ_SYMMETRY=U1 PZ_MODEL=nn PZ_L=32 PZ_T=5 ;;
6) run u1_pl_a2_L32 $common PZ_TIERS=$TIERS_ABC PZ_SYMMETRY=U1 PZ_MODEL=power_law PZ_ALPHAS=2 PZ_L=32 PZ_T=5 ;;
7) run su2_nn_L64_T10 $common PZ_TIERS=$TIERS_AB PZ_SYMMETRY=SU2 PZ_MODEL=nn PZ_L=64 PZ_T=10 ;;
esac
echo "EXIT-pzwp_$task=$fail"; echo ALL-DONE; exit $fail
