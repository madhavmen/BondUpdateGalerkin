#!/bin/bash
#SBATCH --job-name=pf4ordc
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-4
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf4ordc_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf4ordc_%A_%a.err
# FIG 4(a) in the COMPRESSED and STIFFER regime, ACCURACY ONLY. pf4order 18365279: at N = 32 the QTT is
# full rank and BUG / TDVP2 are exact (1e-10..1e-13) at every h; at N = 64/128 the BUG error falls
# faster than h^p over Lambda h = 800 -> 50 and floors at 1e-12 (the stiff pre-asymptotic regime), TDVP2
# diverges for Lambda h >~ 100. Plan §5.1: halve h "until a clear temporal regime and error floor are
# observed", steps "so both algorithms have successful points". Tasks 0-3: N = 256 / 512 (QTT 16 / 18
# sites, full rank > maxdim 128) x nu = 0.01 / 0.1, T = 1, multiscale start; BUG p = 1-4 at h = 0.25 ...
# 2^-8 (tolerances order-scaled by qtt_bug_step!, 1e-8 / 1e-10 at h_ref 0.1); TDVP2 at h = 0.25 ... 2^-12
# (truncation 1e-12, local exponential 1e-12; N = 512, nu = 0.1 has Lambda ~ 5e4, so 2^-12 is Lambda h
# ~ 13); classical solvers at the BUG steps. Task 4: the TDVP2 arms of N = 128, nu = 0.1 that 18365279_5
# lost (its driver died in an unguarded TDVP2 warm-up at Lambda h = 819; warm-ups are now guarded),
# in their own tables (qtt_tdvp2_rerun) next to that case's. Compliance (re-read 12-01): (1) cluster; (2) pf4order ran the class
# at 2^5-2^7; (3) 7 days; (4) 4G: pf4order MaxRSS 1.37G (time -v, N = 128) / 0.85G (sacct); N = 512
# adds a 262144-unknown sparse LU (CN / BE / Radau), not yet measured -> over-requested once (§8),
# re-sized from this job's seffx; (5) -c 1, -t 1; (6) small, 5 tasks; (7) 1 node; (8) $SCRATCH paper-v1;
# (9) seffx + oom + EXIT greps per task.
# 12-03 USER RERUN (paper-v2, tree 4afeebf + missfix): timed comparisons are BUG1/2 vs two-site TDVP (same
# integration order); BUG3/4 only show the order scaling (accuracy jobs). Krylov recurrence per problem:
# XX Lanczos, heat Arnoldi, GP Arnoldi (ranked, residual-integral stop; paper/common/bug_options.jl).
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/env.sh
cases=("8 0.01 all" "8 0.1 all" "9 0.01 all" "9 0.1 all" "7 0.1 tdvp2")
set -- ${cases[$SLURM_ARRAY_TASK_ID]}; bits=$1; nu=$2; scope=$3
O=$D/fig4a/N$((2**bits))_nu$nu; mkdir -p $O; banner; cd $NEW; fail=0
J="julia -t 1 --startup-file=no --project=."
BUG_HS=0.25,0.125,0.0625,0.03125,0.015625,0.0078125,0.00390625
TDVP_HS=$BUG_HS,0.001953125,0.0009765625,0.00048828125,0.000244140625
METHODS=bug1,bug2,bug3,bug4,tdvp2; QTT_DIR=$O/qtt
[ "$scope" = tdvp2 ] && { METHODS=tdvp2; QTT_DIR=$O/qtt_tdvp2_rerun; }   # own tables: no duplicate reference rows
s=$(date +%s)
env PH_OUT=$QTT_DIR PH_BITS=$bits PH_NUS=$nu PH_INIT=multiscale PH_T=1 PH_OBS=0.25 PH_HS=$BUG_HS \
    PH_TDVP_HS=$TDVP_HS PH_METHODS=$METHODS PH_TOL_BASIS=1e-8 \
    PH_TOL_TRUNC=1e-10 PH_TDVP_TRUNC=1e-12 PH_TDVP_KRYLOV=1e-12 PH_MAXDIM=128 \
    /usr/bin/time -v -o $O/rss_qtt_$scope.txt timeout -k 60 518400 $J paper/qtts/heat2d.jl > $O/log_qtt_$scope.txt 2>&1; rc=$?
echo "EXIT-qtt=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_qtt_$scope.txt)K"; grep -E "^GRID|^ARM|^WARMUP" $O/log_qtt_$scope.txt; [ $rc -eq 0 ] || { fail=1; tail -30 $O/log_qtt_$scope.txt; }
if [ "$scope" = all ]; then
    s=$(date +%s)
    env JULIA_LOAD_PATH="@:$PAPERENV:@stdlib" PC_OUT=$O/classical PC_BITS=$bits PC_NUS=$nu PC_INIT=multiscale PC_T=1 \
        PC_OBS=0.25 PC_HS=$BUG_HS /usr/bin/time -v -o $O/rss_classical.txt timeout -k 60 86400 $J paper/classical/heat_classical.jl > $O/log_classical.txt 2>&1; rc=$?
    echo "EXIT-classical=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_classical.txt)K"; grep -E "^ARM" $O/log_classical.txt; [ $rc -eq 0 ] || { fail=1; tail -30 $O/log_classical.txt; }
fi
echo "EXIT-pf4ordc=$fail"; echo ALL-DONE; exit $fail
