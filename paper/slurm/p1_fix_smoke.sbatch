#!/bin/bash
#SBATCH --job-name=pp1fix
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/pp1fix_%j.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/pp1fix_%j.err
# PAPER P1 FIX SMOKE, ACCURACY ONLY, after pp1smoke 18366366 (EXIT 1):
#   suite          the full package suite (the engine patch: `_projection_miss` retags its split legs,
#                  and the new test_step_gauge_centre.jl, a QTT heat step from every gauge centre)
#   cbe            cbe_stopping (TLArray import fixed), the pp1smoke settings
#   amplification  heat_amplification, the pp1smoke settings (its perturbation test hit the duplicate
#                  "qrR" index the patch removes: a BUG step from a centre > 1 state)
#   closure        closure_validation at L = 8, tol_basis 1e-4: frames rank-limited by the tolerance,
#                  so delta_j is measurable (L = 6 at 1e-8 spanned the whole root space: all 1e-16)
# RESUBMITTED after pp1fix 18366917 (precompile OOM in 4G): runs afterok on pp1stage, warm cache.
# Compliance (re-read 12-01 from git HEAD:cluster_compliance.md): (1) cluster; (2) this IS the test
# run of the fixes, tiny sizes; (3) 7 days; (4) 6G: pp1smoke stages MaxRSS <= 1.6G, the suite with 2
# threads unmeasured on this tree (the killed run reached 3.9-4.2G while compiling); (5) -c 2 with -t 2 for the
# suite only (Pkg.test's parallel testsets), the drivers -t 1; (6) small; (7) 1 node; (8) $SCRATCH
# paper-v1; (9) seffx + oom + EXIT greps.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/env.sh
O=$D/p1fix; mkdir -p $O; fail=0; banner; cd $NEW
J="julia -t 1 --startup-file=no --project=."
stage() {   # name, then the command; logs to $O/<name>.txt
    local name=$1; shift; local s=$(date +%s)
    /usr/bin/time -v -o $O/rss_$name.txt timeout -k 60 10800 "$@" > $O/$name.txt 2>&1; local rc=$?
    echo "EXIT-$name=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_$name.txt)K"
    grep -E "DONE$|^CASE|^BOND|^STAGES|Test Summary|gauge centre|Fail|Error" $O/$name.txt | head -40
    [ $rc -eq 0 ] || { fail=1; tail -40 $O/$name.txt; }
}
stage suite julia -t 2 --startup-file=no --project=. -e 'using Pkg; Pkg.test(coverage = false)'
stage cbe env PB_OUT=$O/cbe PB_L=8 PB_TIMES=0.1,1 PB_SEEDS=2 PB_WIDTHS=4,8 PB_FIXED_RANKS=1,2 PB_TOLS=1e-6 $J paper/qmb/cbe_stopping.jl
stage amplification env PA_OUT=$O/amplification PA_BITS=5 PA_NUS=0.01 PA_LAMBDA_H=1,100 PA_TIMES=0 PA_SEEDS=1 PA_PERTURB_MAXBITS=5 $J paper/qtts/heat_amplification.jl
stage closure env PV_OUT=$O/closure PV_L=8 PV_TOL_BASIS=1e-4 PV_T0S=0.5 PV_ORDERS=1,2 PV_HS=0.1,0.05 PV_VARIANTS=default $J paper/qmb/closure_validation.jl
echo "EXIT-pp1fix=$fail"; echo ALL-DONE; exit $fail
