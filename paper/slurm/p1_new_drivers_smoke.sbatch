#!/bin/bash
#SBATCH --job-name=pp1smoke
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/pp1smoke_%j.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/pp1smoke_%j.err
# PAPER P1 SMOKE, ACCURACY ONLY: every driver written for the plan audit (12-01), end to end at tiny
# sizes, before any production scan: closure_validation (§4.2), krylov_stopping (Fig 1b),
# cbe_stopping (Fig 1a), heat_amplification (§5.2), heat2d with the new variants (relaxed_cap,
# exact_dd, fixed_both: the knobs reach the QTT step) and the shared heat_problem.jl, xx_dynamics
# with the converged XXZ reference (§4.4, L = 18 > the sector limit), gpe_soliton with every classical
# GP method and split_tdvp (shared gpe_methods.jl), vortex_shedding (Fig 7) on 2^5 x 2^5.
# Compliance (re-read 12-01): (1) cluster; (2) THIS is the test run of the new drivers, tiny sizes;
# (3) 7 days; (4) 3G: same-class jobs 1.15-1.6G (pp0b, pp0c, pf2abl); new drivers unmeasured ->
# over-requested once; (5) -c 1, -t 1; (6) small; (7) 1 node; (8) $SCRATCH paper-v1; (9) seffx + oom +
# EXIT greps.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/env.sh
O=$D/p1smoke; mkdir -p $O; fail=0; banner; cd $NEW
J="julia -t 1 --startup-file=no --project=."
JF="env JULIA_LOAD_PATH=@:$PAPERENV:@stdlib julia -t 1 --startup-file=no --project=."
stage() {   # name, then the command; logs to $O/<name>.txt
    local name=$1; shift; local s=$(date +%s)
    /usr/bin/time -v -o $O/rss_$name.txt timeout -k 60 7200 "$@" > $O/$name.txt 2>&1; local rc=$?
    echo "EXIT-$name=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_$name.txt)K"
    grep -E "DONE$|^CASE|^CHAIN|^BOND|^STAGES|^ARM|^REFERENCE|^GRID|WARMUP-FAILED|frames_ok=false" $O/$name.txt | head -60
    [ $rc -eq 0 ] || { fail=1; tail -40 $O/$name.txt; }
}
stage closure env PV_OUT=$O/closure PV_L=6 PV_T0S=0.5 PV_ORDERS=1,2,3 PV_HS=0.1,0.05 PV_VARIANTS=default,checked $J paper/qmb/closure_validation.jl
stage krylov env PK_OUT=$O/krylov PK_XX_L=8 PK_XX_T0=1 PK_HEAT_BITS=3 PK_DGPE_BITS=3 PK_DGPE_GAMMAS=0.1 PK_MAXDEPTH=10 $J paper/qmb/krylov_stopping.jl
stage cbe env PB_OUT=$O/cbe PB_L=8 PB_TIMES=0.1,1 PB_SEEDS=2 PB_WIDTHS=4,8 PB_FIXED_RANKS=1,2 PB_TOLS=1e-6 $J paper/qmb/cbe_stopping.jl
stage amplification env PA_OUT=$O/amplification PA_BITS=5 PA_NUS=0.01 PA_LAMBDA_H=1,100 PA_TIMES=0 PA_SEEDS=1 PA_PERTURB_MAXBITS=5 $J paper/qtts/heat_amplification.jl
stage heat_variants env PH_OUT=$O/heat_variants PH_BITS=5 PH_NUS=0.01 PH_T=0.5 PH_OBS=0.25 PH_HS=0.25 PH_TDVP_HS=0.25 PH_METHODS=bug2,tdvp2 PH_VARIANTS=default,relaxed_cap,exact_dd,fixed_both $J paper/qtts/heat2d.jl
stage xxz_converged env PX_OUT=$O/xxz_converged PX_L=18 PX_DELTA=1 PX_T=0.4 PX_OBS=0.2 PX_HS=0.1 PX_METHODS=bug2 PX_REF_DT=0.05 PX_REF_MAXDIM=32 $J paper/qmb/xx_dynamics.jl
stage soliton_methods env PS_OUT=$O/soliton PS_BITS_X=7 PS_T=1 PS_OBS=0.5 PS_HS=0.1,0.05 PS_REF_DT=1e-4 PS_METHODS=bug2,split_tdvp,split_step,split_step4,cn_newton,cn_newton_dense,cn_newton_gmres $JF paper/qtts/gpe_soliton.jl
stage shedding env PW_OUT=$O/shedding PW_BITS=5 PW_BOX=16 PW_T=1 PW_OBS=0.5 PW_HS=0.1 PW_RELAX=0.5 PW_GAMMAS=0.1 PW_METHODS=bug2,tdvp2_lagged,tdvp2_mid,split_tdvp,split_step,cn_newton_gmres PW_MAP_METHODS=bug2 $JF paper/qtts/vortex_shedding.jl
echo "EXIT-pp1smoke=$fail"; echo ALL-DONE; exit $fail
