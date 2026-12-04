#!/bin/bash
#SBATCH --job-name=pp3stage
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pp3stage_%j.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pp3stage_%j.err
# STAGE the paper-v2 tree (USER 12-03 rerun of every figure): src_4afeebf = git archive 4afeebf (latest
# committed perf/higher-order: Lanczos periodic reorthogonalisation off by default, cheaper Krylov
# weights, fewer allocations, QTT step overhead) + the _projection_miss per-site retag (missfix,
# uncommitted, with test_step_gauge_centre.jl) + paper/ (Krylov recurrence per problem). Every paper-v2
# job depends afterok on this job.
# GATE: (1) both precompile flavours; (2) the full suite with NO failure (4afeebf's parent 3d0c293 ran
# 7397/7397; the MPDO tests opted out of the ranked Krylov default in 8cbaeb5); (3) driver smokes: each
# BUG driver runs and its runs.csv records the requested recurrence, also on an ablation arm
# (fixed_both), so the knob reaches the step (XX krylov=lanczos, heat / soliton / vortex krylov=arnoldi).
# Compliance (cluster_compliance.md): (1) cluster (compile + suite); (2) test run = pp2stage 18373459 (same
# job class); (3) 7 days; (4) 10G: cold precompile 8.0G / 9.1G check-bounds (pp1stage), suite 1.99G;
# (5) -c 1, -t 1; (6) small; (7) 1 node; (8) $SCRATCH paper-v2; (9) seffx + oom + EXIT greps.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/env.sh
O=$D/p3stage; mkdir -p $O; banner; cd $NEW; fail=0
[ "$NEW" = "$D/src_4afeebf" ] || { echo "WRONG-TREE NEW=$NEW"; exit 1; }
[ -s Manifest.toml ] || { echo "MANIFEST-MISSING"; exit 1; }
stage() {
    local name=$1; shift; local s=$(date +%s)
    /usr/bin/time -v -o $O/rss_$name.txt timeout -k 60 14400 "$@" > $O/$name.txt 2>&1; local rc=$?
    echo "EXIT-$name=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_$name.txt)K"; tail -3 $O/$name.txt
    return $rc
}
stage precompile julia -t 1 --startup-file=no --project=. -e 'using BondUpdateGalerkin; println("PRECOMPILE-OK")' || fail=1
stage precompile_checkbounds julia -t 1 --startup-file=no --project=. --check-bounds=yes -e 'using BondUpdateGalerkin; println("PRECOMPILE-CHECKBOUNDS-OK")' || fail=1
stage suite julia -t 1 --startup-file=no --project=. -e 'using Pkg; Pkg.test()'
grep -E "Some tests did not pass|tests passed" $O/suite.txt
grep -q "Testing BondUpdateGalerkin tests passed" $O/suite.txt && echo "SUITE-CLEAN" || { echo "SUITE-NOT-CLEAN"; grep -E "Test Failed|Error During" -A3 $O/suite.txt | head -40; fail=1; }
# driver smokes: the run exits 0 AND every BUG row records the requested recurrence (a must-match count, not a pipe status)
smoke() {   # label, driver, expected krylov=..., then ENV assignments (the driver's OUT variable points at $O/$label)
    local label=$1 driver=$2 expected=$3; shift 3
    stage smoke_$label env JULIA_LOAD_PATH="@:$PAPERENV:@stdlib" "$@" julia -t 1 --startup-file=no --project=. $driver || { fail=1; tail -20 $O/smoke_$label.txt; return; }
    local runs=$O/$label/runs.csv bug_rows matching
    bug_rows=$(grep -c ",bug," $runs; true); matching=$(grep ",bug," $runs | grep -c "krylov=$expected"; true)
    echo "SMOKE-$label bug_rows=$bug_rows krylov=$expected rows=$matching"
    { [ "$bug_rows" -gt 0 ] && [ "$bug_rows" = "$matching" ]; } || { echo "SMOKE-$label KNOB-NOT-RECORDED"; fail=1; }
}
smoke xx paper/qmb/xx_dynamics.jl lanczos PX_OUT=$O/xx PX_L=8 PX_T=0.4 PX_OBS=0.2 PX_HS=0.2,0.1 \
    PX_METHODS=bug1,bug2,tdvp2 PX_VARIANTS=default,fixed_both
smoke heat paper/qtts/heat2d.jl arnoldi PH_OUT=$O/heat PH_BITS=4 PH_NUS=0.1 PH_T=0.2 PH_OBS=0.1 PH_HS=0.1,0.05 \
    PH_METHODS=bug1,bug2,tdvp2 PH_VARIANTS=default,fixed_both
smoke soliton paper/qtts/gpe_soliton.jl arnoldi PS_OUT=$O/soliton PS_BITS_X=6 PS_BITS_Y=2 PS_T=0.4 PS_OBS=0.2 \
    PS_HS=0.2,0.1 PS_REF_DT=1e-3 PS_METHODS=bug2,tdvp2_mid,split_step
smoke vortex paper/qtts/vortex_shedding.jl arnoldi PW_OUT=$O/vortex PW_BITS=5 PW_BOX=16 PW_GAMMAS=0.1 PW_T=0.4 PW_OBS=0.2 \
    PW_HS=0.2,0.1 PW_RELAX=0.2 PW_REF_DT=1e-3 PW_METHODS=bug2,tdvp2_mid PW_MAP_METHODS=bug2
echo "EXIT-pp3stage=$fail"; echo ALL-DONE; exit $fail
