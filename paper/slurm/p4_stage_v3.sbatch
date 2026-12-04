#!/bin/bash
#SBATCH --job-name=pp4stage
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v3/pp4stage_%j.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v3/pp4stage_%j.err
# STAGE paper-v3 (the Heisenberg / SU(2) study, USER 12-03): src_4afeebf_polar = git archive 4afeebf + the
# missfix (as paper-v2) + the SU(2) polar-frame fix (Sweeps/frontier_sweeps.jl `_polar_frame`: the stored
# unit singular value is sqrt(irrep dimension), not 1; pzpolar 18422342, pzdiag 18422281) + its test
# test/BUG/Core/Sweeps/test_polar_frame_su2.jl + paper/ (code only). paper-v2 keeps running on its own
# tree, untouched: the fix leaves every abelian path bit for bit (stored unit sqrt(1) = 1.0).
# GATE: (1) both precompile flavours; (2) the full suite with NO failure, and the new SU(2) polar test
# run and passed.
# Compliance (cluster_compliance.md re-read 12-03): (1) cluster (compile + suite); (2) test run = pp3stage
# 18418271 (same job class); (3) 7 days; (4) 10G: cold precompile 8.1G / 9.1G check-bounds (pp3stage),
# suite 2.0G; (5) -c 1, -t 1; (6) small; (7) 1 node; (8) $SCRATCH paper-v3; (9) seffx + oom + EXIT greps.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v3/env.sh
O=$D/p4stage; mkdir -p $O; banner; cd $NEW; fail=0
[ "$NEW" = "$D/src_4afeebf_polar" ] || { echo "WRONG-TREE NEW=$NEW"; exit 1; }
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
# the new test must have RUN (a must-match count, not a pipe status), and its measured SU(2) steps
grep -n "polar frame under SU(2)" $O/suite.txt | head -3
polar_runs=$(grep -c "test_polar_frame_su2" $O/suite.txt; true); echo "POLAR-TEST-LINES=$polar_runs"
[ "$polar_runs" -gt 0 ] || { echo "POLAR-TEST-NOT-RUN"; fail=1; }
grep -A4 "SU(2) BUG step" $O/suite.txt | head -20
echo "EXIT-pp4stage=$fail"; echo ALL-DONE; exit $fail
