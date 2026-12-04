#!/bin/bash
#SBATCH --job-name=pp2stage
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/pp2stage_%j.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/pp2stage_%j.err
# STAGE the 4bf9405 tree (src_4bf9405 = src + ad1baa3 tests + 4bf9405 Krylov second pass: typed Telum
# block sum, Hermitian Krylov-weight shift; hov14sum measured the stiff heat BUG2 step 1.5-1.7x faster
# at the same defaults). Every job from here on runs on it (env.sh NEW); the jobs already running keep
# the 20d333e tree they sourced. Both cache flavours, then the full suite. GATE: precompile OK and
# every suite failure is one of the two attributed to the 3af2bd1 defaults by hov12dattr/hov12dattr2
# (ranked Krylov on a non-normal Lindbladian: test_krylov_cbe.jl:226 MPDO trace, test_liouville.jl:123
# OS-U3 Hermiticity); any other failure blocks the chain.
# Compliance (re-read 12-01 from git HEAD:cluster_compliance.md): (1) cluster (compile + suite);
# (2) test run = pp1stage 18368228 (same tree class) and pp1fix suite 18368229; (3) 7 days;
# (4) 10G: cold precompile 8.0G default / 9.1G check-bounds (pp1stage), suite 1.99G; (5) -c 1, -t 1;
# (6) small; (7) 1 node; (8) $SCRATCH paper-v1; (9) seffx + oom + EXIT greps.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/env.sh
O=$D/p2stage; mkdir -p $O; banner; cd $NEW; fail=0
[ "$NEW" = "$D/src_4bf9405" ] || { echo "WRONG-TREE NEW=$NEW"; exit 1; }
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
suite_gate() {   # suite log -> 0 iff the suite reached its summary, nothing errored, and every failure is known
    local log=$1
    grep "Test Failed\|Error During" $log | grep -oE "/test/[A-Za-z0-9/_]+\.jl:[0-9]+" | sed 's|^/||' | sort -u > $O/failures.txt
    printf '%s\n' test/BUG/Core/RankAdaptation/test_krylov_cbe.jl:226 test/QMB/OpenSystem/MPDO/test_liouville.jl:123 | sort > $O/known.txt
    echo "SUITE-FAILURES:"; cat $O/failures.txt
    grep -qE "Testing BondUpdateGalerkin tests passed|Some tests did not pass: [0-9]+ passed, [0-9]+ failed, 0 errored" $log \
        || { echo "SUITE-NO-CLEAN-SUMMARY (crashed or errored)"; return 1; }
    local unexpected=$(comm -23 $O/failures.txt $O/known.txt)
    [ -z "$unexpected" ] || { echo "SUITE-UNEXPECTED: $unexpected"; return 1; }
    echo "SUITE-ONLY-KNOWN-OK"
}
grep -E "Some tests did not pass|tests passed" $O/suite.txt
suite_gate $O/suite.txt || fail=1
echo "EXIT-pp2stage=$fail"; echo ALL-DONE; exit $fail
