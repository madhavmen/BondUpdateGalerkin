#!/bin/bash
#SBATCH --job-name=p6suite
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --exclude=cip-cl-compute1,cip-cl-compute2,cip-cl-compute3,cip-cl-compute4,cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,cip-cl-h01g01n1,cip-cl-h01g01n2,cip-cl-h01g01n3,cip-cl-h01g01n4,cip-cl-h01g01n5,cip-cl-h01g01n6,cip-cl-h01g02n1,cip-cl-h01g02n2,cip-cl-h01g02n3,cip-cl-h01g03n1,cip-cl-h01g03n2,cip-cl-h01g03n3,cip-cl-h01g04n1,cip-cl-h01g04n2,cip-cl-h01g04n3,cip-cl-h01g05n1,cip-cl-h01g05n2,cip-cl-h01g06n1,cip-cl-h01g06n2,cip-cl-h01g07n1,cip-cl-h01g07n2,cip-cl-h01g08n1,cip-cl-nv01,cip-ws-101,cip-ws-102,cip-ws-103,cip-ws-104,cip-ws-105,cip-ws-106,cip-ws-107,cip-ws-108,cip-ws-109,cip-ws-110,cip-ws-111,cip-ws-112,cip-ws-113,cip-ws-114,cip-ws-115,cip-ws-116,cip-ws-117,cip-ws-118,cip-ws-119,cip-ws-120,cip-ws-121,cip-ws-122,cip-ws-123,cip-ws-124,cip-ws-125,cip-ws-126,cip-ws-127,cip-ws-128,cip-ws-129,cip-ws-130,cip-ws-131,cip-ws-132,cip-ws-133,cip-ws-134,cip-ws-201,cip-ws-202,cip-ws-203,cip-ws-204,cip-ws-205,cip-ws-206,cip-ws-207,cip-ws-208,cip-ws-209,cip-ws-213,cip-ws-214,cip-ws-215,cip-ws-216,cip-ws-217,cip-ws-218,cip-ws-219,cip-ws-220,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n1,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n3,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v6/p6suite_%j.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v6/p6suite_%j.err
# paper-v6 gate for the nested-sketch widening of DDQRExpansion(mode = :rank_adaptive) (src/BUG/Randomised/
# dd_cbe.jl `_dd_probe(...; nested_from)`, dd_cbe_expand.jl `ranked_dd`): the changed test file standalone first
# (its deps are package deps: LurCGT, Telum), then the full suite; the two NESTED-WIDENING evidence lines must
# appear in the Pkg.test log (a count, not a pipe status).
# Compliance (cluster_compliance.md re-read in full 12-23): (1) no Julia locally, suite needs the cluster; (2) same
# class as p5suite 18905907 (suite green 7214/7214); (3) 7 days; (4) 12G: cold precompile 9.33G (18440912), suite
# MaxRSS 8.97G (18905907) -> +34%; the src change invalidates the image; (5) -c 2, julia -t 2, OMP 1; (6) small,
# within 4 CPU / 100G; (7) nodes=1; (8) $SCRATCH paper-v6; (9) seffx + oom + EXIT greps afterwards. Accuracy only.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v6/env.sh
O=$D/p6suite; mkdir -p $O; fail=0; banner; cd $NEW
[ "$NEW" = "$D/src" ] || { echo "GATE-FAILED wrong tree $NEW"; exit 2; }
[ -s Manifest.toml ] || { echo "GATE-FAILED Manifest missing"; exit 2; }
grep -q "nested_from = sketched_width" src/BUG/Randomised/dd_cbe_expand.jl || { echo "GATE-FAILED overlay absent"; exit 2; }
s=$(date +%s); /usr/bin/time -v -o $O/rss_precompile.txt timeout -k 60 7200 julia --startup-file=no --project=. -e 'using BondUpdateGalerkin; println("PRECOMPILE-OK")' > $O/log_precompile.txt 2>&1; rc=$?
echo "EXIT-precompile=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_precompile.txt)K"; [ $rc -eq 0 ] || { tail -60 $O/log_precompile.txt; exit $rc; }
t=test/BUG/Randomised/test_rrqr_selection.jl; name=$(basename $t .jl); s=$(date +%s)
/usr/bin/time -v -o $O/rss_$name.txt timeout -k 60 3600 julia -t 2 --startup-file=no --project=. -e "using Test; include(\"$t\")" > $O/log_$name.txt 2>&1; rc=$?
echo "EXIT-$name=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_$name.txt)K"; [ $rc -eq 0 ] || { fail=1; grep -E "Test Failed|Error During|Evaluated|Expression|ERROR|Stacktrace|\[[0-9]+\]" $O/log_$name.txt | head -40; }
grep -E "^NESTED-WIDENING|Test Summary|Pass|Fail" $O/log_$name.txt | tail -6
s=$(date +%s); /usr/bin/time -v -o $O/rss_suite.txt timeout -k 60 10800 julia -t 2 --startup-file=no --project=. -e 'using Pkg; Pkg.test(coverage = false)' > $O/log_suite.txt 2>&1; rc=$?
echo "EXIT-suite=$rc WALL-suite=$(( $(date +%s) - s ))s MAXRSS-suite=$(rss $O/rss_suite.txt)K"; [ $rc -eq 0 ] || fail=1
grep -E "^BondUpdateGalerkin  *\|" $O/log_suite.txt | tail -1
[ $rc -eq 0 ] || grep -E "Test Failed at|Error During Test at" $O/log_suite.txt | sort | uniq -c | head -30
nested_lines=$(grep -c "^NESTED-WIDENING" $O/log_suite.txt; true); echo "NESTED-LINES=$nested_lines"
grep -E "^NESTED-WIDENING" $O/log_suite.txt
[ "$nested_lines" -eq 2 ] || { echo "NESTED-TESTS-NOT-RUN"; fail=1; }
echo "EXIT-all=$fail"; echo ALL-DONE; exit $fail
