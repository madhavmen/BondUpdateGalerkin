#!/bin/bash
#SBATCH --job-name=pp1stage
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/pp1stage_%j.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/pp1stage_%j.err
# STAGE the package cache after the 12-01 src patch (_projection_miss). Any src/ change invalidates
# the shared depot's compiled cache, and a cold precompile of this tree (with its precompile workload)
# peaks at 8.29G (pp0gate 18339589, 1728 s): pp1fix 18366917 ran it inside 4G and the cgroup killed it
# (suite 3.94G, cbe 4.17G MaxRSS, "Failed to precompile" with no other message). Two cache flavours:
# the drivers' default flags, and Pkg.test's --check-bounds=yes (a separate cache).
# Compliance (re-read 12-01 from git HEAD:cluster_compliance.md): (1) cluster (compilation of a
# 1.7k-line-workload package is not login-node work); (2) test run = pp0gate's precompile stage, same
# tree; (3) 7 days; (4) 10G from the measured 8.29G peak; (5) -c 1, -t 1; (6) small; (7) 1 node;
# (8) $SCRATCH paper-v1; (9) seffx + oom + EXIT greps.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/env.sh
O=$D/p1stage; mkdir -p $O; banner; cd $NEW; fail=0
stage() {
    local name=$1; shift; local s=$(date +%s)
    /usr/bin/time -v -o $O/rss_$name.txt timeout -k 60 14400 "$@" > $O/$name.txt 2>&1; local rc=$?
    echo "EXIT-$name=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_$name.txt)K"; tail -3 $O/$name.txt
    [ $rc -eq 0 ] || fail=1
}
stage precompile julia -t 1 --startup-file=no --project=. -e 'using BondUpdateGalerkin; println("PRECOMPILE-OK")'
stage precompile_checkbounds julia -t 1 --startup-file=no --project=. --check-bounds=yes -e 'using BondUpdateGalerkin; println("PRECOMPILE-CHECKBOUNDS-OK")'
echo "EXIT-pp1stage=$fail"; echo ALL-DONE; exit $fail
