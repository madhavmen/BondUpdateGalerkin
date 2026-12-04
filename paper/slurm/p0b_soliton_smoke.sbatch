#!/bin/bash
#SBATCH --job-name=pp0b
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/pp0b_%j.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/pp0b_%j.err
# PAPER P0b, ACCURACY ONLY: (a) the reference gate again (pp0val 18365267: one check of the cancelling
# distance formula against its own floor, fixed), (b) the soliton driver end to end at 2^8 x 4, T = 2,
# every method, h = 0.2 / 0.1. Compliance (re-read 12-01): (1) cluster; (2) first soliton run = this smoke,
# small; (3) 7 days; (4) 3G: pp0val validate 1.48G, the GP drivers ran at 0.9-1.8G (hov9fair, gd runs);
# (5) -c 1, -t 1; (6) small; (7) 1 node; (8) $SCRATCH paper-v1; (9) seffx + oom + EXIT greps.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/env.sh
O=$D/p0b; mkdir -p $O; fail=0; banner; cd $NEW
J="julia -t 1 --startup-file=no --project=."
s=$(date +%s); /usr/bin/time -v -o $O/rss_validate.txt timeout -k 60 7200 $J paper/qmb/validate_references.jl > $O/log_validate.txt 2>&1; rc=$?
echo "EXIT-validate=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_validate.txt)K"; [ $rc -eq 0 ] || { fail=1; grep -E "Test Failed|Evaluated" $O/log_validate.txt | head -30; }
grep -E "PAPER-REFERENCES-OK" $O/log_validate.txt
s=$(date +%s); env PS_OUT=$O/soliton PS_BITS_X=8 PS_T=2 PS_OBS=1 PS_HS=0.2,0.1 PS_REF_DT=1e-4 \
    /usr/bin/time -v -o $O/rss_soliton.txt timeout -k 60 14400 $J paper/qtts/gpe_soliton.jl > $O/log_soliton.txt 2>&1; rc=$?
echo "EXIT-soliton=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_soliton.txt)K"; grep -E "^GRID|^ARM" $O/log_soliton.txt; [ $rc -eq 0 ] || { fail=1; tail -40 $O/log_soliton.txt; }
echo "EXIT-pp0b=$fail"; echo ALL-DONE; exit $fail
