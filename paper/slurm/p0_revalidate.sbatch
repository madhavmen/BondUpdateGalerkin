#!/bin/bash
#SBATCH --job-name=pp0val
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/pp0val_%j.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/pp0val_%j.err
# PAPER P0 re-validation after pp0gate 18339589 (3 failed checks were the checks' own defects: Neel
# under the per-bond ceiling, observed_orders pairing, fftw_vendor) and the E_psi fix (amplitude
# differences instead of the cancelling norm formula). ACCURACY ONLY. Compliance (re-read): (1) cluster;
# (2) pp0gate ran this class; (3) 7 days; (4) 3G: pp0gate validate MaxRSS 1.50G, here + an L = 6 no-symmetry
# case (seffx-sized after); (5) -c 1, -t 1; (6) small; (7) 1 node; (8) $SCRATCH; (9) seffx + greps.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/env.sh
O=$D/p0val; mkdir -p $O; fail=0; banner; cd $NEW
J="julia -t 1 --startup-file=no --project=."
s=$(date +%s); env JULIA_LOAD_PATH="@:$PAPERENV:@stdlib" timeout -k 60 3600 $J -e 'using FFTW; println("FFTW-OK ", pathof(FFTW))' > $O/log_fftw.txt 2>&1; rc=$?
echo "EXIT-fftw=$rc WALL=$(( $(date +%s) - s ))s"; tail -2 $O/log_fftw.txt; [ $rc -eq 0 ] || fail=1
s=$(date +%s); /usr/bin/time -v -o $O/rss_validate.txt timeout -k 60 7200 $J paper/qmb/validate_references.jl > $O/log_validate.txt 2>&1; rc=$?
echo "EXIT-validate=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_validate.txt)K"; [ $rc -eq 0 ] || { fail=1; grep -E "Test Failed|Evaluated" $O/log_validate.txt | head -30; }
grep -E "Test Summary|paper XX|PAPER-REFERENCES" -A1 $O/log_validate.txt | tail -4
echo "EXIT-pp0val=$fail"; echo ALL-DONE; exit $fail
