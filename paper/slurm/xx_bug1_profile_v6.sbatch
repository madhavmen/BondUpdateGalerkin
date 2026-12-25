#!/bin/bash
#SBATCH --job-name=pxprof6
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v6/pxprof6_%j.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v6/pxprof6_%j.err
# USER 12-23: "rerun the BUG1 profile on v6 once the suite passes" -- the nested-sketch widening of
# DDQRExpansion(mode = :rank_adaptive) against the v5 BUG1 profile (pxprof 18906981 task 0: 4.18 s/step
# unprofiled, 5951 probes / 10 steps, dd_cbe_expand 57% of samples). Identical problem: XX domain wall, U(1),
# L = 30, TDVP2 start state at t0 = 15, h = 0.05, maxdim 120, tol_trunc 1e-12, tol_basis 1e-10, 2 warm + 10
# profiled steps; bug1 only. Submitted with --dependency=afterok on p6suite 18907548 (suite + NESTED gate).
# Timing: th-cl-hua only like the v5 profile (--exclude generated from sinfo on the sbatch line), -t 1, BLAS 1.
# Compliance (cluster_compliance.md re-read in full 12-23): (1) cluster, timing/profiling; (2) test runs =
# pxprof 18906981 smoke (same driver) + the inline bug1 smoke below on the new code; (3) 7 days; (4) 12G (cold
# image recompile 9.33G, 18440912; v6 suite MaxRSS pending); (5) -c 1, -t 1, OMP 1; (6) small, 1 CPU;
# (7) 1 node; (8) $SCRATCH paper-v6; (9) seffx + oom + EXIT greps.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v6/env.sh
banner; cd $NEW; J="julia -t 1 --startup-file=no --project=."
[ "$NEW" = "$D/src" ] || { echo "GATE-FAILED wrong tree $NEW"; exit 2; }
[ -s Manifest.toml ] || { echo "GATE-FAILED Manifest missing"; exit 2; }
[ -s paper/qmb/xx_three_method_profile.jl ] || { echo "GATE-FAILED profile driver missing"; exit 2; }
grep -q "nested_from = sketched_width" src/BUG/Randomised/dd_cbe_expand.jl || { echo "GATE-FAILED nested overlay absent"; exit 2; }
O=$D/xxprof/L30; mkdir -p $O
env PF_L=12 PF_T0=0.5 PF_MAXDIM=16 PF_WARM=1 PF_STEPS=2 PF_MINCOUNT=1 PF_METHODS=bug1 \
    timeout -k 60 3600 $J paper/qmb/xx_three_method_profile.jl > $O/smoke.txt 2>&1; smoke_rc=$?
smoke_methods=$(grep -c "^END-METHOD" $O/smoke.txt; true)
echo "SMOKE-pxprof6 rc=$smoke_rc methods=$smoke_methods"
[ $smoke_rc -eq 0 ] && [ "$smoke_methods" = 1 ] || { echo "GATE-FAILED smoke"; tail -30 $O/smoke.txt; exit 3; }
s=$(date +%s)
env PF_L=30 PF_T0=15 PF_MAXDIM=120 PF_METHODS=bug1 \
    /usr/bin/time -v -o $O/rss.txt timeout -k 60 518400 $J paper/qmb/xx_three_method_profile.jl > $O/profile.txt 2>&1; rc=$?
echo "EXIT-pxprof6_L30=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss.txt)K"
grep -E "^(START-STATE|UNPROFILED|COUNTERS|STAGE-TIMERS|PROFILE-DONE)" $O/profile.txt | cut -c1-240
[ $rc -eq 0 ] || tail -30 $O/profile.txt
echo ALL-DONE; exit $rc
