#!/bin/bash
#SBATCH --job-name=pxprof
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-1
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v5/pxprof_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v5/pxprof_%A_%a.err
# USER 12-23: "profile all three solvers to pinpoint where the hotspots are and optimise them", with
# BUG1 as the fair global-error partner. paper/qmb/xx_three_method_profile.jl on the XX domain wall,
# U(1), h = 0.05, maxdim 120, tol_trunc 1e-12, tol_basis 1e-10; methods bug1, bug2, tdvp1cbe, tdvp2 from
# one TDVP2-evolved start state with developed ranks.
#   task 0: L = 30, t0 = 15 (the calibration problem)      task 1: L = 60, t0 = 20 (the production problem)
# Timing: th-cl-hua only (--exclude generated from sinfo on the sbatch line), -t 1, BLAS 1 thread.
# Compliance (cluster_compliance.md re-read 12-23): (1) cluster, profiling; (2) test runs = p5suite
# 18905907, pxsmoke 18906686 (same solver calls); (3) 7 days; (4) 12G (cold image recompile 9.33G,
# 18440912; 12-16 rule; profile buffer default 10^6 frames ~ 8 MB); (5) -c 1, -t 1, OMP 1; (6) small,
# 2 tasks; (7) 1 node; (8) $SCRATCH paper-v5; (9) seffx + oom + EXIT greps.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v5/env.sh
banner; cd $NEW; J="julia -t 1 --startup-file=no --project=."
[ "$NEW" = "$D/src" ] || { echo "GATE-FAILED wrong tree $NEW"; exit 2; }
[ -s Manifest.toml ] || { echo "GATE-FAILED Manifest missing"; exit 2; }
[ -s paper/qmb/xx_three_method_profile.jl ] || { echo "GATE-FAILED profile driver missing"; exit 2; }
lengths=(30 60); start_times=(15 20)
length=${lengths[$SLURM_ARRAY_TASK_ID]}; start_time=${start_times[$SLURM_ARRAY_TASK_ID]}
O=$D/xxprof/L$length; mkdir -p $O
# compliance gate 2: the driver is new, so a tiny run of every method and every print must pass first
env PF_L=12 PF_T0=0.5 PF_MAXDIM=16 PF_WARM=1 PF_STEPS=2 PF_MINCOUNT=1 PF_METHODS=bug1,bug2,tdvp1cbe,tdvp2 \
    timeout -k 60 3600 $J paper/qmb/xx_three_method_profile.jl > $O/smoke.txt 2>&1; smoke_rc=$?
smoke_methods=$(grep -c "^END-METHOD" $O/smoke.txt)
echo "SMOKE-pxprof_L$length rc=$smoke_rc methods=$smoke_methods"
[ $smoke_rc -eq 0 ] && [ "$smoke_methods" = 4 ] || { echo "GATE-FAILED smoke"; tail -30 $O/smoke.txt; exit 3; }
s=$(date +%s)
env PF_L=$length PF_T0=$start_time PF_MAXDIM=120 PF_METHODS=bug1,bug2,tdvp1cbe,tdvp2 \
    /usr/bin/time -v -o $O/rss.txt timeout -k 60 518400 $J paper/qmb/xx_three_method_profile.jl > $O/profile.txt 2>&1; rc=$?
echo "EXIT-pxprof_L$length=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss.txt)K"
grep -E "^(START-STATE|UNPROFILED|COUNTERS|STAGE-TIMERS|PROFILE-DONE)" $O/profile.txt | cut -c1-240
[ $rc -eq 0 ] || tail -30 $O/profile.txt
echo ALL-DONE; exit $rc
