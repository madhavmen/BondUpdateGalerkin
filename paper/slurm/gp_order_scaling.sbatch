#!/bin/bash
#SBATCH --job-name=pgord
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-6
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pgord_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pgord_%A_%a.err
# FIGS 6-7 ORDER SCALING, ACCURACY ONLY (USER 12-03: BUG3/4 only show the order scaling; the timed
# comparison is BUG2 vs the order-2 TDVP2 midpoint in pf6 / pf7, so walls here are not compared):
#   0-3  soliton, Nx = 2^(8 + task), the pf6 problem and ladder: BUG3 / BUG4, TDVP2 CF4 (the consistent
#        order-4 TDVP2), Yoshida split step (order-4 classical)
#   4-6  vortex shedding 2^7 (box 64, the pf7 problem and ladder), gamma = 0 / 0.1 / 1: BUG3 / BUG4. Each
#        task relaxes its own start (one cache per task; the relaxation is deterministic, so it equals pf7's)
# Any allowed node (not hua-only): accuracy only. 6G: pf6 soliton peaked 1.5G (Nx 1024), the 2^7 vortex
# 2.4G with BUG2; BUG3 / BUG4 carry 2.4x / 3.6x wider frames; over-requested once, re-sized from seffx.
# Compliance (cluster_compliance.md): (1) cluster; (2) test runs = pf6 / pf7 (same drivers, same problems)
# and the pp3stage driver smokes; (3) 7 days; (4) 6G (above); (5) -c 1, -t 1; (6) small; (7) 1 node;
# (8) $SCRATCH paper-v2; (9) seffx + oom + EXIT greps per task.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/env.sh
banner; cd $NEW; JF="env JULIA_LOAD_PATH=@:$PAPERENV:@stdlib julia -t 1 --startup-file=no --project=."
task=$SLURM_ARRAY_TASK_ID; fail=0
if [ $task -le 3 ]; then
    bits=$((8 + task)); O=$D/order/fig6/Nx$((2**bits)); mkdir -p $O; s=$(date +%s)
    env PS_OUT=$O PS_BITS_X=$bits PS_BITS_Y=2 PS_T=16 PS_OBS=2 PS_HS=0.2,0.1,0.05,0.025,0.0125,0.00625 PS_REF_DT=1e-4 \
        PS_METHODS=bug3,bug4,tdvp2_cf4,split_step4 \
        PS_TOL_BASIS=1e-8 PS_TOL_TRUNC=1e-10 PS_TOL_STAGE=1e-11 PS_TDVP_TRUNC=1e-10 PS_TDVP_KRYLOV=1e-12 PS_MAXDIM=128 \
        /usr/bin/time -v -o $O/rss.txt timeout -k 60 518400 $JF paper/qtts/gpe_soliton.jl > $O/log.txt 2>&1; rc=$?
    label=soliton_Nx$((2**bits))
else
    gammas=(0 0.1 1); gamma=${gammas[$((task - 4))]}; O=$D/order/fig7/N128_gamma$gamma; mkdir -p $O; s=$(date +%s)
    env PW_OUT=$O PW_START_CACHE=$O/start_cache PW_RELAX_MAXDIM=128 PW_BITS=7 PW_BOX=64 PW_GAMMAS=$gamma PW_T=24 PW_OBS=2 \
        PW_HS=0.2,0.1,0.05 PW_METHODS=bug3,bug4 PW_MAXDIM=128 PW_MAP_METHODS=bug4 PW_MAP_H=0.1 PW_REF_DT=1e-3 \
        /usr/bin/time -v -o $O/rss.txt timeout -k 60 518400 $JF paper/qtts/vortex_shedding.jl > $O/log.txt 2>&1; rc=$?
    label=vortex_N128_gamma$gamma
fi
echo "EXIT-$label=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss.txt)K"
grep -E "^ARM|^REFERENCE|WARMUP-FAILED|DONE$" $O/log.txt | cut -c1-150 | tail -60; [ $rc -eq 0 ] || { fail=1; tail -30 $O/log.txt; }
echo "EXIT-pgord_$task=$fail"; echo ALL-DONE; exit $fail
