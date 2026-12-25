#!/bin/bash
#SBATCH --job-name=pxorder
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-3
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v5/pxorder_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v5/pxorder_%A_%a.err
# USER 12-23 XX higher order: the scaling of the GLOBAL error with h, BUG p = 1-4 and TDVP2 (the only plot
# exempt from the uniform L = 60 setting). fig2a_xx_order.sbatch rerun on the paper-v5 tree (USER 12-03:
# every run on the latest committed HEAD; paper-v2 ran 4afeebf): XX domain wall, U(1), N = 12 and 16,
# T = 2, h = 0.2 ... 0.00625, tolerances scaled as (h / 0.2)^(p+1), tiers A (1e-6 / 1e-8 / 1e-12) and
# B (1e-8 / 1e-10 / 1e-13); E_psi from Slater determinants. Expected slope p + 1 (USER 12-23, Lubich).
# ACCURACY ONLY (walls not used): any v3 node outside cip / th-cl-262h (--exclude on the sbatch line).
# Compliance (cluster_compliance.md re-read 12-23): (1) cluster only; (2) test run = pf2order (same
# script, paper-v2, green); (3) 7 days; (4) 12G (pf2order MaxRSS ~1.2G warm; cold recompile 9.33G,
# 12-16 rule); (5) -c 1, -t 1; (6) small, 4 tasks; (7) 1 node; (8) $SCRATCH paper-v5; (9) seffx + oom + EXIT.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v5/env.sh
cases=("12 A" "12 B" "16 A" "16 B"); set -- ${cases[$SLURM_ARRAY_TASK_ID]}; length=$1; tier=$2
[ $tier = A ] && tols="PX_TOL_BASIS=1e-6 PX_TOL_TRUNC=1e-8 PX_TOL_ROOT=1e-12" || tols="PX_TOL_BASIS=1e-8 PX_TOL_TRUNC=1e-10 PX_TOL_ROOT=1e-13"
O=$D/xxorder/L${length}_tier$tier; mkdir -p $O; banner; cd $NEW
[ -s Manifest.toml ] || { echo "GATE-FAILED Manifest missing"; exit 2; }
s=$(date +%s)
env $tols PX_OUT=$O PX_L=$length PX_STATE=dw PX_SYMMETRY=U1 PX_T=2 PX_OBS=0.4 PX_HS=0.2,0.1,0.05,0.025,0.0125,0.00625 \
    PX_METHODS=bug1,bug2,bug3,bug4,tdvp2 PX_TOL_SCALING=order PX_MAXDIM=256 PX_TDVP_CONV=1e-12 \
    /usr/bin/time -v -o $O/rss.txt timeout -k 60 518400 julia -t 1 --startup-file=no --project=. paper/qmb/xx_dynamics.jl > $O/log.txt 2>&1; rc=$?
echo "EXIT-pxorder_L${length}_$tier=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss.txt)K"
grep -E "^ARM" $O/log.txt; [ $rc -eq 0 ] || tail -30 $O/log.txt
echo ALL-DONE; exit $rc
