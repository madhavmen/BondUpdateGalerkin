#!/bin/bash
#SBATCH --job-name=pzorder
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-7
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v3/pzorder_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v3/pzorder_%A_%a.err
# HEISENBERG ORDER TEST (USER 12-03, the XX Fig 2a analogue): SU(2) cut-and-join quench, BUG1-4 (engine
# defaults, Lanczos) and TDVP2, h = 0.2 ... 0.00625 (five halvings), tolerances scaled as (h / 0.2)^(p+1)
# (§2.2) from tier B (basis 1e-8 / trunc 1e-10 / root 1e-13), T = 2, observations every 0.4; E_psi against
# the TDVP2 reference extrapolated in dt and dt^2 (dt 0.00625 ... 0.05), E_bond, and at L = 16 the reference against
# exact diagonalisation. Every BUG order with the default AND the relaxed (maxdim) work ceiling: the default
# per-bond ceiling starves BUG1/2 at the one-multiplet bonds around the cut (pzval 18423326). BUG3/4 here ONLY (USER 12-03: higher orders show the order scaling, not timing).
#   0  nn L = 16     1  nn L = 32
#   2  power law alpha 1.5, L = 16    3  alpha 2, L = 16    4  alpha 3, L = 16
#   5  alpha 1.5, L = 32              6  alpha 2, L = 32    7  alpha 3, L = 32
# ACCURACY ONLY (any allowed node). Compliance (cluster_compliance.md re-read 12-03): (1) cluster;
# (2) test run = pzval 18435369 (same driver, L <= 12, every model, BUG1-4 + TDVP2); (3) 7 days;
# (4) pzval MaxRSS 1.5G at L = 12 -> 4G for L = 16 (tasks 0, 2-4), 6G for L = 32 (tasks 1, 5-7), over-requested once; (5) -c 1, julia -t 1; (6) small; (7) 1 node; (8) $SCRATCH paper-v3/heisenberg;
# (9) seffx + oom + EXIT greps per task.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v3/env.sh
banner; cd $NEW; J="julia -t 1 --startup-file=no --project=."
cases=("nn 16 0" "nn 32 0" "power_law 16 1.5" "power_law 16 2" "power_law 16 3" "power_law 32 1.5" "power_law 32 2" "power_law 32 3")
set -- ${cases[$SLURM_ARRAY_TASK_ID]}; model=$1; length=$2; alpha=$3
O=$D/heisenberg/order/${model}_L${length}_a${alpha}; mkdir -p $O
s=$(date +%s)
env PZ_OUT=$O PZ_MODEL=$model PZ_ALPHAS=$alpha PZ_L=$length PZ_SYMMETRY=SU2 PZ_T=2 PZ_OBS=0.4 \
    PZ_HS=0.2,0.1,0.05,0.025,0.0125,0.00625 PZ_METHODS=bug1,bug2,bug3,bug4,tdvp2 PZ_TOL_SCALING=order \
    PZ_TOL_BASIS=1e-8 PZ_TOL_TRUNC=1e-10 PZ_TDVP_TRUNC=1e-10 PZ_TOL_ROOT=1e-13 PZ_TDVP_CONV=1e-13 PZ_MAXDIM=256 \
    PZ_REF_DT=0.00625 PZ_REF_MAXDIM=512 PZ_ED_LIMIT=16 PZ_WARMUP=short PZ_VARIANTS=default,relaxed_cap \
    /usr/bin/time -v -o $O/rss.txt timeout -k 60 518400 $J paper/qmb/heisenberg_dynamics.jl > $O/log.txt 2>&1; rc=$?
echo "EXIT-pzorder_${model}_L${length}_a${alpha}=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss.txt)K"
grep -E "^PIN|^REFERENCE|^ED-CHECK|^ARM|WARMUP-FAILED" $O/log.txt | cut -c1-200
[ $rc -eq 0 ] || tail -30 $O/log.txt
echo ALL-DONE; exit $rc
