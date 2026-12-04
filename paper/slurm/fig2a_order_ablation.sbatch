#!/bin/bash
#SBATCH --job-name=pf2abl
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-4
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf2abl_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf2abl_%A_%a.err
# FIG 2(a) / §4.2 OBSERVED-ORDER ABLATION, ACCURACY ONLY. pf2order 18365324 (XX DW, N = 12, T = 2,
# both tolerance tiers identical to 3 digits): the default BUG p = 1/2/3/4 converges at GLOBAL order
# 2.0 / 3.0 / 4.0 / 5.0 (TDVP2 2.0), one above the plan's fixed-T global order p (§4.2). Question:
# which part of the default step supplies the extra order? One variant per task, same grid as Fig 2(a)
# tier A (basis 1e-6 / trunc 1e-8 / root 1e-12 at h = 0.2, scaled (h/0.2)^(p+1)), h = 0.2 ... 0.0125:
#   default        the engine default (ranked residual-weighted adaptive Krylov) = the 18365324 rows
#   sequential     unranked adaptive Krylov (krylov_rank_tol = 0)
#   krylov_depth1  local Krylov stage stopped at depth 1 (no residual control)
#   krylov_depth2  ... at depth 2
#   checked        the validated closure loop (closure_checks = true)
# If a depth-1 Krylov stage still gives p + 1, the extra order is not from the adaptive Krylov depth.
# Compliance (re-read 12-01): (1) cluster; (2) same driver/class as pf2order 18365324 (L = 12 ran
# clean); (3) 7 days; (4) 2G: 18365324_0/1 MaxRSS 1.16-1.18G (time -v) / 0.69-0.70G (sacct), warm
# image; (5) -c 1, -t 1; (6) small, 5 tasks; (7) 1 node; (8) $SCRATCH paper-v1; (9) seffx + oom + EXIT.
# 12-03 USER RERUN (paper-v2, tree 4afeebf + missfix): timed comparisons are BUG1/2 vs two-site TDVP (same
# integration order); BUG3/4 only show the order scaling (accuracy jobs). Krylov recurrence per problem:
# XX Lanczos, heat Arnoldi, GP Arnoldi (ranked, residual-integral stop; paper/common/bug_options.jl).
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/env.sh
variants=(default sequential krylov_depth1 krylov_depth2 checked); variant=${variants[$SLURM_ARRAY_TASK_ID]}
O=$D/fig2a_ablation/L12_$variant; mkdir -p $O; banner; cd $NEW
J="julia -t 1 --startup-file=no --project=."
# wiring gate: the variant parses and its keywords reach the step's options record
$J -e 'using BondUpdateGalerkin, BondUpdateGalerkin.BUG; include("paper/common/bug_options.jl"); v = ARGS[1]; println("VARIANT ", v, " ", bug_variant(v), " ", bug_option_record(v, 2))' $variant > $O/gate.txt 2>&1; rc=$?
cat $O/gate.txt; [ $rc -eq 0 ] || { echo "EXIT-pf2abl=1 (variant gate)"; exit 1; }
s=$(date +%s)
env PX_TOL_BASIS=1e-6 PX_TOL_TRUNC=1e-8 PX_TOL_ROOT=1e-12 PX_OUT=$O PX_L=12 PX_STATE=dw PX_SYMMETRY=U1 PX_T=2 \
    PX_OBS=0.4 PX_HS=0.2,0.1,0.05,0.025,0.0125 PX_METHODS=bug1,bug2,bug3,bug4 PX_VARIANTS=$variant \
    PX_TOL_SCALING=order PX_MAXDIM=256 PX_TDVP_CONV=1e-12 \
    /usr/bin/time -v -o $O/rss.txt timeout -k 60 518400 $J paper/qmb/xx_dynamics.jl > $O/log.txt 2>&1; rc=$?
echo "EXIT-pf2abl_$variant=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss.txt)K"
grep -E "^ARM|^WARMUP" $O/log.txt; [ $rc -eq 0 ] || tail -30 $O/log.txt
echo ALL-DONE; exit $rc
