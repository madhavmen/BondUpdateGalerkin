#!/bin/bash
#SBATCH --job-name=pxvar1
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-6
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v5/pxvar1_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v5/pxvar1_%A_%a.err
# USER 12-23: "repeat the variant study on BUG1 too" -- BUG1 is the fair timed partner of both TDVPs
# (all globally O(h^2)), so the randomised-CBE and Krylov-scheme comparison of
# xx_cbe_krylov_variants.sbatch (pxvar, BUG2) is repeated on BUG1, arm for arm and setting for setting.
# BUG1 runs the same half-sweep CBE and local Krylov stage (half_sweeps.jl `_krylov_enrich` is not
# order-gated; only the frontier closure is order > 1), so every arm is a real deviation for BUG1 too.
# Problem: XX domain wall, U(1), L = 30, h = 0.05, T = 30, maxdim 40 / 80 / 120, tol_trunc 1e-12,
# tol_basis 1e-10, root 1e-12, E_z vs free fermions.
# Arms (paper/common/bug_options.jl): 0 default (holdout ranked RSVD + residual Krylov); 1-3 fixed RSVD
# (oversampling W, retention R) = (4,2), (8,4), (16,8); 4-6 Krylov capped at N = 2, 4, 8 vectors.
# Timing: th-cl-hua only (--exclude generated from sinfo on the sbatch line), -t 1, in parallel (USER 12-01).
# Compliance (cluster_compliance.md re-read 12-23): (1) cluster, timing; (2) test runs = pxsmoke 18906686
# (variant arms), pxorder L12 tasks of 18906246 (bug1 path, EXIT 0, MaxRSS 1.19G); (3) 7 days; (4) 12G
# (cold precompile 7.93G, p5suite 18905907; 12-16 rule); (5) -c 1, -t 1, OMP 1; (6) small, 7 tasks;
# (7) 1 node; (8) $SCRATCH paper-v5; (9) seffx + oom + EXIT greps.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v5/env.sh
banner; cd $NEW; J="julia -t 1 --startup-file=no --project=."
[ "$NEW" = "$D/src" ] || { echo "GATE-FAILED wrong tree $NEW"; exit 2; }
[ -s Manifest.toml ] || { echo "GATE-FAILED Manifest missing"; exit 2; }
grep -q "fixed_cbe_w" paper/common/bug_options.jl || { echo "GATE-FAILED fixed_cbe_wW_rR variant absent"; exit 2; }
variants=(default fixed_cbe_w4_r2 fixed_cbe_w8_r4 fixed_cbe_w16_r8 krylov_depth2 krylov_depth4 krylov_depth8)
variant=${variants[$SLURM_ARRAY_TASK_ID]}
O=$D/xxvar_bug1/$variant; mkdir -p $O; s=$(date +%s)
env PX_OUT=$O PX_L=30 PX_STATE=dw PX_SYMMETRY=U1 PX_T=30 PX_OBS=0.5 PX_HS=0.05 PX_MAXDIM=40,80,120 \
    PX_METHODS=bug1 PX_VARIANTS=$variant PX_TOL_TRUNC=1e-12 PX_TOL_BASIS=1e-10 PX_TOL_ROOT=1e-12 PX_SEEDS=1 \
    /usr/bin/time -v -o $O/rss.txt timeout -k 60 518400 $J paper/qmb/xx_dynamics.jl > $O/log.txt 2>&1; rc=$?
echo "EXIT-pxvar1_$variant=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss.txt)K"
grep -E "^ARM|WARMUP-FAILED" $O/log.txt | cut -c1-200; [ $rc -eq 0 ] || tail -30 $O/log.txt
echo ALL-DONE; exit $rc
