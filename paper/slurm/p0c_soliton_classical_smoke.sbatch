#!/bin/bash
#SBATCH --job-name=pp0c
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/pp0c_%j.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/pp0c_%j.err
# PAPER P0c, ACCURACY ONLY: the full-grid GPE baselines (paper/classical/gpe_classical.jl, split-step
# Fourier with the FD symbol + exact pointwise nonlinear substep; trapezoidal CN with Newton on the
# doubled real system) through the soliton driver at 2^8 x 4, T = 2, h = 0.2 / 0.1 / 0.05. Expected:
# both order 2 against the RK4 reference (error ratio ~4 per halving), mass conserved to the Newton
# tolerance (cn_newton) / roundoff (split_step), energy drift O(h^2) for split_step.
# Compliance (re-read before submission): (1) cluster; (2) first classical GPE run = this smoke, small;
# (3) 7 days; (4) 2G: pp0b 18365323 soliton smoke MaxRSS 1.21G (time -v) / 1.07G (sacct, incl. the
# validate stage), dense 1024-point fields are KB, the doubled real Jacobian 2048^2 sparse LU < 10 MB; (5) -c 1, -t 1;
# (6) small; (7) 1 node; (8) $SCRATCH paper-v1; (9) seffx + oom + EXIT greps.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/env.sh
O=$D/p0c; mkdir -p $O; fail=0; banner; cd $NEW
J="julia -t 1 --startup-file=no --project=."
s=$(date +%s); env JULIA_LOAD_PATH="@:$PAPERENV:@stdlib" PS_OUT=$O/soliton PS_BITS_X=8 PS_T=2 PS_OBS=1 \
    PS_HS=0.2,0.1,0.05 PS_REF_DT=1e-4 PS_METHODS=split_step,cn_newton \
    /usr/bin/time -v -o $O/rss_soliton.txt timeout -k 60 14400 $J paper/qtts/gpe_soliton.jl > $O/log_soliton.txt 2>&1; rc=$?
echo "EXIT-soliton=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_soliton.txt)K"; grep -E "^GRID|^ARM" $O/log_soliton.txt; [ $rc -eq 0 ] || { fail=1; tail -40 $O/log_soliton.txt; }
echo "EXIT-pp0c=$fail"; echo ALL-DONE; exit $fail
