#!/bin/bash
#SBATCH --job-name=pf4order
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-5
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf4order_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf4order_%A_%a.err
# FIG 4(a), plan §5.1 order test: periodic 2D heat, multiscale start, N = 32/64/128 x nu = 0.01/0.1,
# T = 1, observations every 0.25; BUG p = 1-4 at h = 0.25 ... 0.015625 (tolerances order-scaled by
# qtt_bug_step!, tol_basis 1e-8 / tol_trunc 1e-10 at h_ref 0.1), TDVP2 at h = 0.25 ... 0.00390625 (its
# own truncation 1e-12, local exponential 1e-12; unstable points kept as failures), and the classical
# solvers (CN FFT/sparse/CG/dense, BE, Radau IIA 5) at the BUG steps, the same field and reference.
# ACCURACY ONLY (walls not used). Compliance (re-read 12-01): (1) cluster; (2) pp0gate 18339589 ran both
# heat drivers (2^5-2^6); (3) 7 days; (4) 2G: pp0gate heat/classical smokes MaxRSS 1.11G, 2^7 dense
# reference fields 128^2 small (first of class at 2^7); (5) -c 1, -t 1 (BLAS/FFTW 1 thread);
# (6) small, 6 tasks; (7) 1 node; (8) $SCRATCH paper-v1; (9) seffx + oom + EXIT greps per task.
# 12-03 USER RERUN (paper-v2, tree 4afeebf + missfix): timed comparisons are BUG1/2 vs two-site TDVP (same
# integration order); BUG3/4 only show the order scaling (accuracy jobs). Krylov recurrence per problem:
# XX Lanczos, heat Arnoldi, GP Arnoldi (ranked, residual-integral stop; paper/common/bug_options.jl).
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/env.sh
cases=("5 0.01" "5 0.1" "6 0.01" "6 0.1" "7 0.01" "7 0.1"); set -- ${cases[$SLURM_ARRAY_TASK_ID]}; bits=$1; nu=$2
O=$D/fig4a/N$((2**bits))_nu$nu; mkdir -p $O; banner; cd $NEW; fail=0
J="julia -t 1 --startup-file=no --project=."
BUG_HS=0.25,0.125,0.0625,0.03125,0.015625
s=$(date +%s)
env PH_OUT=$O/qtt PH_BITS=$bits PH_NUS=$nu PH_INIT=multiscale PH_T=1 PH_OBS=0.25 PH_HS=$BUG_HS \
    PH_TDVP_HS=$BUG_HS,0.0078125,0.00390625 PH_METHODS=bug1,bug2,bug3,bug4,tdvp2 PH_TOL_BASIS=1e-8 \
    PH_TOL_TRUNC=1e-10 PH_TDVP_TRUNC=1e-12 PH_TDVP_KRYLOV=1e-12 PH_MAXDIM=128 \
    /usr/bin/time -v -o $O/rss_qtt.txt timeout -k 60 518400 $J paper/qtts/heat2d.jl > $O/log_qtt.txt 2>&1; rc=$?
echo "EXIT-qtt=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_qtt.txt)K"; grep -E "^GRID|^ARM" $O/log_qtt.txt; [ $rc -eq 0 ] || { fail=1; tail -30 $O/log_qtt.txt; }
s=$(date +%s)
env JULIA_LOAD_PATH="@:$PAPERENV:@stdlib" PC_OUT=$O/classical PC_BITS=$bits PC_NUS=$nu PC_INIT=multiscale PC_T=1 \
    PC_OBS=0.25 PC_HS=$BUG_HS /usr/bin/time -v -o $O/rss_classical.txt timeout -k 60 86400 $J paper/classical/heat_classical.jl > $O/log_classical.txt 2>&1; rc=$?
echo "EXIT-classical=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_classical.txt)K"; grep -E "^ARM" $O/log_classical.txt; [ $rc -eq 0 ] || { fail=1; tail -30 $O/log_classical.txt; }
echo "EXIT-pf4order=$fail"; echo ALL-DONE; exit $fail
