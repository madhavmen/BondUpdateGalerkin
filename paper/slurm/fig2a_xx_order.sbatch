#!/bin/bash
#SBATCH --job-name=pf2order
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-3
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf2order_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pf2order_%A_%a.err
# FIG 2(a), plan §4.1 "clean temporal-order test": XX domain wall, U(1), N = 12 and 16, T = 2,
# h = 0.2 ... 0.00625 (six halvings), BUG p = 1-4 (engine defaults) and TDVP2; tolerances scaled as
# (h / 0.2)^(p+1) (§2.2), two tiers (A: basis 1e-6 / trunc 1e-8 / root 1e-12, B: 1e-8 / 1e-10 / 1e-13)
# to show temporal-error dominance; E_psi from Slater determinants, E_z, drifts at t = 0.4 ... 2.
# ACCURACY ONLY (walls not used). Compliance (cluster_compliance.md re-read): (1) cluster only;
# (2) test run = pp0gate 18339589 (same driver, L <= 10); (3) 7 days; (4) 2G: pp0gate XX driver stages
# MaxRSS 1.11-1.14G on the warm image, L = 16 adds the 12870-amplitude reference (first of class); (5) -c 1, julia -t 1; (6) small, 4 array tasks; (7) 1 node; (8) $SCRATCH paper-v1;
# (9) seffx + oom + EXIT greps per task.
# 12-03 USER RERUN (paper-v2, tree 4afeebf + missfix): timed comparisons are BUG1/2 vs two-site TDVP (same
# integration order); BUG3/4 only show the order scaling (accuracy jobs). Krylov recurrence per problem:
# XX Lanczos, heat Arnoldi, GP Arnoldi (ranked, residual-integral stop; paper/common/bug_options.jl).
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/env.sh
cases=("12 A" "12 B" "16 A" "16 B"); set -- ${cases[$SLURM_ARRAY_TASK_ID]}; length=$1; tier=$2
[ $tier = A ] && tols="PX_TOL_BASIS=1e-6 PX_TOL_TRUNC=1e-8 PX_TOL_ROOT=1e-12" || tols="PX_TOL_BASIS=1e-8 PX_TOL_TRUNC=1e-10 PX_TOL_ROOT=1e-13"
O=$D/fig2a/L${length}_tier$tier; mkdir -p $O; banner; cd $NEW
s=$(date +%s)
env $tols PX_OUT=$O PX_L=$length PX_STATE=dw PX_SYMMETRY=U1 PX_T=2 PX_OBS=0.4 PX_HS=0.2,0.1,0.05,0.025,0.0125,0.00625 \
    PX_METHODS=bug1,bug2,bug3,bug4,tdvp2 PX_TOL_SCALING=order PX_MAXDIM=256 PX_TDVP_CONV=1e-12 \
    /usr/bin/time -v -o $O/rss.txt timeout -k 60 518400 julia -t 1 --startup-file=no --project=. paper/qmb/xx_dynamics.jl > $O/log.txt 2>&1; rc=$?
echo "EXIT-fig2a_L${length}_$tier=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss.txt)K"
grep -E "^ARM" $O/log.txt; [ $rc -eq 0 ] || tail -30 $O/log.txt
echo ALL-DONE; exit $rc
