#!/bin/bash
#SBATCH --job-name=pzval
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-4
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v3/pzval_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v3/pzval_%A_%a.err
# HEISENBERG VALIDATION (USER 12-03: the XX study for the SU(2) Heisenberg chain and the SU(2)
# long-range Heisenberg chain at alpha = 1.5 / 2 / 3, cut-and-join local quench; paper/qmb/
# heisenberg_dynamics.jl). The test run before any production job (compliance item 2). Checks:
#   - the MPO normalisation pin (<H> of the dimer / Neel start from pair_mpo against the analytic value;
#     the driver stops on a failure), SU(2) and U(1), nearest-neighbour and power law;
#   - the cut-and-join start: imaginary-time BUG energy and variance of the cut Hamiltonian against the
#     exact half-chain ground-state energies (start.csv);
#   - the Yoshida-TDVP2 reference against exact diagonalisation of the quench, L = 8 / 12 / 16: bond
#     energies on the central window and the middle entropy (reference.csv), and its 2 dt estimate;
#   - smokes of every arm (BUG1-4, TDVP2) at L = 12 under SU(2) and U(1): E_psi, E_bond, ranks in
#     multiplets and states, the SU(2) / U(1) step-time breakdown.
#   0-2  validation only (PZ_VALIDATE=1): SU(2) nn, SU(2) power law (3 alphas), U(1) nn; L = 8, 12, 16
#   3-6  arms at L = 12, T = 1: SU(2) nn, SU(2) power law alpha = 2, U(1) nn, U(1) power law alpha = 2
# ACCURACY ONLY. Compliance (cluster_compliance.md re-read 12-03): (1) cluster (L = 16 ED, new SU(2)
# paths); (2) this IS the test run (small L, short T), production sized from it; (3) 7 days; (4) 6G,
# over-requested once (new class: SU(2) compiled at run time, no SU(2) precompile block; XX driver
# 1.1-1.2G warm; ED at L = 16: 2^16 sparse H with up to 120 pairs ~0.2G + 80 Lanczos vectors ~0.1G);
# (5) -c 1, julia -t 1; (6) small; (7) 1 node; (8) $SCRATCH paper-v2/heisenberg; (9) seffx + oom + EXIT.
# 12-03 RERUN on paper-v3 (pzval 18422027 on paper-v2 found: SU(2) BUG2-4 lost the norm -> the
# _polar_frame fix staged in v3; the Yoshida reference not fourth order -> Richardson TDVP2 at
# dt 0.005 / 0.01 / 0.02; U(1) starved by the default work ceiling at the D = 1 cut -> U(1) smokes
# also run the relaxed_cap arm; tasks 0-2 had stopped on the PZ_HS / PZ_OBS check, now skipped in
# validation mode). MaxRSS of pzval: 0.77-1.13G (sacct), 1.6G (time -v) -> 4G.
# 12-04 RERUN 2 (pzval 18423326: nearest-neighbour reference 5e-10 against ED, but TDVP2 FIRST order for the
# power law -> the reference now extrapolates dt / 2dt / 4dt (/8dt for its estimate) removing the dt and dt^2
# terms, PZ_REF_DT 0.00625; start variance 1e-14 (SU(2) L = 12 stopped at 2e-12: its 3.9e-7 ED mismatch);
# the default work ceiling starves BUG1/2 under SU(2) too -> arms with default AND relaxed_cap). Tasks:
#   0  SU(2) power law alpha 1.5, validation, L = 8, 12      1  alpha 3, validation, L = 8, 12
#   2  SU(2) nn, validation, L = 12 (tighter start)
#   3  U(1) power law alpha 2, arms L = 12 (default, relaxed_cap)   4  SU(2) power law alpha 2, arms L = 12 (same)
# MaxRSS of 18423326: 1.28-2.32G (time -v) -> 4G.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v3/env.sh
banner; cd $NEW; J="julia -t 1 --startup-file=no --project=."
task=$SLURM_ARRAY_TASK_ID; O=$D/heisenberg/validation2/task$task; mkdir -p $O
common="PZ_T=2 PZ_OBS=0.5 PZ_REF_DT=0.00625 PZ_REF_MAXDIM=512 PZ_ED_LIMIT=16 PZ_BOND_WINDOW=4"
arms="PZ_T=1 PZ_OBS=0.5 PZ_REF_DT=0.00625 PZ_REF_MAXDIM=512 PZ_ED_LIMIT=16 PZ_L=12 PZ_HS=0.1,0.05 PZ_VARIANTS=default,relaxed_cap       PZ_METHODS=bug1,bug2,bug3,bug4,tdvp2 PZ_TOL_BASIS=1e-8 PZ_TOL_TRUNC=1e-10 PZ_TDVP_TRUNC=1e-10 PZ_TOL_ROOT=1e-13"
case $task in
0) settings="$common PZ_VALIDATE=1 PZ_L=8,12 PZ_SYMMETRY=SU2 PZ_MODEL=power_law PZ_ALPHAS=1.5" ;;
1) settings="$common PZ_VALIDATE=1 PZ_L=8,12 PZ_SYMMETRY=SU2 PZ_MODEL=power_law PZ_ALPHAS=3" ;;
2) settings="$common PZ_VALIDATE=1 PZ_L=12 PZ_SYMMETRY=SU2 PZ_MODEL=nn" ;;
3) settings="$arms PZ_SYMMETRY=U1 PZ_MODEL=power_law PZ_ALPHAS=2" ;;
4) settings="$arms PZ_SYMMETRY=SU2 PZ_MODEL=power_law PZ_ALPHAS=2" ;;
esac
s=$(date +%s)
env PZ_OUT=$O $settings /usr/bin/time -v -o $O/rss.txt timeout -k 60 518400 $J paper/qmb/heisenberg_dynamics.jl > $O/log.txt 2>&1; rc=$?
echo "EXIT-pzval_$task=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss.txt)K"
grep -E "^PIN|^REFERENCE|^ED-CHECK|^ARM|WARMUP-FAILED" $O/log.txt | cut -c1-230
[ $rc -eq 0 ] || tail -40 $O/log.txt
echo ALL-DONE; exit $rc
