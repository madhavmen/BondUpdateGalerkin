#!/bin/bash
#SBATCH --job-name=pzevo
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0,2-6
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-computea,cip-cl-computeb,cip-cl-computec,met-cl-lx017,met-cl-lx018,met-cl-lx019,met-cl-lx020,met-cl-lx022,met-cl-lx024,th-cl-cappm17,th-cl-cappm18,th-cl-cappm21,th-cl-dell04,th-cl-dell05,th-cl-dell06,th-cl-dell07,th-cl-dell08,th-cl-dell09,th-cl-edger731,th-cl-lfycom1,th-cl-lfycom2,th-cl-naples01,th-cl-naples02,th-cl-naples03,th-cl-naples05,th-cl-naples06,th-cl-naples07,th-cl-naples08,th-cl-naples09,th-cl-naples10,th-cl-naples11,th-cl-naples12,th-cl-naples13,th-cl-naples14,th-cl-naples15,th-cl-naples16,th-cl-naples17,th-cl-naples18,th-cl-naples19,th-cl-naples20,th-cl-naples21,th-cl-naples22,th-cl-naples23,th-cl-naples24,th-cl-naples25,th-cl-naples26,th-cl-naples27,th-cl-naples28,th-cl-rome01n1,th-cl-rome01n2,th-cl-rome01n3,th-cl-rome01n4,th-cl-rome02n1,th-cl-rome02n2,th-cl-rome02n3,th-cl-rome02n4,th-cl-rome03n1,th-cl-rome03n2,th-cl-rome03n3,th-cl-rome03n4,th-cl-rome04n1,th-cl-rome04n2,th-cl-rome04n3,th-cl-rome04n4,th-cl-rome05n1,th-cl-rome05n2,th-cl-rome05n3,th-cl-rome05n4,th-cl-rome06n1,th-cl-rome06n3,th-cl-uv201,th-cl-uv202,th-cl-uv203,th-cl-uv301,th-cl-uv302
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v3/pzevo_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v3/pzevo_%A_%a.err
# HEISENBERG EVOLUTION (USER 12-04: "we dont do order runs for heisenberg, just evolution fot fixed dt =0.05
# BUG2 and TDVP2 site show the walltime, error growth with time, bond dimension growth with time and
# snapshots"). Replaces heisenberg_order.sbatch / heisenberg_workprecision.sbatch (pzorder 18436545-46 and
# pzwp 18436571-72 cancelled 12-04). SU(2) cut-and-join quench, h = 0.05, T = 10, BUG2 (default AND
# relaxed_cap work ceiling: the default ceiling starves the one-multiplet middle bond at the start) and
# two-site TDVP, two tolerance tiers sharing one start and one Richardson TDVP2 reference per task:
#   B = basis 1e-6 / trunc 1e-8 / TDVP2 trunc 1e-8 / root 1e-12 (the XX evolution runs' common setting)
#   C = 1e-8 / 1e-10 / 1e-10 / 1e-13 (tight: shows where truncation, not the step, sets the error growth)
# Recorded per arm: steps.csv (step wall, D_ret multiplets + D_ret_states per step -> bond dimension and
# cumulative wall versus time), snapshots.csv every PZ_OBS = 0.5 (E_psi, E_bond, middle entropy, the
# bond-dimension profile and -- PZ_BOND_WINDOW = L/2 -- the bond energies <S_j.S_j+1> of EVERY bond: the
# light-cone snapshots), reference.csv (the reference's profiles at the same times).
# Note (pzorder 18436545, 12-04): from this start E_psi is constant in time for every method -- the error
# is made in the first steps at the one-multiplet middle bond; E_bond carries the time dependence.
#   0  SU(2) nn L = 32        1  SU(2) nn L = 64 (submitted separately: --array=1 --mem=20G)
#   2-4  SU(2) power law alpha 1.5 / 2 / 3, L = 32
#   5  U(1) nn L = 32         6  U(1) power law alpha 2, L = 32  (SU(2) vs U(1) wall, USER 12-03 "expand
#      the basis in SU(2) efficiently"; U(1) ranks count STATES, so its caps are 3x the SU(2) multiplet caps)
# TIMING: th-cl-hua only (USER 12-02; every non-hua node of small excluded above), in parallel (USER 12-01), -t 1.
# Compliance (cluster_compliance.md re-read 12-04 from git HEAD): (1) cluster, timing; (2) test runs = pzval
# 18435369 (same driver, every model) and pzorder 18436545_0/_2/_3 (same driver and tree, h = 0.05 BUG2 /
# TDVP2 arms at L = 16, completed); (3) 7 days; (4) cancelled pzwp MaxRSS 1.5-2.4G (L = 32, T = 5, partial)
# and 5.0G (L = 64, partial) -> 8G for L = 32 and 20G for L = 64 at T = 10, over-requested ONCE (unmeasured
# at T = 10), re-sized from seffx; LurCGT databases node-local via env.sh; (5) -c 1, julia -t 1; (6) small;
# (7) 1 node; (8) $SCRATCH paper-v3/heisenberg/evolution; (9) seffx + oom + EXIT greps per task.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v3/env.sh
banner; cd $NEW; J="julia -t 1 --startup-file=no --project=."
task=$SLURM_ARRAY_TASK_ID; O=$D/heisenberg/evolution/task$task; mkdir -p $O; fail=0
run() {   # label, then ENV assignments; heisenberg_dynamics into $O/<label>
    local label=$1; shift; local s=$(date +%s)
    env PZ_OUT=$O/$label "$@" /usr/bin/time -v -o $O/rss_$label.txt timeout -k 60 518400 $J paper/qmb/heisenberg_dynamics.jl > $O/log_$label.txt 2>&1; local rc=$?
    echo "EXIT-$label=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_$label.txt)K"; grep -E "^ARM|^REFERENCE|^ED-CHECK|WARMUP-FAILED" $O/log_$label.txt | cut -c1-170
    [ $rc -eq 0 ] || { fail=1; tail -30 $O/log_$label.txt; }
}
TIERS_BC="1e-6/1e-8/1e-8/1e-12;1e-8/1e-10/1e-10/1e-13"
common="PZ_METHODS=bug2,tdvp2 PZ_HS=0.05 PZ_T=10 PZ_OBS=0.5 PZ_TIERS=$TIERS_BC PZ_VARIANTS=default,relaxed_cap PZ_TDVP_CONV=1e-12 PZ_REF_DT=0.00625"
su2_caps="PZ_MAXDIM=256 PZ_REF_MAXDIM=512"
u1_caps="PZ_MAXDIM=768 PZ_REF_MAXDIM=1536"
case $task in
0) run su2_nn_L32 $common $su2_caps PZ_SYMMETRY=SU2 PZ_MODEL=nn PZ_L=32 PZ_BOND_WINDOW=16 ;;
1) run su2_nn_L64 $common $su2_caps PZ_SYMMETRY=SU2 PZ_MODEL=nn PZ_L=64 PZ_BOND_WINDOW=32 ;;
2|3|4) alphas=(1.5 2 3); alpha=${alphas[$((task - 2))]}
   run su2_pl_a${alpha}_L32 $common $su2_caps PZ_SYMMETRY=SU2 PZ_MODEL=power_law PZ_ALPHAS=$alpha PZ_L=32 PZ_BOND_WINDOW=16 ;;
5) run u1_nn_L32 $common $u1_caps PZ_SYMMETRY=U1 PZ_MODEL=nn PZ_L=32 PZ_BOND_WINDOW=16 ;;
6) run u1_pl_a2_L32 $common $u1_caps PZ_SYMMETRY=U1 PZ_MODEL=power_law PZ_ALPHAS=2 PZ_L=32 PZ_BOND_WINDOW=16 ;;
esac
echo "EXIT-pzevo_$task=$fail"; echo ALL-DONE; exit $fail
