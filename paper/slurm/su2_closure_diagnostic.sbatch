#!/bin/bash
#SBATCH --job-name=pzdiag
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --array=0-2
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pzdiag_%A_%a.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/pzdiag_%A_%a.err
# SU(2) BUG2-4 NORM COLLAPSE DIAGNOSTIC (pzval 18422027 tasks 3-4: <psi|psi> -> 0 by t = 0.5 for p >= 2
# under SU(2) only; BUG1, TDVP2 and every U(1) order keep the norm). paper/qmb/su2_closure_diagnostic.jl:
# norm and TDVP2 fidelity after each of 5 steps, every order, one engine knob changed at a time.
#   0  SU(2) cut-and-join start, L = 8     1  SU(2) dimer start (bulk quench), L = 8     2  U(1) cut start (control)
# Compliance (cluster_compliance.md re-read 12-03): (1) cluster (no local Julia); (2) test run = pzval
# (same tree, same models); (3) 7 days; (4) 3G: pzval L = 12 MaxRSS 1.13-1.63G (/usr/bin/time 1.6G);
# (5) -c 1, -t 1; (6) small; (7) 1 node; (8) $SCRATCH paper-v2/heisenberg; (9) seffx + oom + EXIT.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2/env.sh
banner; cd $NEW; task=$SLURM_ARRAY_TASK_ID; O=$D/heisenberg/diagnostic; mkdir -p $O
case $task in
0) settings="PD_SYMMETRY=SU2 PD_START=cut" ;;
1) settings="PD_SYMMETRY=SU2 PD_START=dimer" ;;
2) settings="PD_SYMMETRY=U1 PD_START=cut" ;;
esac
s=$(date +%s)
env $settings /usr/bin/time -v -o $O/rss_$task.txt timeout -k 60 86400 julia -t 1 --startup-file=no --project=. paper/qmb/su2_closure_diagnostic.jl > $O/log_$task.txt 2>&1; rc=$?
echo "EXIT-pzdiag_$task=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_$task.txt)K"
grep -E "^SETUP|^p=" $O/log_$task.txt | cut -c1-400
[ $rc -eq 0 ] || tail -30 $O/log_$task.txt
echo ALL-DONE; exit $rc
