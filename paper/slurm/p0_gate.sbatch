#!/bin/bash
#SBATCH --job-name=pp0gate
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/pp0gate_%j.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/pp0gate_%j.err
# PAPER P0 GATE, ACCURACY ONLY (no wall is used; hov12kw/hov13sum are the timing jobs). Engine 20d333e
# (the suite of that commit runs in hov13sum 18339310). Compliance (cluster_compliance.md re-read 11-30):
# (1) cluster only; (2) first run of the paper drivers = this gate, small sizes; (3) 7 days; (4) 10G: cold
# precompile of a new tree path peaks at 8.26G (hov12kw), the drivers here < 2G (hov9fair 0.9G); (5) -c 1,
# julia -t 1; (6) small (<= 4 CPU); (7) 1 node; (8) $SCRATCH paper-v1 tree; (9) seffx + oom + EXIT greps.
# (a) cold precompile + FFTW in the stacked paper env, (b) paper/qmb/validate_references.jl,
# (c) XX driver smokes (U(1) L10; no symmetry L8), (d) XX DW L20 T10 OLD defaults (rank_tail +
# sequential Krylov) vs NEW defaults, p2/p4 dt .2/.4 (accuracy), (e) QTT heat smoke 2^6, (f) classical
# heat smoke 2^5/2^6 (every method).
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/env.sh
O=$D/p0; mkdir -p $O; fail=0; banner; cd $NEW
[ -s Manifest.toml ] || { echo "Manifest missing"; exit 2; }
[ -s paper/qmb/xx_dynamics.jl ] && [ -s paper/classical/heat_classical.jl ] || { echo "paper drivers missing"; exit 2; }
grep -q "mode::Symbol = :rank_adaptive" src/BUG/Randomised/cbe.jl || { echo "GATE-FAILED new defaults absent"; exit 2; }
stage() { name=$1; shift; s=$(date +%s); /usr/bin/time -v -o $O/rss_$name.txt timeout -k 60 14400 "$@" > $O/log_$name.txt 2>&1; rc=$?
  echo "EXIT-$name=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_$name.txt)K"; [ $rc -eq 0 ] || { fail=1; grep -E "Test Failed|Evaluated|ERROR|Error" $O/log_$name.txt | head -20; tail -15 $O/log_$name.txt; }; return $rc; }
J="julia -t 1 --startup-file=no --project=."
stage precompile $J -e 'using BondUpdateGalerkin; println("PRECOMPILE-OK")' || exit 1
stage fftw env JULIA_LOAD_PATH="@:$PAPERENV:@stdlib" $J -e 'using FFTW; println("FFTW-OK ", pathof(FFTW))'
stage validate $J paper/qmb/validate_references.jl; tail -3 $O/log_validate.txt
stage xx_smoke_U1 env PX_OUT=$O/xx_U1 PX_L=10 PX_SYMMETRY=U1 PX_T=1 PX_OBS=0.5 PX_HS=0.1,0.05 $J paper/qmb/xx_dynamics.jl; grep -E "^ARM" $O/log_xx_smoke_U1.txt
stage xx_smoke_none env PX_OUT=$O/xx_none PX_L=8 PX_SYMMETRY=none PX_T=1 PX_OBS=0.5 PX_HS=0.1 $J paper/qmb/xx_dynamics.jl; grep -E "^ARM" $O/log_xx_smoke_none.txt
C="HO_L=20 HO_T=10 HO_ORDERS=2,4 HO_DTS=0.2,0.4 HO_TOL=1e-4 HO_TRUNC=1e-5 HO_TDVP2=0"
stage xx_old_defaults env $C HO_RSVD=rank_tail HO_KRYLOV_RANK_RATIO=0 $J benchmarks/QMB/ClosedSystem/xx_higher_order_cost.jl $O/xx_old_defaults; grep -E "^ARM" $O/log_xx_old_defaults.txt
stage xx_new_defaults env $C $J benchmarks/QMB/ClosedSystem/xx_higher_order_cost.jl $O/xx_new_defaults; grep -E "^ARM" $O/log_xx_new_defaults.txt
for name in xx_old_defaults xx_new_defaults; do echo "== $name final rows (method order dt step time chi_max chi_exact sz_error status)"; awk -F, 'NR>1 && $13!="" && $13!="NaN" {print $1,$2,$3,$6,$7,$10,$11,$13,$14}' $O/$name/steps.csv | awk '{key=$2" "$3; last[key]=$0} END {for (k in last) print last[k]}' | sort; done
stage heat_smoke env PH_OUT=$O/heat PH_BITS=6 PH_NUS=1e-2 PH_T=0.5 PH_OBS=0.25 PH_HS=0.25 PH_TDVP_HS=0.0625 $J paper/qtts/heat2d.jl; grep -E "^GRID|^ARM" $O/log_heat_smoke.txt
stage classical_smoke env JULIA_LOAD_PATH="@:$PAPERENV:@stdlib" PC_OUT=$O/classical PC_BITS=5,6 PC_T=0.5 PC_OBS=0.25 PC_HS=0.25,0.125 $J paper/classical/heat_classical.jl; grep -E "^ARM" $O/log_classical_smoke.txt
for table in $O/xx_U1/runs.csv $O/xx_none/runs.csv $O/heat/runs.csv $O/classical/runs.csv; do
  [ -s $table ] && awk -F, -v name=$table 'NR==1 {for (i=1;i<=NF;i++) col[$i]=i; next} {rows++; if ($col["completed"]!="true") {bad++; print "  FAILED", $col["run_id"], $col["failure_reason"]}} END {print name, "rows=" rows, "failed=" bad+0}' $table; done
echo "EXIT-pp0gate=$fail"; echo ALL-DONE; exit $fail
