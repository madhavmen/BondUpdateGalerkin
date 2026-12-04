#!/bin/bash
#SBATCH --job-name=pp1fix2
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=7-00:00:00
#SBATCH --constraint=x86-64-v3
#SBATCH --exclude=cip-cl-compute5,cip-cl-compute6,cip-cl-compute7,cip-cl-compute8,cip-cl-compute9,cip-cl-computea,cip-cl-computeb,cip-cl-computec,th-cl-dell03,th-cl-262h01n1,th-cl-262h01n2,th-cl-262h01n3,th-cl-262h01n4,th-cl-262h02n1,th-cl-262h02n2,th-cl-262h02n3,th-cl-262h02n4,th-cl-262h03n1,th-cl-262h03n2,th-cl-262h03n3,th-cl-262h03n4,th-cl-262h04n1,th-cl-262h04n2,th-cl-262h04n3,th-cl-262h04n4,th-cl-262h05n2,th-cl-262h05n3,th-cl-262h05n4,th-cl-262h06n1,th-cl-262h06n2,th-cl-262h06n4
#SBATCH --output=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/pp1fix2_%j.out
#SBATCH --error=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/pp1fix2_%j.err
# PAPER P1 SECOND FIX SMOKE, ACCURACY ONLY, the 12-01 driver changes not covered by pp1fix:
#   soliton   gpe_soliton writes profiles.csv (Fig. 6a: every method at PS_PROFILE_H, the reference and
#             the analytic soliton at t = 0 and every observation)
#   shedding  vortex_shedding PW_START_CACHE / PW_RELAX_MAXDIM: two runs with different gamma into
#             separate output dirs share ONE cached start (the second must not relax again)
#   headers   records.jl CsvTable header fix: every new table's first line is its header
#   frozen    bug2_frozen (the §6.1 frozen-density BUG ablation) through both GP drivers
# Compliance (re-read 12-01 from git HEAD:cluster_compliance.md): (1) cluster; (2) THIS is the test
# run, tiny sizes; (3) 7 days; (4) 3G: pp1smoke soliton 1.34G, shedding 1.57G (same sizes); (5) -c 1,
# -t 1; (6) small; (7) 1 node; (8) $SCRATCH paper-v1; (9) seffx + oom + EXIT greps.
set -u; source /scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1/env.sh
O=$D/p1fix2; rm -rf $O; mkdir -p $O; fail=0; banner; cd $NEW
JF="env JULIA_LOAD_PATH=@:$PAPERENV:@stdlib julia -t 1 --startup-file=no --project=."
stage() {
    local name=$1; shift; local s=$(date +%s)
    /usr/bin/time -v -o $O/rss_$name.txt timeout -k 60 7200 "$@" > $O/$name.txt 2>&1; local rc=$?
    echo "EXIT-$name=$rc WALL=$(( $(date +%s) - s ))s MAXRSS=$(rss $O/rss_$name.txt)K"
    grep -E "DONE$|^GRID|^ARM|^REFERENCE|WARMUP-FAILED" $O/$name.txt | cut -c1-150 | head -30
    [ $rc -eq 0 ] || { fail=1; tail -30 $O/$name.txt; }
}
stage soliton env PS_OUT=$O/soliton PS_BITS_X=7 PS_T=1 PS_OBS=0.5 PS_HS=0.1,0.05 PS_REF_DT=1e-4 PS_METHODS=bug2,bug2_frozen,tdvp2_mid,split_step $JF paper/qtts/gpe_soliton.jl
for gamma in 0.1 1; do
    stage shedding_g$gamma env PW_OUT=$O/shedding_g$gamma PW_START_CACHE=$O/start_cache PW_RELAX_MAXDIM=32 PW_BITS=5 PW_BOX=16 \
        PW_T=1 PW_OBS=0.5 PW_HS=0.1 PW_RELAX=0.5 PW_GAMMAS=$gamma PW_METHODS=bug2,bug2_frozen,split_step PW_MAP_METHODS=bug2 $JF paper/qtts/vortex_shedding.jl
done
echo "== checks"
ls $O/start_cache; [ $(ls $O/start_cache/*.jls | wc -l) -eq 1 ] && echo "CACHE-SHARED-OK" || { echo "CACHE-SHARED-FAIL"; fail=1; }
[ ! -e $O/shedding_g0.1/start_N32_box16.0_relax0.5_chi32.jls ] && echo "CACHE-NOT-IN-OUTDIR-OK" || { echo "CACHE-IN-OUTDIR-FAIL"; fail=1; }
awk -F, 'NR > 1 { methods[$2] = 1 } END { for (m in methods) printf "%s ", m; print "" }' $O/soliton/profiles.csv
grep -c . $O/soliton/profiles.csv
for table in $(find $O -name "*.csv"); do
    head -1 $table | grep -qE "^(run_id|bits|file|case|t,|chain_N)" && echo "HEADER-OK $table" || { echo "HEADER-MISSING $table"; fail=1; }
done
echo "EXIT-pp1fix2=$fail"; echo ALL-DONE; exit $fail
