#!/bin/bash
# 12-03 USER rerun of every paper figure (run cluster-side: `ssh lmu-hpc bash -s < p3_setup_and_submit.sh`,
# after the tree tarball is unpacked into $D/src_4afeebf). Builds paper-v2 next to paper-v1 (v1 keeps the
# 4bf9405 results), submits the stage + gate job, then every figure job afterok on it, IN PARALLEL
# (USER 12-01): timing jobs on th-cl-hua only (USER 12-02), accuracy jobs on any allowed node. --mem from
# the paper-v1 MaxRSS of the same task (seffx / rss.txt), over-requested where the v1 task was close.
set -u
V1=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v1
D=/scratch/m/Madhav.Menon/bondupdategalerkin/2026-11-30-paper-v2
NEW=$D/src_4afeebf
cd $D || exit 1
[ -d $NEW/src ] && [ -d $NEW/paper/slurm ] || { echo "ABORT: tree missing in $NEW"; exit 1; }
cp $V1/src_4bf9405/Manifest.toml $NEW/Manifest.toml      # Project.toml identical (md5 da31b389...)
cmp -s $V1/src_4bf9405/Project.toml $NEW/Project.toml || { echo "ABORT: Project.toml differs from v1"; exit 1; }
find $NEW/paper -type f \( -name "*.jl" -o -name "*.sbatch" -o -name "*.sh" \) -exec sed -i 's/\r$//' {} +
echo "4afeebf (perf/higher-order HEAD 12-03: Lanczos periodic reorth off, Krylov weight / allocation / QTT overhead speed-ups) + missfix (_projection_miss per-site retag, test_step_gauge_centre.jl; uncommitted) + paper-v2 (Krylov recurrence per problem: XX lanczos, heat / GP arnoldi; BUG1/2 vs TDVP2 timed, BUG3/4 order only)" > $NEW/commit.txt
sed -e "s|^D=.*|D=$D|" -e "s|^NEW=.*|NEW=\$D/src_4afeebf|" -e 's|^export PAPER_COMMIT=.*|export PAPER_COMMIT="4afeebf+missfix+paper-v2"|' $V1/env.sh > env.sh
grep -q "^D=$D$" env.sh && grep -q 'NEW=$D/src_4afeebf' env.sh && grep -q 'PAPER_COMMIT="4afeebf+missfix+paper-v2"' env.sh || { echo "ABORT: env.sh"; exit 1; }
S=$NEW/paper/slurm
# the scripts this rerun submits (the older smoke / stage scripts stay as written for paper-v1)
for name in p3_stage_4afeebf fig1ab_stopping_and_closure fig2a_xx_order fig2a_order_ablation fig3_xx_xxz_accuracy \
            fig4a_heat_order fig4a_heat_order_compressed fig4b_heat_amplification fig7_vortex_validation gp_order_scaling \
            timing_t1_ablation timing_t2_xx_workprecision timing_t3_heat_crossover timing_t4_heat_grid timing_t5_soliton timing_t6_vortex; do
    f=$S/$name.sbatch; [ -s $f ] || { echo "ABORT: $f missing"; exit 1; }
    grep -q "2026-11-30-paper-v1" $f && { echo "ABORT: $f still points at paper-v1"; exit 1; }
    grep -q "2026-11-30-paper-v2" $f || { echo "ABORT: $f does not point at paper-v2"; exit 1; }
done
log() { echo "$(date '+%F %T') $*" >> $D/jobs.txt; echo "$*"; }
HUA=$(sinfo -p small -h -N -o "%N" | sort -u | grep -v '^th-cl-hua' | paste -sd,)
stage=$(sbatch --parsable $S/p3_stage_4afeebf.sbatch) || exit 1
log "$stage pp3stage: precompile src_4afeebf (both flavours) + full suite (gate: no failure) + driver smokes (krylov recorded)"
after="--dependency=afterok:$stage"
timing() { sbatch --parsable $after --constraint=x86-64-v3 --exclude=$HUA "$@"; }   # hua only
accuracy() { sbatch --parsable $after "$@"; }                                        # the script's own exclude list
# ── accuracy (any allowed node) ──
log "$(accuracy --array=0-7 --mem=4G $S/fig1ab_stopping_and_closure.sbatch) pf1ab Fig 1a/b stops + closure (v1 4G)"
log "$(accuracy --array=0-3 --mem=2G $S/fig2a_xx_order.sbatch) pf2order XX order BUG1-4 + TDVP2 (v1 1.2G)"
log "$(accuracy --array=0-4 --mem=2G $S/fig2a_order_ablation.sbatch) pf2abl XX order ablation (v1 1.2G)"
log "$(accuracy --array=0-6,8 --mem=3G $S/fig3_xx_xxz_accuracy.sbatch) pf3acc scans (BUG1/2) + XXZ orders N 12 / 32"
log "$(accuracy --array=7,9 --mem=8G $S/fig3_xx_xxz_accuracy.sbatch) pf3acc XXZ N 16 (sector ED, OOM at 3.5G in v1) / N 64 (chi 512)"
log "$(accuracy --array=0-5 --mem=2G $S/fig4a_heat_order.sbatch) pf4order heat order N <= 128"
log "$(accuracy --array=0-4 --mem=4G $S/fig4a_heat_order_compressed.sbatch) pf4ordc heat order N 256 / 512"
log "$(accuracy --array=0-2 --mem=3G $S/fig4b_heat_amplification.sbatch) pf4amp TDVP2 amplification (v1 1.4G)"
log "$(accuracy --array=0-2 --mem=4G $S/fig7_vortex_validation.sbatch) pf7val vortex validation 2^5 / 2^6 (v1 1.7G)"
log "$(accuracy --array=0-6 --mem=6G $S/gp_order_scaling.sbatch) pgord GP order scaling: soliton BUG3/4 + CF4 + Yoshida, vortex 2^7 BUG3/4"
# ── timing (hua only, in parallel) ──
log "$(timing --array=0-1 --mem=4G $S/timing_t1_ablation.sbatch) pf1c ablation arms at BUG1/2"
log "$(timing --array=0-4 --mem=6G $S/timing_t2_xx_workprecision.sbatch) pf2wp XX BUG1/2 vs TDVP2 (v1 task 3 3.5G)"
log "$(timing --array=0-17 --mem=4G $S/timing_t3_heat_crossover.sbatch) pf45 heat crossover BUG1/2 vs TDVP2, same ladder (v1 1.9G)"
log "$(timing --array=0-4 --mem=4G $S/timing_t4_heat_grid.sbatch) pf5grid N 32-512 (v1 2.9G)"
log "$(timing --array=5-6 --mem=32G $S/timing_t4_heat_grid.sbatch) pf5grid N 1024 / 2048"
log "$(timing --array=7 --mem=32G $S/timing_t4_heat_grid.sbatch) pf5grid N 4096"
log "$(timing --array=8 --mem=64G $S/timing_t4_heat_grid.sbatch) pf5grid N 8192"
log "$(timing --array=0-3 --mem=4G $S/timing_t5_soliton.sbatch) pf6 soliton BUG2 vs TDVP2 midpoint + classical (v1 1.5G)"
# vortex: the first task of each grid builds the shared relaxed start; the rest wait for it (afterany:
# a builder that fails after writing the cache must not strand them, v1 18376022)
vortex() {   # builder task, its mem, the dependent tasks, their mem
    local builder
    builder=$(timing --array=$1 --mem=$2 $S/timing_t6_vortex.sbatch); LAST_BUILDER=$builder
    log "$builder pf7 vortex task $1 (builds the start cache) $2"
    log "$(sbatch --parsable --dependency=afterok:$stage,afterany:$builder --constraint=x86-64-v3 --exclude=$HUA --array=$3 --mem=$4 $S/timing_t6_vortex.sbatch) pf7 vortex tasks $3 $4 afterany:$builder"
}
vortex 0 6G 1-8 6G          # 2^7 (v1 2.4G)
vortex 9 12G 10-11 12G      # 2^8 (v1 OOM at 4G, > 4.5G)
log "$(sbatch --parsable --dependency=afterok:$stage,afterany:$LAST_BUILDER --constraint=x86-64-v3 --exclude=$HUA --array=12 --mem=16G $S/timing_t6_vortex.sbatch) pf7 vortex task 12 (2^8 maxdim scan, wider frames) 16G afterany:$LAST_BUILDER"
vortex 13 48G 14-15 48G     # 2^9 (v1 OOM at 8G in the relaxation, >= 9.3G after)
vortex 16 96G 17-18 96G     # 2^10 (QOS small caps a job at 100G)
squeue -u $USER -h -o "%.18i %.9j %.8T %R" | grep -E "pp3|pf|pgord" | head -40
