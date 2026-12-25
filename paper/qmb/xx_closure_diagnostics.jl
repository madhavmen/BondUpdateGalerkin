# Where the order-2 frontier closure spends its work (USER 12-23: "optimise the closure Krylov
# enrichment for BUG2"): the XX domain wall at the profile setting (start state = TDVP2 to CD_T0),
# then CD_STEPS BUG2 steps, each printing its closure sweeps (`closure_log`: leak, added, skipped
# bonds, measure / enrich / carry seconds, one-site applications) and every frontier bond
# (`bond_log` entries carrying a `frontier` field: leak gate, Krylov depth n_h1, directions added,
# CBE probes), next to the half-sweep bonds' Krylov depth for comparison.
# ENV: CD_L (30) CD_MAXDIM (120) CD_H (0.05) CD_T0 (15) CD_STEPS (3) CD_ORDER (2)
#      CD_SKIP_AT_CEILING (1; 0 runs the CBE and Krylov stages at frontier bonds already at the
#      work ceiling, so one tree measures what the skip saves -- the state is the same either way)

using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB, BondUpdateGalerkin.Baselines
using LinearAlgebra, Printf, Random
import BondUpdateGalerkin.BUG: _SKIP_FRAMES_AT_CEILING
include(joinpath(@__DIR__, "references.jl"))   # initial_mps
include(joinpath(@__DIR__, "..", "common", "bug_options.jl"))   # bug_variant

const CHAIN_LENGTH = parse(Int, get(ENV, "CD_L", "30"))
const MAXDIM = parse(Int, get(ENV, "CD_MAXDIM", "120"))
const STEP_SIZE = parse(Float64, get(ENV, "CD_H", "0.05"))
const START_TIME = parse(Float64, get(ENV, "CD_T0", "15"))
const STEP_COUNT = parse(Int, get(ENV, "CD_STEPS", "3"))
const ORDER = parse(Int, get(ENV, "CD_ORDER", "2"))
const SKIP_AT_CEILING = get(ENV, "CD_SKIP_AT_CEILING", "1") == "1"
# the paper arm (bug_options.jl) with the XX recurrence, so higher orders can be checked per variant
const VARIANT = get(ENV, "CD_VARIANT", "default")
const VARIANT_KEYWORDS = bug_variant(VARIANT; krylov_mode = :lanczos)

_SKIP_FRAMES_AT_CEILING[] = SKIP_AT_CEILING
println("SKIP-AT-CEILING ", SKIP_AT_CEILING, " VARIANT ", VARIANT, " ORDER ", ORDER, " H ", STEP_SIZE)
BLAS.set_num_threads(1)
set_symmetry!(:U1)
hamiltonian = xxz_mpo(CHAIN_LENGTH; J = 1.0, delta = 0.0)
tau = ComplexF64(-im * STEP_SIZE)
psi = initial_mps("dw", CHAIN_LENGTH)
for _ = 1:round(Int, START_TIME / STEP_SIZE)
    tdvp2_step!(psi, hamiltonian, tau; maxdim = MAXDIM, weight_tol = 1e-12, conv_tol = 1e-12)
end
@printf("START-STATE L=%d t0=%.2f bonds %s\n", CHAIN_LENGTH, START_TIME, string(bond_dims(psi)))

random_stream = MersenneTwister(1)
for step = 1:(STEP_COUNT+1)          # step 1 compiles; reported but its seconds are not timing
    step_seconds = @elapsed info = cbe_bug_step!(psi, hamiltonian, tau; order = ORDER, maxdim = MAXDIM,
                                                 tol_basis = 1e-10, tol_trunc = 1e-12, tol_root = 1e-12,
                                                 rng = random_stream, VARIANT_KEYWORDS...)
    ledger = info.ledger
    @printf("STEP %d wall %.3f s t_closure %.3f s n_h1_closure %d n_h2_leak %d n_h1_all %d\n", step,
            step_seconds, ledger.t_closure, ledger.n_h1_closure, ledger.n_h2_leak, ledger.n_h1)
    for sweep in ledger.closure_log
        get(sweep, :zero, false) && (println("  CLOSURE-SWEEP zero frontier ", sweep); continue)
        @printf("  CLOSURE-SWEEP pass %d degree %d enrich %s norm %.3e leak %.3e met %s added %d (L %d R %d) skipped %d/%d width %d->%d n_h2 %d n_h1 %d probes %d krylov %d t %.3f measure %.3f enrich %.3f carry %.3f\n",
                sweep.pass, sweep.frontier, sweep.enrich, sweep.norm, sweep.leak, sweep.met, sweep.added,
                sweep.added_left, sweep.added_right, sweep.skipped, sweep.bonds, sweep.width_before,
                sweep.width_after, sweep.n_h2, sweep.n_h1, sweep.n_probes, sweep.n_krylov, sweep.t,
                sweep.t_measure, sweep.t_enrich, sweep.t_carry)
    end
    frontier_bonds = [entry for entry in ledger.bond_log if haskey(entry, :frontier)]
    half_sweep_bonds = [entry for entry in ledger.bond_log if !haskey(entry, :frontier)]
    for entry in frontier_bonds
        @printf("  FRONTIER-BOND %s %2d leak %.2e skipped %s at_ceiling %s added %2d width %3d n_h1 %2d krylov %2d probes %3d selected %2d krylov_c %.2e krylov_d %.2e workcap %s met %s\n",
                entry.side, entry.bond, get(entry, :leak, NaN), get(entry, :skipped, missing),
                get(entry, :at_ceiling, false),
                get(entry, :added, -1), entry.width, entry.n_h1, entry.n_krylov, entry.n_probes,
                entry.n_selected, entry.krylov_c, entry.krylov_d, entry.workcap, entry.met)
    end
    half_depths = [entry.n_h1 for entry in half_sweep_bonds]
    frontier_depths = [entry.n_h1 for entry in frontier_bonds if entry.n_h1 > 0]
    @printf("  DEPTHS half-sweep bonds %d n_h1 sum %d mean %.2f | frontier bonds enriched %d of %d n_h1 sum %d mean %.2f krylov added %d\n",
            length(half_depths), sum(half_depths; init = 0), isempty(half_depths) ? 0.0 : sum(half_depths) / length(half_depths),
            length(frontier_depths), length(frontier_bonds), sum(frontier_depths; init = 0),
            isempty(frontier_depths) ? 0.0 : sum(frontier_depths) / length(frontier_depths),
            sum(entry.n_krylov for entry in frontier_bonds; init = 0))
end
# fingerprint of the evolved state: equal between CD_SKIP_AT_CEILING = 1 and 0 if the skip is exact
final_profile = real.(magnetisation(copy(psi)))
@printf("FINAL-STATE bonds %s sz %s\n", string(bond_dims(psi)),
        join((@sprintf("%.12e", value) for value in final_profile), ","))
println("CLOSURE-DIAGNOSTICS-DONE")
