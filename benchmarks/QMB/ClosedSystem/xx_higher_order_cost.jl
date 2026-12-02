# Cost and bond growth of the higher-order CBE-BUG step on the spin-1/2 XX domain wall.
#
# What it measures, per (order, dt) arm, every step: wall time and its split over the step's own
# timers (DD sketch-and-select, half-sweep Krylov, frame SVDs, environments, root solve, final
# truncation, order-p closure), the closure split by frontier degree (seconds, directions added,
# frame width, one-site applications, probe columns), the largest bond, and the S^z error against
# the exact free-fermion solution. At sampled steps it also records every bond dimension next to the
# EXACT free-fermion chi under the same per-cut truncation allowance the step's compression uses
# (`truncate_recursive!`: `tol_trunc / (sqrt(root - 1) + sqrt(L - root))` per cut), so the bond
# growth is graded against the rank the state actually needs, not against another integrator.
#
# Settings are cbe_bug_step!'s defaults (closure_checks off, fold_omega on for order > 1, the :bond
# work ceiling) except the basis settings of the study: the adaptive ranked RSVD
# (`DDQRExpansion(mode = :rank_adaptive)`) and the ranked adaptive residual Krylov (`krylov_rank_tol =
# tol_basis`). Knobs under test are passed only when set, so an unset knob is the engine default.
#
# Timing discipline: every arm runs after a short warm-up of the same arm at L = 8 (compilation
# excluded), all arms in ONE process, so their wall-clock ratios come from the same node. Use
# `julia -t 1` for timing (a multi-threaded process slows the serial step 1.5-2.4x on this chain).
# HO_PROFILE=1 instead runs every arm under the sampling profiler and writes a flat profile per arm;
# its wall times are then not timings.
#
# Usage (repository root): julia --project benchmarks/QMB/ClosedSystem/xx_higher_order_cost.jl OUT
# Environment: HO_L=20 HO_T=10 HO_ORDERS="1,2,3,4" HO_DTS="0.1" HO_TOL=1e-4 HO_TRUNC=1e-5
#              HO_MAXDIM=256 HO_SAMPLE_EVERY=5 HO_TDVP2=0|1 HO_PROFILE=0|1
#              HO_RSVD=rank_adaptive HO_KRYLOV_RANK_RATIO=1 (0 = sequential Krylov selection)
#              knobs (unset = default): HO_FRONTIER_TOL HO_CEILING_FACTOR HO_LANCZOS_PERIODIC
#              TDVP2 (its own settings, USER 11-16: the two do not share a truncation): HO_TDVP_DTS
#              (= HO_DTS), HO_TDVP_TRUNC (= HO_TRUNC, the per-cut weight_tol), HO_TDVP_CONV_TOL
#              (1e-10 = the BUG root tolerance: Lanczos stops when converged; 0 runs all 30 vectors)
# Writes OUT/steps.csv (one row per arm and step) and, with HO_PROFILE=1, OUT/profile_<arm>.txt.

using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB, BondUpdateGalerkin.Baselines
using LinearAlgebra, Printf, Profile

include(joinpath(@__DIR__, "..", "..", "..", "test", "common", "free_fermion.jl"))

isempty(ARGS) && error("usage: xx_higher_order_cost.jl OUTPUT_DIR")
const OUTPUT_DIR = ARGS[1]
parse_list(T, text) = [parse(T, strip(item)) for item in split(text, ",") if !isempty(strip(item))]
const CHAIN_LENGTH = parse(Int, get(ENV, "HO_L", "20"))
const FINAL_TIME = parse(Float64, get(ENV, "HO_T", "10"))
const ORDERS = parse_list(Int, get(ENV, "HO_ORDERS", "1,2,3,4"))
const TIME_STEPS = parse_list(Float64, get(ENV, "HO_DTS", "0.1"))
const BASIS_TOL = parse(Float64, get(ENV, "HO_TOL", "1e-4"))
const TRUNC_TOL = parse(Float64, get(ENV, "HO_TRUNC", "1e-5"))
const MAXDIM = parse(Int, get(ENV, "HO_MAXDIM", "256"))
const SAMPLE_EVERY = parse(Int, get(ENV, "HO_SAMPLE_EVERY", "5"))
const RUN_TDVP2 = get(ENV, "HO_TDVP2", "0") == "1"
const PROFILE_RUN = get(ENV, "HO_PROFILE", "0") == "1"
const ROOT_TOL = 1e-10
# TDVP2's own settings: its step ladder, its per-cut truncation (2(L-1) cuts per step against the
# BUG's one compression) and its Lanczos convergence test (without it every local exponential runs
# all maxiter = 30 vectors and the baseline's wall is inflated)
const TDVP_TIME_STEPS = parse_list(Float64, get(ENV, "HO_TDVP_DTS", get(ENV, "HO_DTS", "0.1")))
const TDVP_TRUNC_TOL = parse(Float64, get(ENV, "HO_TDVP_TRUNC", string(TRUNC_TOL)))
const TDVP_CONV_TOL = parse(Float64, get(ENV, "HO_TDVP_CONV_TOL", string(ROOT_TOL)))
const WARMUP_LENGTH = 8
const WARMUP_STEPS = 2
# The study's basis settings (USER 11-28: for every method the RSVD is the adaptive ranked RSVD and
# the local Krylov the ranked adaptive residual Krylov): `DDQRExpansion(mode = :rank_adaptive)`,
# and the residual-integral adaptive stop with its directions ranked at `krylov_rank_tol =
# HO_KRYLOV_RANK_RATIO * tol_basis`. `HO_RSVD=rank_tail HO_KRYLOV_RANK_RATIO=0` is the engine default.
const RSVD_MODE = Symbol(get(ENV, "HO_RSVD", "rank_adaptive"))
const KRYLOV_RANK_RATIO = parse(Float64, get(ENV, "HO_KRYLOV_RANK_RATIO", "1"))
# HO_LANCZOS_PERIODIC=0|1 (unset = the engine default): `DDQRExpansion(lanczos_periodic_reorth)`,
# whether the Lanczos chains also reorthogonalise every other vector past depth 20
const LANCZOS_PERIODIC = haskey(ENV, "HO_LANCZOS_PERIODIC") ?
    (lanczos_periodic_reorth = ENV["HO_LANCZOS_PERIODIC"] == "1",) : NamedTuple()
const EXPANSION = DDQRExpansion(; mode = RSVD_MODE, LANCZOS_PERIODIC...)

# Knobs under test: an unset variable passes nothing, so the engine default applies.
function knob_keywords()
    settings = Pair{Symbol,Any}[]
    haskey(ENV, "HO_FRONTIER_TOL") &&
        push!(settings, :frontier_tol => parse(Float64, ENV["HO_FRONTIER_TOL"]))
    haskey(ENV, "HO_CEILING_FACTOR") &&
        push!(settings, :bond_ceiling_factor => parse(Float64, ENV["HO_CEILING_FACTOR"]))
    return (; settings...)
end
const KNOBS = knob_keywords()
const KNOB_LABEL = join(
    [
        "rsvd=$RSVD_MODE",
        "krylov_rank_ratio=$KRYLOV_RANK_RATIO",
        ("$key=$value" for (key, value) in pairs(LANCZOS_PERIODIC))...,
        ("$key=$value" for (key, value) in pairs(KNOBS))...,
    ],
    ";",
)

# ── exact free-fermion reference ──────────────────────────────────────────────────────────

"S^z of every site, normalised by the state's own norm."
sz_profile(psi) = real.(magnetisation(copy(psi))) ./ real(overlap(psi, psi))

"Largest S^z deviation from the exact domain-wall solution at time `time`."
sz_error(psi, time) = maximum(abs.(sz_profile(psi) .- xx_free_fermion_sz(CHAIN_LENGTH, time)))

"""
Schmidt weights (squared values) of a Slater determinant across a cut, from the eigenvalues
`occupations` of its correlation matrix restricted to one side, largest first. Each mode
contributes a factor `nu` or `1 - nu`; products below `floor` are dropped as they are formed.
Modes pure to roundoff are skipped so eps noise does not inflate the count; `purity` sits far
below the per-cut allowance (~1e-12 at tol_trunc 1e-5), so skipping them cannot change a rank.
"""
function slater_schmidt_weights(occupations; floor = 1e-20, purity = 1e-15)
    weights = [1.0]
    for occupation in occupations
        majority = max(occupation, 1 - occupation)
        1 - majority < purity && continue
        weights = vcat(weights .* majority, weights .* (1 - majority))
        weights = filter(weight -> weight >= floor, weights)
    end
    return sort(weights; rev = true)
end

"""
The exact chi on every bond at time `time`: the fewest Schmidt states whose discarded weight fits
the per-cut allowance `cut_weight` (a squared relative norm).
"""
function exact_chi_profile(time, cut_weight)
    propagator = exp(-im * time * xx_single_particle_hamiltonian(CHAIN_LENGTH))
    occupied = 1:(CHAIN_LENGTH÷2)
    correlation = propagator[:, occupied] * propagator[:, occupied]'
    return map(1:(CHAIN_LENGTH-1)) do bond
        occupations = clamp.(eigvals(Hermitian(correlation[1:bond, 1:bond])), 0.0, 1.0)
        weights = slater_schmidt_weights(occupations)
        discarded = 1 .- cumsum(weights)
        kept = findfirst(<=(cut_weight), discarded)
        kept === nothing ? length(weights) : kept
    end
end

# The per-cut allowance of the step's compression, squared (`_cut_divisor`, root at L/2 + 1).
const ROOT_SITE = CHAIN_LENGTH ÷ 2 + 1
const CUT_WEIGHT = (TRUNC_TOL / (sqrt(ROOT_SITE - 1) + sqrt(CHAIN_LENGTH - ROOT_SITE)))^2

# ── one arm ───────────────────────────────────────────────────────────────────────────────

const HEADER = [
    "method",
    "order",
    "dt",
    "knobs",
    "threads",
    "step",
    "time",
    "wall",
    "bytes",
    "chi_max",
    "chi_exact_max",
    "chi_excess_max",
    "sz_error",
    "budget_status",
    "unmet",
    "t_cbe",
    "t_kry",
    "t_frame",
    "t_env",
    "t_root",
    "t_trunc",
    "t_closure",
    "n_h1",
    "n_h1_closure",
    "n_h2_leak",
    "n_root",
    "n_root_frontier",
    "n_probes",
    "n_selected",
    "n_krylov",
    "root_frame_left",
    "root_frame_right",
    "discarded",
    "ceiling_hits",
    # per closure frontier: degree:seconds:added:width_after:n_h1:n_probes:capped:met
    "frontiers",
    # the trial-frame width each bond reached in the step (`info.expanded`, the root's left frame
    # at the root), the bond dimensions after the compression, and the exact chi; sampled steps only
    "frame_profile",
    "bond_profile",
    "exact_profile",
]
format_field(value::AbstractFloat) = isfinite(value) ? @sprintf("%.6e", value) : string(value)
format_field(value) = replace(string(value), ',' => ';')
write_row(io, fields) = (println(io, join(format_field.(fields), ",")); flush(io))

is_sample_step(step, step_count) = step == 1 || step % SAMPLE_EVERY == 0 || step == step_count

"""
The closure log of one step, one
`degree:seconds:added:width:n_h1:n_probes:capped:met:t_measure:t_enrich:t_carry` entry per sweep;
`capped` (0/1) is an enrichment of that sweep stopped at the work ceiling, the last three its split.
"""
frontier_summary(ledger) = join(
    (
        @sprintf(
            "%d:%.4f:%d:%d:%d:%d:%d:%d:%.4f:%.4f:%.4f",
            entry.frontier,
            entry.t,
            entry.added,
            get(entry, :width_after, 0),
            get(entry, :n_h1, 0),
            get(entry, :n_probes, 0),
            get(entry, :capped, false),
            get(entry, :met, true),
            get(entry, :t_measure, NaN),
            get(entry, :t_enrich, NaN),
            get(entry, :t_carry, NaN)
        ) for entry in ledger.closure_log
    ),
    ";",
)

"Bond-log visits of the step (half-sweeps and frontier sweeps) that stopped at the work ceiling."
ceiling_hits(ledger) = count(entry -> get(entry, :workcap, false) === true, ledger.bond_log)

"""
Evolve the domain wall of `chain_length` sites with one method for `step_count` steps of `dt`;
with `io === nothing` (the warm-up) nothing is written or graded.
"""
function run_arm(io, method, order, dt, chain_length, step_count)
    hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
    psi = domain_wall_state(chain_length)
    tau = ComplexF64(-im * dt)
    for step = 1:step_count
        timed = if method == "bug"
            @timed cbe_bug_step!(
                psi,
                hamiltonian,
                tau;
                order = order,
                maxdim = MAXDIM,
                tol_basis = BASIS_TOL,
                tol_trunc = TRUNC_TOL,
                tol_root = ROOT_TOL,
                expansion = EXPANSION,
                krylov_rank_tol = KRYLOV_RANK_RATIO * BASIS_TOL,
                KNOBS...,
            )
        else
            @timed tdvp2_step!(
                psi,
                hamiltonian,
                tau;
                maxdim = MAXDIM,
                weight_tol = TDVP_TRUNC_TOL,
                conv_tol = TDVP_CONV_TOL,
            )
        end
        io === nothing && continue
        physical_time = step * dt
        sampled = is_sample_step(step, step_count)
        bonds = bond_dims(psi)
        exact = sampled ? exact_chi_profile(physical_time, CUT_WEIGHT) : Int[]
        error_now = sampled ? sz_error(psi, physical_time) : NaN
        info = method == "bug" ? timed.value : nothing
        # TDVP2: its operator applications (two- and one-site) and worst cut weight in their columns
        tdvp_info = method == "bug" ? nothing : timed.value
        ledger = info === nothing ? nothing : info.ledger
        timers =
            info === nothing ? fill(NaN, 7) :
            [
                info.t_cbe,
                info.t_kry,
                info.t_frame,
                info.t_env,
                info.t_root,
                info.t_trunc,
                ledger.t_closure,
            ]
        counters =
            info === nothing ? [tdvp_info.krylov_dims; fill(0, 7)] :
            [
                info.record.counters.n_one_site,
                ledger.n_h1_closure,
                ledger.n_h2_leak,
                info.record.counters.n_root,
                ledger.n_root_frontier,
                ledger.n_probes,
                ledger.n_selected,
                ledger.n_krylov,
            ]
        write_row(
            io,
            (
                method,
                order,
                dt,
                KNOB_LABEL,
                Threads.nthreads(),
                step,
                physical_time,
                timed.time,
                timed.bytes,
                maximum(bonds),
                sampled ? maximum(exact) : 0,
                sampled ? maximum(bonds .- exact) : 0,
                error_now,
                ledger === nothing ? "" : budget_status(ledger),
                ledger === nothing ? "" : join(string.(ledger.unmet), ";"),
                timers...,
                counters...,
                info === nothing ? 0 : info.expanded[info.root],
                info === nothing ? 0 : info.root_right,
                ledger === nothing ? tdvp_info.cumulative : ledger.discarded,
                ledger === nothing ? 0 : ceiling_hits(ledger),
                ledger === nothing ? "" : frontier_summary(ledger),
                sampled && info !== nothing ? join(info.expanded, ";") : "",
                sampled ? join(bonds, ";") : "",
                sampled ? join(exact, ";") : "",
            ),
        )
        @printf(
            "RUN %s p=%d dt=%.4g step=%d t=%.2f wall=%.3fs chi=%d exact=%s sz_err=%.2e status=%s\n",
            method,
            order,
            dt,
            step,
            physical_time,
            timed.time,
            maximum(bonds),
            sampled ? string(maximum(exact)) : "-",
            error_now,
            ledger === nothing ? "-" : string(budget_status(ledger))
        )
    end
    return psi
end

"Write the flat profile of the arm just sampled, heaviest functions first."
function write_profile(name)
    open(joinpath(OUTPUT_DIR, "profile_$name.txt"), "w") do io
        Profile.print(
            IOContext(io, :displaysize => (100000, 250)),
            format = :flat,
            sortedby = :count,
            noisefloor = 2,
            C = false,
        )
    end
    Profile.clear()
end

set_symmetry!(:U1)
mkpath(OUTPUT_DIR)
# 5 ms sampling: at the 1 ms default the profiled run took 5-10x the timed one (job 18245643)
PROFILE_RUN && Profile.init(n = 10_000_000, delay = 0.005)
arms = [("bug", order, dt) for dt in TIME_STEPS for order in ORDERS]
RUN_TDVP2 && append!(arms, [("tdvp2", 2, dt) for dt in TDVP_TIME_STEPS])
@printf(
    "SETTINGS L=%d T=%.3g tol_basis=%.1e tol_trunc=%.1e maxdim=%d knobs=%s threads=%d profile=%s tdvp2=%s tdvp_dts=%s tdvp_trunc=%.1e tdvp_conv_tol=%.1e\n",
    CHAIN_LENGTH,
    FINAL_TIME,
    BASIS_TOL,
    TRUNC_TOL,
    MAXDIM,
    KNOB_LABEL,
    Threads.nthreads(),
    string(PROFILE_RUN),
    string(RUN_TDVP2),
    join(TDVP_TIME_STEPS, ";"),
    TDVP_TRUNC_TOL,
    TDVP_CONV_TOL
)
open(joinpath(OUTPUT_DIR, "steps.csv"), "w") do io
    println(io, join(HEADER, ","))
    for (method, order, dt) in arms
        run_arm(nothing, method, order, dt, WARMUP_LENGTH, WARMUP_STEPS)   # compilation only
        step_count = round(Int, FINAL_TIME / dt)
        start = time_ns()
        if PROFILE_RUN
            Profile.clear()
            Profile.@profile run_arm(io, method, order, dt, CHAIN_LENGTH, step_count)
            write_profile(@sprintf("%s_p%d_dt%g", method, order, dt))
        else
            run_arm(io, method, order, dt, CHAIN_LENGTH, step_count)
        end
        @printf(
            "ARM %s p=%d dt=%.4g steps=%d total_wall=%.2fs\n",
            method,
            order,
            dt,
            step_count,
            (time_ns() - start) / 1e9
        )
    end
end
