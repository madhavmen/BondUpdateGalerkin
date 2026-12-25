# Paper driver, Figures 2-3 (and the XX arms of Figure 1c): quench dynamics of the open spin-1/2
# XX / XXZ chain from a domain wall or Neel state, BUG orders 1-4 (engine defaults, see
# paper/common/bug_options.jl) and symmetric two-site TDVP, under U(1) or without symmetry.
#
# Problem:  H = J sum_j [ (S+_j S-_{j+1} + h.c.)/2 + Delta S^z_j S^z_{j+1} ], J = 1, open chain
#           (`xxz_mpo`); real time, unitary, time independent: norm and energy are conserved.
# Methods:  bugP  `cbe_bug_step!(...; order = P)`, exponential root, tolerances only (+ the
#                 ablation variant's keywords, PX_VARIANTS);
#           tdvp2 `tdvp2_step!` with its own per-cut truncation and Lanczos convergence tolerance
#                 (USER 11-16: BUG compresses once per step, TDVP2 cuts every bond twice).
#           tdvp1cbe `tdvp1_cbe_step!`: one-site TDVP with the BUG's CBE (DDQRExpansion) at every
#                 bond, its own per-cut truncation PX_TDVP1_TRUNC and basis tolerance
#                 PX_TDVP1_BASIS, so each method's thresholds are calibrated separately (USER 12-23).
# Reference (paper/qmb/references.jl): XX magnetisation from Jordan-Wigner at any L; the state
#           from Slater determinants (XX) or sector diagonalisation (XXZ) up to PX_STATE_LIMIT.
# Errors:   at every observation time (a multiple of every step): E_psi (phase free, the state
#           as integrated), E_z, the weight outside the S^z = 0 sector, norm and energy drift;
#           error_final = at T, error_max = over the observation times (§2.2 trajectory error);
#           the run's error metric is E_psi where available, else E_z (`error_metric` column).
# Tolerances: PX_TOL_SCALING=order scales basis, root and truncation tolerances (and TDVP2's)
#           as (h / h_max)^(p+1) from their values at the largest step (§2.2 order tests), with
#           floors; "fixed" keeps them.
# Timing:   every arm first runs 2 untimed steps at L = 8 (compilation); one process per job, so
#           walls in one job share a node. -t 1 for timing jobs (the plan compares serial first).
# Output (PX_OUT): runs.csv (§8), steps.csv, snapshots.csv, metadata.txt.
#
# ENV: PX_OUT (required) PX_L ("12") PX_DELTA ("0") PX_STATE (dw) PX_SYMMETRY (U1) PX_T (2)
#      PX_OBS (0.5) PX_METHODS ("bug1,bug2,bug3,bug4,tdvp2") PX_HS ("0.2,0.1,0.05")
#      PX_TOL_BASIS (1e-6) PX_TOL_TRUNC (1e-8) PX_TOL_ROOT (1e-12) PX_TOL_SCALING (fixed|order)
#      PX_MAXDIM ("256") PX_VARIANTS ("default") PX_SEEDS ("1") PX_TDVP_TRUNC (= PX_TOL_TRUNC)
#      PX_TDVP_CONV (1e-12) PX_TDVP1_TRUNC (= PX_TDVP_TRUNC) PX_TDVP1_BASIS (= PX_TOL_BASIS) PX_TDVP1_GROWTH (none) PX_TDVP1_EXPANSION (default | rank_adaptive | fixed_cbe_wW_rR) PX_TDVP1_REORTH (false) PX_STATE_LIMIT (16) PX_RUN_TIMEOUT (86400 s) PX_PROFILE_EVERY (obs)
#      PX_KRYLOV_MODE (lanczos: the local Krylov recurrence of every BUG arm (paper/common/bug_options.jl, USER 12-03))
#      PX_REF_DT (0.01) PX_REF_MAXDIM (256): the XXZ reference above PX_STATE_LIMIT, converged TDVP2
#      magnetisation (`converged_chain_reference`), its estimate in `reference_error_estimate`

using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB, BondUpdateGalerkin.Baselines
using LinearAlgebra, Printf, Random
import Telum
import BondUpdateGalerkin.Baselines: default_tdvp1_expansion

include(joinpath(@__DIR__, "..", "common", "records.jl"))
include(joinpath(@__DIR__, "..", "common", "bug_options.jl"))
include(joinpath(@__DIR__, "references.jl"))

env_list(T, name, default) =
    [parse(T, strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]
env_strings(name, default) = [String(strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]

haskey(ENV, "PX_OUT") || error("set PX_OUT to the output directory")
const OUTPUT_DIR = ENV["PX_OUT"]
const CHAIN_LENGTHS = env_list(Int, "PX_L", "12")
const DELTA = parse(Float64, get(ENV, "PX_DELTA", "0"))
const STATE_ID = get(ENV, "PX_STATE", "dw")
const SYMMETRY = Symbol(get(ENV, "PX_SYMMETRY", "U1"))
const FINAL_TIME = parse(Float64, get(ENV, "PX_T", "2"))
const OBSERVATION_INTERVAL = parse(Float64, get(ENV, "PX_OBS", "0.5"))
const METHODS = env_strings("PX_METHODS", "bug1,bug2,bug3,bug4,tdvp2")
const STEP_SIZES = env_list(Float64, "PX_HS", "0.2,0.1,0.05")
const TOL_BASIS = parse(Float64, get(ENV, "PX_TOL_BASIS", "1e-6"))
const TOL_TRUNC = parse(Float64, get(ENV, "PX_TOL_TRUNC", "1e-8"))
const TOL_ROOT = parse(Float64, get(ENV, "PX_TOL_ROOT", "1e-12"))
const TOL_SCALING = get(ENV, "PX_TOL_SCALING", "fixed")
const MAXDIMS = env_list(Int, "PX_MAXDIM", "256")
const VARIANTS = env_strings("PX_VARIANTS", "default")
const SEEDS = env_list(Int, "PX_SEEDS", "1")
const TDVP_TRUNC = parse(Float64, get(ENV, "PX_TDVP_TRUNC", string(TOL_TRUNC)))
const TDVP_CONV = parse(Float64, get(ENV, "PX_TDVP_CONV", "1e-12"))
# one-site CBE-TDVP: per-cut truncation and the tolerance of its bond expansion
const TDVP1_TRUNC = parse(Float64, get(ENV, "PX_TDVP1_TRUNC", string(TDVP_TRUNC)))
const TDVP1_BASIS = parse(Float64, get(ENV, "PX_TDVP1_BASIS", string(TOL_BASIS)))
# "none" fills the work ceiling; a number g caps each expansion at max(ceil(g D_b), D_b + 1)
const TDVP1_GROWTH_TEXT = get(ENV, "PX_TDVP1_GROWTH", "none")
const TDVP1_GROWTH = TDVP1_GROWTH_TEXT == "none" ? nothing : parse(Float64, TDVP1_GROWTH_TEXT)
# The expansion strategy: "default" (`tdvp1_cbe_step!`'s own default, an 8-column fixed sketch keeping
# 4), "rank_adaptive" (holdout-validated, the default before 2026-12-25) or a BUG arm that changes
# only the expansion (`fixed_cbe`, `fixed_cbe_wW_rR`, paper/common/bug_options.jl), so the
# fixed-RSVD scan runs on both methods with the same parsing. TDVP1-CBE has no Krylov stage, so the
# fixed rank R is all the new rank one expansion adds.
const TDVP1_EXPANSION_NAME = get(ENV, "PX_TDVP1_EXPANSION", "default")
const TDVP1_EXPANSION = if TDVP1_EXPANSION_NAME == "default"
    default_tdvp1_expansion()
else
    expansion_keywords = bug_variant(TDVP1_EXPANSION_NAME)
    keys(expansion_keywords) == (:expansion,) ||
        error("PX_TDVP1_EXPANSION=$TDVP1_EXPANSION_NAME sets more than the expansion: $(keys(expansion_keywords))")
    expansion_keywords.expansion
end
# Full reorthogonalisation in TDVP1-CBE's local Lanczos: "false" is its default (as TDVP2's expv);
# "true" reproduces the runs before 2026-12-25.
const TDVP1_REORTH_TEXT = get(ENV, "PX_TDVP1_REORTH", "false")
TDVP1_REORTH_TEXT in ("true", "false") || error("PX_TDVP1_REORTH must be true or false")
const TDVP1_REORTH = TDVP1_REORTH_TEXT == "true"
const STATE_LIMIT = parse(Int, get(ENV, "PX_STATE_LIMIT", "16"))
const RUN_TIMEOUT = parse(Float64, get(ENV, "PX_RUN_TIMEOUT", "86400"))
const PROFILE_EVERY = parse(Float64, get(ENV, "PX_PROFILE_EVERY", string(OBSERVATION_INTERVAL)))
# XXZ above PX_STATE_LIMIT (§4.4, N = 32 / 64): the converged TDVP2 magnetisation reference
const KRYLOV_MODE = paper_krylov_mode("PX_KRYLOV_MODE", "lanczos")
const REFERENCE_STEP = parse(Float64, get(ENV, "PX_REF_DT", "0.01"))
const REFERENCE_MAXDIM = parse(Int, get(ENV, "PX_REF_MAXDIM", "256"))
const SITE_DIMENSION = 2
TOL_SCALING in ("fixed", "order") || error("PX_TOL_SCALING must be fixed or order")

"Smallest tolerances the order scaling may reach (below them roundoff, not the setting, decides)."
const TOLERANCE_FLOORS = (basis = 1e-13, trunc = 1e-14, root = 1e-14)

"The tolerances of one arm: as given, or scaled as (h / h_max)^(p+1) for an order test (§2.2)."
function arm_tolerances(order::Int, step_size::Float64)
    TOL_SCALING == "fixed" && return (basis = TOL_BASIS, trunc = TOL_TRUNC, root = TOL_ROOT, tdvp_trunc = TDVP_TRUNC,
                                      tdvp1_trunc = TDVP1_TRUNC, tdvp1_basis = TDVP1_BASIS)
    factor = (step_size / maximum(STEP_SIZES))^(order + 1)
    return (
        basis = max(TOL_BASIS * factor, TOLERANCE_FLOORS.basis),
        trunc = max(TOL_TRUNC * factor, TOLERANCE_FLOORS.trunc),
        root = max(TOL_ROOT * factor, TOLERANCE_FLOORS.root),
        tdvp_trunc = max(TDVP_TRUNC * factor, TOLERANCE_FLOORS.trunc),
        tdvp1_trunc = max(TDVP1_TRUNC * factor, TOLERANCE_FLOORS.trunc),
        tdvp1_basis = max(TDVP1_BASIS * factor, TOLERANCE_FLOORS.basis),
    )
end

"`(method, order)` of a PX_METHODS entry."
function parse_method(entry::AbstractString)
    entry == "tdvp2" && return ("tdvp2", 2)
    entry == "tdvp1cbe" && return ("tdvp1cbe", 2)
    startswith(entry, "bug") || error("unknown method $entry")
    order = parse(Int, entry[4:end])
    order >= 1 || error("BUG order $order must be >= 1")   # the engine takes any order (frontiers 1..p-1)
    return ("bug", order)
end

"Stored coefficients of an MPS: the entries of every stored nonzero block (§2.3, U(1)-aware)."
function stored_coefficients(psi::SymMPS)
    total = 0
    for site = 1:length(psi)
        tensor = Telum.TLArray(psi[site])
        for (slot, block) in enumerate(tensor.RMTs)
            (tensor.isdefined[slot] && !tensor.iszero[slot]) && (total += length(block))
        end
    end
    return total
end

"Upper bound of TDVP2's two-site working rank at a step from the bond dimensions it starts with."
two_site_working_rank(bonds::Vector{Int}) =
    maximum(min(SITE_DIMENSION * (index == 1 ? 1 : bonds[index-1]), SITE_DIMENSION * (index == length(bonds) ? 1 : bonds[index+1])) for index in eachindex(bonds))

"Whether `time` lies on the grid of `interval` (to rounding)."
on_grid(time, interval) = abs(time / interval - round(time / interval)) < 1e-9

const STEP_FIELDS = [
    :run_id, :step, :time, :wall, :bytes, :D_ret, :D_work, :D_stage, :root_frame_left,
    :root_frame_right, :peak_elements, :stored_coefficients, :H1_calls, :H0_calls, :H2_calls,
    :probe_columns, :cbe_selected, :krylov_selected, :closure_added, :discarded, :budget_status,
    :unmet, :limits, :ceiling_hits, :t_cbe, :t_kry, :t_frame, :t_env, :t_root, :t_trunc,
    :t_closure, :t_step,
]
const SNAPSHOT_FIELDS = [
    :run_id, :time, :error_psi, :error_z, :outside_weight, :norm_drift, :energy_drift,
    :total_sz, :max_bond, :bond_profile, :frame_profile, :sz_profile,
]

"""
Evolve one arm; returns the run summary, writing step and snapshot rows unless `tables` is
`nothing` (the warm-up). Raises on non-finite states and on the per-run timeout.
"""
function evolve_arm(tables, run_id, method, order, variant, chain_length, step_size, tolerances, maxdim, seed, reference)
    hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = DELTA)
    psi = initial_mps(STATE_ID, chain_length)
    tau = ComplexF64(-im * step_size)
    step_count = round(Int, FINAL_TIME / step_size)
    random_stream = MersenneTwister(seed)
    variant_keywords = bug_variant(variant; krylov_mode = KRYLOV_MODE)
    summary = Dict{Symbol,Any}(
        :max_retained_rank => 0, :max_working_rank => 0, :H1_calls => 0, :H0_calls => 0,
        :H2_calls => 0, :probe_columns => 0, :peak_elements => 0, :max_stored_coefficients => 0,
        :tolerance_met => true, :error_final => NaN, :error_max => 0.0, :state_norm_drift => 0.0,
        :energy_drift => 0.0, :wall_seconds => 0.0, :error_metric => "",
        :timers => zeros(7),
    )
    run_start = time()
    for step = 1:step_count
        bonds_before = bond_dims(psi)
        timed = if method == "bug"
            @timed cbe_bug_step!(
                psi, hamiltonian, tau;
                order = order, maxdim = maxdim, tol_basis = tolerances.basis,
                tol_trunc = tolerances.trunc, tol_root = tolerances.root, rng = random_stream,
                variant_keywords...,
            )
        elseif method == "tdvp1cbe"
            @timed tdvp1_cbe_step!(
                psi, hamiltonian, tau;
                maxdim = maxdim, weight_tol = tolerances.tdvp1_trunc, tol_basis = tolerances.tdvp1_basis,
                conv_tol = TDVP_CONV, expansion = TDVP1_EXPANSION, expansion_growth = TDVP1_GROWTH,
                reorth = TDVP1_REORTH, rng = random_stream,
            )
        else
            @timed tdvp2_step!(
                psi, hamiltonian, tau;
                maxdim = maxdim, weight_tol = tolerances.tdvp_trunc, conv_tol = TDVP_CONV,
            )
        end
        tables === nothing && continue
        info = timed.value
        bonds = bond_dims(psi)
        physical_time = step * step_size
        all(isfinite, (real(overlap(psi, psi)),)) || error("nonfinite state at step $step")
        summary[:wall_seconds] += timed.time
        stored = stored_coefficients(psi)
        summary[:max_stored_coefficients] = max(summary[:max_stored_coefficients], stored)
        summary[:max_retained_rank] = max(summary[:max_retained_rank], maximum(bonds))
        row = Dict{Symbol,Any}(
            :run_id => run_id, :step => step, :time => physical_time, :wall => timed.time,
            :bytes => timed.bytes, :D_ret => maximum(bonds), :stored_coefficients => stored,
        )
        if method == "bug"
            ledger, record = info.ledger, info.record
            closure_widths = [get(entry, :width_after, 0) for entry in ledger.closure_log]
            working = maximum(vcat(record.D_work, info.expanded, info.root_right, closure_widths))
            timers = [info.t_cbe, info.t_kry, info.t_frame, info.t_env, info.t_root, info.t_trunc, ledger.t_closure]
            summary[:timers] .+= timers
            summary[:max_working_rank] = max(summary[:max_working_rank], working)
            summary[:H1_calls] += record.counters.n_one_site
            summary[:H0_calls] += record.counters.n_root
            summary[:H2_calls] += ledger.n_h2_leak
            summary[:probe_columns] += ledger.n_probes
            summary[:peak_elements] = max(summary[:peak_elements], info.peak_elements)
            status = budget_status(ledger)
            status === :met || (summary[:tolerance_met] = false)
            merge!(row, Dict{Symbol,Any}(
                :D_work => working, :D_stage => record.D_stage,
                :root_frame_left => info.expanded[info.root], :root_frame_right => info.root_right,
                :peak_elements => info.peak_elements, :H1_calls => record.counters.n_one_site,
                :H0_calls => record.counters.n_root, :H2_calls => ledger.n_h2_leak,
                :probe_columns => ledger.n_probes, :cbe_selected => ledger.n_selected,
                :krylov_selected => ledger.n_krylov,
                :closure_added => sum((entry.added for entry in ledger.closure_log); init = 0),
                :discarded => ledger.discarded, :budget_status => status,
                :unmet => join(string.(ledger.unmet), ";"), :limits => join(string.(record.limits), ";"),
                :ceiling_hits => count(entry -> get(entry, :workcap, false) === true, ledger.bond_log),
                :t_cbe => timers[1], :t_kry => timers[2], :t_frame => timers[3], :t_env => timers[4],
                :t_root => timers[5], :t_trunc => timers[6], :t_closure => timers[7], :t_step => info.t_step,
            ))
        elseif method == "tdvp1cbe"
            # the widest bond an expansion actually built (measured, not a bound)
            ledger = info.ledger
            status = budget_status(ledger)
            status === :met || (summary[:tolerance_met] = false)
            summary[:max_working_rank] = max(summary[:max_working_rank], info.max_expanded)
            summary[:H1_calls] += info.one_site_calls
            summary[:H0_calls] += info.zero_site_calls
            summary[:probe_columns] += ledger.n_probes
            summary[:peak_elements] = max(summary[:peak_elements], info.peak_elements)
            merge!(row, Dict{Symbol,Any}(
                :D_work => info.max_expanded, :D_stage => info.max_expanded,
                :peak_elements => info.peak_elements, :H1_calls => info.one_site_calls,
                :H0_calls => info.zero_site_calls, :probe_columns => ledger.n_probes,
                :cbe_selected => sum(info.n_new), :discarded => info.cumulative,
                :budget_status => status, :unmet => join(string.(ledger.unmet), ";"),
                :t_step => timed.time,
            ))
        else
            working = two_site_working_rank(bonds_before)
            summary[:max_working_rank] = max(summary[:max_working_rank], working)
            summary[:H1_calls] += info.krylov_dims
            summary[:peak_elements] = max(summary[:peak_elements], info.peak_elements)
            merge!(row, Dict{Symbol,Any}(
                :D_work => working, :peak_elements => info.peak_elements,
                :H1_calls => info.krylov_dims, :discarded => info.cumulative, :t_step => timed.time,
            ))
        end
        write_row(tables.steps, row)
        if on_grid(physical_time, OBSERVATION_INTERVAL) || step == step_count
            errors = state_errors(psi, reference, physical_time)
            energy = real(mpo_energy(psi, hamiltonian)) / errors.norm2
            profile = real.(magnetisation(copy(psi))) ./ errors.norm2
            metric = isnan(errors.error_psi) ? errors.error_z : errors.error_psi
            summary[:error_metric] = isnan(errors.error_psi) ? "E_z" : "E_psi"
            summary[:error_max] = max(summary[:error_max], metric)
            summary[:error_final] = metric
            summary[:state_norm_drift] = max(summary[:state_norm_drift], abs(errors.norm2 - 1))
            summary[:energy_drift] = max(summary[:energy_drift], abs(energy - reference.energy))
            write_row(tables.snapshots, Dict{Symbol,Any}(
                :run_id => run_id, :time => physical_time, :error_psi => errors.error_psi,
                :error_z => errors.error_z, :outside_weight => errors.outside_weight,
                :norm_drift => errors.norm2 - 1, :energy_drift => energy - reference.energy,
                :total_sz => sum(profile), :max_bond => maximum(bonds), :bond_profile => bonds,
                :frame_profile => method == "bug" && on_grid(physical_time, PROFILE_EVERY) ? info.expanded : nothing,
                :sz_profile => on_grid(physical_time, PROFILE_EVERY) ? round.(profile; sigdigits = 12) : nothing,
            ))
            @printf("RUN %s t=%.3f err=%.3e (%s) Ez=%.2e chi=%d wall=%.1fs\n", run_id, physical_time, metric, summary[:error_metric], errors.error_z, maximum(bonds), summary[:wall_seconds])
        end
        time() - run_start > RUN_TIMEOUT && error("timeout after $(round(time() - run_start)) s at step $step")
    end
    return summary
end

set_symmetry!(SYMMETRY)
mkpath(OUTPUT_DIR)
for step_size in STEP_SIZES
    on_grid(OBSERVATION_INTERVAL, step_size) || error("PX_OBS = $OBSERVATION_INTERVAL is not a multiple of h = $step_size")
end
settings = Dict(
    "PX_L" => CHAIN_LENGTHS, "PX_DELTA" => DELTA, "PX_STATE" => STATE_ID, "PX_SYMMETRY" => SYMMETRY,
    "PX_T" => FINAL_TIME, "PX_OBS" => OBSERVATION_INTERVAL, "PX_METHODS" => METHODS,
    "PX_HS" => STEP_SIZES, "PX_TOL_BASIS" => TOL_BASIS, "PX_TOL_TRUNC" => TOL_TRUNC,
    "PX_TOL_ROOT" => TOL_ROOT, "PX_TOL_SCALING" => TOL_SCALING, "PX_MAXDIM" => MAXDIMS,
    "PX_VARIANTS" => VARIANTS, "PX_SEEDS" => SEEDS, "PX_TDVP_TRUNC" => TDVP_TRUNC,
    "PX_TDVP_CONV" => TDVP_CONV, "PX_TDVP1_TRUNC" => TDVP1_TRUNC, "PX_TDVP1_BASIS" => TDVP1_BASIS,
    "PX_TDVP1_GROWTH" => TDVP1_GROWTH_TEXT, "PX_TDVP1_EXPANSION" => TDVP1_EXPANSION_NAME,
    "PX_TDVP1_REORTH" => TDVP1_REORTH_TEXT,
    "PX_STATE_LIMIT" => STATE_LIMIT, "PX_KRYLOV_MODE" => KRYLOV_MODE,
)
write_metadata(OUTPUT_DIR, settings)
tables = (
    runs = run_table(OUTPUT_DIR),
    steps = CsvTable(joinpath(OUTPUT_DIR, "steps.csv"), STEP_FIELDS),
    snapshots = CsvTable(joinpath(OUTPUT_DIR, "snapshots.csv"), SNAPSHOT_FIELDS),
)
println("SETTINGS ", join(("$key=$value" for (key, value) in sort!(collect(settings); by = first)), " "))

warmed = Set{Tuple}()
for chain_length in CHAIN_LENGTHS
    # the exact reference where one exists; the XXZ chain above the sector limit gets the converged
    # TDVP2 magnetisation (E_z only) with its error estimate (§4.4)
    reference, reference_error = if DELTA != 0 && chain_length > STATE_LIMIT
        observation_times = collect(OBSERVATION_INTERVAL:OBSERVATION_INTERVAL:(FINAL_TIME+1e-12))
        reference_seconds = @elapsed converged = converged_chain_reference(chain_length, DELTA, STATE_ID, observation_times;
                                                                           step = REFERENCE_STEP, maxdim = REFERENCE_MAXDIM)
        @printf("REFERENCE %s error estimate %.2e (%.0f s)\n", converged[1].id, converged[2], reference_seconds)
        converged
    else
        chain_reference(chain_length, DELTA, STATE_ID; state_limit = STATE_LIMIT), nothing
    end
    for entry in METHODS, variant in VARIANTS, step_size in STEP_SIZES, maxdim in MAXDIMS, seed in SEEDS
        method, order = parse_method(entry)
        method == "tdvp2" && (variant != VARIANTS[1] || seed != SEEDS[1]) && continue   # deterministic
        method == "tdvp1cbe" && variant != VARIANTS[1] && continue   # randomised (seeds), no BUG variants
        tolerances = arm_tolerances(order, step_size)
        configuration = (chain_length, DELTA, STATE_ID, SYMMETRY, FINAL_TIME, variant, tolerances, maxdim, TDVP_CONV)
        # TDVP1-CBE expansions other than "rank_adaptive" (the default before 2026-12-25) get their own
        # run ids, as does reorth = false; rank_adaptive with reorth keeps its earlier id
        if method == "tdvp1cbe" && (TDVP1_EXPANSION_NAME != "rank_adaptive" || TDVP1_GROWTH_TEXT != "none")
            configuration = (configuration..., TDVP1_EXPANSION_NAME, TDVP1_GROWTH_TEXT)
        end
        method == "tdvp1cbe" && !TDVP1_REORTH && (configuration = (configuration..., "reorth=false"))
        run_id = run_identifier("xx", method, order, step_size, configuration, seed)
        key = (method, order, variant)
        if !(key in warmed)                      # compilation, untimed, at L = 8
            warm_reference = chain_reference(8, DELTA, STATE_ID)
            # a failed warm-up must not end the job (pf4order 18365279_5): the next step size warms instead
            _, warmup_failure = guarded(() -> evolve_arm(nothing, run_id, method, order, variant, 8, step_size, tolerances, maxdim, seed, warm_reference))
            isempty(warmup_failure) ? push!(warmed, key) : println("WARMUP-FAILED $run_id: $warmup_failure")
        end
        summary, failure = guarded(() -> evolve_arm(tables, run_id, method, order, variant, chain_length, step_size, tolerances, maxdim, seed, reference))
        row = merge(provenance(), Dict{Symbol,Any}(
            :run_id => run_id, :model => DELTA == 0 ? "xx" : "xxz", :method => method,
            :order => order, :symmetry => SYMMETRY, :chain_N => chain_length, :T => FINAL_TIME,
            :h => step_size, :initial_state_id => STATE_ID, :seed => seed, :delta => DELTA,
            :basis_tol => method == "bug" ? tolerances.basis : method == "tdvp1cbe" ? tolerances.tdvp1_basis : nothing,
            :trunc_tol => method == "bug" ? tolerances.trunc : method == "tdvp1cbe" ? tolerances.tdvp1_trunc : tolerances.tdvp_trunc,
            :root_tol => method == "bug" ? tolerances.root : TDVP_CONV, :maxdim => maxdim,
            :reference_id => reference.id, :reference_error_estimate => reference_error,
            :n_steps => round(Int, FINAL_TIME / step_size),
            :completed => failure == "", :failure_reason => failure,
        ))
        if method == "bug"
            merge!(row, bug_option_record(variant, order; krylov_mode = KRYLOV_MODE))
        elseif method == "tdvp1cbe"
            row[:expansion_mode] = "tdvp1cbe:$(TDVP1_EXPANSION_NAME):$(TDVP1_EXPANSION.mode):conv_tol=$(TDVP_CONV):growth=$(TDVP1_GROWTH_TEXT):reorth=$(TDVP1_REORTH_TEXT)"
            row[:sketch_width] = TDVP1_EXPANSION.mode === :fixed ?
                "width=$(TDVP1_EXPANSION.fixed_width);rank=$(TDVP1_EXPANSION.fixed_rank)" :
                "pilot=$(TDVP1_EXPANSION.rank_initial_width);holdout=$(TDVP1_EXPANSION.holdout_width)"
            row[:root_method] = "lanczos_expv"
        else
            row[:expansion_mode] = "tdvp2:conv_tol=$(TDVP_CONV)"
            row[:root_method] = "lanczos_expv"
        end
        if summary !== nothing
            for key in (:error_final, :error_max, :state_norm_drift, :max_retained_rank, :max_working_rank,
                        :H1_calls, :H2_calls, :probe_columns, :H0_calls, :wall_seconds, :tolerance_met,
                        :error_metric, :max_stored_coefficients)
                row[key] = summary[key]
            end
            row[:energy_balance_error] = summary[:energy_drift]
            row[:peak_memory_bytes] = 16 * summary[:peak_elements]
            method == "bug" && (row[:timing_breakdown] = join(
                ("$name=$(@sprintf("%.4g", value))" for (name, value) in zip(("cbe", "krylov", "frame", "env", "root", "trunc", "closure"), summary[:timers])), ";"))
        end
        write_row(tables.runs, row)
        @printf("ARM %s variant=%s completed=%s err_final=%s wall=%s\n", run_id, variant, failure == "", summary === nothing ? "-" : @sprintf("%.3e", summary[:error_final]), summary === nothing ? failure : @sprintf("%.1f", summary[:wall_seconds]))
    end
end
println("PAPER-XX-DONE")
