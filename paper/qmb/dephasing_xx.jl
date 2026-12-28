# Paper driver, dissipative step-size study (USER 2026-12-25): the XX chain with bulk dephasing of
# strength gamma, evolved as a vectorised density matrix (MPDO), BUG orders 1-2 against two-site TDVP
# and one-site CBE-TDVP on one step-size ladder. The question is the largest usable step as gamma
# grows: dephasing damps every coherence at rate gamma (a stiff, heat-equation-like part of the
# generator; at large gamma the density obeys a diffusion equation with D ~ 2 J^2 / gamma), the BUG
# integrates it in one forward Galerkin solve, and the TDVP schemes take backward substeps that
# amplify the damped modes by up to exp(gamma h / 2).
#
# Problem:  d rho / dt = -i [H, rho] + gamma sum_j (n_j rho n_j - {n_j, rho} / 2),
#           H = J sum_j (sigma+_j sigma-_{j+1} + h.c.), J = 1 (hopping J; the free-fermion
#           convention of test/common/free_fermion_open.jl, twice the xx_dynamics.jl coupling),
#           open chain, no drive. `lindblad_mpo` on Liouville sites (d = 4) under weak U(1).
#           Trace preserving, Hermiticity and positivity preserving; not norm preserving.
# Methods:  every method integrates the same Lindblad MPO at tau = h (`exp(tau W)`), with Arnoldi
#           (`hermitian = false`).
#           bugP  `cbe_bug_step!(...; order = P)`, exponential root, tolerances only, plus the
#                 arm's variant (paper/common/bug_options.jl; the study default
#                 `fixed_cbe_w4_r2_k0`: the engine's fixed sketch with the Krylov chain stopping at
#                 its tolerance only, the per-problem tune for a stiff generator, USER 12-25);
#                 `keep_states = [|I>>]` when PD_KEEP_IDENTITY (the step then contains the trace
#                 functional exactly and is trace preserving up to its one compression).
#           tdvp2 `tdvp2_step!`, its own per-cut truncation.
#           tdvp1cbe `tdvp1_cbe_step!` with its default expansion, its own per-cut truncation.
#           For both TDVP schemes every backward substep's raw norm growth ||after|| / ||before|| is
#           recorded (steps.csv `backward_amplification` per step, runs.csv
#           `max_backward_amplification`), the measured mechanism of their step-size limit: the
#           generator's Hermitian part is <= 0, so a backward substep can only amplify.
# Reference: exact. The model is quadratic in Jordan-Wigner fermions and dephasing closes on the
#           two-point function: C_jk = Tr(rho c+_j c_k) obeys the N x N linear ODE of
#           `xx_open_generator` (certified against the dense Liouvillian in the test suite), solved
#           here by one exp(M dt) per observation interval. Up = occupied; for neighbours
#           c+_j c_{j+1} = sigma+_j sigma-_{j+1}, so both observables are product covectors.
# Errors:   at every observation time E_n = max_j |<n_j> - C_jj| and E_c = max_j |<c+_j c_{j+1}> -
#           C_{j,j+1}| (expectation values divided by the trace), the run metric E = max(E_n, E_c);
#           trace drift |Tr rho - 1|, and (PD_CHECKS) the nearest-neighbour two-site reduced density
#           matrices' Hermiticity defect and smallest eigenvalue (`mpdo_checks(...; dense = false)`,
#           which can witness a violation but not certify its absence).
# Timing:   every arm first runs 2 untimed steps at L = 8 (compilation). -t 1 for timing jobs.
# Output (PD_OUT): runs.csv (§8), steps.csv, snapshots.csv, metadata.txt.
#
# ENV: PD_OUT (required) PD_L ("32") PD_GAMMAS ("0.1,1,10") PD_STATE (dw | neel) PD_T (4)
#      PD_OBS (0.5) PD_METHODS ("bug1,bug2,tdvp2,tdvp1cbe") PD_HS ("0.5,0.25,0.125,0.0625")
#      PD_TOL_BASIS (1e-6) PD_TOL_TRUNC (1e-8) PD_TOL_ROOT (1e-12) PD_TOL_SCALING (fixed | order)
#      PD_MAXDIM ("256") PD_VARIANTS ("fixed_cbe_w4_r2_k0") PD_SEEDS ("1")
#      PD_TDVP_TRUNC (= PD_TOL_TRUNC) PD_TDVP_CONV (1e-12) PD_TDVP_MAXITER (30) PD_TDVP_SUBSTEPS (1)
#      PD_TDVP1_TRUNC (= PD_TDVP_TRUNC)
#      PD_TDVP1_BASIS (= PD_TOL_BASIS) PD_KEEP_IDENTITY (true) PD_CHECKS (true)
#      PD_KRYLOV_MODE (arnoldi) PD_RUN_TIMEOUT (86400 s) PD_ERROR_CAP (1.0: a run whose error
#      exceeds it is recorded as failed and stopped, the unstable-step outcome)

using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB, BondUpdateGalerkin.Baselines
using LinearAlgebra, Printf, Random
import BondUpdateGalerkin.Baselines: default_tdvp1_expansion

include(joinpath(@__DIR__, "..", "common", "records.jl"))
include(joinpath(@__DIR__, "..", "common", "bug_options.jl"))
include(joinpath(@__DIR__, "..", "..", "test", "common", "free_fermion.jl"))
include(joinpath(@__DIR__, "..", "..", "test", "common", "free_fermion_open.jl"))

env_list(T, name, default) =
    [parse(T, strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]
env_strings(name, default) = [String(strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]
env_flag(name, default) = (text = get(ENV, name, default); text in ("true", "false") || error("$name must be true or false"); text == "true")

haskey(ENV, "PD_OUT") || error("set PD_OUT to the output directory")
const OUTPUT_DIR = ENV["PD_OUT"]
const CHAIN_LENGTHS = env_list(Int, "PD_L", "32")
const GAMMAS = env_list(Float64, "PD_GAMMAS", "0.1,1,10")
const STATE_ID = get(ENV, "PD_STATE", "dw")
const FINAL_TIME = parse(Float64, get(ENV, "PD_T", "4"))
const OBSERVATION_INTERVAL = parse(Float64, get(ENV, "PD_OBS", "0.5"))
const METHODS = env_strings("PD_METHODS", "bug1,bug2,tdvp2,tdvp1cbe")
const STEP_SIZES = env_list(Float64, "PD_HS", "0.5,0.25,0.125,0.0625")
const TOL_BASIS = parse(Float64, get(ENV, "PD_TOL_BASIS", "1e-6"))
const TOL_TRUNC = parse(Float64, get(ENV, "PD_TOL_TRUNC", "1e-8"))
const TOL_ROOT = parse(Float64, get(ENV, "PD_TOL_ROOT", "1e-12"))
const TOL_SCALING = get(ENV, "PD_TOL_SCALING", "fixed")
const MAXDIMS = env_list(Int, "PD_MAXDIM", "256")
const VARIANTS = env_strings("PD_VARIANTS", "fixed_cbe_w4_r2_k0")
const SEEDS = env_list(Int, "PD_SEEDS", "1")
const TDVP_TRUNC = parse(Float64, get(ENV, "PD_TDVP_TRUNC", string(TOL_TRUNC)))
const TDVP_CONV = parse(Float64, get(ENV, "PD_TDVP_CONV", "1e-12"))
# Both TDVP schemes' local Krylov exponentials: Arnoldi dimension and time splitting (`expv`; 0 =
# adaptive splitting under PD_TDVP_CONV). The defaults are the schemes' own. An exponential that
# misses PD_TDVP_CONV within PD_TDVP_MAXITER vectors still takes the whole substep, silently, so
# raising both separates a Krylov failure from the backward flow itself.
const TDVP_MAXITER = parse(Int, get(ENV, "PD_TDVP_MAXITER", "30"))
const TDVP_SUBSTEPS = parse(Int, get(ENV, "PD_TDVP_SUBSTEPS", "1"))
const TDVP1_TRUNC = parse(Float64, get(ENV, "PD_TDVP1_TRUNC", string(TDVP_TRUNC)))
const TDVP1_BASIS = parse(Float64, get(ENV, "PD_TDVP1_BASIS", string(TOL_BASIS)))
const KEEP_IDENTITY = env_flag("PD_KEEP_IDENTITY", "true")
const CHECKS = env_flag("PD_CHECKS", "true")
const KRYLOV_MODE = paper_krylov_mode("PD_KRYLOV_MODE", "arnoldi")
const RUN_TIMEOUT = parse(Float64, get(ENV, "PD_RUN_TIMEOUT", "86400"))
const ERROR_CAP = parse(Float64, get(ENV, "PD_ERROR_CAP", "1.0"))
const HOPPING = 1.0
TOL_SCALING in ("fixed", "order") || error("PD_TOL_SCALING must be fixed or order")

"Smallest tolerances the order scaling may reach (below them roundoff, not the setting, decides)."
const TOLERANCE_FLOORS = (basis = 1e-13, trunc = 1e-14, root = 1e-14)

"The tolerances of one arm: as given, or scaled as (h / h_max)^(p+1) for an order test (§2.2)."
function arm_tolerances(order::Int, step_size::Float64)
    factor = TOL_SCALING == "fixed" ? 1.0 : (step_size / maximum(STEP_SIZES))^(order + 1)
    return (
        basis = max(TOL_BASIS * factor, TOLERANCE_FLOORS.basis),
        trunc = max(TOL_TRUNC * factor, TOLERANCE_FLOORS.trunc),
        root = max(TOL_ROOT * factor, TOLERANCE_FLOORS.root),
        tdvp_trunc = max(TDVP_TRUNC * factor, TOLERANCE_FLOORS.trunc),
        tdvp1_trunc = max(TDVP1_TRUNC * factor, TOLERANCE_FLOORS.trunc),
        tdvp1_basis = max(TDVP1_BASIS * factor, TOLERANCE_FLOORS.basis),
    )
end

"`(method, order)` of a PD_METHODS entry (TDVP2 and TDVP1-CBE are second order)."
function parse_method(entry::AbstractString)
    entry in ("tdvp2", "tdvp1cbe") && return (entry, 2)
    startswith(entry, "bug") || error("unknown method $entry")
    order = parse(Int, entry[4:end])
    1 <= order <= 4 || error("BUG order $order out of 1-4")
    return ("bug", order)
end

# ── the model ─────────────────────────────────────────────────────────────────────────────────
const OCCUPIED_PROJECTOR = ComplexF64[1 0; 0 0]          # n = |up><up|, state 1 = up = occupied
const RAISING = ComplexF64[0 1; 0 0]                      # sigma+ (down -> up)
const LOWERING = ComplexF64[0 0; 1 0]
const LIOUVILLE = liouville_space([1, -1]; sym = :weak)

"The initial occupations: `dw` (left half occupied) or `neel` (odd sites occupied)."
initial_occupations(state_id::AbstractString, chain_length::Int) =
    state_id == "dw" ? [site <= chain_length ÷ 2 for site = 1:chain_length] :
    state_id == "neel" ? [isodd(site) for site = 1:chain_length] : error("unknown initial state $state_id")

"The Lindblad MPO of the dephasing XX chain (hopping `HOPPING`, dephasing rate `gamma` on every site)."
function dephasing_lindblad_mpo(chain_length::Int, gamma::Float64)
    couplings = zeros(chain_length, chain_length)
    for site = 1:(chain_length-1)
        couplings[site, site+1] = HOPPING
    end
    return lindblad_mpo(
        LIOUVILLE, chain_length;
        pairs = Any[(RAISING, LOWERING, couplings), (LOWERING, RAISING, couplings)],
        jumps = Any[(OCCUPIED_PROJECTOR, gamma)],
    )
end

"The initial MPDO `rho = prod_j |n_j><n_j|` (bond dimension 1)."
initial_mpdo(state_id::AbstractString, chain_length::Int) = mpdo_product_state(
    LIOUVILLE, [occupied ? OCCUPIED_PROJECTOR : I - OCCUPIED_PROJECTOR for occupied in initial_occupations(state_id, chain_length)])

"""
    DephasingReference

The exact two-point function `C(t)` at every observation time (keyed by the time rounded to 10
digits), from the covariance ODE of `xx_open_generator` without drive. The homogeneous ODE has no
unique steady state (every diagonal `C` is stationary), so it is propagated directly from `C0`.
"""
struct DephasingReference
    id::String
    covariances::Dict{Float64,Matrix{ComplexF64}}
end

function dephasing_reference(chain_length::Int, gamma::Float64, state_id::AbstractString, times)
    generator, source = xx_open_generator(chain_length; gamma = gamma, J = HOPPING, eps_L = 0.0, eps_R = 0.0)
    iszero(source) || error("the undriven chain must have no source term")
    covariance = vec(ComplexF64.(Diagonal(Float64.(initial_occupations(state_id, chain_length)))))
    propagators = Dict{Float64,Matrix{ComplexF64}}()
    table = Dict{Float64,Matrix{ComplexF64}}()
    previous = 0.0
    for time in sort(collect(times))
        interval = round(time - previous; sigdigits = 12)
        interval > 0 && (covariance = get!(() -> exp(generator .* interval), propagators, interval) * covariance)
        table[round(time; digits = 10)] = reshape(covariance, chain_length, chain_length)
        previous = time
    end
    return DephasingReference("covariance_ode_L$(chain_length)_g$(gamma)_$(state_id)", table)
end

reference_covariance(reference::DephasingReference, time::Real) =
    get(() -> error("no reference covariance at t = $time"), reference.covariances, round(time; digits = 10))

"The numerical `<n_j>` and `<c+_j c_{j+1}>`, each divided by the trace."
function mpdo_two_point(rho::SymMPS)
    chain_length = length(rho)
    occupations = [real(mpdo_expect(rho, LIOUVILLE, Dict(site => OCCUPIED_PROJECTOR))) for site = 1:chain_length]
    hoppings = [mpdo_expect(rho, LIOUVILLE, Dict(site => RAISING, site + 1 => LOWERING)) for site = 1:(chain_length-1)]
    return occupations, hoppings
end

"`E_n`, `E_c` and the profiles at one observation time."
function observable_errors(rho::SymMPS, reference::DephasingReference, time::Real)
    covariance = reference_covariance(reference, time)
    occupations, hoppings = mpdo_two_point(rho)
    exact_hoppings = [covariance[site, site+1] for site = 1:(length(rho)-1)]
    return (
        error_n = maximum(abs.(occupations .- real.(diag(covariance)))),
        error_c = maximum(abs.(hoppings .- exact_hoppings)),
        occupations = occupations,
        current = [-2 * HOPPING * imag(value) for value in hoppings],
    )
end

"Whether `time` lies on the grid of `interval` (to rounding)."
on_grid(time, interval) = abs(time / interval - round(time / interval)) < 1e-9

const STEP_FIELDS = [
    :run_id, :step, :time, :wall, :bytes, :D_ret, :D_work, :H1_calls, :H0_calls, :probe_columns,
    :cbe_selected, :krylov_selected, :discarded, :budget_status, :ceiling_hits, :backward_amplification,
    :t_cbe, :t_kry, :t_frame, :t_env, :t_root, :t_trunc, :t_closure, :t_step,
]
const SNAPSHOT_FIELDS = [
    :run_id, :time, :error_n, :error_c, :trace_drift, :hermiticity_defect, :min_eigenvalue,
    :max_bond, :bond_profile, :occupation_profile, :current_profile,
]

"An empty run summary, filled by `evolve_arm` step by step."
new_summary() = Dict{Symbol,Any}(
    :max_retained_rank => 0, :max_working_rank => 0, :H1_calls => 0, :H0_calls => 0,
    :probe_columns => 0, :peak_elements => 0, :tolerance_met => true, :error_final => NaN,
    :error_max => 0.0, :trace_drift => 0.0, :wall_seconds => 0.0, :backward => 0.0,
    :timers => zeros(7),
)

"""
Evolve one arm for `step_count` steps, accumulating into `summary` (created by the caller, so a
failed arm keeps what it measured up to the failure, the TDVP backward amplification above all),
writing step and snapshot rows unless `tables` is `nothing` (the warm-up, which also skips the
observables). Raises on a non-finite trace, on an error above PD_ERROR_CAP and on the per-run
timeout.
"""
function evolve_arm(tables, summary, run_id, method, order, variant, chain_length, gamma, step_size, step_count,
                    tolerances, maxdim, seed, reference)
    generator = dephasing_lindblad_mpo(chain_length, gamma)
    rho = initial_mpdo(STATE_ID, chain_length)
    kept = KEEP_IDENTITY ? Any[mpdo_identity(LIOUVILLE, chain_length)] : Any[]
    tau = ComplexF64(step_size)
    random_stream = MersenneTwister(seed)
    variant_keywords = bug_variant(variant; krylov_mode = KRYLOV_MODE)
    run_start = time()
    for step = 1:step_count
        backward_norms = Float64[]
        timed = if method == "bug"
            @timed cbe_bug_step!(
                rho, generator, tau;
                order = order, maxdim = maxdim, tol_basis = tolerances.basis, tol_trunc = tolerances.trunc,
                tol_root = tolerances.root, hermitian = false, keep_states = kept, rng = random_stream,
                variant_keywords...,
            )
        elseif method == "tdvp1cbe"
            @timed tdvp1_cbe_step!(
                rho, generator, tau;
                maxdim = maxdim, weight_tol = tolerances.tdvp1_trunc, tol_basis = tolerances.tdvp1_basis,
                conv_tol = TDVP_CONV, maxiter = TDVP_MAXITER, substeps = TDVP_SUBSTEPS,
                hermitian = false, rng = random_stream, backward_norms = backward_norms,
            )
        else
            @timed tdvp2_step!(
                rho, generator, tau;
                maxdim = maxdim, weight_tol = tolerances.tdvp_trunc, conv_tol = TDVP_CONV,
                maxiter = TDVP_MAXITER, substeps = TDVP_SUBSTEPS, hermitian = false, backward_norms = backward_norms,
            )
        end
        tables === nothing && continue
        info = timed.value
        bonds = bond_dims(rho)
        physical_time = step * step_size
        trace = mpdo_trace(rho, LIOUVILLE)
        isfinite(abs(trace)) || error("nonfinite trace at step $step")
        summary[:wall_seconds] += timed.time
        summary[:max_retained_rank] = max(summary[:max_retained_rank], maximum(bonds))
        summary[:trace_drift] = max(summary[:trace_drift], abs(trace - 1))
        row = Dict{Symbol,Any}(
            :run_id => run_id, :step => step, :time => physical_time, :wall => timed.time,
            :bytes => timed.bytes, :D_ret => maximum(bonds),
        )
        if method == "bug"
            ledger, record = info.ledger, info.record
            working = maximum(vcat(record.D_work, info.expanded, info.root_right))
            timers = [info.t_cbe, info.t_kry, info.t_frame, info.t_env, info.t_root, info.t_trunc, ledger.t_closure]
            summary[:timers] .+= timers
            summary[:max_working_rank] = max(summary[:max_working_rank], working)
            summary[:H1_calls] += record.counters.n_one_site
            summary[:H0_calls] += record.counters.n_root
            summary[:probe_columns] += ledger.n_probes
            summary[:peak_elements] = max(summary[:peak_elements], info.peak_elements)
            status = budget_status(ledger)
            status === :met || (summary[:tolerance_met] = false)
            merge!(row, Dict{Symbol,Any}(
                :D_work => working, :H1_calls => record.counters.n_one_site, :H0_calls => record.counters.n_root,
                :probe_columns => ledger.n_probes, :cbe_selected => ledger.n_selected,
                :krylov_selected => ledger.n_krylov, :discarded => ledger.discarded, :budget_status => status,
                :ceiling_hits => count(entry -> get(entry, :workcap, false) === true, ledger.bond_log),
                :t_cbe => timers[1], :t_kry => timers[2], :t_frame => timers[3], :t_env => timers[4],
                :t_root => timers[5], :t_trunc => timers[6], :t_closure => timers[7], :t_step => info.t_step,
            ))
        elseif method == "tdvp1cbe"
            backward = isempty(backward_norms) ? NaN : maximum(backward_norms)
            summary[:backward] = max(summary[:backward], backward)
            row[:backward_amplification] = backward
            status = budget_status(info.ledger)
            status === :met || (summary[:tolerance_met] = false)
            summary[:max_working_rank] = max(summary[:max_working_rank], info.max_expanded)
            summary[:H1_calls] += info.one_site_calls
            summary[:H0_calls] += info.zero_site_calls
            summary[:probe_columns] += info.ledger.n_probes
            summary[:peak_elements] = max(summary[:peak_elements], info.peak_elements)
            merge!(row, Dict{Symbol,Any}(
                :D_work => info.max_expanded, :H1_calls => info.one_site_calls, :H0_calls => info.zero_site_calls,
                :probe_columns => info.ledger.n_probes, :cbe_selected => sum(info.n_new),
                :discarded => info.cumulative, :budget_status => status, :t_step => timed.time,
            ))
        else
            backward = isempty(backward_norms) ? NaN : maximum(backward_norms)
            summary[:backward] = max(summary[:backward], backward)
            summary[:H1_calls] += info.krylov_dims
            summary[:peak_elements] = max(summary[:peak_elements], info.peak_elements)
            merge!(row, Dict{Symbol,Any}(
                :H1_calls => info.krylov_dims, :discarded => info.cumulative,
                :backward_amplification => backward, :t_step => timed.time,
            ))
        end
        write_row(tables.steps, row)
        if on_grid(physical_time, OBSERVATION_INTERVAL) || step == step_count
            errors = observable_errors(rho, reference, physical_time)
            metric = max(errors.error_n, errors.error_c)
            checks = CHECKS ? mpdo_checks(rho, LIOUVILLE; dense = false) : (herm = NaN, min_eig = NaN)
            summary[:error_max] = max(summary[:error_max], metric)
            summary[:error_final] = metric
            write_row(tables.snapshots, Dict{Symbol,Any}(
                :run_id => run_id, :time => physical_time, :error_n => errors.error_n, :error_c => errors.error_c,
                :trace_drift => real(trace) - 1, :hermiticity_defect => checks.herm, :min_eigenvalue => checks.min_eig,
                :max_bond => maximum(bonds), :bond_profile => bonds,
                :occupation_profile => round.(errors.occupations; sigdigits = 12),
                :current_profile => round.(errors.current; sigdigits = 12),
            ))
            @printf("RUN %s t=%.3f E=%.3e (n %.2e c %.2e) trace-1=%.1e minev=%.1e chi=%d backward=%.4g wall=%.1fs\n", run_id, physical_time, metric,
                    errors.error_n, errors.error_c, real(trace) - 1, checks.min_eig, maximum(bonds), summary[:backward], summary[:wall_seconds])
            (isfinite(metric) && metric <= ERROR_CAP) || error("unstable: error $(metric) above PD_ERROR_CAP at t = $physical_time")
        end
        time() - run_start > RUN_TIMEOUT && error("timeout after $(round(time() - run_start)) s at step $step")
    end
    return summary
end

set_symmetry!(:U1)
mkpath(OUTPUT_DIR)
for step_size in STEP_SIZES
    on_grid(OBSERVATION_INTERVAL, step_size) || error("PD_OBS = $OBSERVATION_INTERVAL is not a multiple of h = $step_size")
end
settings = Dict(
    "PD_L" => CHAIN_LENGTHS, "PD_GAMMAS" => GAMMAS, "PD_STATE" => STATE_ID, "PD_T" => FINAL_TIME,
    "PD_OBS" => OBSERVATION_INTERVAL, "PD_METHODS" => METHODS, "PD_HS" => STEP_SIZES,
    "PD_TOL_BASIS" => TOL_BASIS, "PD_TOL_TRUNC" => TOL_TRUNC, "PD_TOL_ROOT" => TOL_ROOT,
    "PD_TOL_SCALING" => TOL_SCALING, "PD_MAXDIM" => MAXDIMS, "PD_VARIANTS" => VARIANTS, "PD_SEEDS" => SEEDS,
    "PD_TDVP_TRUNC" => TDVP_TRUNC, "PD_TDVP_CONV" => TDVP_CONV, "PD_TDVP_MAXITER" => TDVP_MAXITER,
    "PD_TDVP_SUBSTEPS" => TDVP_SUBSTEPS, "PD_TDVP1_TRUNC" => TDVP1_TRUNC,
    "PD_TDVP1_BASIS" => TDVP1_BASIS, "PD_KEEP_IDENTITY" => KEEP_IDENTITY, "PD_CHECKS" => CHECKS,
    "PD_KRYLOV_MODE" => KRYLOV_MODE, "PD_ERROR_CAP" => ERROR_CAP, "HOPPING" => HOPPING,
)
write_metadata(OUTPUT_DIR, settings)
tables = (
    runs = run_table(OUTPUT_DIR),
    steps = CsvTable(joinpath(OUTPUT_DIR, "steps.csv"), STEP_FIELDS),
    snapshots = CsvTable(joinpath(OUTPUT_DIR, "snapshots.csv"), SNAPSHOT_FIELDS),
)
println("SETTINGS ", join(("$key=$value" for (key, value) in sort!(collect(settings); by = first)), " "))

warmed = Set{Tuple}()
observation_times = collect(OBSERVATION_INTERVAL:OBSERVATION_INTERVAL:(FINAL_TIME+1e-12))
for chain_length in CHAIN_LENGTHS, gamma in GAMMAS
    reference_seconds = @elapsed reference = dephasing_reference(chain_length, gamma, STATE_ID, observation_times)
    @printf("REFERENCE %s (%.1f s)\n", reference.id, reference_seconds)
    for entry in METHODS, variant in VARIANTS, step_size in STEP_SIZES, maxdim in MAXDIMS, seed in SEEDS
        method, order = parse_method(entry)
        method == "tdvp2" && (variant != VARIANTS[1] || seed != SEEDS[1]) && continue   # deterministic
        method == "tdvp1cbe" && variant != VARIANTS[1] && continue                       # no BUG variants
        tolerances = arm_tolerances(order, step_size)
        step_count = round(Int, FINAL_TIME / step_size)
        configuration = (chain_length, gamma, STATE_ID, FINAL_TIME, variant, tolerances, maxdim, TDVP_CONV, KEEP_IDENTITY,
                         TDVP_MAXITER, TDVP_SUBSTEPS)
        run_id = run_identifier("dephasing_xx", method, order, step_size, configuration, seed)
        key = (method, order, variant)
        if !(key in warmed)                      # compilation, untimed, at L = 8
            _, warmup_failure = guarded(() -> evolve_arm(nothing, new_summary(), run_id, method, order, variant, 8, gamma,
                                                         step_size, 2, tolerances, maxdim, seed, nothing))
            isempty(warmup_failure) ? push!(warmed, key) : println("WARMUP-FAILED $run_id: $warmup_failure")
        end
        summary = new_summary()
        _, failure = guarded(() -> evolve_arm(tables, summary, run_id, method, order, variant, chain_length, gamma, step_size,
                                              step_count, tolerances, maxdim, seed, reference))
        row = merge(provenance(), Dict{Symbol,Any}(
            :run_id => run_id, :model => "dephasing_xx", :method => method, :order => order, :symmetry => "U1_weak",
            :chain_N => chain_length, :T => FINAL_TIME, :h => step_size, :gamma => gamma,
            :initial_state_id => STATE_ID, :seed => seed,
            :basis_tol => method == "bug" ? tolerances.basis : method == "tdvp1cbe" ? tolerances.tdvp1_basis : nothing,
            :trunc_tol => method == "bug" ? tolerances.trunc : method == "tdvp1cbe" ? tolerances.tdvp1_trunc : tolerances.tdvp_trunc,
            :root_tol => method == "bug" ? tolerances.root : TDVP_CONV, :maxdim => maxdim,
            :reference_id => reference.id, :reference_error_estimate => 0.0, :n_steps => step_count,
            :completed => failure == "", :failure_reason => failure, :error_metric => "max(E_n,E_c)",
        ))
        if method == "bug"
            merge!(row, bug_option_record(variant, order; krylov_mode = KRYLOV_MODE))
            row[:expansion_mode] = string(row[:expansion_mode], ";keep_identity=", KEEP_IDENTITY)
        elseif method == "tdvp1cbe"
            expansion = default_tdvp1_expansion()
            row[:expansion_mode] = "tdvp1cbe:default:$(expansion.mode):conv_tol=$(TDVP_CONV):arnoldi"
            row[:sketch_width] = "width=$(expansion.fixed_width);rank=$(expansion.fixed_rank)"
            row[:root_method] = "arnoldi_expv"
        else
            row[:expansion_mode] = "tdvp2:conv_tol=$(TDVP_CONV):arnoldi"
            row[:root_method] = "arnoldi_expv"
        end
        # a failed arm keeps its partial summary (up to the failure), flagged by completed = false
        for key in (:error_final, :error_max, :max_retained_rank, :max_working_rank, :H1_calls, :probe_columns,
                    :H0_calls, :wall_seconds, :tolerance_met)
            row[key] = summary[key]
        end
        row[:state_norm_drift] = summary[:trace_drift]           # the MPDO's conserved quantity is the trace
        row[:peak_memory_bytes] = 16 * summary[:peak_elements]
        method != "bug" && (row[:max_backward_amplification] = summary[:backward])
        method == "bug" && (row[:timing_breakdown] = join(
            ("$name=$(@sprintf("%.4g", value))" for (name, value) in zip(("cbe", "krylov", "frame", "env", "root", "trunc", "closure"), summary[:timers])), ";"))
        write_row(tables.runs, row)
        @printf("ARM %s gamma=%g h=%g gamma*h=%g completed=%s err_max=%.3e backward=%.4g wall=%.1f %s\n", run_id, gamma, step_size,
                gamma * step_size, failure == "", summary[:error_max], summary[:backward], summary[:wall_seconds], failure)
    end
end
println("PAPER-DEPHASING-DONE")
