# Paper study (USER 2026-12-25, dissipative step-size study, trajectory arm): the collective-emission
# XXZ chain (BUG-Julia models A2/B2) unravelled into quantum-jump trajectories, every method
# integrating the SAME no-jump generator on the SAME step ladder, graded against the exact
# sector reference (`collective_emission_reference.jl`).
#
# Why this model: the no-jump generator G = -iH - Q/2 has Q = L₊'L₊ + L₋'L₋ nonlocal (all-pairs
# hopping with weight 2Γ cos(k(x_j - x_i))) and not commuting with H, so the damping spectrum is
# wide (subradiant states near 0, superradiant ones near Γ N (L - N + 1)): a stiff, non-Hermitian
# segment that cannot be split into an exact local dissipator plus a unitary part, the setting
# where the BUG's forward-only Galerkin step should take larger steps than TDVP's projector
# splitting (whose backward substeps amplify damped modes). With dephasing or single-site emission
# instead, Q = γ N commutes with H and is a constant inside a sector: nothing to integrate.
# Symmetry: U(1) throughout (`set_symmetry!(:U1)`). The no-jump segment conserves N, a jump L_±
# lowers it by one (a charged MPO, `collective_emission_channels`).
#
# Modes (CE_MODE):
#   segment     the no-jump segment alone (`jumps = false` physics): log survival log P0(t),
#               conditional <n_j> and the jump rate <Q>, deterministic, the step-size study.
#   trajectory  full trajectories through `jump_trajectory` (Illinois event location) with fixed
#               seeds; the exact reference replays the same random stream, so every path is
#               graded against its own exact path: jump times, channels, and the conditional
#               observables up to the first divergence (a jump-count or channel mismatch).
# Methods: bugP (`cbe_bug_step!`, order P, the arm's variant, closure checks CE_CLOSURE, and on a
#          step from a product state the global Krylov vectors G ψ ... G^K ψ kept, K = CE_KEEP_KRYLOV:
#          a U(1) product state's local frames cannot see the long-range S⁺_a S⁻_b of Q,
#          `global_krylov_states`); tdvp2 (`tdvp2_step!`); tdvp1cbe (`tdvp1_cbe_step!`, default
#          expansion). All at tau = -i h with Arnoldi (`hermitian = false`), one step of size h at
#          a time. For both TDVP schemes every backward substep's raw norm growth is recorded
#          (steps.csv `backward_amplification`, runs.csv `max_backward_amplification`): G's
#          Hermitian part -Q/2 is <= 0, so a backward substep can only amplify.
# Errors:  E_logp = |log P0 - exact|, E_n = max_j |<n_j> - exact|, E_rate = |<Q> - exact| / exact,
#          metric max(E_logp, E_n). Trajectory runs add the event table (Δt per matched jump).
# Output (CE_OUT): runs.csv (§8), steps.csv, snapshots.csv, events.csv (trajectory), metadata.txt.
#
# ENV: CE_OUT (required) CE_MODE (segment | trajectory) CE_L ("32") CE_EXCITATIONS ("4")
#      CE_STATE (alt | block) CE_J (1) CE_JZ (1) CE_GAMMAS ("0.5,2,8") CE_KA (pi/3) CE_T (2)
#      CE_OBS (0.1) CE_METHODS ("bug1,bug2,tdvp2,tdvp1cbe") CE_HS ("0.2,0.1,0.05,0.025")
#      CE_TOL_BASIS (1e-8) CE_TOL_TRUNC (1e-9) CE_TOL_ROOT (1e-12) CE_MAXDIM ("512")
#      CE_VARIANTS ("fixed_cbe_w4_r2_k0") CE_SEEDS ("1") CE_TDVP_TRUNC (= CE_TOL_TRUNC)
#      CE_TDVP_CONV (1e-12) CE_TDVP_MAXITER (30) CE_TDVP_SUBSTEPS (1)
#      CE_TDVP1_TRUNC (= CE_TDVP_TRUNC) CE_TDVP1_BASIS (= CE_TOL_BASIS)
#      CE_CLOSURE (true) CE_KEEP_KRYLOV (= the BUG order) CE_EVENT_TOL (1e-10)
#      CE_KRYLOV_MODE (arnoldi) CE_RUN_TIMEOUT (86400 s) CE_ERROR_CAP (1.0, segment mode)

using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB, BondUpdateGalerkin.Baselines
using LinearAlgebra, Printf, Random
import BondUpdateGalerkin.Baselines: default_tdvp1_expansion
import BondUpdateGalerkin.QMB: _jt_normalise!

include(joinpath(@__DIR__, "..", "common", "records.jl"))
include(joinpath(@__DIR__, "..", "common", "bug_options.jl"))
include(joinpath(@__DIR__, "collective_emission_reference.jl"))

env_list(T, name, default) =
    [parse(T, strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]
env_strings(name, default) = [String(strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]
env_flag(name, default) = (text = get(ENV, name, default); text in ("true", "false") || error("$name must be true or false"); text == "true")

haskey(ENV, "CE_OUT") || error("set CE_OUT to the output directory")
const OUTPUT_DIR = ENV["CE_OUT"]
const MODE = get(ENV, "CE_MODE", "segment")
const CHAIN_LENGTHS = env_list(Int, "CE_L", "32")
const EXCITATIONS = env_list(Int, "CE_EXCITATIONS", "4")
const STATE_ID = get(ENV, "CE_STATE", "alt")
const HOPPING = parse(Float64, get(ENV, "CE_J", "1"))
const ANISOTROPY = parse(Float64, get(ENV, "CE_JZ", "1"))
const GAMMAS = env_list(Float64, "CE_GAMMAS", "0.5,2,8")
const WAVENUMBER = parse(Float64, get(ENV, "CE_KA", string(pi / 3)))
const FINAL_TIME = parse(Float64, get(ENV, "CE_T", "2"))
const OBSERVATION_INTERVAL = parse(Float64, get(ENV, "CE_OBS", "0.1"))
const METHODS = env_strings("CE_METHODS", "bug1,bug2,tdvp2,tdvp1cbe")
const STEP_SIZES = env_list(Float64, "CE_HS", "0.2,0.1,0.05,0.025")
const TOL_BASIS = parse(Float64, get(ENV, "CE_TOL_BASIS", "1e-8"))
const TOL_TRUNC = parse(Float64, get(ENV, "CE_TOL_TRUNC", "1e-9"))
const TOL_ROOT = parse(Float64, get(ENV, "CE_TOL_ROOT", "1e-12"))
const MAXDIMS = env_list(Int, "CE_MAXDIM", "512")
const VARIANTS = env_strings("CE_VARIANTS", "fixed_cbe_w4_r2_k0")
const SEEDS = env_list(Int, "CE_SEEDS", "1")
const TDVP_TRUNC = parse(Float64, get(ENV, "CE_TDVP_TRUNC", string(TOL_TRUNC)))
const TDVP_CONV = parse(Float64, get(ENV, "CE_TDVP_CONV", "1e-12"))
# Both TDVP schemes' local Krylov exponentials: Arnoldi dimension and time splitting (`expv`; 0 =
# adaptive splitting under CE_TDVP_CONV). The defaults are the schemes' own. An exponential that
# misses CE_TDVP_CONV within CE_TDVP_MAXITER vectors still takes the whole substep, silently, so
# raising both separates a Krylov failure from the backward flow itself.
const TDVP_MAXITER = parse(Int, get(ENV, "CE_TDVP_MAXITER", "30"))
const TDVP_SUBSTEPS = parse(Int, get(ENV, "CE_TDVP_SUBSTEPS", "1"))
const TDVP1_TRUNC = parse(Float64, get(ENV, "CE_TDVP1_TRUNC", string(TDVP_TRUNC)))
const TDVP1_BASIS = parse(Float64, get(ENV, "CE_TDVP1_BASIS", string(TOL_BASIS)))
const CLOSURE = env_flag("CE_CLOSURE", "true")
const KEEP_KRYLOV = haskey(ENV, "CE_KEEP_KRYLOV") ? parse(Int, ENV["CE_KEEP_KRYLOV"]) : nothing
const EVENT_TOL = parse(Float64, get(ENV, "CE_EVENT_TOL", "1e-10"))
const KRYLOV_MODE = paper_krylov_mode("CE_KRYLOV_MODE", "arnoldi")
const RUN_TIMEOUT = parse(Float64, get(ENV, "CE_RUN_TIMEOUT", "86400"))
const ERROR_CAP = parse(Float64, get(ENV, "CE_ERROR_CAP", "1.0"))
MODE in ("segment", "trajectory") || error("CE_MODE must be segment or trajectory")
STATE_ID in ("alt", "block") || error("CE_STATE must be alt or block")

"`(method, order)` of a CE_METHODS entry (TDVP2 and TDVP1-CBE are second order)."
function parse_method(entry::AbstractString)
    entry in ("tdvp2", "tdvp1cbe") && return (entry, 2)
    startswith(entry, "bug") || error("unknown method $entry")
    order = parse(Int, entry[4:end])
    1 <= order <= 4 || error("BUG order $order out of 1-4")
    return ("bug", order)
end

"The up sites of the start: `alt` (1, 3, ..., 2N - 1) or `block` (1 ... N)."
function initial_up_sites(state_id::AbstractString, chain_length::Int, excitations::Int)
    sites = state_id == "alt" ? collect(1:2:(2excitations-1)) : collect(1:excitations)
    maximum(sites; init = 0) <= chain_length || error("$state_id start with N = $excitations does not fit L = $chain_length")
    return sites
end

initial_mps(up_sites, chain_length) = product_state([site in up_sites ? :up : :down for site = 1:chain_length])

"`(; G, Q, channels)`: the no-jump MPO, the loss MPO and the jumps at Γ₊ = Γ₋ = `gamma`."
function collective_model(chain_length::Int, gamma::Float64)
    hamiltonian = xxz_mpo(chain_length; J = HOPPING, delta = ANISOTROPY)
    loss = collective_emission_mpo(chain_length; gamma_plus = gamma, gamma_minus = gamma, k = WAVENUMBER)
    channels = collective_emission_channels(chain_length; gamma_plus = gamma, gamma_minus = gamma, k = WAVENUMBER)
    return (; G = no_jump_mpo(hamiltonian, loss), Q = loss, channels)
end

"Conditional `<n_j>` and `<Q>` of an MPS (divided by its squared norm)."
function mps_observables(psi::SymMPS, loss::MPO)
    norm_squared = real(overlap(psi, psi))
    occupations = [real(site_expval(psi, site, local_space().Sz)) / norm_squared + 0.5 for site = 1:length(psi)]
    return occupations, real(mpo_energy(psi, loss)) / norm_squared
end

"""
A step function `(psi, h) -> psi` for `jump_trajectory` and the segment loop, recording into
`summary` (wall, ranks, calls, TDVP2's backward amplification) and, if `steps` is a table, one row
per step.
"""
function make_stepper(method, order, variant, model, tolerances, maxdim, seed, summary, steps, run_id)
    random_stream = MersenneTwister(seed)
    bug_keywords = merge((closure_checks = CLOSURE,), bug_variant(variant; krylov_mode = KRYLOV_MODE))
    keep_count = something(KEEP_KRYLOV, order)
    step_index = Ref(0)
    return function (psi, step_size)
        tau = ComplexF64(-im * step_size)
        backward_norms = Float64[]
        from_product = maximum(bond_dims(psi); init = 1) == 1
        timed = if method == "bug"
            kept = from_product && keep_count > 0 ?
                   Any[global_krylov_states(model.G, psi, keep_count; tol_trunc = 1e-13)...] : Any[]
            @timed cbe_bug_step!(
                psi, model.G, tau;
                order = order, maxdim = maxdim, tol_basis = tolerances.basis, tol_trunc = tolerances.trunc,
                tol_root = tolerances.root, hermitian = false, keep_states = kept, rng = random_stream,
                bug_keywords...,
            )
        elseif method == "tdvp1cbe"
            @timed tdvp1_cbe_step!(
                psi, model.G, tau;
                maxdim = maxdim, weight_tol = tolerances.tdvp1_trunc, tol_basis = tolerances.tdvp1_basis,
                conv_tol = TDVP_CONV, maxiter = TDVP_MAXITER, substeps = TDVP_SUBSTEPS,
                hermitian = false, rng = random_stream, backward_norms = backward_norms,
            )
        else
            @timed tdvp2_step!(
                psi, model.G, tau;
                maxdim = maxdim, weight_tol = tolerances.tdvp_trunc, conv_tol = TDVP_CONV,
                maxiter = TDVP_MAXITER, substeps = TDVP_SUBSTEPS, hermitian = false, backward_norms = backward_norms,
            )
        end
        step_index[] += 1
        info, bonds = timed.value, bond_dims(psi)
        summary[:wall_seconds] += timed.time
        summary[:steps_taken] += 1
        summary[:max_retained_rank] = max(summary[:max_retained_rank], maximum(bonds; init = 1))
        row = Dict{Symbol,Any}(:run_id => run_id, :step => step_index[], :h => step_size, :wall => timed.time,
                               :D_ret => maximum(bonds; init = 1), :from_product => from_product)
        if method == "bug"
            working = maximum(vcat(info.record.D_work, info.expanded, info.root_right))
            summary[:max_working_rank] = max(summary[:max_working_rank], working)
            summary[:H1_calls] += info.record.counters.n_one_site
            summary[:H0_calls] += info.record.counters.n_root
            summary[:probe_columns] += info.ledger.n_probes
            summary[:peak_elements] = max(summary[:peak_elements], info.peak_elements)
            status = budget_status(info.ledger)
            status === :met || (summary[:tolerance_met] = false)
            merge!(row, Dict{Symbol,Any}(:D_work => working, :H1_calls => info.record.counters.n_one_site,
                                         :discarded => info.ledger.discarded, :budget_status => status))
        elseif method == "tdvp1cbe"
            backward = isempty(backward_norms) ? NaN : maximum(backward_norms)
            summary[:backward] = max(summary[:backward], backward)
            row[:backward_amplification] = backward
            summary[:max_working_rank] = max(summary[:max_working_rank], info.max_expanded)
            summary[:H1_calls] += info.one_site_calls
            summary[:H0_calls] += info.zero_site_calls
            summary[:peak_elements] = max(summary[:peak_elements], info.peak_elements)
            status = budget_status(info.ledger)
            status === :met || (summary[:tolerance_met] = false)
            merge!(row, Dict{Symbol,Any}(:D_work => info.max_expanded, :H1_calls => info.one_site_calls,
                                         :discarded => info.cumulative, :budget_status => status))
        else
            backward = isempty(backward_norms) ? NaN : maximum(backward_norms)
            summary[:backward] = max(summary[:backward], backward)
            summary[:H1_calls] += info.krylov_dims
            summary[:peak_elements] = max(summary[:peak_elements], info.peak_elements)
            merge!(row, Dict{Symbol,Any}(:H1_calls => info.krylov_dims, :discarded => info.cumulative,
                                         :backward_amplification => backward))
        end
        steps === nothing || write_row(steps, row)
        summary[:run_start] > 0 && time() - summary[:run_start] > RUN_TIMEOUT &&
            error("timeout after $(round(time() - summary[:run_start])) s")
        return psi
    end
end

new_summary() = Dict{Symbol,Any}(
    :max_retained_rank => 0, :max_working_rank => 0, :H1_calls => 0, :H0_calls => 0, :probe_columns => 0,
    :peak_elements => 0, :tolerance_met => true, :error_final => NaN, :error_max => 0.0, :wall_seconds => 0.0,
    :backward => 0.0, :steps_taken => 0, :norm_growth => 0.0, :run_start => time(),
)

grid_index(time_value) = round(Int, time_value / OBSERVATION_INTERVAL) + 1

"The no-jump segment, graded at every observation time; returns the summary."
function run_segment(tables, run_id, stepper, summary, model, up_sites, chain_length, step_size, reference)
    psi = initial_mps(up_sites, chain_length)
    log_survival = 0.0
    step_count = round(Int, FINAL_TIME / step_size)
    for step = 1:step_count
        stepper(psi, step_size)
        norm_squared = _jt_normalise!(psi)
        summary[:norm_growth] = max(summary[:norm_growth], norm_squared - 1)
        log_survival += log(norm_squared)
        physical_time = step * step_size
        (tables === nothing || !on_grid(physical_time, OBSERVATION_INTERVAL)) && continue
        index = grid_index(physical_time)
        occupations, jump_rate = mps_observables(psi, model.Q)
        error_logp = abs(log_survival - reference.logp[index])
        error_n = maximum(abs.(occupations .- reference.occupations[index]))
        error_rate = abs(jump_rate - reference.jump_rate[index]) / reference.jump_rate[index]
        metric = max(error_logp, error_n)
        summary[:error_max] = max(summary[:error_max], metric)
        summary[:error_final] = metric
        write_row(tables.snapshots, Dict{Symbol,Any}(
            :run_id => run_id, :time => physical_time, :error_logp => error_logp, :error_n => error_n,
            :error_rate => error_rate, :logp => log_survival, :logp_exact => reference.logp[index],
            :jump_rate => jump_rate, :jump_rate_exact => reference.jump_rate[index], :njumps => 0, :njumps_exact => 0,
            :max_bond => maximum(bond_dims(psi); init = 1), :occupation_profile => round.(occupations; sigdigits = 12),
        ))
        @printf("RUN %s t=%.3f E=%.3e (logp %.2e n %.2e rate %.2e) logP0=%.6f chi=%d backward=%.4g wall=%.1fs\n", run_id, physical_time,
                metric, error_logp, error_n, error_rate, log_survival, maximum(bond_dims(psi); init = 1), summary[:backward],
                summary[:wall_seconds])
        (isfinite(metric) && metric <= ERROR_CAP) || error("unstable: error $(metric) above CE_ERROR_CAP at t = $physical_time")
    end
    return summary
end

"One trajectory graded path by path against the exact replay of its seed; returns the summary."
function run_one_trajectory(tables, run_id, stepper, summary, model, up_sites, chain_length, step_size, seed, exact, maxdim)
    grid = collect(0.0:OBSERVATION_INTERVAL:(FINAL_TIME+1e-12))
    result = jump_trajectory(
        initial_mps(up_sites, chain_length), model.G, model.channels, grid;
        dt = step_size, seed = seed, step = stepper, event_tol = EVENT_TOL,
        observe = psi -> (observables = mps_observables(psi, model.Q); vcat(observables[1], observables[2])),
        tol_trunc = TOL_TRUNC, maxdim = maxdim,             # each jump's compression: the arm's rule
    )
    # the paths agree until the first event whose channel differs, or the first unmatched event
    matched = min(length(result.events), length(exact.events))
    divergence_index = something(findfirst(index -> result.events[index].channel != exact.events[index].channel, 1:matched),
                                 length(result.events) == length(exact.events) ? nothing : matched + 1, Some(nothing))
    divergence_time = divergence_index === nothing ? Inf :
                      minimum(event.t for event in (get(result.events, divergence_index, nothing),
                                                    get(exact.events, divergence_index, nothing)) if event !== nothing)
    max_time_shift = 0.0
    for index = 1:max(length(result.events), length(exact.events))
        method_event, exact_event = get(result.events, index, nothing), get(exact.events, index, nothing)
        shift = method_event === nothing || exact_event === nothing ? NaN : method_event.t - exact_event.t
        (divergence_index === nothing || index < divergence_index) && isfinite(shift) &&
            (max_time_shift = max(max_time_shift, abs(shift)))
        write_row(tables.events, Dict{Symbol,Any}(
            :run_id => run_id, :index => index, :t_method => method_event === nothing ? nothing : method_event.t,
            :t_exact => exact_event === nothing ? nothing : exact_event.t, :time_shift => shift,
            :channel_method => method_event === nothing ? nothing : method_event.channel,
            :channel_exact => exact_event === nothing ? nothing : exact_event.channel,
            :weights_method => method_event === nothing ? nothing : method_event.weights,
            :weights_exact => exact_event === nothing ? nothing : exact_event.weights,
            :event_evaluations => method_event === nothing ? nothing : method_event.evals,
        ))
    end
    for (index, time_value) in enumerate(result.times)
        compared = time_value < divergence_time
        occupations, jump_rate = result.obs[index][1:end-1], result.obs[index][end]
        error_logp = abs(result.logp[index] - exact.logp[index])
        error_n = maximum(abs.(occupations .- exact.occupations[index]))
        error_rate = abs(jump_rate - exact.jump_rate[index]) / max(exact.jump_rate[index], 1e-300)
        metric = max(error_logp, error_n)
        compared && (summary[:error_max] = max(summary[:error_max], metric); summary[:error_final] = metric)
        write_row(tables.snapshots, Dict{Symbol,Any}(
            :run_id => run_id, :time => time_value, :error_logp => compared ? error_logp : NaN,
            :error_n => compared ? error_n : NaN, :error_rate => compared ? error_rate : NaN, :logp => result.logp[index],
            :logp_exact => exact.logp[index], :jump_rate => jump_rate, :jump_rate_exact => exact.jump_rate[index],
            :njumps => result.njumps[index], :njumps_exact => exact.njumps[index],
            :occupation_profile => round.(occupations; sigdigits = 12),
        ))
    end
    summary[:events] = length(result.events)
    summary[:events_exact] = length(exact.events)
    summary[:divergence_time] = divergence_time
    summary[:max_time_shift] = max_time_shift
    summary[:event_evaluations] = result.nevals
    summary[:norm_growth_flags] = count(flag -> flag.kind === :norm_growth, result.flags)
    @printf("TRAJ %s seed=%d jumps=%d/%d exact diverge_t=%s max|dt_jump|=%.2e E=%.3e evals=%d wall=%.1fs\n", run_id, seed,
            length(result.events), length(exact.events), string(divergence_time), max_time_shift, summary[:error_max],
            result.nevals, summary[:wall_seconds])
    return summary
end

on_grid(time_value, interval) = abs(time_value / interval - round(time_value / interval)) < 1e-9

const STEP_FIELDS = [:run_id, :step, :h, :wall, :D_ret, :D_work, :H1_calls, :discarded, :budget_status,
                     :backward_amplification, :from_product]
const SNAPSHOT_FIELDS = [:run_id, :time, :error_logp, :error_n, :error_rate, :logp, :logp_exact, :jump_rate,
                         :jump_rate_exact, :njumps, :njumps_exact, :max_bond, :occupation_profile]
const EVENT_FIELDS = [:run_id, :index, :t_method, :t_exact, :time_shift, :channel_method, :channel_exact,
                      :weights_method, :weights_exact, :event_evaluations]

set_symmetry!(:U1)
mkpath(OUTPUT_DIR)
for step_size in STEP_SIZES
    on_grid(OBSERVATION_INTERVAL, step_size) || error("CE_OBS = $OBSERVATION_INTERVAL is not a multiple of h = $step_size")
end
settings = Dict(
    "CE_MODE" => MODE, "CE_L" => CHAIN_LENGTHS, "CE_EXCITATIONS" => EXCITATIONS, "CE_STATE" => STATE_ID,
    "CE_J" => HOPPING, "CE_JZ" => ANISOTROPY, "CE_GAMMAS" => GAMMAS, "CE_KA" => WAVENUMBER, "CE_T" => FINAL_TIME,
    "CE_OBS" => OBSERVATION_INTERVAL, "CE_METHODS" => METHODS, "CE_HS" => STEP_SIZES, "CE_TOL_BASIS" => TOL_BASIS,
    "CE_TOL_TRUNC" => TOL_TRUNC, "CE_TOL_ROOT" => TOL_ROOT, "CE_MAXDIM" => MAXDIMS, "CE_VARIANTS" => VARIANTS,
    "CE_SEEDS" => SEEDS, "CE_TDVP_TRUNC" => TDVP_TRUNC, "CE_TDVP_CONV" => TDVP_CONV,
    "CE_TDVP_MAXITER" => TDVP_MAXITER, "CE_TDVP_SUBSTEPS" => TDVP_SUBSTEPS, "CE_TDVP1_TRUNC" => TDVP1_TRUNC,
    "CE_TDVP1_BASIS" => TDVP1_BASIS, "CE_CLOSURE" => CLOSURE, "CE_KEEP_KRYLOV" => something(KEEP_KRYLOV, "order"),
    "CE_EVENT_TOL" => EVENT_TOL, "CE_KRYLOV_MODE" => KRYLOV_MODE, "CE_ERROR_CAP" => ERROR_CAP,
    "reference_krylov" => "tol=$(KRYLOV_TOLERANCE);m=$(KRYLOV_DIMENSION)",
)
write_metadata(OUTPUT_DIR, settings)
tables = (
    runs = run_table(OUTPUT_DIR),
    steps = CsvTable(joinpath(OUTPUT_DIR, "steps.csv"), STEP_FIELDS),
    snapshots = CsvTable(joinpath(OUTPUT_DIR, "snapshots.csv"), SNAPSHOT_FIELDS),
    events = CsvTable(joinpath(OUTPUT_DIR, "events.csv"), EVENT_FIELDS),
)
println("SETTINGS ", join(("$key=$value" for (key, value) in sort!(collect(settings); by = first)), " "))

tolerances = (basis = TOL_BASIS, trunc = TOL_TRUNC, root = TOL_ROOT, tdvp_trunc = TDVP_TRUNC,
              tdvp1_trunc = TDVP1_TRUNC, tdvp1_basis = TDVP1_BASIS)
grid = collect(0.0:OBSERVATION_INTERVAL:(FINAL_TIME+1e-12))
warmed = Set{Tuple}()
for chain_length in CHAIN_LENGTHS, excitations in EXCITATIONS, gamma in GAMMAS
    up_sites = initial_up_sites(STATE_ID, chain_length, excitations)
    reference_model = CollectiveEmissionReference(chain_length, HOPPING, ANISOTROPY, gamma, WAVENUMBER)
    model = collective_model(chain_length, gamma)
    exact_paths = Dict{Int,Any}()
    exact_for(seed) = get!(exact_paths, seed) do
        seconds = @elapsed path = exact_trajectory(reference_model, up_sites, grid; seed = seed, jumps = MODE == "trajectory")
        @printf("REFERENCE L=%d N=%d gamma=%g seed=%d dim=%d jumps=%d (%.1f s)\n", chain_length, excitations, gamma, seed,
                length(reference_sector(reference_model, excitations).sector.configurations), length(path.events), seconds)
        path
    end
    for entry in METHODS, variant in VARIANTS, step_size in STEP_SIZES, maxdim in MAXDIMS, seed in SEEDS
        method, order = parse_method(entry)
        method != "bug" && variant != VARIANTS[1] && continue                  # no BUG variants
        MODE == "segment" && method == "tdvp2" && seed != SEEDS[1] && continue  # deterministic
        configuration = (MODE, chain_length, excitations, gamma, STATE_ID, HOPPING, ANISOTROPY, WAVENUMBER, FINAL_TIME,
                         variant, tolerances, maxdim, TDVP_CONV, CLOSURE, KEEP_KRYLOV, EVENT_TOL, TDVP_MAXITER, TDVP_SUBSTEPS)
        run_id = run_identifier("collective_" * MODE, method, order, step_size, configuration, seed)
        key = (method, order, variant)
        if !(key in warmed)                       # compilation, untimed, at L = 8, N = 2
            warm_model = collective_model(8, gamma)
            warm_summary = new_summary()
            warm_stepper = make_stepper(method, order, variant, warm_model, tolerances, maxdim, seed, warm_summary, nothing, run_id)
            _, warmup_failure = guarded(() -> begin
                psi = initial_mps(initial_up_sites(STATE_ID, 8, 2), 8)
                warm_stepper(psi, step_size); warm_stepper(psi, step_size)
                mps_observables(psi, warm_model.Q)
            end)
            isempty(warmup_failure) ? push!(warmed, key) : println("WARMUP-FAILED $run_id: $warmup_failure")
        end
        exact = exact_for(MODE == "segment" ? 0 : seed)     # before the run clock starts
        summary = new_summary()
        stepper = make_stepper(method, order, variant, model, tolerances, maxdim, seed, summary, tables.steps, run_id)
        _, failure = guarded(() -> MODE == "segment" ?
            run_segment(tables, run_id, stepper, summary, model, up_sites, chain_length, step_size, exact) :
            run_one_trajectory(tables, run_id, stepper, summary, model, up_sites, chain_length, step_size, seed, exact, maxdim))
        row = merge(provenance(), Dict{Symbol,Any}(
            :run_id => run_id, :model => "collective_emission_" * MODE, :method => method, :order => order,
            :symmetry => "U1", :chain_N => chain_length, :nu => excitations / chain_length, :T => FINAL_TIME,
            :h => step_size, :gamma => gamma, :delta => ANISOTROPY, :initial_state_id => STATE_ID, :seed => seed,
            :basis_tol => method == "bug" ? TOL_BASIS : method == "tdvp1cbe" ? TDVP1_BASIS : nothing,
            :trunc_tol => method == "bug" ? TOL_TRUNC : method == "tdvp1cbe" ? TDVP1_TRUNC : TDVP_TRUNC,
            :root_tol => method == "bug" ? TOL_ROOT : TDVP_CONV, :maxdim => maxdim,
            :closure_checks => method == "bug" ? CLOSURE : nothing,
            :reference_id => "sector_krylov_L$(chain_length)_N$(excitations)_g$(gamma)_$(STATE_ID)",
            :reference_error_estimate => KRYLOV_TOLERANCE, :n_steps => summary[:steps_taken],
            :completed => failure == "", :failure_reason => failure,
            :error_metric => MODE == "segment" ? "max(E_logp,E_n)" :
                             "max(E_logp,E_n) before divergence;events=$(get(summary, :events, -1))/$(get(summary, :events_exact, -1));" *
                             "diverge_t=$(get(summary, :divergence_time, NaN));max_dt_jump=$(get(summary, :max_time_shift, NaN));" *
                             "event_evals=$(get(summary, :event_evaluations, -1));norm_growth_flags=$(get(summary, :norm_growth_flags, -1))",
        ))
        if method == "bug"
            merge!(row, bug_option_record(variant, order; krylov_mode = KRYLOV_MODE))
            row[:expansion_mode] = string(row[:expansion_mode], ";keep_krylov=", something(KEEP_KRYLOV, order), "_on_product_steps")
        elseif method == "tdvp1cbe"
            expansion = default_tdvp1_expansion()
            row[:expansion_mode] = "tdvp1cbe:default:$(expansion.mode):conv_tol=$(TDVP_CONV):maxiter=$(TDVP_MAXITER):substeps=$(TDVP_SUBSTEPS):arnoldi"
            row[:sketch_width] = "width=$(expansion.fixed_width);rank=$(expansion.fixed_rank)"
            row[:root_method] = "arnoldi_expv"
        else
            row[:expansion_mode] = "tdvp2:conv_tol=$(TDVP_CONV):maxiter=$(TDVP_MAXITER):substeps=$(TDVP_SUBSTEPS):arnoldi"
            row[:root_method] = "arnoldi_expv"
        end
        for field in (:error_final, :error_max, :max_retained_rank, :max_working_rank, :H1_calls, :probe_columns,
                      :H0_calls, :wall_seconds, :tolerance_met)
            row[field] = summary[field]
        end
        row[:state_norm_drift] = summary[:norm_growth]      # P0 cannot grow: a positive value is a defect
        row[:peak_memory_bytes] = 16 * summary[:peak_elements]
        method != "bug" && (row[:max_backward_amplification] = summary[:backward])
        write_row(tables.runs, row)
        @printf("ARM %s gamma=%g h=%g gamma*h=%g completed=%s err_max=%.3e backward=%.4g wall=%.1f %s\n", run_id, gamma, step_size,
                gamma * step_size, failure == "", summary[:error_max], summary[:backward], summary[:wall_seconds], failure)
    end
end
println("PAPER-COLLECTIVE-DONE")
