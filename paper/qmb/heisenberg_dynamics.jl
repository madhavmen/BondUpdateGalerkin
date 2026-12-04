# Paper driver (USER 12-03: "the same as XX" for the SU(2) Heisenberg chain and the SU(2) long-range
# Heisenberg chain at three interaction parameters): the cut-and-join local quench of the open
# spin-1/2 Heisenberg chain, BUG orders 1-4 (engine defaults, paper/common/bug_options.jl) and
# symmetric two-site TDVP, under SU(2) (the production symmetry) or U(1) (the same physics with an
# abelian symmetry, to measure what SU(2) saves in the basis expansion).
#
# Problem:  H = sum_{i<j} J[i,j] S_i . S_j (`pair_mpo`, exact at any range; paper/qmb/
#           heisenberg_references.jl): `nn` (J = 1 on neighbours) or `power_law`
#           (J[i,i+1] = 1, J[i,j] = PZ_LR_STRENGTH |i-j|^-alpha beyond, one run set per PZ_ALPHAS).
# Start:    the cut-and-join local quench (USER 12-03: the domain wall is not an SU(2) state; an
#           SU(2) start whose entanglement grows slowly like a domain-wall quench): the ground state of
#           H without the couplings across the middle cut -- two half-chain singlets, zero
#           entanglement across the middle -- relaxed by the package's imaginary-time BUG from the
#           dimer (SU(2)) or Neel (U(1)) state, then evolved with the full H. Its normalisation is
#           pinned before any run: <H> of the dimer / Neel start from the MPO against the analytic
#           value (a failed pin ends the job).
# Methods:  bugP  `cbe_bug_step!(...; order = P)`, exponential root, tolerances only, Lanczos local
#                 Krylov recurrence (PZ_KRYLOV_MODE, as XX);
#           tdvp2 `tdvp2_step!` with its own per-cut truncation and Lanczos convergence tolerance.
# Reference: TDVP2 (an integrator independent of BUG) at dt, 2 dt, 4 dt, 8 dt (dt = PZ_REF_DT,
#           PZ_REF_MAXDIM), extrapolated as (8/3) a - 2 b + (1/3) c, which removes an O(dt) AND an
#           O(dt^2) error term: two-site TDVP is second order for the nearest-neighbour chain but only
#           first order for the power-law couplings (pzval 18423326: plain / (4a - b)/3 error = 1.50 at
#           every time and alpha). MPS are never added: every distance is a Gram-matrix quadratic form of
#           the stored states' overlaps. The estimate is ||R(dt) - R(2dt)|| (R(2dt) from 2dt, 4dt, 8dt); the
#           plain ||a - b|| is recorded too. (A Yoshida composition of TDVP2 was tried first and is NOT
#           fourth order here: pzval 18422027.) For L <= PZ_ED_LIMIT the reference's bond energies and
#           middle entropy are checked against exact diagonalisation (reference.csv).
# Errors:   E_psi = phase-free ||psi - psi_ref|| (overlaps only: floor ~1e-8), E_bond = max over the
#           central window of |<S_j.S_j+1> - ref| (normalised states), norm and energy drift, the
#           middle entropy. error_final / error_max of the run's metric (PZ_ERROR_METRIC): E_psi for the
#           nearest-neighbour chain (reference state 4e-8 against ED), E_bond for the power law, whose
#           extrapolated reference matches ED bond energies to 3e-9 but keeps a time-constant ~1e-6 state
#           error from TDVP2's first steps at the one-state middle bond (pzval 18435369: plain dt/2dt
#           distance 7.235e-5 at t = 0.5 AND 1; BUG3/4 E_psi pinned at 1.0e-6 while their E_bond equals the
#           reference's own ED offset), as XXZ uses E_z where no exact state exists.
# Ranks:    bond dimensions in MULTIPLETS (`bond_dims`, the engine's rank and `maxdim` unit under
#           SU(2)) and in STATES (`state_bond_dims`, comparable with U(1)); `multiplet_ratio`.
# Timing:   walls are step walls only. PZ_WARMUP=short: each arm first runs 2 untimed steps at L = 8
#           (compilation; enough under U(1)); full (the default under SU(2)): each arm's whole
#           trajectory at its largest step, untimed, on the actual problem first -- under SU(2) the
#           first arm paid 2-5 s per step for the per-process caches of newly reached spin sectors
#           (pzval task 3, steps 3-7, then 0.8 s), which a short warm-up at L = 8 never reaches.
# Output (PZ_OUT): runs.csv (§8), steps.csv, snapshots.csv, reference.csv, start.csv, metadata.txt.
#
# ENV: PZ_OUT (required) PZ_L ("16") PZ_MODEL (nn | power_law) PZ_ALPHAS ("1.5,2,3", power_law only)
#      PZ_LR_STRENGTH (1) PZ_SYMMETRY (SU2 | U1) PZ_T (4) PZ_OBS (1)
#      PZ_METHODS ("bug1,bug2,bug3,bug4,tdvp2") PZ_HS ("0.2,0.1,0.05") PZ_TOL_BASIS (1e-6)
#      PZ_TOL_TRUNC (1e-8) PZ_TOL_ROOT (1e-12) PZ_TOL_SCALING (fixed | order) PZ_MAXDIM ("256")
#      PZ_VARIANTS ("default") PZ_SEEDS ("1") PZ_TDVP_TRUNC (= PZ_TOL_TRUNC) PZ_TDVP_CONV (1e-12)
#      PZ_RUN_TIMEOUT (86400 s) PZ_KRYLOV_MODE (lanczos) PZ_REF_DT (0.00625; 4 dt (dt2) / 8 dt (dt_dt2) must divide PZ_OBS)
#      PZ_REF_EXTRAPOLATION (dt2 for nn, dt_dt2 for power_law) PZ_REF_MAXDIM (512)
#      PZ_WARMUP (full under SU2, short under U1)
#      PZ_TIERS ("basis/trunc/tdvp_trunc/root;...": several tolerance tiers in one process, sharing the
#      start and the reference; unset = the single tier of PZ_TOL_BASIS / TRUNC / TDVP_TRUNC / ROOT)
#      PZ_REF_TRUNC (1e-12) PZ_ED_LIMIT (16) PZ_BOND_WINDOW (4: bonds on each side of the cut)
#      PZ_START_TOL_BASIS (1e-8) PZ_START_TOL_TRUNC (1e-10) PZ_START_MAXDIM (256)
#      PZ_START_BETA_MAX (200) PZ_START_VARIANCE (1e-14) PZ_VALIDATE (0; 1 = start, reference and ED
#      checks only, no arms)

using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB, BondUpdateGalerkin.Baselines
using LinearAlgebra, Printf, Random
import Telum

include(joinpath(@__DIR__, "..", "common", "records.jl"))
include(joinpath(@__DIR__, "..", "common", "bug_options.jl"))
include(joinpath(@__DIR__, "heisenberg_references.jl"))

env_list(T, name, default) =
    [parse(T, strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]
env_strings(name, default) = [String(strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]

haskey(ENV, "PZ_OUT") || error("set PZ_OUT to the output directory")
const OUTPUT_DIR = ENV["PZ_OUT"]
const CHAIN_LENGTHS = env_list(Int, "PZ_L", "16")
const MODEL = get(ENV, "PZ_MODEL", "nn")
const ALPHAS = MODEL == "nn" ? [Inf] : env_list(Float64, "PZ_ALPHAS", "1.5,2,3")
const LR_STRENGTH = parse(Float64, get(ENV, "PZ_LR_STRENGTH", "1"))
const SYMMETRY = Symbol(get(ENV, "PZ_SYMMETRY", "SU2"))
const FINAL_TIME = parse(Float64, get(ENV, "PZ_T", "4"))
const OBSERVATION_INTERVAL = parse(Float64, get(ENV, "PZ_OBS", "1"))
const METHODS = env_strings("PZ_METHODS", "bug1,bug2,bug3,bug4,tdvp2")
const STEP_SIZES = env_list(Float64, "PZ_HS", "0.2,0.1,0.05")
const TOL_BASIS = parse(Float64, get(ENV, "PZ_TOL_BASIS", "1e-6"))
const TOL_TRUNC = parse(Float64, get(ENV, "PZ_TOL_TRUNC", "1e-8"))
const TOL_ROOT = parse(Float64, get(ENV, "PZ_TOL_ROOT", "1e-12"))
const TOL_SCALING = get(ENV, "PZ_TOL_SCALING", "fixed")
const MAXDIMS = env_list(Int, "PZ_MAXDIM", "256")
const VARIANTS = env_strings("PZ_VARIANTS", "default")
const SEEDS = env_list(Int, "PZ_SEEDS", "1")
const TDVP_TRUNC = parse(Float64, get(ENV, "PZ_TDVP_TRUNC", string(TOL_TRUNC)))
const TDVP_CONV = parse(Float64, get(ENV, "PZ_TDVP_CONV", "1e-12"))
const RUN_TIMEOUT = parse(Float64, get(ENV, "PZ_RUN_TIMEOUT", "86400"))
const KRYLOV_MODE = paper_krylov_mode("PZ_KRYLOV_MODE", "lanczos")
const REFERENCE_STEP = parse(Float64, get(ENV, "PZ_REF_DT", "0.00625"))
const REFERENCE_MAXDIM = parse(Int, get(ENV, "PZ_REF_MAXDIM", "512"))
const REFERENCE_TRUNC = parse(Float64, get(ENV, "PZ_REF_TRUNC", "1e-12"))
const ED_LIMIT = parse(Int, get(ENV, "PZ_ED_LIMIT", "16"))
const BOND_WINDOW = parse(Int, get(ENV, "PZ_BOND_WINDOW", "4"))
const START_SETTINGS = (
    tol_basis = parse(Float64, get(ENV, "PZ_START_TOL_BASIS", "1e-8")),
    tol_trunc = parse(Float64, get(ENV, "PZ_START_TOL_TRUNC", "1e-10")),
    maxdim = parse(Int, get(ENV, "PZ_START_MAXDIM", "256")),
    beta_max = parse(Float64, get(ENV, "PZ_START_BETA_MAX", "200")),
    variance_tol = parse(Float64, get(ENV, "PZ_START_VARIANCE", "1e-14")),
)
const VALIDATE_ONLY = get(ENV, "PZ_VALIDATE", "0") == "1"
const ERROR_METRIC = get(ENV, "PZ_ERROR_METRIC", MODEL == "nn" ? "psi" : "bond")
ERROR_METRIC in ("psi", "bond") || error("PZ_ERROR_METRIC must be psi or bond")
const WARMUP = get(ENV, "PZ_WARMUP", SYMMETRY === :SU2 ? "full" : "short")
WARMUP in ("full", "short") || error("PZ_WARMUP must be full or short")
const WARMUP_LENGTH = 8
const SITE_DIMENSION = 2
TOL_SCALING in ("fixed", "order") || error("PZ_TOL_SCALING must be fixed or order")
SYMMETRY in (:SU2, :U1) || error("PZ_SYMMETRY must be SU2 or U1")
MODEL in ("nn", "power_law") || error("PZ_MODEL must be nn or power_law")

"Smallest tolerances the order scaling may reach (below them roundoff, not the setting, decides)."
const TOLERANCE_FLOORS = (basis = 1e-13, trunc = 1e-14, root = 1e-14)

"""
The tolerance tiers of the job: PZ_TIERS = "basis/trunc/tdvp_trunc/root;..." (one process reuses its start
and reference over every tier), else the single tier PZ_TOL_BASIS / PZ_TOL_TRUNC / PZ_TDVP_TRUNC / PZ_TOL_ROOT.
"""
function parse_tiers()
    haskey(ENV, "PZ_TIERS") || return [(basis = TOL_BASIS, trunc = TOL_TRUNC, tdvp_trunc = TDVP_TRUNC, root = TOL_ROOT)]
    tiers = NamedTuple{(:basis, :trunc, :tdvp_trunc, :root),NTuple{4,Float64}}[]
    for item in split(ENV["PZ_TIERS"], ";")
        isempty(strip(item)) && continue
        values = parse.(Float64, split(strip(item), "/"))
        length(values) == 4 || error("PZ_TIERS entry '$item' needs basis/trunc/tdvp_trunc/root")
        push!(tiers, (basis = values[1], trunc = values[2], tdvp_trunc = values[3], root = values[4]))
    end
    return tiers
end
const TIERS = parse_tiers()

"The tolerances of one arm in `tier`: as given, or scaled as (h / h_max)^(p+1) for an order test (§2.2)."
function arm_tolerances(order::Int, step_size::Float64, tier = first(TIERS))
    TOL_SCALING == "fixed" && return (basis = tier.basis, trunc = tier.trunc, root = tier.root, tdvp_trunc = tier.tdvp_trunc)
    factor = (step_size / maximum(STEP_SIZES))^(order + 1)
    return (
        basis = max(tier.basis * factor, TOLERANCE_FLOORS.basis),
        trunc = max(tier.trunc * factor, TOLERANCE_FLOORS.trunc),
        root = max(tier.root * factor, TOLERANCE_FLOORS.root),
        tdvp_trunc = max(tier.tdvp_trunc * factor, TOLERANCE_FLOORS.trunc),
    )
end

"`(method, order)` of a PZ_METHODS entry."
function parse_method(entry::AbstractString)
    entry == "tdvp2" && return ("tdvp2", 2)
    startswith(entry, "bug") || error("unknown method $entry")
    order = parse(Int, entry[4:end])
    1 <= order <= 4 || error("BUG order $order out of 1-4")
    return ("bug", order)
end

"Stored coefficients of an MPS: the entries of every stored reduced block (SU(2): multiplet blocks)."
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

"Upper bound of TDVP2's two-site working rank (multiplets) from the bond dimensions it starts with."
two_site_working_rank(bonds::Vector{Int}) =
    maximum(min(SITE_DIMENSION * (index == 1 ? 1 : bonds[index-1]), SITE_DIMENSION * (index == length(bonds) ? 1 : bonds[index+1])) for index in eachindex(bonds))

"The largest MPO virtual dimension (multiplets under SU(2))."
mpo_rank(mpo::MPO) = maximum(leg_dim(mpo[site], 4) for site = 1:(length(mpo)-1))

"Whether `time` lies on the grid of `interval` (to rounding)."
on_grid(time, interval) = abs(time / interval - round(time / interval)) < 1e-9

"Middle-cut entanglement entropy of an MPS (from a copy: `bond_spectrum` moves the gauge centre)."
mps_middle_entropy(psi::SymMPS) = schmidt_entropy(bond_spectrum(copy(psi), length(psi) ÷ 2))

"Bond energies `<S_j.S_j+1>` of the NORMALISED state on the window, one MPO per bond."
mps_bond_energies(psi::SymMPS, bond_mpos, norm2) = [real(mpo_energy(psi, bond_mpo)) / norm2 for bond_mpo in bond_mpos]

const OBSERVATION_TIMES = collect(OBSERVATION_INTERVAL:OBSERVATION_INTERVAL:(FINAL_TIME+1e-12))

"""
The TDVP2 states at the observation times from `start` (copied), at `step` and `maxdim`, with their
bond energies and middle entropy.
"""
function tabulate_tdvp2(start::SymMPS, hamiltonian::MPO, bond_mpos, step::Real, maxdim::Int)
    psi = copy(start)
    table = Dict{Float64,Any}()
    current = 0.0
    for time in OBSERVATION_TIMES
        step_count = round(Int, (time - current) / step)
        abs(step_count * step - (time - current)) < 1e-9 || error("observation time $time is not a multiple of the reference step $step")
        for _ = 1:step_count
            tdvp2_step!(psi, hamiltonian, ComplexF64(-im * step); maxdim = maxdim, weight_tol = REFERENCE_TRUNC, conv_tol = 1e-13)
        end
        current = time
        norm2 = real(overlap(psi, psi))
        table[round(time; digits = 10)] = (
            state = copy(psi), norm2 = norm2, bond_energies = mps_bond_energies(psi, bond_mpos, norm2),
            middle_entropy = mps_middle_entropy(psi), max_bond = maximum(bond_dims(psi)),
            max_bond_states = maximum(state_bond_dims(psi)),
        )
    end
    return table
end

"""
A state held as `sum_k coefficients[k] * states[k]` (never formed: MPS are not added), with the
Gram matrix of `states` for its norm.
"""
struct CombinedState
    states::Vector{SymMPS}
    coefficients::Vector{Float64}
    gram::Matrix{ComplexF64}
end

CombinedState(states::Vector{SymMPS}, coefficients::Vector{Float64}) =
    CombinedState(states, coefficients, [overlap(bra, ket) for bra in states, ket in states])

"`<combined|combined>`, the quadratic form of the Gram matrix."
combined_norm2(combined::CombinedState) = real(dot(combined.coefficients, combined.gram * combined.coefficients))

"`<combined|psi>`, linear in the stored overlaps."
combined_overlap(combined::CombinedState, psi::SymMPS) =
    sum(coefficient * overlap(state, psi) for (coefficient, state) in zip(combined.coefficients, combined.states))

# The extrapolation of TDVP2 at dt, 2dt, 4dt, ... (PZ_REF_EXTRAPOLATION):
#   dt2     (4/3, -1/3): cancels an O(dt^2) term -- two-site TDVP is second order for the nearest-neighbour
#           chain (its 2-run form reached 4e-8 in state against 1.85e-7 for dt_dt2, pzval 18435369 task 2:
#           cancelling an absent O(dt) term only amplifies roundoff);
#   dt_dt2  (8/3, -2, 1/3): x + y + z = 1, x + 2y + 4z = 0, x + 4y + 16z = 0 cancels an O(dt) AND an O(dt^2)
#           term -- two-site TDVP is FIRST order for the power-law couplings (pzval 18423326: plain /
#           (4a - b)/3 error against exact diagonalisation = 1.50 at every time and alpha, exactly
#           c dt / (2/3 c dt)), and this form matched ED bond energies to 3e-9 (pzval 18435369 task 3).
const EXTRAPOLATIONS = Dict("dt2" => [4 / 3, -1 / 3], "dt_dt2" => [8 / 3, -2.0, 1 / 3])
const EXTRAPOLATION = get(ENV, "PZ_REF_EXTRAPOLATION", MODEL == "nn" ? "dt2" : "dt_dt2")
haskey(EXTRAPOLATIONS, EXTRAPOLATION) || error("PZ_REF_EXTRAPOLATION must be one of $(collect(keys(EXTRAPOLATIONS)))")
const EXTRAPOLATION_WEIGHTS = EXTRAPOLATIONS[EXTRAPOLATION]
"The coarsest reference step: one more run than the weights, for the estimate."
const COARSEST_REFERENCE_MULTIPLE = 2^length(EXTRAPOLATION_WEIGHTS)

"""
    richardson_reference(start, hamiltonian, bond_mpos) -> Dict(time => NamedTuple)

TDVP2 at dt, 2 dt, ..., 2^k dt (dt = PZ_REF_DT, k = the number of extrapolation weights) extrapolated as
R(dt) = sum_i w_i TDVP2(2^(i-1) dt) (state, bond energies, entropy; `EXTRAPOLATION_WEIGHTS`). Per time:
the reference as a `CombinedState`, its norm, observables, the estimates ||R(dt) - R(2dt)|| (state) and
max |R(dt) - R(2dt)| (bond energies), R(2dt) from the runs at 2dt ... 2^k dt, and the plain ||a - b||.
Every norm is a Gram-matrix quadratic form: floor ~sqrt(eps) x the weights' sum.
"""
function richardson_reference(start::SymMPS, hamiltonian::MPO, bond_mpos)
    weights = EXTRAPOLATION_WEIGHTS
    term_count = length(weights)
    runs = [tabulate_tdvp2(start, hamiltonian, bond_mpos, 2^power * REFERENCE_STEP, REFERENCE_MAXDIM) for power = 0:term_count]
    # R(dt) - R(2dt) = sum_i w_i run_i - sum_i w_i run_(i+1)
    difference_weights = vcat(weights, 0.0) .- vcat(0.0, weights)
    table = Dict{Float64,Any}()
    for key in keys(runs[1])
        entries = [run[key] for run in runs]
        states = SymMPS[entry.state for entry in entries]
        reference = CombinedState(states[1:term_count], weights)
        difference = CombinedState(states, difference_weights)
        pair = CombinedState(states[1:2], [1.0, -1.0])
        extrapolate(values) = sum(weight .* value for (weight, value) in zip(weights, values))
        bonds_fine = extrapolate([entry.bond_energies for entry in entries[1:term_count]])
        bonds_coarse = extrapolate([entry.bond_energies for entry in entries[2:end]])
        fine = entries[1]
        table[key] = (
            reference = reference, norm2 = combined_norm2(reference),
            bond_energies = bonds_fine, bond_estimate = maximum(abs.(bonds_fine .- bonds_coarse)),
            middle_entropy = extrapolate([entry.middle_entropy for entry in entries[1:term_count]]),
            plain_bond_energies = fine.bond_energies, plain_middle_entropy = fine.middle_entropy,
            extrapolation_estimate = sqrt(max(combined_norm2(difference), 0.0)),
            plain_distance = sqrt(max(combined_norm2(pair), 0.0)),
            max_bond = fine.max_bond, max_bond_states = fine.max_bond_states,
        )
    end
    return table
end

"Phase-free `||psi - ref|| / ||ref||` against a Richardson reference entry."
reference_distance(entry, psi::SymMPS, norm2::Real) =
    phase_free_distance(norm2, entry.norm2, combined_overlap(entry.reference, psi)) / sqrt(entry.norm2)

const STEP_FIELDS = [
    :run_id, :step, :time, :wall, :bytes, :D_ret, :D_ret_states, :D_work, :D_stage, :root_frame_left,
    :root_frame_right, :peak_elements, :stored_coefficients, :H1_calls, :H0_calls, :H2_calls,
    :probe_columns, :cbe_selected, :krylov_selected, :closure_added, :discarded, :budget_status,
    :unmet, :limits, :ceiling_hits, :t_cbe, :t_kry, :t_frame, :t_env, :t_root, :t_trunc,
    :t_closure, :t_step,
]
const SNAPSHOT_FIELDS = [
    :run_id, :time, :error_psi, :error_bond, :norm_drift, :energy_drift, :middle_entropy,
    :max_bond, :max_bond_states, :multiplet_ratio, :bond_profile, :state_bond_profile, :bond_energies,
]
const REFERENCE_FIELDS = [
    :reference_id, :model, :symmetry, :chain_N, :time, :ref_middle_entropy, :ref_bond_energies,
    :ref_extrapolation_estimate, :ref_bond_estimate, :ref_plain_distance, :ref_max_bond, :ref_max_bond_states,
    :ed_middle_entropy, :ed_bond_energies, :ref_vs_ed_bond, :ref_vs_ed_entropy, :plain_vs_ed_bond,
    :plain_vs_ed_entropy, :ed_norm_drift, :ed_energy, :ed_krylov_error,
]
const START_FIELDS = [
    :model, :symmetry, :chain_N, :mpo_rank, :analytic_start_energy, :mpo_start_energy, :pin_error,
    :cut_energy, :cut_variance, :ed_cut_energy, :ed_half_gaps, :start_beta, :start_failed_steps,
    :start_max_bond, :start_max_bond_states, :quench_energy, :ed_quench_energy, :start_seconds,
    :reference_seconds, :ed_seconds,
]

"""
Evolve one arm; returns the run summary, writing step and snapshot rows unless `tables` is
`nothing` (a warm-up: `step_count` untimed steps, the whole trajectory when `nothing`). Raises on
non-finite states and on the per-run timeout.
"""
function evolve_arm(tables, run_id, method, order, variant, problem, step_size, tolerances, maxdim, seed; step_count = nothing)
    psi = copy(problem.start)
    hamiltonian = problem.hamiltonian
    tau = ComplexF64(-im * step_size)
    step_count = something(step_count, round(Int, FINAL_TIME / step_size))
    random_stream = MersenneTwister(seed)
    variant_keywords = bug_variant(variant; krylov_mode = KRYLOV_MODE)
    summary = Dict{Symbol,Any}(
        :max_retained_rank => 0, :max_working_rank => 0, :H1_calls => 0, :H0_calls => 0,
        :H2_calls => 0, :probe_columns => 0, :peak_elements => 0, :max_stored_coefficients => 0,
        :tolerance_met => true, :error_final => NaN, :error_max => 0.0, :state_norm_drift => 0.0,
        :energy_drift => 0.0, :wall_seconds => 0.0, :timers => zeros(7), :max_retained_states => 0,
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
        else
            @timed tdvp2_step!(
                psi, hamiltonian, tau;
                maxdim = maxdim, weight_tol = tolerances.tdvp_trunc, conv_tol = TDVP_CONV,
            )
        end
        tables === nothing && continue
        info = timed.value
        bonds, state_bonds = bond_dims(psi), state_bond_dims(psi)
        physical_time = step * step_size
        isfinite(real(overlap(psi, psi))) || error("nonfinite state at step $step")
        summary[:wall_seconds] += timed.time
        stored = stored_coefficients(psi)
        summary[:max_stored_coefficients] = max(summary[:max_stored_coefficients], stored)
        summary[:max_retained_rank] = max(summary[:max_retained_rank], maximum(bonds))
        summary[:max_retained_states] = max(summary[:max_retained_states], maximum(state_bonds))
        row = Dict{Symbol,Any}(
            :run_id => run_id, :step => step, :time => physical_time, :wall => timed.time,
            :bytes => timed.bytes, :D_ret => maximum(bonds), :D_ret_states => maximum(state_bonds),
            :stored_coefficients => stored,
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
            reference = problem.reference[round(physical_time; digits = 10)]
            norm2 = real(overlap(psi, psi))
            error_psi = reference_distance(reference, psi, norm2)
            bond_energies = mps_bond_energies(psi, problem.bond_mpos, norm2)
            error_bond = maximum(abs.(bond_energies .- reference.bond_energies))
            energy = real(mpo_energy(psi, hamiltonian)) / norm2
            metric = ERROR_METRIC == "psi" ? error_psi : error_bond
            summary[:error_max] = max(summary[:error_max], metric)
            summary[:error_final] = metric
            summary[:state_norm_drift] = max(summary[:state_norm_drift], abs(norm2 - 1))
            summary[:energy_drift] = max(summary[:energy_drift], abs(energy - problem.quench_energy))
            write_row(tables.snapshots, Dict{Symbol,Any}(
                :run_id => run_id, :time => physical_time, :error_psi => error_psi, :error_bond => error_bond,
                :norm_drift => norm2 - 1, :energy_drift => energy - problem.quench_energy,
                :middle_entropy => mps_middle_entropy(psi), :max_bond => maximum(bonds),
                :max_bond_states => maximum(state_bonds), :multiplet_ratio => multiplet_ratio(psi),
                :bond_profile => bonds, :state_bond_profile => state_bonds,
                :bond_energies => round.(bond_energies; sigdigits = 12),
            ))
            @printf("RUN %s t=%.3f Epsi=%.3e Ebond=%.2e chi=%d (states %d) wall=%.1fs\n", run_id, physical_time,
                    error_psi, error_bond, maximum(bonds), maximum(state_bonds), summary[:wall_seconds])
        end
        time() - run_start > RUN_TIMEOUT && error("timeout after $(round(time() - run_start)) s at step $step")
    end
    return summary
end

"""
The quench problem at one (L, alpha): couplings, the full MPO, the cut-and-join start (pinned and
relaxed), the window's bond MPOs, and -- unless `warmup` -- the Richardson TDVP2 reference with its
estimate and, for L <= PZ_ED_LIMIT, the exact-diagonalisation check. Writes start.csv and
reference.csv rows; raises when the MPO normalisation pin fails.
"""
function build_problem(chain_length::Int, alpha::Float64, tables; warmup::Bool = false)
    model_label = heisenberg_model_label(MODEL, alpha, LR_STRENGTH)
    couplings = heisenberg_couplings(chain_length, MODEL; alpha = alpha, lr_strength = LR_STRENGTH)
    hamiltonian = heisenberg_mpo(couplings)
    # the normalisation pin: the representable start's energy from the MPO against its analytic value
    pin_start = relaxation_start(chain_length)
    analytic_energy = analytic_start_energy(couplings)
    mpo_start_energy = real(mpo_energy(pin_start, hamiltonian)) / real(overlap(pin_start, pin_start))
    pin_error = abs(mpo_start_energy - analytic_energy)
    pin_error < 1e-10 * max(1.0, abs(analytic_energy)) ||
        error("MPO normalisation pin failed for $model_label L=$chain_length $SYMMETRY: <H>_start = $mpo_start_energy, analytic $analytic_energy")
    start, start_record = nothing, nothing
    start_seconds = @elapsed begin
        start, start_record = cut_ground_state(couplings; START_SETTINGS...)
    end
    quench_energy = real(mpo_energy(start, hamiltonian)) / real(overlap(start, start))
    window_bonds = bond_window(chain_length, BOND_WINDOW)
    bond_mpos = [bond_energy_mpo(chain_length, bond) for bond in window_bonds]
    problem = (start = start, hamiltonian = hamiltonian, bond_mpos = bond_mpos, quench_energy = quench_energy,
               model_label = model_label, alpha = alpha, reference = Dict{Float64,Any}(),
               reference_id = "", reference_error = NaN, mpo_rank = mpo_rank(hamiltonian))
    @printf("PIN %s L=%d %s analytic=%.12f mpo=%.12f err=%.1e | start E_cut=%.12f var=%.1e beta=%.0f chi=%d (states %d) failed=%d %.0fs\n",
            model_label, chain_length, SYMMETRY, analytic_energy, mpo_start_energy, pin_error, start_record.cut_energy,
            start_record.cut_variance, start_record.beta, maximum(start_record.bonds), maximum(start_record.state_bonds),
            start_record.failed_steps, start_seconds)
    warmup && return problem

    reference = nothing
    reference_seconds = @elapsed begin
        reference = richardson_reference(start, hamiltonian, bond_mpos)
    end
    state_estimate = maximum(entry.extrapolation_estimate for entry in values(reference))
    bond_estimate = maximum(entry.bond_estimate for entry in values(reference))
    # the estimate of the run's error metric
    reference_error = ERROR_METRIC == "psi" ? state_estimate : bond_estimate
    plain_error = maximum(entry.plain_distance for entry in values(reference))
    reference_id = "$(EXTRAPOLATION)_tdvp2_$(model_label)_L$(chain_length)_$(SYMMETRY)_dt$(REFERENCE_STEP)_chi$(REFERENCE_MAXDIM)"
    @printf("REFERENCE %s state estimate %.2e bond estimate %.2e (plain dt/2dt distance %.2e) (%.0f s)\n",
            reference_id, state_estimate, bond_estimate, plain_error, reference_seconds)

    exact = nothing
    ed_seconds = @elapsed begin
        chain_length <= ED_LIMIT && (exact = ed_cut_quench(couplings, OBSERVATION_TIMES, window_bonds))
    end
    for time in OBSERVATION_TIMES
        key = round(time; digits = 10)
        entry = reference[key]
        row = Dict{Symbol,Any}(
            :reference_id => reference_id, :model => model_label, :symmetry => SYMMETRY, :chain_N => chain_length,
            :time => time, :ref_middle_entropy => entry.middle_entropy,
            :ref_bond_energies => round.(entry.bond_energies; sigdigits = 14),
            :ref_extrapolation_estimate => entry.extrapolation_estimate, :ref_bond_estimate => entry.bond_estimate,
            :ref_plain_distance => entry.plain_distance,
            :ref_max_bond => entry.max_bond, :ref_max_bond_states => entry.max_bond_states,
        )
        if exact !== nothing
            record = exact.records[key]
            merge!(row, Dict{Symbol,Any}(
                :ed_middle_entropy => record.middle_entropy, :ed_bond_energies => round.(record.bond_energies; sigdigits = 14),
                :ref_vs_ed_bond => maximum(abs.(entry.bond_energies .- record.bond_energies)),
                :ref_vs_ed_entropy => abs(entry.middle_entropy - record.middle_entropy),
                :plain_vs_ed_bond => maximum(abs.(entry.plain_bond_energies .- record.bond_energies)),
                :plain_vs_ed_entropy => abs(entry.plain_middle_entropy - record.middle_entropy),
                :ed_norm_drift => record.norm_drift, :ed_energy => record.energy,
                :ed_krylov_error => record.krylov_error,
            ))
            @printf("ED-CHECK t=%.2f richardson |dE_bond|=%.2e |dS|=%.2e | plain dt |dE_bond|=%.2e |dS|=%.2e | S_ed=%.6f krylov=%.1e\n",
                    time, row[:ref_vs_ed_bond], row[:ref_vs_ed_entropy], row[:plain_vs_ed_bond], row[:plain_vs_ed_entropy],
                    record.middle_entropy, record.krylov_error)
        end
        write_row(tables.reference, row)
    end
    write_row(tables.start, Dict{Symbol,Any}(
        :model => model_label, :symmetry => SYMMETRY, :chain_N => chain_length, :mpo_rank => problem.mpo_rank,
        :analytic_start_energy => analytic_energy, :mpo_start_energy => mpo_start_energy, :pin_error => pin_error,
        :cut_energy => start_record.cut_energy, :cut_variance => start_record.cut_variance,
        :ed_cut_energy => exact === nothing ? nothing : sum(exact.half_energies),
        :ed_half_gaps => exact === nothing ? nothing : collect(exact.half_gaps),
        :start_beta => start_record.beta, :start_failed_steps => start_record.failed_steps,
        :start_max_bond => maximum(start_record.bonds), :start_max_bond_states => maximum(start_record.state_bonds),
        :quench_energy => quench_energy, :ed_quench_energy => exact === nothing ? nothing : exact.initial_energy,
        :start_seconds => start_seconds, :reference_seconds => reference_seconds, :ed_seconds => ed_seconds,
    ))
    return merge(problem, (reference = reference, reference_id = reference_id, reference_error = reference_error))
end

set_symmetry!(SYMMETRY)
mkpath(OUTPUT_DIR)
on_grid(FINAL_TIME, OBSERVATION_INTERVAL) || error("PZ_T = $FINAL_TIME is not a multiple of PZ_OBS = $OBSERVATION_INTERVAL")
# the arms' steps only matter when arms run; the reference's three steps always do
for step_size in vcat(VALIDATE_ONLY ? Float64[] : STEP_SIZES, COARSEST_REFERENCE_MULTIPLE * REFERENCE_STEP)
    on_grid(OBSERVATION_INTERVAL, step_size) || error("PZ_OBS = $OBSERVATION_INTERVAL is not a multiple of h = $step_size")
end
settings = Dict(
    "PZ_L" => CHAIN_LENGTHS, "PZ_MODEL" => MODEL, "PZ_ALPHAS" => ALPHAS, "PZ_LR_STRENGTH" => LR_STRENGTH,
    "PZ_SYMMETRY" => SYMMETRY, "PZ_T" => FINAL_TIME, "PZ_OBS" => OBSERVATION_INTERVAL, "PZ_METHODS" => METHODS,
    "PZ_HS" => STEP_SIZES, "PZ_TOL_BASIS" => TOL_BASIS, "PZ_TOL_TRUNC" => TOL_TRUNC, "PZ_TOL_ROOT" => TOL_ROOT,
    "PZ_TIERS" => TIERS,
    "PZ_TOL_SCALING" => TOL_SCALING, "PZ_MAXDIM" => MAXDIMS, "PZ_VARIANTS" => VARIANTS, "PZ_SEEDS" => SEEDS,
    "PZ_TDVP_TRUNC" => TDVP_TRUNC, "PZ_TDVP_CONV" => TDVP_CONV, "PZ_KRYLOV_MODE" => KRYLOV_MODE,
    "PZ_REF_DT" => REFERENCE_STEP, "PZ_REF_MAXDIM" => REFERENCE_MAXDIM, "PZ_REF_TRUNC" => REFERENCE_TRUNC,
    "PZ_ED_LIMIT" => ED_LIMIT, "PZ_BOND_WINDOW" => BOND_WINDOW, "PZ_START" => START_SETTINGS,
    "PZ_VALIDATE" => VALIDATE_ONLY, "PZ_ERROR_METRIC" => ERROR_METRIC, "PZ_WARMUP" => WARMUP, "start_state" => "cut_and_join",
    "PZ_REF_EXTRAPOLATION" => EXTRAPOLATION, "reference_weights" => EXTRAPOLATION_WEIGHTS,
)
write_metadata(OUTPUT_DIR, settings)
tables = (
    runs = run_table(OUTPUT_DIR),
    steps = CsvTable(joinpath(OUTPUT_DIR, "steps.csv"), STEP_FIELDS),
    snapshots = CsvTable(joinpath(OUTPUT_DIR, "snapshots.csv"), SNAPSHOT_FIELDS),
    reference = CsvTable(joinpath(OUTPUT_DIR, "reference.csv"), REFERENCE_FIELDS),
    start = CsvTable(joinpath(OUTPUT_DIR, "start.csv"), START_FIELDS),
)
println("SETTINGS ", join(("$key=$value" for (key, value) in sort!(collect(settings); by = first)), " "))

warmed = Set{Tuple}()
for alpha in ALPHAS
    warmup_problem = (VALIDATE_ONLY || WARMUP == "full") ? nothing : build_problem(WARMUP_LENGTH, alpha, tables; warmup = true)
    for chain_length in CHAIN_LENGTHS
        problem = build_problem(chain_length, alpha, tables)
        VALIDATE_ONLY && continue
        for tier in TIERS, entry in METHODS, variant in VARIANTS, step_size in STEP_SIZES, maxdim in MAXDIMS, seed in SEEDS
            method, order = parse_method(entry)
            method == "tdvp2" && (variant != VARIANTS[1] || seed != SEEDS[1]) && continue   # deterministic
            tolerances = arm_tolerances(order, step_size, tier)
            configuration = (chain_length, MODEL, alpha, LR_STRENGTH, SYMMETRY, FINAL_TIME, variant, tolerances, maxdim, TDVP_CONV)
            run_id = run_identifier(problem.model_label, method, order, step_size, configuration, seed)
            if WARMUP == "short"                     # compilation, untimed, 2 steps at L = 8
                key = (method, order, variant, alpha)
                warm = () -> evolve_arm(nothing, run_id, method, order, variant, warmup_problem, step_size, tolerances, maxdim, seed; step_count = 2)
            else                                     # + the SU(2) sector caches: the whole arm at its largest step
                key = (method, order, variant, alpha, chain_length, maxdim)
                warm_step = maximum(STEP_SIZES)
                warm = () -> evolve_arm(nothing, run_id, method, order, variant, problem, warm_step, arm_tolerances(order, warm_step, tier), maxdim, seed)
            end
            if !(key in warmed)
                warmup_failure = ""
                warmup_seconds = @elapsed begin
                    warmup_failure = last(guarded(warm))
                end
                isempty(warmup_failure) ? push!(warmed, key) : println("WARMUP-FAILED $run_id: $warmup_failure")
                @printf("WARMUP %s %s %.1fs\n", run_id, WARMUP, warmup_seconds)
            end
            summary, failure = guarded(() -> evolve_arm(tables, run_id, method, order, variant, problem, step_size, tolerances, maxdim, seed))
            row = merge(provenance(), Dict{Symbol,Any}(
                :run_id => run_id, :model => problem.model_label, :method => method, :order => order,
                :symmetry => SYMMETRY, :chain_N => chain_length, :T => FINAL_TIME, :h => step_size,
                :initial_state_id => "cut_and_join", :seed => seed, :delta => 1.0,
                :basis_tol => method == "bug" ? tolerances.basis : nothing,
                :trunc_tol => method == "bug" ? tolerances.trunc : tolerances.tdvp_trunc,
                :root_tol => method == "bug" ? tolerances.root : TDVP_CONV, :maxdim => maxdim,
                :max_mpo_rank => problem.mpo_rank, :reference_id => problem.reference_id,
                :reference_error_estimate => problem.reference_error, :n_steps => round(Int, FINAL_TIME / step_size),
                :completed => failure == "", :failure_reason => failure, :error_metric => ERROR_METRIC == "psi" ? "E_psi" : "E_bond",
            ))
            if method == "bug"
                merge!(row, bug_option_record(variant, order; krylov_mode = KRYLOV_MODE))
            else
                row[:expansion_mode] = "tdvp2:conv_tol=$(TDVP_CONV)"
                row[:root_method] = "lanczos_expv"
            end
            if summary !== nothing
                for name in (:error_final, :error_max, :state_norm_drift, :max_retained_rank, :max_working_rank,
                             :H1_calls, :H2_calls, :probe_columns, :H0_calls, :wall_seconds, :tolerance_met,
                             :max_stored_coefficients)
                    row[name] = summary[name]
                end
                row[:energy_balance_error] = summary[:energy_drift]
                row[:peak_memory_bytes] = 16 * summary[:peak_elements]
                # under SU(2) the retained rank is in multiplets; the state count rides in the breakdown
                breakdown = ["max_states=$(summary[:max_retained_states])"]
                method == "bug" && append!(breakdown, ("$name=$(@sprintf("%.4g", value))" for (name, value) in
                    zip(("cbe", "krylov", "frame", "env", "root", "trunc", "closure"), summary[:timers])))
                row[:timing_breakdown] = join(breakdown, ";")
            end
            write_row(tables.runs, row)
            @printf("ARM %s variant=%s completed=%s err_final=%s wall=%s\n", run_id, variant, failure == "",
                    summary === nothing ? "-" : @sprintf("%.3e", summary[:error_final]),
                    summary === nothing ? failure : @sprintf("%.1f", summary[:wall_seconds]))
        end
    end
end
println("PAPER-HEISENBERG-DONE")
