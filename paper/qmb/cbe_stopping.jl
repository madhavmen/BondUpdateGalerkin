# Paper driver, Figure 1(a) and its supplement (plan §3.1): the randomised CBE stop on real bonds of
# XX / XXZ states, against the exact double-discarded (DD) response.
#
# At bond b of a state psi (centre at b, frames U_0 / V_0 from `bond_frame`, MPO environments of the
# same state), the K-sweep side of the expansion:
#   G_b = (I - P_L) X_b (I - P_R),  X_b the two-site action H Theta,
# built by the engine's own sketch operator on the COMPLETE DD-projected probe (`_dd_probe(...;
# exact = true)`, `TwoSiteSketchOp`, then the left frame projected out): the exact DD response.
#   exact DD-SVD   E_DD(k) = ||(I - B_k B_k^dagger) G_b||_F / ||G_b||_F with B_k the engine's SVD-ranked
#                  bases of G_b (`_ranked_bases(...; :svd)`), k = 0 ... min(room, PB_MAXRANK);
#   randomised     every mode of `dd_cbe_expand` on the same bond (the real step's code path, with the
#                  step's tolerance allocation): `:rank_adaptive` (default; pilot + independent
#                  holdout), `:rank_fast`, `:adaptive` (the legacy QR controller with holdout),
#                  `:rank_tail` at sketch widths w, and `:fixed` at width w and rank k; per seed.
# Per variant: the selected rank, the TRUE residual ||(I - P_new) G_b|| (relative, and in the step's
# indicator units |tau| / ||psi|| x residual, the units of the per-test tolerance `alloc.sample`),
# whether the true residual exceeds that tolerance (a tolerance failure), the variant's own estimates
# (in-sample `err_pre` / `err_fnl`, and the holdout indicator the ledger records), probe and holdout
# columns, MPO-streamed probe columns, and wall time. A bond with no DD space or ||G_b|| = 0 is
# recorded as such (`zero_dd`), not as a residual.
#
# ENV: PB_OUT (required) PB_L (16) PB_DELTA (0) PB_STATE (dw) PB_SYMMETRY (U1) PB_TIMES ("0.1,1,3")
#      PB_TAU (0.1) PB_ORDER (2) PB_TOLS ("1e-4,1e-6,1e-8") PB_SEEDS (5) PB_WIDTHS ("4,8,16,32")
#      PB_FIXED_RANKS ("1,2,4,8,16") PB_BONDS ("all" or a list) PB_MAXRANK (64) PB_SAMPLE_TRUNC (1e-6)

using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB
using LinearAlgebra, Printf, Random
import Telum
using Telum: TLArray
import BondUpdateGalerkin.BUG: bond_frame, left_env_stack, right_env_stack, left_channels,
    right_channels, TwoSiteSketchOp, apply_two_site_sketch!, _dd_probe, _ranked_bases,
    perp_component, dd_cbe_expand, AdaptiveBudget, basis_allocation, AdaptiveLedger,
    KernelCounters, indicator, truncate_sweep!

include(joinpath(@__DIR__, "..", "common", "records.jl"))
include(joinpath(@__DIR__, "references.jl"))

float_list(name, default) = [parse(Float64, strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]
int_list(name, default) = [parse(Int, strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]

haskey(ENV, "PB_OUT") || error("set PB_OUT")
const OUTPUT_DIR = ENV["PB_OUT"]
const CHAIN_LENGTH = parse(Int, get(ENV, "PB_L", "16"))
const DELTA = parse(Float64, get(ENV, "PB_DELTA", "0"))
const STATE_ID = get(ENV, "PB_STATE", "dw")
const SYMMETRY = Symbol(get(ENV, "PB_SYMMETRY", "U1"))
const SAMPLE_TIMES = float_list("PB_TIMES", "0.1,1,3")
const STEP_TAU = parse(Float64, get(ENV, "PB_TAU", "0.1"))
const ORDER = parse(Int, get(ENV, "PB_ORDER", "2"))
const TOLERANCES = float_list("PB_TOLS", "1e-4,1e-6,1e-8")
const SEED_COUNT = parse(Int, get(ENV, "PB_SEEDS", "5"))
const WIDTHS = int_list("PB_WIDTHS", "4,8,16,32")
const FIXED_RANKS = int_list("PB_FIXED_RANKS", "1,2,4,8,16")
const BONDS = get(ENV, "PB_BONDS", "all") == "all" ? collect(1:(CHAIN_LENGTH-1)) : int_list("PB_BONDS", "")
const MAX_RANK = parse(Int, get(ENV, "PB_MAXRANK", "64"))
# relative truncation applied to each sample state before its DD response is measured (0 = keep the
# near-exact evolved state, the pre-12-02 behaviour)
const SAMPLE_TRUNC = parse(Float64, get(ENV, "PB_SAMPLE_TRUNC", "1e-6"))

"The randomised configurations: (label, sketch width, keywords of `dd_cbe_expand`)."
function variant_configurations()
    configurations = Any[
        ("rank_adaptive", 4, (mode = :rank_adaptive, rank_initial_width = 4, holdout_width = 4)),
        ("rank_fast", 4, (mode = :rank_fast, rank_initial_width = 4, holdout_width = 4)),
        ("adaptive_qr", 0, (mode = :adaptive, holdout_width = 4)),
    ]
    for width in WIDTHS
        push!(configurations, ("rank_tail_w$width", width, (mode = :rank_tail, fixed_width = width)))
        for rank in FIXED_RANKS
            rank <= width && push!(configurations,
                                   ("fixed_w$(width)_k$rank", width, (mode = :fixed, fixed_width = width, fixed_rank = rank)))
        end
    end
    return configurations
end

"The state at each sample time, by tight order-4 BUG steps of 0.05 (`:maxdim` ceiling: a product start)."
function sample_states()
    psi = initial_mps(STATE_ID, CHAIN_LENGTH)
    hamiltonian = xxz_mpo(CHAIN_LENGTH; J = 1.0, delta = DELTA)
    states, current = Dict{Float64,Any}(), 0.0
    for sample_time in sort(SAMPLE_TIMES)
        while current < sample_time - 1e-12
            step = min(0.05, sample_time - current)
            cbe_bug_step!(psi, hamiltonian, ComplexF64(-im * step); order = 4, maxdim = 512, tol_basis = 1e-10,
                          tol_trunc = 1e-13, tol_root = 1e-14, work_ceiling_rule = :maxdim)
            current += step
        end
        sample = copy(psi)
        # The DD response is what H generates OUTSIDE the kept space, so its size is set by the smallest
        # kept Schmidt values: from the near-exact evolved state (tol_trunc 1e-13) it is ~1e-12 at every
        # bond (pf1ab 18368244), below every tolerance, and the stop is never tested. A run's frame is the
        # state compressed to its own truncation tolerance, so the sample is compressed the same way.
        SAMPLE_TRUNC > 0 && truncate_sweep!(sample; maxdim = 512, cutoff = SAMPLE_TRUNC)
        states[sample_time] = sample
    end
    return states
end

"The exact DD response `G_b` of the K-sweep side of `bond` (nothing when there is no DD space)."
function exact_response(frame, hamiltonian, bond, left_channel, right_channel)
    counters = KernelCounters()
    probe = _dd_probe(frame.V0, :right, 0; rng = MersenneTwister(0), exact = true, kc = counters)
    probe === nothing && return nothing
    sketch_operator = TwoSiteSketchOp(frame, hamiltonian, bond, left_channel, right_channel;
                                      adjoint = false, version = bond, counters = counters)
    image = Ref{Any}(nothing)
    apply_two_site_sketch!(image, probe, sketch_operator)
    return TLArray(perp_component(frame.U0, image[]))
end

const EXACT_FIELDS = [:t, :bond, :bond_dim, :dd_norm, :zero_dd, :rank, :relative_residual, :scale, :exact_seconds]
const VARIANT_FIELDS = [:t, :bond, :bond_dim, :variant, :sketch_width, :tolerance, :seed, :threshold,
                        :selected_rank, :exact_rank_at_tolerance, :true_relative, :true_indicator, :failed,
                        :err_pre, :err_fnl, :holdout_indicator, :probe_columns, :holdout_columns,
                        :streamed_columns, :seconds, :failure_reason]

set_symmetry!(SYMMETRY)
clear_fusion_cache!()
mkpath(OUTPUT_DIR)
write_metadata(OUTPUT_DIR, Dict(
    "PB_L" => CHAIN_LENGTH, "PB_DELTA" => DELTA, "PB_STATE" => STATE_ID, "PB_SYMMETRY" => SYMMETRY,
    "PB_TIMES" => SAMPLE_TIMES, "PB_TAU" => STEP_TAU, "PB_ORDER" => ORDER, "PB_TOLS" => TOLERANCES,
    "PB_SEEDS" => SEED_COUNT, "PB_WIDTHS" => WIDTHS, "PB_FIXED_RANKS" => FIXED_RANKS,
    "PB_SAMPLE_TRUNC" => SAMPLE_TRUNC,
))
exact_table = CsvTable(joinpath(OUTPUT_DIR, "cbe_exact.csv"), EXACT_FIELDS)
variant_table = CsvTable(joinpath(OUTPUT_DIR, "cbe_variants.csv"), VARIANT_FIELDS)
hamiltonian = xxz_mpo(CHAIN_LENGTH; J = 1.0, delta = DELTA)
configurations = variant_configurations()
states = sample_states()

for sample_time in sort(SAMPLE_TIMES), bond in BONDS
    psi = copy(states[sample_time])
    canonical!(psi, bond)
    frame = bond_frame(psi, bond)
    left_channel = left_channels(left_env_stack(psi, hamiltonian; upto = bond - 1), bond)
    right_channel = right_channels(right_env_stack(psi, hamiltonian; downto = bond + 2), bond + 2)
    state_norm = norm(psi[bond])
    # the step's allocation of tol_basis (rule :linear, order-p frontiers) and its residual scale
    allocation(tolerance) = basis_allocation(AdaptiveBudget(tolerance, 1e-10, 1e-12), CHAIN_LENGTH - 1;
                                             tau = ComplexF64(-im * STEP_TAU), nrm = state_norm,
                                             nfront = ORDER, rule = :linear)
    scale = allocation(1.0).scale
    exact_seconds = @elapsed response = exact_response(frame, hamiltonian, bond, left_channel, right_channel)
    response_norm = response === nothing ? 0.0 : norm(response)
    if response_norm <= 1e-14
        write_row(exact_table, Dict{Symbol,Any}(:t => sample_time, :bond => bond, :bond_dim => frame.old_rank,
                                                :dd_norm => response_norm, :zero_dd => true, :scale => scale))
        @printf("BOND t=%.2f b=%d D=%d zero DD\n", sample_time, bond, frame.old_rank)
        continue
    end
    # ── the exact DD-SVD curve ──
    room = leg_dim(frame.U0, 1) * leg_dim(frame.U0, 2) - leg_dim(frame.U0, 3)
    svd_seconds = @elapsed begin
        svd_bases = _ranked_bases(frame.U0, response, :left, :svd, KernelCounters())
        exact_curve = Float64[1.0]
        for rank = 1:min(room, MAX_RANK)
            basis = svd_bases(rank)
            basis === nothing && break
            push!(exact_curve, norm(perp_component(basis, response)) / response_norm)
            exact_curve[end] <= 1e-13 && break
        end
    end
    for (index, residual) in enumerate(exact_curve)
        write_row(exact_table, Dict{Symbol,Any}(
            :t => sample_time, :bond => bond, :bond_dim => frame.old_rank, :dd_norm => response_norm,
            :zero_dd => false, :rank => index - 1, :relative_residual => residual, :scale => scale,
            :exact_seconds => exact_seconds + svd_seconds,
        ))
    end
    # ── the randomised variants, per tolerance and seed ──
    for tolerance in TOLERANCES
        alloc = allocation(tolerance)
        threshold = alloc.sample                       # Test B's tolerance, indicator units
        relative_threshold = threshold / (scale * response_norm)
        exact_rank = something(findfirst(<=(relative_threshold), exact_curve), length(exact_curve)) - 1
        for (label, width, keywords) in configurations, seed = 1:SEED_COUNT
            row = Dict{Symbol,Any}(:t => sample_time, :bond => bond, :bond_dim => frame.old_rank, :variant => label,
                                   :sketch_width => width, :tolerance => tolerance, :seed => seed,
                                   :threshold => threshold, :exact_rank_at_tolerance => exact_rank)
            outcome, failure = guarded() do
                ledger, counters = AdaptiveLedger(), KernelCounters()
                seconds = @elapsed expansion = dd_cbe_expand(
                    frame, hamiltonian, bond, left_channel, right_channel, :left;
                    alloc = alloc, ledger = ledger, workcap = 0, rng = MersenneTwister(seed), kc = counters,
                    version = bond, keywords...,
                )
                true_residual = norm(perp_component(expansion.U_ex, response))
                true_indicator = indicator(alloc, true_residual)
                return Dict{Symbol,Any}(
                    :selected_rank => expansion.n_new_l, :true_relative => true_residual / response_norm,
                    :true_indicator => true_indicator, :failed => true_indicator > threshold,
                    :err_pre => expansion.err_pre, :err_fnl => expansion.err_fnl,
                    :holdout_indicator => ledger.max_sample_l, :probe_columns => ledger.n_probes,
                    :holdout_columns => ledger.n_holdout, :streamed_columns => counters.n_stream_cols,
                    :seconds => seconds,
                )
            end
            outcome === nothing || merge!(row, outcome)
            row[:failure_reason] = failure
            write_row(variant_table, row)
        end
    end
    @printf("BOND t=%.2f b=%d D=%d ||G||=%.2e exact ranks %d (curve to %.1e) %.1fs\n", sample_time, bond,
            frame.old_rank, response_norm, length(exact_curve) - 1, exact_curve[end], exact_seconds + svd_seconds)
end
println("CBE-STOPPING-DONE")
