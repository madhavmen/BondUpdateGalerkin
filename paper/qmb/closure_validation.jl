# Paper driver, plan §4.2 (Fig. 2 supplement, "the direct test of the manuscript's mathematical
# mechanism"): the higher-order frontier closure of ONE BUG step on a small chain, measured in the
# final frozen frames the root integrates in.
#
# For one step of size h from a state psi_n (the XX / XXZ chain, A = -i H):
#   E        the dense embedding of the step's final Galerkin frames (left block of sites 1..c times
#            right block of sites c+1..L, c the root link; `frames_report`), P = E E^dagger,
#   B        = E^dagger A E, the Galerkin generator the root exponentiates,
#   delta_j  = ||(I - P) A E B^j E^dagger psi_n|| / ||psi_n||, j = 0 .. p (j <= p - 1 is the closure
#            the order-p step claims; delta_p is recorded to show where the closure stops),
#   defect   = sum_{j < p} h^(j+1) delta_j / (j+1)!, the weighted integrated defect,
#   E_gal    = ||E exp(h B) E^dagger psi_n - exp(h A) psi_n|| / ||psi_n||, the error of the IDEAL root
#            in the final frames (basis error alone),
#   E_step   = ||psi_{n+1} - exp(h A) psi_n|| / ||psi_n||, the step as run (basis + root + truncation),
# and the step's own ledger (discarded weight, state projection error, root error estimate) so the
# state projection, root and truncation errors can be checked against the intended local error.
# Plan: "Check delta_j = O(h^(p-j)) ... Measure all degrees in the SAME final frame generation ...
# Compare ... the unchecked vs checked closure ... Check both one-step order p+1 and fixed-T global
# order p" (the fixed-T global order is `xx_dynamics.jl`; this driver gives the one-step order).
#
# No symmetry (`set_symmetry!(:none)`): the frames are converted to dense arrays block by block, and
# the conversion is checked in the driver (the frames are isometries and contain psi_n to roundoff;
# a case that fails either check is recorded with `frames_ok = false`, never silently used).
#
# ENV: PV_OUT (required) PV_L (8) PV_DELTA (0) PV_STATE (dw) PV_T0S ("0.5,2") PV_ORDERS ("1,2,3,4")
#      PV_HS ("0.2,0.1,0.05,0.025,0.0125") PV_VARIANTS ("default,checked") PV_TOL_BASIS (1e-8)
#      PV_TOL_TRUNC (1e-12) PV_TOL_ROOT (1e-13) PV_TOL_SCALING (order) PV_MAXDIM (256) PV_SEED (1)
#      PV_KRYLOV_MODE (lanczos: the local Krylov recurrence of every BUG arm (paper/common/bug_options.jl, USER 12-03))

using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB
using LinearAlgebra, Printf, Random
import Telum

include(joinpath(@__DIR__, "..", "common", "records.jl"))
include(joinpath(@__DIR__, "..", "common", "bug_options.jl"))
include(joinpath(@__DIR__, "references.jl"))
include(joinpath(@__DIR__, "..", "..", "test", "common", "dense_reference.jl"))

float_list(name, default) = [parse(Float64, strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]
string_list(name, default) = [String(strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]

haskey(ENV, "PV_OUT") || error("set PV_OUT")
const OUTPUT_DIR = ENV["PV_OUT"]
const CHAIN_LENGTH = parse(Int, get(ENV, "PV_L", "8"))
const DELTA = parse(Float64, get(ENV, "PV_DELTA", "0"))
const STATE_ID = get(ENV, "PV_STATE", "dw")
const START_TIMES = float_list("PV_T0S", "0.5,2")
const ORDERS = [round(Int, order) for order in float_list("PV_ORDERS", "1,2,3,4")]
const STEP_SIZES = float_list("PV_HS", "0.2,0.1,0.05,0.025,0.0125")
const VARIANTS = string_list("PV_VARIANTS", "default,checked")
const TOL_BASIS = parse(Float64, get(ENV, "PV_TOL_BASIS", "1e-8"))
const TOL_TRUNC = parse(Float64, get(ENV, "PV_TOL_TRUNC", "1e-12"))
const TOL_ROOT = parse(Float64, get(ENV, "PV_TOL_ROOT", "1e-13"))
const TOL_SCALING = get(ENV, "PV_TOL_SCALING", "order")
const MAXDIM = parse(Int, get(ENV, "PV_MAXDIM", "256"))
const SEED = parse(Int, get(ENV, "PV_SEED", "1"))
const KRYLOV_MODE = paper_krylov_mode("PV_KRYLOV_MODE", "lanczos")
const LARGEST_STEP = maximum(STEP_SIZES)

"The step's tolerances: fixed, or scaled as (h / h_max)^(p+1) (§2.2), with roundoff floors."
function step_tolerances(order, step_size)
    factor = TOL_SCALING == "order" ? (step_size / LARGEST_STEP)^(order + 1) : 1.0
    return (basis = max(TOL_BASIS * factor, 1e-14), trunc = max(TOL_TRUNC * factor, 1e-15),
            root = max(TOL_ROOT * factor, 1e-15))
end

"A frame tensor as a dense array in its visible leg order, the spin site leg ordered up first."
function dense_frame(tensor, site_leg::Int, site_order::Vector{Int})
    array = Array(Telum.to_sparse_array(TLArray(tensor)))
    return site_order == [1, 2] ? array : selectdim_permute(array, site_leg, site_order)
end
selectdim_permute(array, leg, order) = cat((selectdim(array, leg, index:index) for index in order)...; dims = leg)

"Where the conversion puts spin up on a site leg: `[1, 2]` if up is the first index, else `[2, 1]`."
function site_ordering()
    up_site = Array(Telum.to_sparse_array(TLArray(product_state(fill(:up, CHAIN_LENGTH))[1])))
    return argmax(abs.(vec(up_site))) == 1 ? [1, 2] : [2, 1]
end

"""
The dense embedding (2^L x r_L r_R) of the final frames (`KLFrames`), site 1 the most significant
index, spin up first (the ordering of `dense_state` and `dense_heisenberg`).
"""
function frame_embedding(frames, site_order)
    root_link = frames.root_link
    left_block = ones(ComplexF64, 1, 1)                     # (configurations of sites 1..k, bond)
    for site = 1:root_link
        frame = dense_frame(frames.left_frames[site], 2, site_order)    # (link, site, bond)
        configurations = size(left_block, 1)
        joined = reshape(left_block * reshape(frame, size(frame, 1), :), configurations, 2, size(frame, 3))
        # the new site is the least significant index of the block
        left_block = reshape(permutedims(joined, (2, 1, 3)), 2 * configurations, size(frame, 3))
    end
    right_block = ones(ComplexF64, 1, 1)                    # (bond, configurations of sites k..L)
    for bond = (length(frames.right_frames)):-1:root_link
        frame = dense_frame(frames.right_frames[bond], 2, site_order)   # (bond, site, link)
        configurations = size(right_block, 2)
        joined = reshape(reshape(frame, :, size(frame, 3)) * right_block, size(frame, 1), 2, configurations)
        # the new site (bond + 1) is the most significant index of the block
        right_block = reshape(permutedims(joined, (1, 3, 2)), size(frame, 1), 2 * configurations)
    end
    return kron(left_block, transpose(right_block)), size(left_block, 2), size(right_block, 1)
end

"The state at `time` from `initial_mps`, by tight order-4 BUG steps of 0.05 (the start of a test step)."
function start_state(time)
    psi = initial_mps(STATE_ID, CHAIN_LENGTH)
    hamiltonian = xxz_mpo(CHAIN_LENGTH; J = 1.0, delta = DELTA)
    steps = round(Int, time / 0.05)
    for _ = 1:steps
        cbe_bug_step!(psi, hamiltonian, ComplexF64(-0.05im); order = 4, maxdim = MAXDIM,
                      tol_basis = 1e-10, tol_trunc = 1e-13, tol_root = 1e-14, work_ceiling_rule = :maxdim)
    end
    return psi
end

const CLOSURE_FIELDS = [
    :chain_N, :delta, :initial_state_id, :t0, :order, :h, :variant, :basis_tol, :trunc_tol, :root_tol,
    :frames_ok, :isometry_defect, :projection_miss, :root_left, :root_right, :delta_0, :delta_1,
    :delta_2, :delta_3, :delta_4, :defect_integral, :galerkin_error, :one_step_error, :discarded,
    :ledger_projection_error, :expv_error, :budget_status, :closure_added, :H1_calls, :wall,
    :failure_reason,
]

set_symmetry!(:none)
clear_fusion_cache!()
mkpath(OUTPUT_DIR)
write_metadata(OUTPUT_DIR, Dict(
    "PV_L" => CHAIN_LENGTH, "PV_DELTA" => DELTA, "PV_STATE" => STATE_ID, "PV_T0S" => START_TIMES,
    "PV_ORDERS" => ORDERS, "PV_HS" => STEP_SIZES, "PV_VARIANTS" => VARIANTS, "PV_TOL_BASIS" => TOL_BASIS,
    "PV_TOL_TRUNC" => TOL_TRUNC, "PV_TOL_ROOT" => TOL_ROOT, "PV_TOL_SCALING" => TOL_SCALING,
    "PV_KRYLOV_MODE" => KRYLOV_MODE,
    "symmetry" => "none (dense frame conversion)",
))
table = CsvTable(joinpath(OUTPUT_DIR, "closure.csv"), CLOSURE_FIELDS)
site_order = site_ordering()
hamiltonian = xxz_mpo(CHAIN_LENGTH; J = 1.0, delta = DELTA)
dense_hamiltonian = Matrix(dense_heisenberg(CHAIN_LENGTH; J = 1.0, delta = DELTA))
spectrum = eigen(Hermitian(dense_hamiltonian))
exact_propagator(step_size) = spectrum.vectors * Diagonal(cis.(-step_size .* spectrum.values)) * spectrum.vectors'
generator = -im .* dense_hamiltonian
println("SITE-ORDER ", site_order)

for start_time in START_TIMES
    start = start_state(start_time)
    start_vector = dense_state(start)
    start_norm = norm(start_vector)
    # the dense Hamiltonian and the MPO agree on this state (the ordering check of the reference)
    energy_gap = abs(dot(start_vector, dense_hamiltonian * start_vector) / start_norm^2 - real(mpo_energy(start, hamiltonian)) / real(overlap(start, start)))
    @printf("START t0=%.3f norm=%.12f energy check %.2e\n", start_time, start_norm, energy_gap)
    energy_gap < 1e-9 || error("dense H and the MPO disagree on the start state ($energy_gap): ordering")
    for order in ORDERS, variant in VARIANTS, step_size in STEP_SIZES
        tolerances = step_tolerances(order, step_size)
        row = Dict{Symbol,Any}(
            :chain_N => CHAIN_LENGTH, :delta => DELTA, :initial_state_id => STATE_ID, :t0 => start_time,
            :order => order, :h => step_size, :variant => variant, :basis_tol => tolerances.basis,
            :trunc_tol => tolerances.trunc, :root_tol => tolerances.root,
        )
        outcome, failure = guarded() do
            psi = copy(start)
            frames = Ref{Any}(nothing)
            seconds = @elapsed report = cbe_bug_step!(
                psi, hamiltonian, ComplexF64(-im * step_size);
                order = order, maxdim = MAXDIM, tol_basis = tolerances.basis, tol_trunc = tolerances.trunc,
                tol_root = tolerances.root, rng = MersenneTwister(SEED), frames_report = frames,
                bug_variant(variant; krylov_mode = KRYLOV_MODE)...
            )
            embedding, root_left, root_right = frame_embedding(frames[], site_order)
            isometry_defect = opnorm(embedding' * embedding - I)
            coefficients = embedding' * start_vector
            projection_miss = norm(start_vector - embedding * coefficients) / start_norm
            galerkin = embedding' * generator * embedding
            # delta_j on the Krylov vectors of the Galerkin generator, all in the same final frames
            deltas = Float64[]
            krylov_vector = copy(coefficients)
            for degree = 0:4
                image = generator * (embedding * krylov_vector)
                push!(deltas, norm(image - embedding * (embedding' * image)) / start_norm)
                krylov_vector = galerkin * krylov_vector
            end
            exact = exact_propagator(step_size) * start_vector
            ideal = embedding * (exp(step_size .* galerkin) * coefficients)
            ledger = report.ledger
            return Dict{Symbol,Any}(
                :frames_ok => isometry_defect < 1e-8 && projection_miss < 1e-8,
                :isometry_defect => isometry_defect, :projection_miss => projection_miss,
                :root_left => root_left, :root_right => root_right,
                (Symbol("delta_$degree") => deltas[degree+1] for degree = 0:4)...,
                :defect_integral => sum(step_size^(degree + 1) * deltas[degree+1] / factorial(degree + 1) for degree = 0:(order-1)),
                :galerkin_error => norm(ideal - exact) / start_norm,
                :one_step_error => norm(dense_state(psi) - exact) / start_norm,
                :discarded => ledger.discarded, :ledger_projection_error => ledger.proj_err,
                :expv_error => ledger.expv_err, :budget_status => budget_status(ledger),
                :closure_added => sum((entry.added for entry in ledger.closure_log); init = 0),
                :H1_calls => report.record.counters.n_one_site, :wall => seconds,
            )
        end
        outcome === nothing || merge!(row, outcome)
        row[:failure_reason] = failure
        write_row(table, row)
        if outcome === nothing
            println("CASE t0=$start_time p=$order h=$step_size $variant FAILED: $failure")
        else
            @printf("CASE t0=%.2f p=%d h=%.4g %-8s frames_ok=%s miss=%.1e d0=%.2e d1=%.2e d2=%.2e d3=%.2e gal=%.3e step=%.3e\n",
                    start_time, order, step_size, variant, outcome[:frames_ok], outcome[:projection_miss],
                    outcome[:delta_0], outcome[:delta_1], outcome[:delta_2], outcome[:delta_3],
                    outcome[:galerkin_error], outcome[:one_step_error])
        end
    end
end
println("CLOSURE-VALIDATION-DONE")
