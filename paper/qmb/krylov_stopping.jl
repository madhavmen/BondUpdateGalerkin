# Paper driver, Figure 1(b) and its supplement (plan §3.2): the residual-weighted local Krylov stop
# of the BUG step on FROZEN one-site operators, against the exact exponential action.
#
# The local operator: for a dense state psi (2^L amplitudes, site 1 the FASTEST index) and a site j,
# Q_l / Q_r the Schmidt bases of the cuts left / right of j (rank at 1e-12), the one-site embedding
# E_1 = Q_l (x) 1_2 (x) Q_r gives the frozen one-site generator G_1 = E_1^dagger G E_1 and the seed
# v = E_1^dagger psi (the centre tensor in the mixed gauge: exactly what the local Krylov stage of a
# K-sweep sees, up to a unitary gauge). Generators:
#   xx      G = H of the XX / XXZ chain (Hermitian), tau = -i h, Lanczos (the engine's choice);
#   heat    G = nu (L_x + L_y) on a 2^b x 2^b QTT grid (Hermitian, negative), tau = h, Lanczos;
#   dgpe    G = (-i - gamma) H[psi] of the relaxed shedding start (frozen density; non-Hermitian
#           generator), tau = h, Arnoldi; the same chain by Lanczos on H with tau = (-i - gamma) h
#           is recorded as a cross-check of the recurrence.
# Per depth m (= the Krylov dimension, after m one-site applications), from ONE chain of the engine's
# own recurrence `BUG._krylov_basis(...; fixed_depth = m_max)`:
#   w_m      the residual-integral weight the engine stops on (`krylov_weight = :unit`),
#   ||R_m||  the new direction's component OUTSIDE the bond's current left frame U_0 (the spatial
#            content a direction can add), as a (D_l d) x D_r matrix,
#   eta_m    = w_m ||R_m||_F, the spatial score,
#   E_m      = ||V_m exp(tau H_m) e_1 ||v|| - exp(tau G_1) v|| / ||v||, the actual error at depth m.
# Per stopping tolerance: the depth the engine's adaptive stop selects (`fixed_depth = 0`), the error
# there, and the jointly ranked spatial rank k_K of the weighted residual matrix [w_2 R_2 ... w_m R_m]
# at that tolerance (Krylov dimension m is NOT the new bond rank k_K); its singular spectrum goes to
# spectrum.csv (supplement).
#
# ENV: PK_OUT (required) PK_CASES ("xx,heat,dgpe") PK_XX_L (12) PK_XX_T0 (2) PK_HEAT_BITS (5)
#      PK_HEAT_NU (0.01) PK_DGPE_BITS (4) PK_DGPE_GAMMAS ("0.1,1") PK_MAXDEPTH (24)
#      PK_TOLS ("1e-4,1e-6,1e-8,1e-10")

include(joinpath(@__DIR__, "..", "..", "benchmarks", "QTTS", "common.jl"))
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB
using LinearAlgebra, Printf, Random, SparseArrays
import BondUpdateGalerkin.BUG: _krylov_basis

include(joinpath(@__DIR__, "..", "common", "records.jl"))
include(joinpath(@__DIR__, "references.jl"))
include(joinpath(@__DIR__, "..", "..", "test", "common", "dense_reference.jl"))

float_list(name, default) = [parse(Float64, strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]
string_list(name, default) = [String(strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]

haskey(ENV, "PK_OUT") || error("set PK_OUT")
const OUTPUT_DIR = ENV["PK_OUT"]
const CASES = string_list("PK_CASES", "xx,heat,dgpe")
const MAX_DEPTH = parse(Int, get(ENV, "PK_MAXDEPTH", "24"))
const TOLERANCES = float_list("PK_TOLS", "1e-4,1e-6,1e-8,1e-10")

# ── the frozen one-site operators ─────────────────────────────────────────────────────────

"The Schmidt basis of the first `left_sites` sites of `vector` (site 1 fastest), rank at 1e-12."
function left_schmidt(vector, left_sites, site_count)
    left_sites == 0 && return ones(ComplexF64, 1, 1)
    factor = svd(reshape(vector, 2^left_sites, 2^(site_count - left_sites)))
    rank = count(>(1e-12 * factor.S[1]), factor.S)
    return factor.U[:, 1:rank]
end
"The Schmidt basis (as rows' conjugate columns) of the last `right_sites` sites."
function right_schmidt(vector, right_sites, site_count)
    right_sites == 0 && return ones(ComplexF64, 1, 1)
    factor = svd(reshape(vector, 2^(site_count - right_sites), 2^right_sites))
    rank = count(>(1e-12 * factor.S[1]), factor.S)
    return conj.(factor.V[:, 1:rank])            # columns: right Schmidt vectors
end

"""
The one-site problem at `site`: generator `G_1 = E^dagger G E`, seed `E^dagger psi`, the left frame
of the bond (site, site + 1) inside the one-site space, and the shape `(D_l * 2, D_r)`.
"""
function one_site_problem(vector, operator, site, site_count)
    left = left_schmidt(vector, site - 1, site_count)                # (2^(j-1), D_l)
    right = right_schmidt(vector, site_count - site, site_count)    # (2^(L-j), D_r)
    # site 1 fastest: the global index is (left configs, site j, right configs) in column-major order
    embedding = kron(right, Matrix{ComplexF64}(I, 2, 2), left)       # (2^L, D_l 2 D_r)
    seed = embedding' * vector
    local_operator = embedding' * (operator * embedding)
    rows, columns = 2 * size(left, 2), size(right, 2)
    # the bond's current left frame: the column space of the centre tensor (the state's own frame)
    centre = reshape(seed, rows, columns)
    factor = svd(centre)
    frame = factor.U[:, 1:count(>(1e-12 * factor.S[1]), factor.S)]
    return (operator = local_operator, seed = seed, frame = frame, shape = (rows, columns))
end

"The bit-reversal of the 2^L index (site 1 most significant <-> fastest)."
bit_reversed(site_count) = [foldl((value, bit) -> 2value + ((index >> bit) & 1), 0:(site_count-1); init = 0) + 1 for index = 0:(2^site_count-1)]

"XX / XXZ chain: the evolved domain wall at t0 and H, both with site 1 fastest."
function xx_case()
    chain_length = parse(Int, get(ENV, "PK_XX_L", "12"))
    start_time = parse(Float64, get(ENV, "PK_XX_T0", "2"))
    psi = initial_mps("dw", chain_length)
    hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
    for _ = 1:round(Int, start_time / 0.05)
        cbe_bug_step!(psi, hamiltonian, ComplexF64(-0.05im); order = 4, maxdim = 256,
                      tol_basis = 1e-10, tol_trunc = 1e-13, tol_root = 1e-14)
    end
    order = bit_reversed(chain_length)
    vector = dense_state(psi)[order]
    # sparse: the 2^L x 2^L matrix is only ever applied to the one-site embedding
    operator = sparse(dense_heisenberg(chain_length; J = 1.0, delta = 0.0))[order, order]
    return (name = "xx_dw_L$(chain_length)_t$(start_time)", vector = vector / norm(vector), operator = operator,
            site_count = chain_length, steps = [0.1, 0.5], tau = step -> ComplexF64(-im * step),
            recurrences = [:lanczos], hermitian = true)
end

"The QTT state of a grid field and the grid operator, permuted to the QTT site order (site 1 fastest)."
function qtt_problem(field_grid, operator_grid, grid)
    permutation = vec(qtt_site_permutation(grid))
    return field_grid[permutation], operator_grid[permutation, permutation]
end

"Heat: the multiscale field of heat2d.jl on a 2^b x 2^b grid, A = nu (L_x + L_y)."
function heat_case()
    bits = parse(Int, get(ENV, "PK_HEAT_BITS", "5"))
    nu = parse(Float64, get(ENV, "PK_HEAT_NU", "0.01"))
    grid = qtt_grid(bits, bits; x = (-1.0, 1.0), y = (-1.0, 1.0))
    xs, ys = qtt_coords(grid)
    field = ComplexF64[exp(-((x - 0.3)^2 + (y + 0.2)^2) / 0.01) + 0.7 * exp(-((x + 0.4)^2 + (y - 0.35)^2) / 0.002) +
                       0.5 * exp(-(sqrt(x^2 + y^2) - 0.5)^2 / 0.003) +
                       0.3 * cos(40pi * x) * cos(24pi * y) * exp(-(x^2 + y^2) / 0.05) for x in xs, y in ys]
    second_x = sparse_stencil(2^bits, grid.dx, 2, :periodic)
    second_y = sparse_stencil(2^bits, grid.dy, 2, :periodic)
    laplacian = nu .* (grid_kron(grid, second_x, nothing) + grid_kron(grid, nothing, second_y))
    vector, operator = qtt_problem(vec(field), SparseMatrixCSC{ComplexF64}(laplacian), grid)
    stiffness = 8 * nu / grid.dx^2
    return (name = "heat_N$(2^bits)_nu$(nu)", vector = vector / norm(vector), operator = operator,
            site_count = 2bits, steps = [1.0, 10.0, 100.0] ./ stiffness, tau = step -> ComplexF64(step),
            recurrences = [:arnoldi], hermitian = true)   # heat: Arnoldi (USER 12-03), as the heat runs
end

"Damped GPE: the relaxed shedding start (2^b per axis, box 16), frozen H[psi] at t = 1, G = (-i - gamma) H."
function dgpe_cases()
    bits = parse(Int, get(ENV, "PK_DGPE_BITS", "4"))
    cases = []
    for gamma in float_list("PK_DGPE_GAMMAS", "0.1,1")
        grid, model, cores = gp_shedding_problem(bits, 16.0; gamma = gamma, relax_time = 1.0, maxdim = 64)
        field = grid_vec(cores, grid)
        hamiltonian = Matrix(gp_sparse_linear(model, 1.0)) + Diagonal(model.g .* abs2.(field))
        vector, frozen = qtt_problem(field, Matrix{ComplexF64}(hamiltonian), grid)
        push!(cases, (name = "dgpe_N$(2^bits)_gamma$(gamma)", vector = vector / norm(vector),
                      operator = (-im - gamma) .* frozen, hermitian_part = frozen, gamma = gamma,
                      site_count = 2bits, steps = [0.05, 0.2], tau = step -> ComplexF64(step),
                      recurrences = [:arnoldi], hermitian = false))
    end
    return cases
end

# ── one chain, every depth ────────────────────────────────────────────────────────────────

"The Galerkin approximation of exp(tau G) v at Krylov dimension `depth` from the chain."
function krylov_approximation(chain, seed_norm, depth, tau)
    coefficients = exp(tau .* chain.hessenberg[1:depth, 1:depth])[:, 1]
    return seed_norm .* sum(coefficients[index] .* chain.basis[index] for index = 1:depth)
end

const DEPTH_FIELDS = [:case, :site, :h, :tau_re, :tau_im, :recurrence, :depth, :weight, :outside_norm,
                      :spatial_score, :actual_error, :actual_outside_error, :local_dimension, :frame_rank]
const STOP_FIELDS = [:case, :site, :h, :recurrence, :tolerance, :selected_depth, :engine_depth,
                     :error_at_selected, :joint_rank, :applications]
const SPECTRUM_FIELDS = [:case, :site, :h, :recurrence, :singular_values]

mkpath(OUTPUT_DIR)
write_metadata(OUTPUT_DIR, Dict("PK_CASES" => CASES, "PK_MAXDEPTH" => MAX_DEPTH, "PK_TOLS" => TOLERANCES))
depth_table = CsvTable(joinpath(OUTPUT_DIR, "krylov_depth.csv"), DEPTH_FIELDS)
stop_table = CsvTable(joinpath(OUTPUT_DIR, "krylov_stop.csv"), STOP_FIELDS)
spectrum_table = CsvTable(joinpath(OUTPUT_DIR, "krylov_spectrum.csv"), SPECTRUM_FIELDS)

cases = []
"xx" in CASES && push!(cases, xx_case())
"heat" in CASES && push!(cases, heat_case())
"dgpe" in CASES && append!(cases, dgpe_cases())

accept_all(direction, weight, first) = true
for case in cases
    # the middle site and the site of the widest one-site space
    widths = [begin
        left = left_schmidt(case.vector, site - 1, case.site_count)
        right = right_schmidt(case.vector, case.site_count - site, case.site_count)
        size(left, 2) * size(right, 2)
    end for site = 1:case.site_count]
    sites = unique([case.site_count ÷ 2, argmax(widths)])
    for site in sites
        problem = one_site_problem(case.vector, case.operator, site, case.site_count)
        seed_norm = norm(problem.seed)
        dimension = length(problem.seed)
        depth_limit = min(MAX_DEPTH, dimension - 1)
        outside(vector) = norm(reshape(vector, problem.shape) - problem.frame * (problem.frame' * reshape(vector, problem.shape)))
        for step_size in case.steps
            tau = case.tau(step_size)
            exact = exp(tau .* problem.operator) * problem.seed
            # recurrences: the engine's; for the damped GP also Lanczos on H with the complex step
            runs = [(recurrence, problem.operator, tau) for recurrence in case.recurrences]
            if !case.hermitian
                hermitian_local = one_site_problem(case.vector, case.hermitian_part, site, case.site_count).operator
                push!(runs, (:lanczos, hermitian_local, ComplexF64((-im - case.gamma) * step_size)))
            end
            for (recurrence, generator, chain_tau) in runs
                apply_generator(vector) = generator * vector
                chain = _krylov_basis(problem.seed, apply_generator, chain_tau, 0.0, accept_all;
                                      maxdepth = depth_limit, fixed_depth = depth_limit, recurrence = recurrence)
                depth_count = min(chain.n_h1, length(chain.weights))
                errors, scores, residual_blocks = Float64[], Float64[], Matrix{ComplexF64}[]
                for depth = 1:depth_count
                    approximation = krylov_approximation(chain, seed_norm, depth, chain_tau)
                    actual = norm(approximation - exact) / seed_norm
                    # The score bounds only the response OUTSIDE the frame (what enrichment adds); the
                    # in-frame part is the Galerkin root's. With a rank-limited frame (XX) the two differ
                    # by orders, so the spatial part of the actual error is recorded on its own.
                    actual_outside = outside(approximation - exact) / seed_norm
                    direction = depth + 1 <= length(chain.basis) ? chain.basis[depth+1] : zero(problem.seed)
                    outside_norm = outside(direction)
                    weight = chain.weights[depth]
                    push!(errors, actual); push!(scores, weight * outside_norm)
                    block = reshape(direction, problem.shape)
                    push!(residual_blocks, weight .* (block - problem.frame * (problem.frame' * block)))
                    write_row(depth_table, Dict{Symbol,Any}(
                        :case => case.name, :site => site, :h => step_size, :tau_re => real(chain_tau),
                        :tau_im => imag(chain_tau), :recurrence => recurrence, :depth => depth,
                        :weight => weight, :outside_norm => outside_norm, :spatial_score => weight * outside_norm,
                        :actual_error => actual, :actual_outside_error => actual_outside, :local_dimension => dimension, :frame_rank => size(problem.frame, 2),
                    ))
                end
                for tolerance in TOLERANCES
                    selected = something(findfirst(<=(tolerance), chain.weights[1:depth_count]), depth_count)
                    engine = _krylov_basis(problem.seed, apply_generator, chain_tau, tolerance, accept_all;
                                           maxdepth = depth_limit, recurrence = recurrence)
                    stacked = reduce(hcat, residual_blocks[1:selected])
                    singular_values = svdvals(stacked)
                    tail = reverse(sqrt.(cumsum(reverse(singular_values .^ 2))))
                    joint_rank = count(>(tolerance), tail)
                    write_row(stop_table, Dict{Symbol,Any}(
                        :case => case.name, :site => site, :h => step_size, :recurrence => recurrence,
                        :tolerance => tolerance, :selected_depth => selected, :engine_depth => engine.n_h1,
                        :error_at_selected => errors[selected], :joint_rank => joint_rank,
                        :applications => engine.n_h1,
                    ))
                end
                write_row(spectrum_table, Dict{Symbol,Any}(
                    :case => case.name, :site => site, :h => step_size, :recurrence => recurrence,
                    :singular_values => round.(svdvals(reduce(hcat, residual_blocks)); sigdigits = 6)[1:min(end, 48)],
                ))
                @printf("CHAIN %s site=%d h=%.4g %s dim=%d depths=%d w_end=%.2e err_end=%.2e\n", case.name, site,
                        step_size, recurrence, dimension, depth_count, chain.weights[depth_count], errors[end])
            end
        end
    end
end
println("KRYLOV-STOPPING-DONE")
