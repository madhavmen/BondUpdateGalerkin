# Paper driver, Figure 4(b) and the §5.2 measurements: backward amplification of two-site TDVP on
# the 2D heat equation, separated into the four quantities of plan §5.2.
#
# For a state u (the exact heat field at time t0, compressed to QTT) and a step h, ONE diagnostic copy
# of TDVP2's first (left-to-right) half-sweep, built from the baseline's own kernels (`_eff2`,
# `_eff1`, `_dense_expv`, the same per-cut rule as `qtt_tdvp2_step!`), records at every backward
# centre substep exp(-h/2 F_1) (F_1 = the one-site compression of A, Hermitian, <= 0):
#   1. operator amplification  ||exp(-h/2 F_1)||_2 = exp(h/2 lambda_max(-F_1)): lambda_max from the
#      dense local matrix up to PA_DENSE_MAX unknowns, else a Lanczos Ritz ESTIMATE (column `estimate`);
#   2. vector amplification    ||exp(-h/2 F_1) M|| / ||M||, on the actual centre tensor M;
#      the envelope exp(h Lambda / 2) for comparison (an upper bound, NOT the growth);
#   3. perturbation test       at the middle site and the stage of largest operator amplification, a
#      random unit centre perturbation R (fixed seeds): its local amplification ||exp(-h/2 F_1) R||;
#      and end to end, psi + eps dpsi with dpsi = R in the mixed gauge (||dpsi|| = 1), through one
#      complete TDVP2 step (truncation PA_PERTURB_TRUNC), one BUG step (order 2, the heat basis setting
#      of paper/common/bug_options.jl) and
#      the exact propagator: ||step(psi + eps dpsi) - step(psi)|| / eps.
# Item 4 (h_max, step count, cost, rank vs nu and N at fixed target error) comes from `heat2d.jl`
# runs (Fig. 4c,d); the trajectory-wide observed A_max is in its steps.csv.
#
# ENV: PA_OUT (required) PA_BITS ("6,7,8") PA_NUS ("0.001,0.01,0.1,1") PA_LAMBDA_H
#      ("0.5,1,2,5,10,20,50,100,200,500") PA_TIMES ("0,0.05") PA_INIT (multiscale) PA_MAXDIM (128)
#      PA_TRUNC (1e-10) PA_KRYLOV (1e-12) PA_DENSE_MAX (1500) PA_LANCZOS (80) PA_SEEDS (3)
#      PA_EPS (1e-6) PA_PERTURB_TRUNC (1e-14) PA_PERTURB_MAXBITS (7)

include(joinpath(@__DIR__, "..", "..", "benchmarks", "QTTS", "common.jl"))
include(joinpath(@__DIR__, "..", "common", "records.jl"))
include(joinpath(@__DIR__, "..", "common", "bug_options.jl"))   # problem_variant(:heat)
include(joinpath(@__DIR__, "heat_problem.jl"))
using Printf, Random
import BondUpdateGalerkin.Baselines: _eff1, _eff2, _dense_expv
import BondUpdateGalerkin.QTTS: _env_left, _env_right, _unit_env, _qtt_rank
import BondUpdateGalerkin.BUG: _cut_divisor, _bug_root_link

float_list(name, default) = [parse(Float64, strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]
int_list(name, default) = [parse(Int, strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]

haskey(ENV, "PA_OUT") || error("set PA_OUT")
const OUTPUT_DIR = ENV["PA_OUT"]
const BITS_LIST = int_list("PA_BITS", "6,7,8")
const DIFFUSIVITIES = float_list("PA_NUS", "0.001,0.01,0.1,1")
const STIFFNESS_STEPS = float_list("PA_LAMBDA_H", "0.5,1,2,5,10,20,50,100,200,500")
const START_TIMES = float_list("PA_TIMES", "0,0.05")
const INITIAL_ID = get(ENV, "PA_INIT", "multiscale")
const MAXDIM = parse(Int, get(ENV, "PA_MAXDIM", "128"))
const TRUNCATION = parse(Float64, get(ENV, "PA_TRUNC", "1e-10"))
const KRYLOV_TOL = parse(Float64, get(ENV, "PA_KRYLOV", "1e-12"))
const DENSE_MAX = parse(Int, get(ENV, "PA_DENSE_MAX", "1500"))
const LANCZOS_STEPS = parse(Int, get(ENV, "PA_LANCZOS", "80"))
const SEED_COUNT = parse(Int, get(ENV, "PA_SEEDS", "3"))
const EPSILON = parse(Float64, get(ENV, "PA_EPS", "1e-6"))
const PERTURB_TRUNC = parse(Float64, get(ENV, "PA_PERTURB_TRUNC", "1e-14"))
const PERTURB_MAXBITS = parse(Int, get(ENV, "PA_PERTURB_MAXBITS", "7"))

"The largest eigenvalue of the Hermitian map `apply` on tensors shaped like `like`: (value, estimate?)."
function largest_eigenvalue(apply, like)
    dimension = length(like)
    if dimension <= DENSE_MAX
        matrix = zeros(ComplexF64, dimension, dimension)
        unit = zeros(ComplexF64, size(like))
        for column = 1:dimension
            unit[column] = 1
            matrix[:, column] = vec(apply(unit))
            unit[column] = 0
        end
        return eigmax(Hermitian((matrix + matrix') / 2)), false
    end
    # Lanczos with full reorthogonalisation from a fixed random start: a Ritz value (a lower bound)
    basis = Vector{Array{ComplexF64}}()
    start = randn(MersenneTwister(7), ComplexF64, size(like))
    push!(basis, start / norm(start))
    diagonal, offdiagonal = Float64[], Float64[]
    for iteration = 1:min(LANCZOS_STEPS, dimension)
        image = apply(basis[end])
        push!(diagonal, real(dot(basis[end], image)))
        for vector in basis, _ = 1:2
            image .-= dot(vector, image) .* vector
        end
        beta = norm(image)
        (beta < 1e-12 || iteration == min(LANCZOS_STEPS, dimension)) && break
        push!(offdiagonal, beta)
        push!(basis, image / beta)
    end
    tridiagonal = SymTridiagonal(diagonal, offdiagonal[1:(length(diagonal)-1)])
    return eigmax(tridiagonal), true
end

"Cores in the mixed gauge with the centre at `centre` (from right-canonical `cores`, centre 1)."
function move_centre(cores, centre)
    moved = [copy(core) for core in cores]
    for site = 1:(centre-1)
        left, physical, right = size(moved[site])
        factor = qr(reshape(moved[site], left * physical, right))
        isometry = Matrix(factor.Q)
        moved[site] = reshape(isometry, left, physical, size(isometry, 2))
        next_left, next_physical, next_right = size(moved[site+1])
        moved[site+1] = reshape(factor.R * reshape(moved[site+1], next_left, :), size(isometry, 2), next_physical, next_right)
    end
    return moved
end

"""
One diagnostic left-to-right TDVP2 half-sweep of `h/2` from `cores`; calls `stage(site, M, F_1)` before
every backward centre substep and returns the per-stage records it collects.
"""
function backward_stage_sweep(cores, flow, step_size, stage)
    C, _ = tt_compress(cores; tol = 0.0)                 # right-canonical, centre at site 1
    site_count = length(C)
    operator = first(flow_op(frozen_flow(flow, C, 0.0), C, 0.0))
    left_envs, right_envs = Vector{Any}(undef, site_count), Vector{Any}(undef, site_count)
    left_envs[1], right_envs[site_count] = _unit_env(), _unit_env()
    for site = site_count:-1:2
        right_envs[site-1] = _env_right(right_envs[site], C[site], operator[site], C[site])
    end
    half = step_size / 2
    cut_divisor = _cut_divisor(site_count, _bug_root_link(site_count) + 1)
    records = Any[]
    for site = 1:(site_count-1)
        theta = reshape(reshape(C[site], :, size(C[site], 3)) * reshape(C[site+1], size(C[site+1], 1), :),
                        size(C[site], 1), 2, 2, size(C[site+1], 3))
        two_site(z) = flow.pref .* _eff2(left_envs[site], operator[site], operator[site+1], right_envs[site+1], z)
        theta, _ = _dense_expv(two_site, theta, half; tol = KRYLOV_TOL)
        left_dim, _, _, right_dim = size(theta)
        factor = svd!(reshape(theta, 2left_dim, 2right_dim))
        rank = _qtt_rank(factor.S, TRUNCATION * norm(factor.S) / cut_divisor, MAXDIM)
        C[site] = reshape(factor.U[:, 1:rank], left_dim, 2, rank)
        centre = reshape(Diagonal(factor.S[1:rank]) * factor.Vt[1:rank, :], rank, 2, right_dim)
        left_envs[site+1] = _env_left(left_envs[site], C[site], operator[site], C[site])
        if site < site_count - 1
            one_site(z) = flow.pref .* _eff1(left_envs[site+1], operator[site+1], right_envs[site+1], z)
            push!(records, stage(site + 1, centre, one_site))
            centre, _ = _dense_expv(one_site, centre, -half; tol = KRYLOV_TOL)
            # The backward substep grows the centre by up to exp(Lambda h / 2); over the sweep's stages
            # that overflows (pf4amp 18368245: N = 64 / 128 died at Lambda h = 500, NaN in exp). The heat
            # flow is LINEAR and the left environments are built from isometries, so rescaling the centre
            # changes no recorded quantity (stage eigenvalues, vector-amplification ratios, relative
            # truncation) and keeps every later stage finite. A stage that overflows by itself ends the sweep.
            scale = norm(centre)
            (isfinite(scale) && scale > 0) || break
            centre ./= scale
        end
        C[site+1] = centre
    end
    return records
end

const STAGE_FIELDS = [:bits, :nu, :t0, :h, :lambda_h, :site, :local_dimension, :lambda_max, :estimate,
                      :operator_amplification, :vector_amplification, :envelope, :state_rank]
const PERTURB_FIELDS = [:bits, :nu, :t0, :h, :lambda_h, :site, :seed, :epsilon, :local_amplification,
                        :tdvp2_sensitivity, :bug_sensitivity, :exact_sensitivity, :operator_amplification]

mkpath(OUTPUT_DIR)
write_metadata(OUTPUT_DIR, Dict(
    "PA_BITS" => BITS_LIST, "PA_NUS" => DIFFUSIVITIES, "PA_LAMBDA_H" => STIFFNESS_STEPS, "PA_TIMES" => START_TIMES,
    "PA_INIT" => INITIAL_ID, "PA_MAXDIM" => MAXDIM, "PA_TRUNC" => TRUNCATION, "PA_KRYLOV" => KRYLOV_TOL,
    "PA_DENSE_MAX" => DENSE_MAX, "PA_SEEDS" => SEED_COUNT, "PA_EPS" => EPSILON, "PA_PERTURB_TRUNC" => PERTURB_TRUNC,
))
stage_table = CsvTable(joinpath(OUTPUT_DIR, "stages.csv"), STAGE_FIELDS)
perturb_table = CsvTable(joinpath(OUTPUT_DIR, "perturbation.csv"), PERTURB_FIELDS)

for bits in BITS_LIST
    problem = heat_problem(bits; initial_id = INITIAL_ID)
    for nu in DIFFUSIVITIES, start_time in START_TIMES
        stiffness = heat_stiffness(problem, nu)
        field = exact_field(problem, nu, start_time)
        cores = grid_to_qtt(vec(field), problem.grid; tol = 1e-10)
        flow = heat_flow(problem, nu)
        for lambda_h in STIFFNESS_STEPS
            step_size = lambda_h / stiffness
            stage_records = backward_stage_sweep(cores, flow, step_size, function (site, centre, one_site)
                lambda_max, estimate = largest_eigenvalue(z -> -one_site(z), centre)
                backward, _ = _dense_expv(one_site, centre, -step_size / 2; tol = KRYLOV_TOL)
                return (site = site, dimension = length(centre), lambda_max = lambda_max, estimate = estimate,
                        operator = exp(step_size / 2 * lambda_max), vector = norm(backward) / norm(centre),
                        rank = size(centre, 1), centre = copy(centre), one_site = one_site)
            end)
            for record in stage_records
                write_row(stage_table, Dict{Symbol,Any}(
                    :bits => bits, :nu => nu, :t0 => start_time, :h => step_size, :lambda_h => lambda_h,
                    :site => record.site, :local_dimension => record.dimension, :lambda_max => record.lambda_max,
                    :estimate => record.estimate, :operator_amplification => record.operator,
                    :vector_amplification => record.vector, :envelope => exp(lambda_h / 2), :state_rank => record.rank,
                ))
            end
            worst = argmax([record.operator for record in stage_records])
            @printf("STAGES N=%d nu=%g t0=%g Lambda h=%g: max operator amp %.3e (site %d), max vector amp %.3e, envelope %.3e\n",
                    2^bits, nu, start_time, lambda_h, stage_records[worst].operator, stage_records[worst].site,
                    maximum(record.vector for record in stage_records), exp(lambda_h / 2))
            bits <= PERTURB_MAXBITS || continue
            # ── the perturbation test at two representative stages ──
            right_canonical, _ = tt_compress(cores; tol = 0.0)
            for record in unique(r -> r.site, [stage_records[worst], stage_records[cld(length(stage_records), 2)]]), seed = 1:SEED_COUNT
                perturbation = randn(MersenneTwister(seed), ComplexF64, size(record.centre))
                perturbation ./= norm(perturbation)
                local_image, _ = _dense_expv(record.one_site, perturbation, -step_size / 2; tol = KRYLOV_TOL)
                # dpsi: the unit perturbation of the centre core in the mixed gauge of the START state
                site = record.site
                mixed = move_centre(right_canonical, site)
                size(mixed[site]) == size(perturbation) || (perturbation = randn(MersenneTwister(seed), ComplexF64, size(mixed[site])); perturbation ./= norm(perturbation))
                perturbed = [copy(core) for core in mixed]
                perturbed[site] = mixed[site] .+ EPSILON .* perturbation
                direction = [copy(core) for core in mixed]
                direction[site] = perturbation
                difference(stepper) = begin
                    base, moved = qtt_mps(mixed; center = site), qtt_mps(perturbed; center = site)
                    stepper(base); stepper(moved)
                    norm(qtt_values(qtt_cores(moved), problem.grid) - qtt_values(qtt_cores(base), problem.grid)) / EPSILON
                end
                # A step that overflows (TDVP2's backward stages at large Lambda h) is a measured outcome,
                # recorded as Inf, not a reason to lose the rest of the scan.
                sensitivity(stepper) = something(first(guarded(() -> difference(stepper))), Inf)
                tdvp2 = sensitivity(psi -> qtt_tdvp2_step!(psi, flow, 0.0, step_size; maxdim = 4MAXDIM, tol_trunc = PERTURB_TRUNC, tol_krylov = KRYLOV_TOL))
                bug = sensitivity(psi -> qtt_bug_step!(psi, flow, 0.0, step_size; order = 2, root = :exp, maxdim = 4MAXDIM, tol_basis = 1e-10, tol_trunc = PERTURB_TRUNC,
                                                          # the heat setting (K = 0) with Arnoldi (USER 12-03)
                                                          bug_variant(problem_variant(:heat); krylov_mode = :arnoldi)...))
                direction_field = qtt_values(direction, problem.grid)
                exact = norm(exact_propagate(problem, nu, step_size, direction_field)) / norm(direction_field)
                write_row(perturb_table, Dict{Symbol,Any}(
                    :bits => bits, :nu => nu, :t0 => start_time, :h => step_size, :lambda_h => lambda_h, :site => site,
                    :seed => seed, :epsilon => EPSILON, :local_amplification => norm(local_image),
                    :tdvp2_sensitivity => tdvp2, :bug_sensitivity => bug, :exact_sensitivity => exact,
                    :operator_amplification => record.operator,
                ))
            end
        end
    end
end
println("HEAT-AMPLIFICATION-DONE")
