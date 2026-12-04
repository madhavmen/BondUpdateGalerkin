# Paper driver, Figure 5 (classical side, §5.3): full-grid solvers of the SAME semidiscrete 2D heat
# problem as paper/qtts/heat2d.jl (same grid, start field, observation times and reference), so
# every error compares time integration only.
#
#   u' = A u, A = nu (L_x (x) I + I (x) L_y), periodic three-point Laplacian, M = N^2 unknowns,
#   vec ordering ix + N iy (x fastest), real Float64 state.
#
# Methods (PC_METHODS), each one rational stability function R(hA) applied per step:
#   exact_fft     the exact multiplier exp(t lambda_kl) applied once per requested time to the initial
#                 FFT (no time stepping; the strongest baseline and an independent reference check)
#   cn_fft        Crank-Nicolson, Fourier multiplier (1 + z/2)/(1 - z/2), z = h lambda_kl, stepped
#   cn_sparse     CN with the sparse LU of (I - hA/2) factorised once per h, then repeated solves
#   cn_cg         CN by preconditioned conjugate gradients (Jacobi; I - hA/2 is SPD), relative
#                 residual PC_CG_TOL, warm-started from the previous step
#   cn_dense      CN with the dense LU of (I - hA/2); small grids only (M <= PC_DENSE_MAX)
#   be_sparse     backward Euler, sparse LU of (I - hA) (L-stable, order 1)
#   radau5_sparse Radau IIA, three stages (L-stable, order 5): R(z) = (1 + 2z/5 + z^2/20) /
#                 (1 - 3z/5 + 3z^2/20 - z^3/60) in partial fractions, one real and one complex sparse
#                 LU (for a linear autonomous system this IS the stage solve)
# Timings: setup (plans, factorisations, preconditioners) separately from stepping; each method is
#   run once untimed first (compilation); BLAS and FFTW on one thread (PC_THREADS) for the serial
#   comparison. Memory: bytes of the arrays and factors the method keeps (dense matrix, L+U nonzeros,
#   FFT buffers), recorded as `peak_memory_bytes`; infeasible dense points are recorded as failures
#   with reason "memory", never extrapolated.
# Output (PC_OUT): runs.csv (§8), snapshots.csv, metadata.txt.
# ENV: PC_OUT PC_BITS ("6,7,8") PC_NUS ("1e-2") PC_INIT (multiscale) PC_T (1) PC_OBS (0.25)
#      PC_METHODS (all) PC_HS ("0.25,0.125,0.0625") PC_CG_TOL (1e-12) PC_DENSE_MAX (4096)
#      PC_THREADS (1). Needs FFTW: JULIA_LOAD_PATH="@:<paperenv>:@stdlib".

using LinearAlgebra, SparseArrays, Printf, FFTW
include(joinpath(@__DIR__, "..", "common", "records.jl"))

float_list(name, default) = [parse(Float64, strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]
int_list(name, default) = [parse(Int, strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]
string_list(name, default) = [String(strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]

haskey(ENV, "PC_OUT") || error("set PC_OUT")
const OUTPUT_DIR = ENV["PC_OUT"]
const BITS_LIST = int_list("PC_BITS", "6,7,8")
const DIFFUSIVITIES = float_list("PC_NUS", "1e-2")
const INITIAL_ID = get(ENV, "PC_INIT", "multiscale")
const FINAL_TIME = parse(Float64, get(ENV, "PC_T", "1"))
const OBSERVATION_INTERVAL = parse(Float64, get(ENV, "PC_OBS", "0.25"))
const METHODS = string_list("PC_METHODS", "exact_fft,cn_fft,cn_sparse,cn_cg,cn_dense,be_sparse,radau5_sparse")
const STEP_SIZES = float_list("PC_HS", "0.25,0.125,0.0625")
const CG_TOL = parse(Float64, get(ENV, "PC_CG_TOL", "1e-12"))
const DENSE_MAX = parse(Int, get(ENV, "PC_DENSE_MAX", "4096"))
const SOLVER_THREADS = parse(Int, get(ENV, "PC_THREADS", "1"))
BLAS.set_num_threads(SOLVER_THREADS)
FFTW.set_num_threads(SOLVER_THREADS)

# the start field of paper/qtts/heat2d.jl (kept identical; PH_INIT / PC_INIT name the same functions)
function initial_field(x, y)
    INITIAL_ID == "multiscale" && return exp(-((x - 0.3)^2 + (y + 0.2)^2) / 0.01) +
           0.7 * exp(-((x + 0.4)^2 + (y - 0.35)^2) / 0.002) +
           0.5 * exp(-(sqrt(x^2 + y^2) - 0.5)^2 / 0.003) +
           0.3 * cos(40pi * x) * cos(24pi * y) * exp(-(x^2 + y^2) / 0.05)
    INITIAL_ID == "localized" && return exp(-((x - 0.25)^2 + (y - 0.1)^2) / 0.0008) +
           0.25 * (1 + tanh((0.15 - abs(x + 0.3)) / 0.01)) * (1 + tanh((0.15 - abs(y + 0.3)) / 0.01))
    INITIAL_ID == "mode" && return cos(3pi * x) * cos(2pi * y)
    error("unknown PC_INIT $INITIAL_ID")
end

"Sparse periodic three-point second difference of one axis."
function sparse_periodic_laplacian(points, spacing)
    rows, columns, values = Int[], Int[], Float64[]
    for index = 1:points, (offset, weight) in ((0, -2.0), (1, 1.0), (-1, 1.0))
        push!(rows, index); push!(columns, mod1(index + offset, points)); push!(values, weight / spacing^2)
    end
    return sparse(rows, columns, values, points, points)
end

"The grid problem: points per axis, spacing, start samples, sparse generator, Fourier symbol."
function classical_problem(bits, nu)
    points = 2^bits
    spacing = 2.0 / points
    coordinates = [-1.0 + index * spacing for index = 0:(points-1)]
    start = [initial_field(x, y) for x in coordinates, y in coordinates]
    axis = sparse_periodic_laplacian(points, spacing)
    identity_axis = sparse(1.0I, points, points)
    generator = nu * (kron(identity_axis, axis) + kron(axis, identity_axis))
    # Fourier symbol of the same stencil: -(4/dx^2) sin^2(pi k / N) per axis (§5.1)
    axis_symbol = [-(4 / spacing^2) * sin(pi * k / points)^2 for k = 0:(points-1)]
    symbol = nu .* (axis_symbol .+ transpose(axis_symbol))
    axis_eigen = eigen(Symmetric(Matrix(axis)))
    return (bits = bits, points = points, spacing = spacing, start = start, generator = generator,
            symbol = symbol, axis_eigen = axis_eigen, nu = nu, cell = spacing^2)
end

"The reference of paper/qtts/heat2d.jl: per-axis eigendecomposition of the dense 1D Laplacian."
function reference_field(problem, time)
    vectors, values = problem.axis_eigen.vectors, problem.axis_eigen.values
    propagator = vectors * Diagonal(exp.(time * problem.nu .* values)) * vectors'
    return propagator * problem.start * transpose(propagator)
end

const RADAU5_NUMERATOR = (1.0, 2 / 5, 1 / 20)                  # P(z) coefficients, ascending
const RADAU5_DENOMINATOR = (1.0, -3 / 5, 3 / 20, -1 / 60)      # Q(z)
"Poles p_i of Q and residues r_i = P(p_i) / Q'(p_i): R(z) = sum_i r_i / (z - p_i)."
function radau5_partial_fractions()
    companion_roots = roots_cubic(RADAU5_DENOMINATOR)
    evaluate(coefficients, z) = sum(coefficient * z^(power - 1) for (power, coefficient) in enumerate(coefficients))
    derivative(z) = RADAU5_DENOMINATOR[2] + 2 * RADAU5_DENOMINATOR[3] * z + 3 * RADAU5_DENOMINATOR[4] * z^2
    return [(pole, evaluate(RADAU5_NUMERATOR, pole) / derivative(pole)) for pole in companion_roots]
end
"Roots of c0 + c1 z + c2 z^2 + c3 z^3 (companion eigenvalues)."
roots_cubic(coefficients) = eigvals(ComplexF64[0 0 -coefficients[1]/coefficients[4]; 1 0 -coefficients[2]/coefficients[4]; 0 1 -coefficients[3]/coefficients[4]])
radau5_stability(z) = (1 + 2z / 5 + z^2 / 20) / (1 - 3z / 5 + 3z^2 / 20 - z^3 / 60)

"Bytes a sparse LU keeps (L and U values and indices)."
lu_bytes(factor) = (nnz(factor.L) + nnz(factor.U)) * (sizeof(eltype(factor.L)) + sizeof(Int))

"Jacobi-preconditioned CG for an SPD sparse matrix; returns (solution, iterations)."
function preconditioned_cg!(solution, matrix, right_side, inverse_diagonal, tolerance)
    residual = right_side - matrix * solution
    preconditioned = inverse_diagonal .* residual
    direction = copy(preconditioned)
    product_old = dot(residual, preconditioned)
    target = tolerance * norm(right_side)
    iterations = 0
    while norm(residual) > target && iterations < 10 * length(right_side)
        image = matrix * direction
        step_length = product_old / dot(direction, image)
        solution .+= step_length .* direction
        residual .-= step_length .* image
        preconditioned .= inverse_diagonal .* residual
        product_new = dot(residual, preconditioned)
        direction .= preconditioned .+ (product_new / product_old) .* direction
        product_old = product_new
        iterations += 1
    end
    return solution, iterations
end

"""
Set up one method at step `step_size`: returns `(advance!, setup_seconds, memory_bytes)` where
`advance!(state, steps)` advances a real grid matrix by `steps` steps in place.
"""
function setup_method(method, problem, step_size)
    unknowns = problem.points^2
    generator = problem.generator
    identity_full = sparse(1.0I, unknowns, unknowns)
    if method in ("cn_fft", "exact_fft")
        buffer = zeros(ComplexF64, problem.points, problem.points)
        seconds = @elapsed begin
            plan = plan_fft!(buffer; flags = FFTW.MEASURE)
            inverse = plan_ifft!(buffer; flags = FFTW.MEASURE)
        end
        if method == "exact_fft"
            # `advance!(state, time)`: the exact multiplier from the START to `time`, no stepping
            start_spectrum = plan * complex(problem.start)
            advance! = function (state, time)
                buffer .= start_spectrum .* exp.(time .* problem.symbol)
                inverse * buffer
                state .= real.(buffer)
            end
            return advance!, seconds, 3 * sizeof(buffer)
        end
        # CN in Fourier space: n steps are the multiplier's n-th power, applied at once
        multiplier = (1 .+ step_size .* problem.symbol ./ 2) ./ (1 .- step_size .* problem.symbol ./ 2)
        advance! = function (state, steps)
            buffer .= state
            plan * buffer
            buffer .*= multiplier .^ steps
            inverse * buffer
            state .= real.(buffer)
        end
        return advance!, seconds, 2 * sizeof(buffer)
    elseif method == "cn_sparse" || method == "be_sparse"
        theta = method == "cn_sparse" ? 0.5 : 1.0
        seconds = @elapsed factor = lu(identity_full - theta * step_size * generator)
        explicit = identity_full + (1 - theta) * step_size * generator
        work = zeros(unknowns)
        advance! = function (state, steps)
            vector = vec(state)
            for _ = 1:steps
                mul!(work, explicit, vector)
                vector .= factor \ work
            end
        end
        return advance!, seconds, lu_bytes(factor) + nnz(explicit) * 16
    elseif method == "cn_cg"
        implicit = identity_full - 0.5 * step_size * generator
        explicit = identity_full + 0.5 * step_size * generator
        seconds = @elapsed inverse_diagonal = 1 ./ Vector(diag(implicit))
        work = zeros(unknowns)
        iteration_count = Ref(0)
        advance! = function (state, steps)
            vector = vec(state)
            for _ = 1:steps
                mul!(work, explicit, vector)
                _, iterations = preconditioned_cg!(vector, implicit, work, inverse_diagonal, CG_TOL)
                iteration_count[] += iterations
            end
        end
        return advance!, seconds, (nnz(implicit) + nnz(explicit)) * 16 + 5 * unknowns * 8
    elseif method == "cn_dense"
        unknowns <= DENSE_MAX || throw(ErrorException("memory: dense CN needs $(unknowns^2 * 8) bytes for M = $unknowns"))
        # Exactly two dense M x M matrices live at once (USER 12-04: measure dense CN at N = 128 / 256, where one
        # matrix is 2 / 34 GB): the explicit matrix reuses the generator's storage and the LU overwrites the
        # implicit one. The arithmetic is the same as lu(I - (h/2) A) and I + (h/2) A, element for element.
        GC.gc()   # the previous step size's two matrices must be gone before these are allocated
        explicit = Matrix(generator)
        seconds = @elapsed begin
            explicit .*= 0.5 * step_size                  # (h/2) A
            implicit = -explicit                          # -(h/2) A
            for index in 1:unknowns
                implicit[index, index] += 1               # I - (h/2) A
            end
            factor = lu!(implicit)
        end
        for index in 1:unknowns
            explicit[index, index] += 1                   # I + (h/2) A
        end
        work = zeros(unknowns)
        advance! = function (state, steps)
            vector = vec(state)
            for _ = 1:steps
                mul!(work, explicit, vector)
                ldiv!(vector, factor, work)
            end
        end
        return advance!, seconds, 2 * unknowns^2 * 8
    elseif method == "radau5_sparse"
        fractions = radau5_partial_fractions()
        real_pole = argmin(term -> abs(imag(term[1])), fractions)
        complex_pole = first(term for term in fractions if imag(term[1]) > 1e-12)
        seconds = @elapsed begin
            real_factor = lu(step_size * generator - real(real_pole[1]) * identity_full)
            complex_factor = lu(complex(step_size * generator) - complex_pole[1] * identity_full)
        end
        advance! = function (state, steps)
            vector = vec(state)
            for _ = 1:steps
                vector .= real(real_pole[2]) .* (real_factor \ vector) .+ 2 .* real.(complex_pole[2] .* (complex_factor \ complex(vector)))
            end
        end
        return advance!, seconds, lu_bytes(real_factor) + lu_bytes(complex_factor)
    end
    error("unknown method $method")
end

method_order(method) = method == "be_sparse" ? 1 : method == "radau5_sparse" ? 5 : method == "exact_fft" ? 0 : 2

"""
Run one method over the observation times; `exact_fft` jumps straight to each time from the start.
Returns the summary and writes snapshot rows.
"""
function run_method(table, run_id, method, problem, step_size, references)
    advance!, setup_seconds, memory_bytes = setup_method(method, problem, step_size)
    state = copy(problem.start)
    wall, error_max, error_final, steps_done = 0.0, 0.0, NaN, 0
    previous_time = 0.0
    for (time, reference) in references
        if method == "exact_fft"
            wall += @elapsed advance!(state, time)   # exact multiplier from the start, independent of h
        else
            steps = round(Int, (time - previous_time) / step_size)
            wall += @elapsed advance!(state, steps)
            steps_done += steps
        end
        previous_time = time
        error_u = norm(state - reference) / norm(reference)
        error_max, error_final = max(error_max, error_u), error_u
        table === nothing || write_row(table, Dict{Symbol,Any}(
            :run_id => run_id, :time => time, :error_u => error_u,
            :mass => problem.cell * sum(state), :l2 => sqrt(problem.cell) * norm(state),
            :minimum => minimum(state),
        ))
    end
    return (wall = wall, setup = setup_seconds, memory = memory_bytes, error_max = error_max,
            error_final = error_final, steps = steps_done)
end

mkpath(OUTPUT_DIR)
write_metadata(OUTPUT_DIR, Dict(
    "PC_BITS" => BITS_LIST, "PC_NUS" => DIFFUSIVITIES, "PC_INIT" => INITIAL_ID, "PC_T" => FINAL_TIME,
    "PC_OBS" => OBSERVATION_INTERVAL, "PC_METHODS" => METHODS, "PC_HS" => STEP_SIZES,
    "PC_CG_TOL" => CG_TOL, "PC_DENSE_MAX" => DENSE_MAX, "PC_THREADS" => SOLVER_THREADS,
))
runs = run_table(OUTPUT_DIR)
snapshots = CsvTable(joinpath(OUTPUT_DIR, "snapshots.csv"), [:run_id, :time, :error_u, :mass, :l2, :minimum])
# the stability functions against their definitions at sample points (a wiring check, not a result)
@assert abs(radau5_stability(-0.7) - sum(residue / (-0.7 - pole) for (pole, residue) in radau5_partial_fractions())) < 1e-12
observation_times = collect(OBSERVATION_INTERVAL:OBSERVATION_INTERVAL:(FINAL_TIME+1e-12))
for bits in BITS_LIST, nu in DIFFUSIVITIES
    problem = classical_problem(bits, nu)
    references = [(time, reference_field(problem, time)) for time in observation_times]
    for method in METHODS, step_size in (method == "exact_fft" ? STEP_SIZES[1:1] : STEP_SIZES)
        configuration = (bits, nu, INITIAL_ID, FINAL_TIME, CG_TOL, SOLVER_THREADS)
        run_id = run_identifier("heat2d_classical", method, method_order(method), step_size, configuration, 0)
        warm, _ = guarded(() -> run_method(nothing, run_id, method, classical_problem(min(bits, 5), nu), step_size, [(observation_times[1], reference_field(classical_problem(min(bits, 5), nu), observation_times[1]))]))
        summary, failure = guarded(() -> run_method(snapshots, run_id, method, problem, step_size, references))
        row = merge(provenance(), Dict{Symbol,Any}(
            :run_id => run_id, :model => "heat2d", :method => method, :order => method_order(method),
            :symmetry => "none", :N_x => problem.points, :N_y => problem.points, :T => FINAL_TIME,
            :h => method == "exact_fft" ? nothing : step_size, :nu => nu, :initial_state_id => INITIAL_ID,
            :root_tol => method == "cn_cg" ? CG_TOL : nothing,
            :reference_id => "fourier_axis_eigen_$(INITIAL_ID)_N$(problem.points)",
            :completed => failure == "", :failure_reason => failure, :error_metric => "E_u",
            :threads => SOLVER_THREADS,
        ))
        if summary !== nothing
            row[:error_final], row[:error_max] = summary.error_final, summary.error_max
            row[:wall_seconds], row[:setup_seconds] = summary.wall, summary.setup
            row[:peak_memory_bytes], row[:n_steps] = summary.memory, summary.steps
        end
        write_row(runs, row)
        @printf("ARM %s N=%d nu=%g h=%g completed=%s err=%s wall=%s setup=%s\n", method, problem.points, nu, step_size, failure == "",
                summary === nothing ? "-" : @sprintf("%.3e", summary.error_final),
                summary === nothing ? failure : @sprintf("%.3f", summary.wall),
                summary === nothing ? "-" : @sprintf("%.3f", summary.setup))
    end
end
println("PAPER-HEAT-CLASSICAL-DONE")
