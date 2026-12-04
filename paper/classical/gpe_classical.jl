# Full-grid integrators of the (damped) Gross-Pitaevskii equation on the SAME semidiscrete system as
# the QTT runs (plan §6.5): the periodic FD Laplacian of `gp_model`, the grid of `qtt_grid`, the vec
# ordering ix + 1 + Nx iy of `gp_sparse_linear` (benchmarks/QTTS/common.jl, included by the caller):
#
#   d_t u = F(t, u) = s (H_lin(t) u + g |u|^2 u),   s = -i - gamma,
#   H_lin(t) = -Delta_h / 2 + W(t),  W = V_pad(t) - mu  (no trap, no rotation in the paper's tests).
#
# split_step  Strang splitting N(h/2) K(h) N(h/2), both factors exact: K multiplies the 2D FFT by
#             exp(s h kappa_kl), kappa the symbol of -Delta_h / 2 (the FD symbol, not k^2, so the
#             semidiscrete equation is unchanged); N solves the pointwise ODE d_t u = s (g|u|^2 + W) u
#             exactly with W frozen at t_n + h/2: n = |u|^2 obeys dn/dt = -2 gamma (W + g n) n, so
#             n(t) = W n0 e^{-2 gamma W t} / (W + g n0 (1 - e^{-2 gamma W t})) and
#             u(t) = u0 (n/n0)^{(1 + i/gamma)/2}; gamma = 0 is u0 exp(-i (W + g n0) t). Order 2.
# cn_newton   the trapezoidal rule u_{n+1} = u_n + h/2 (F(t_n, u_n) + F(t_{n+1}, u_{n+1})), Newton on the
#             doubled real system, Jacobian of F: s (H_lin + 2 g diag|u|^2) du + s g diag(u^2) conj(du)
#             (the conjugate term included), one sparse LU per Newton iteration (the Jacobian changes
#             with u, so it cannot be factored once); stop at ||residual|| <= newton_tol ||u||. Order 2.
# cn_newton_dense   the same Newton with a DENSE direct solve of the doubled Jacobian (§6.5 "a small
#             dense direct Jacobian solve"); refused above `dense_max` unknowns (a memory failure).
# cn_newton_gmres   the same trapezoidal rule, matrix-free Newton-GMRES (§6.5 "scalable sparse /
#             matrix-free Newton-GMRES with suitable preconditioner"): the Jacobian action on the
#             doubled real vector, right-preconditioned by the exact inverse of the kinetic part
#             (I - h/2 s K)^-1 (one FFT pair), restarted GMRES to `gmres_tol` relative; the linear
#             and nonlinear iterations are counted.
# split_step4 the fourth-order Yoshida triple-jump composition of the Strang step (weights w1, w0, w1,
#             w1 = 1/(2 - 2^(1/3)), w0 = 1 - 2 w1; a negative middle substep, valid for these exact
#             substeps when gamma = 0; with gamma > 0 the backward substep amplifies the damped modes
#             by exp(gamma |w0| h lambda), recorded, not hidden). A high-order classical competitor.

using FFTW, SparseArrays, LinearAlgebra

"Symbol of -Delta_h/2 of the periodic three-point stencil on an `nx x ny` grid (matrix, FFT layout)."
function kinetic_symbol(grid)
    points_x, points_y = 2^grid.nx, 2^grid.ny
    axis_x = [(2 / grid.dx^2) * sin(pi * k / points_x)^2 for k = 0:(points_x-1)]
    axis_y = [(2 / grid.dy^2) * sin(pi * k / points_y)^2 for k = 0:(points_y-1)]
    return axis_x .+ transpose(axis_y)
end

# `pointwise_potential` (W = V_pad - mu on the grid) lives in paper/qtts/gpe_diagnostics.jl, which the
# caller includes first.

"Exact solution of d_t u = (-i - gamma)(g|u|^2 + W) u over `duration`, pointwise, in place."
function nonlinear_substep!(field, potential, coupling, gamma, duration)
    @inbounds for index in eachindex(field)
        value, shift = field[index], potential[index]
        density = abs2(value)
        if gamma == 0 || density == 0
            field[index] = value * cis(-(shift + coupling * density) * duration)
            continue
        end
        decay = 2 * gamma * duration
        new_density = shift == 0 ? density / (1 + decay * coupling * density) :
                      shift * density * exp(-decay * shift) / (shift + coupling * density * (1 - exp(-decay * shift)))
        ratio = new_density / density
        field[index] = value * sqrt(ratio) * cis(log(ratio) / (2 * gamma))
    end
    return field
end

"""
    split_step_integrator(model; order = 2) -> (advance!, setup_seconds, memory_bytes)

`advance!(field, start_time, step_size, steps)`: Strang split steps of the model (`order = 2`) or
their Yoshida triple jump (`order = 4`), in place.
"""
function split_step_integrator(model; order::Int = 2)
    order in (2, 4) || error("split_step order must be 2 or 4")
    pref = -1im - model.gamma
    buffer = zeros(ComplexF64, 2^model.grid.nx, 2^model.grid.ny)
    seconds = @elapsed begin
        forward = plan_fft!(buffer; flags = FFTW.MEASURE)
        backward = plan_ifft!(buffer; flags = FFTW.MEASURE)
        symbol = kinetic_symbol(model.grid)
    end
    static_potential = model.paddle === nothing ? pointwise_potential(model, 0.0) : nothing
    multipliers = Dict{Float64,Matrix{ComplexF64}}()
    "One Strang step of size `size` from `time` (W frozen at its midpoint)."
    function strang!(field, time, size)
        multiplier = get!(() -> exp.(pref * size .* symbol), multipliers, size)
        potential = something(static_potential, pointwise_potential(model, time + size / 2))
        nonlinear_substep!(field, potential, model.g, model.gamma, size / 2)
        buffer .= field
        forward * buffer
        buffer .*= multiplier
        backward * buffer
        field .= buffer
        nonlinear_substep!(field, potential, model.g, model.gamma, size / 2)
        return field
    end
    advance! = function (field, start_time, step_size, steps)
        for step = 1:steps
            time = start_time + (step - 1) * step_size
            if order == 4
                outer = 1 / (2 - 2^(1 / 3))
                inner = 1 - 2outer
                strang!(field, time, outer * step_size)
                strang!(field, time + outer * step_size, inner * step_size)
                strang!(field, time + (outer + inner) * step_size, outer * step_size)
            else
                strang!(field, time, step_size)
            end
        end
        return (newton = 0, solves = 0)
    end
    return advance!, seconds, 3 * sizeof(buffer)
end

"The real 2M x 2M matrix of the real-linear map du -> A du + B conj(du) (A, B complex sparse)."
function doubled_real(linear_part::SparseMatrixCSC, conjugate_part::SparseMatrixCSC)
    return [real(linear_part)+real(conjugate_part) -imag(linear_part)+imag(conjugate_part)
            imag(linear_part)+imag(conjugate_part) real(linear_part)-real(conjugate_part)]
end

"""
    gmres_solve(apply, right_hand_side, preconditioner; tol, restart = 60, max_cycles = 20) -> (x, iterations)

Restarted right-preconditioned GMRES (modified Gram-Schmidt, Givens rotations) for `apply(x) = b`
on real vectors; stops when the residual is within `tol ||b||`.
"""
function gmres_solve(apply, right_hand_side::Vector{Float64}, preconditioner; tol::Real, restart::Int = 60, max_cycles::Int = 20)
    solution = zeros(length(right_hand_side))
    target = tol * norm(right_hand_side)
    iterations = 0
    for _ = 1:max_cycles
        residual = right_hand_side .- apply(solution)
        beta = norm(residual)
        beta <= target && return solution, iterations
        basis = [residual ./ beta]
        hessenberg = zeros(restart + 1, restart)
        cosines, sines = zeros(restart), zeros(restart)
        projected = zeros(restart + 1)
        projected[1] = beta
        columns = 0
        for column = 1:restart
            columns = column
            iterations += 1
            candidate = apply(preconditioner(basis[column]))
            for row = 1:column
                hessenberg[row, column] = dot(basis[row], candidate)
                candidate .-= hessenberg[row, column] .* basis[row]
            end
            hessenberg[column+1, column] = norm(candidate)
            push!(basis, candidate ./ max(hessenberg[column+1, column], eps()))
            for row = 1:(column-1)
                upper, lower = hessenberg[row, column], hessenberg[row+1, column]
                hessenberg[row, column] = cosines[row] * upper + sines[row] * lower
                hessenberg[row+1, column] = -sines[row] * upper + cosines[row] * lower
            end
            radius = hypot(hessenberg[column, column], hessenberg[column+1, column])
            cosines[column], sines[column] = hessenberg[column, column] / radius, hessenberg[column+1, column] / radius
            hessenberg[column, column], hessenberg[column+1, column] = radius, 0.0
            projected[column+1] = -sines[column] * projected[column]
            projected[column] = cosines[column] * projected[column]
            abs(projected[column+1]) <= target && break
        end
        coefficients = UpperTriangular(hessenberg[1:columns, 1:columns]) \ projected[1:columns]
        solution .+= preconditioner(sum(coefficients[index] .* basis[index] for index = 1:columns))
    end
    return solution, iterations
end

"""
    cn_newton_integrator(model; solver = :sparse_lu, newton_tol = 1e-12, max_newton = 30,
                         gmres_tol = 1e-10, dense_max = 4096) -> (advance!, setup, memory)

`advance!(field, start_time, step_size, steps)`: trapezoidal steps solved by Newton on the doubled
real system, the Jacobian `I - h/2 [s (H_lin + 2g|u|^2) du + s g u^2 conj(du)]` solved per iteration by
`solver`: `:sparse_lu` (a fresh sparse LU), `:dense` (a dense LU; refused above `dense_max` unknowns,
recorded as a memory failure), `:gmres` (matrix-free, right-preconditioned by the exact kinetic
inverse through one FFT pair). Returns the Newton and the linear iteration counts so far.
"""
function cn_newton_integrator(model; solver::Symbol = :sparse_lu, newton_tol = 1e-12, max_newton = 30,
                              gmres_tol = 1e-10, dense_max = 4096)
    solver in (:sparse_lu, :dense, :gmres) || error("unknown CN Newton solver $solver")
    pref = -1im - model.gamma
    points_x, points_y = 2^model.grid.nx, 2^model.grid.ny
    unknowns = points_x * points_y
    solver === :dense && unknowns > dense_max &&
        error("memory: dense Newton CN needs $(8 * (2unknowns)^2) bytes for M = $unknowns (dense_max $dense_max)")
    static_operator = model.paddle === nothing ? gp_sparse_linear(model, 0.0) : nothing
    operator_at(time) = something(static_operator, gp_sparse_linear(model, time))
    vector_field(time, vector) = pref .* (operator_at(time) * vector .+ model.g .* abs2.(vector) .* vector)
    identity_real = sparse(1.0I, 2unknowns, 2unknowns)
    newton_total, linear_total = Ref(0), Ref(0)
    split_parts(vector) = vcat(real(vector), imag(vector))
    join_parts(real_vector) = complex.(real_vector[1:unknowns], real_vector[(unknowns+1):end])
    # the kinetic preconditioner (I - h/2 s K)^-1 on complex fields, K the FD symbol of -Delta_h/2
    symbol = solver === :gmres ? kinetic_symbol(model.grid) : nothing
    buffer = zeros(ComplexF64, points_x, points_y)
    forward = solver === :gmres ? plan_fft!(buffer; flags = FFTW.MEASURE) : nothing
    backward = solver === :gmres ? plan_ifft!(buffer; flags = FFTW.MEASURE) : nothing
    function newton_correction(residual, iterate, next_operator, step_size)
        if solver === :gmres
            density, square = abs2.(iterate), iterate .^ 2
            function jacobian_action(real_vector)
                change = join_parts(real_vector)
                image = change .- (step_size / 2) .* pref .*
                                  (next_operator * change .+ 2 * model.g .* density .* change .+ model.g .* square .* conj.(change))
                return split_parts(image)
            end
            inverse_kinetic = 1 ./ (1 .- (step_size / 2) .* pref .* symbol)
            function precondition(real_vector)
                buffer .= reshape(join_parts(real_vector), points_x, points_y)
                forward * buffer
                buffer .*= inverse_kinetic
                backward * buffer
                return split_parts(vec(buffer))
            end
            correction, iterations = gmres_solve(jacobian_action, split_parts(residual), precondition; tol = gmres_tol)
            linear_total[] += iterations
            return join_parts(correction)
        end
        linear_part = pref .* (next_operator .+ spdiagm(0 => 2 * model.g .* abs2.(iterate)))
        conjugate_part = spdiagm(0 => pref * model.g .* iterate .^ 2)
        jacobian = identity_real .- (step_size / 2) .* doubled_real(linear_part, conjugate_part)
        linear_total[] += 1
        correction = solver === :dense ? lu(Matrix(jacobian)) \ split_parts(residual) : lu(jacobian) \ split_parts(residual)
        return join_parts(correction)
    end
    advance! = function (field, start_time, step_size, steps)
        vector = vec(field)
        for step = 1:steps
            now, next = start_time + (step - 1) * step_size, start_time + step * step_size
            explicit = vector .+ (step_size / 2) .* vector_field(now, vector)
            next_operator = operator_at(next)
            iterate = copy(vector)
            converged = false
            for _ = 1:max_newton
                residual = iterate .- explicit .- (step_size / 2) .* vector_field(next, iterate)
                norm(residual) <= newton_tol * norm(iterate) && (converged = true; break)
                iterate .-= newton_correction(residual, iterate, next_operator, step_size)
                newton_total[] += 1
            end
            converged || error("Newton did not converge at t = $next (tol $newton_tol)")
            vector .= iterate
        end
        return (newton = newton_total[], solves = linear_total[])
    end
    # memory: the Jacobian's factor (sparse LU fill measured from one factorisation, or the dense
    # 2M x 2M matrix), or for GMRES its Krylov basis (61 real 2M vectors) and the FFT buffer
    seconds = @elapsed begin
        memory = if solver === :gmres
            61 * 2unknowns * 8 + 2 * sizeof(buffer)
        elseif solver === :dense
            (2unknowns)^2 * 8
        else
            sample = zeros(ComplexF64, unknowns)
            probe = identity_real .- 0.1 .* doubled_real(pref .* operator_at(0.0), spdiagm(0 => pref * model.g .* sample))
            factor = lu(probe)
            (nnz(factor.L) + nnz(factor.U)) * 16
        end
    end
    return advance!, seconds, memory
end

"The classical GPE methods and their nominal temporal orders."
const CLASSICAL_GPE_METHODS = Dict("split_step" => 2, "split_step4" => 4, "cn_newton" => 2,
                                   "cn_newton_dense" => 2, "cn_newton_gmres" => 2)

"The integrator of a method name: `(advance!, setup_seconds, memory_bytes)`."
function classical_integrator(method, model)
    method == "split_step" && return split_step_integrator(model)
    method == "split_step4" && return split_step_integrator(model; order = 4)
    method == "cn_newton" && return cn_newton_integrator(model)
    method == "cn_newton_dense" && return cn_newton_integrator(model; solver = :dense)
    method == "cn_newton_gmres" && return cn_newton_integrator(model; solver = :gmres)
    error("unknown classical GPE method $method")
end
