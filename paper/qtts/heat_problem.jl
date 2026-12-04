# The periodic 2D heat problem of Figures 4-5 (plan §5.1), shared by the QTT drivers (`heat2d.jl`,
# `heat_amplification.jl`): the initial fields, the semidiscrete operator and its exact propagator.
# Needs benchmarks/QTTS/common.jl (grid_to_qtt) included first.
#
#   d_t u = A u, A = nu (L_x (x) I + I (x) L_y), the centred three-point Laplacian on the periodic
#   square [-1, 1)^2, N = 2^n points per axis, dx = 2 / N, grouped QTT ordering. A = A' <= 0,
#   lambda_kl = -(4 nu / dx^2)(sin^2(pi k/N) + sin^2(pi l/N)), Lambda = 8 nu / dx^2.

using LinearAlgebra

const HEAT_BOX = (-1.0, 1.0)

"""
The initial field `initial_id` at a point: `multiscale` (two Gaussian blobs, a ring and an oscillating
packet: smooth, nonseparable), `localized` (a narrow Gaussian and a smoothed square, sharper), `mode`
(one Fourier mode, operator sanity only). The same physical function on every grid.
"""
function heat_initial_field(initial_id, x, y)
    initial_id == "multiscale" && return exp(-((x - 0.3)^2 + (y + 0.2)^2) / 0.01) +
           0.7 * exp(-((x + 0.4)^2 + (y - 0.35)^2) / 0.002) +
           0.5 * exp(-(sqrt(x^2 + y^2) - 0.5)^2 / 0.003) +
           0.3 * cos(40pi * x) * cos(24pi * y) * exp(-(x^2 + y^2) / 0.05)
    initial_id == "localized" && return exp(-((x - 0.25)^2 + (y - 0.1)^2) / 0.0008) +
           0.25 * (1 + tanh((0.15 - abs(x + 0.3)) / 0.01)) * (1 + tanh((0.15 - abs(y + 0.3)) / 0.01))
    initial_id == "mode" && return cos(3pi * x) * cos(2pi * y)
    error("unknown heat initial field $initial_id")
end

"The dense periodic three-point Laplacian of one axis (the stencil of `qtt_d(...; bc = :periodic)`)."
function periodic_laplacian(points, spacing)
    matrix = zeros(points, points)
    for index = 1:points
        matrix[index, index] = -2 / spacing^2
        matrix[index, mod1(index + 1, points)] += 1 / spacing^2
        matrix[index, mod1(index - 1, points)] += 1 / spacing^2
    end
    return Symmetric(matrix)
end

# ── dense grid field <-> QTT at any size ──
# `qtt_site_permutation` (behind `grid_to_qtt` / `qtt_values`) refuses L > 24 sites (a small-grid check), so
# the N = 8192 grid (L = 26, USER 12-02) died in setup (pf5grid 18419205_8). For the heat grid's ordering
# (:grouped, :lsb_first) the permutation is the IDENTITY -- configuration c - 1 = ix + 2^nx iy is the
# flattened grid index -- so the dense field is the (2, ..., 2) sample tensor by a reshape. The identity is
# checked once per ordering on a small grid of the same kind; any other ordering keeps the guarded path.

"Whether the site permutation of grids ordered like `grid` is the identity (checked at 2 x 2 bits)."
function identity_site_order(grid)
    ordering = grid.ordering
    small = qtt_grid(2, 2; x = HEAT_BOX, y = HEAT_BOX, order = ordering.order, endian = ordering.endian)
    return qtt_site_permutation(small) == collect(1:2^qtt_length(small))
end

"The QTT of a grid field flattened as `ix + 1 + Nx iy` (TT-SVD at `tol`), at any size for an identity ordering."
grid_field_to_qtt(field::AbstractVector, grid; tol::Real) =
    identity_site_order(grid) ? tt_from_dense(reshape(field, ntuple(_ -> 2, qtt_length(grid))); tol = tol) :
    grid_to_qtt(field, grid; tol = tol)

"The grid field `M[ix + 1, iy + 1]` of QTT cores, at any size for an identity ordering."
qtt_grid_values(cores, grid) =
    identity_site_order(grid) ? reshape(tt_dense(cores), 2^grid.nx, 2^grid.ny) : qtt_values(cores, grid)

"""
One grid: geometry, start samples (`M[ix + 1, iy + 1]`) and their QTT (TT-SVD at 1e-12, its fit error
recorded), the axis eigendecomposition behind the exact reference, the cell area.
"""
function heat_problem(bits; initial_id = "multiscale")
    grid = qtt_grid(bits, bits; x = HEAT_BOX, y = HEAT_BOX)
    xs, ys = qtt_coords(grid)
    start = ComplexF64[heat_initial_field(initial_id, x, y) for x in xs, y in ys]
    cores = grid_field_to_qtt(vec(start), grid; tol = 1e-12)
    fitted = qtt_grid_values(cores, grid)
    return (
        bits = bits, grid = grid, start = start, cores = cores,
        fit_error = norm(fitted - start) / norm(start),
        axis = eigen(periodic_laplacian(2^bits, grid.dx)), cell = grid.dx * grid.dy,
    )
end

"The exact semidiscrete field at `time`: per axis exp(t nu L_1D) from the axis eigendecomposition."
function exact_field(problem, nu, time)
    propagator = problem.axis.vectors * Diagonal(exp.(time * nu .* problem.axis.values)) * problem.axis.vectors'
    return propagator * problem.start * transpose(propagator)
end

"`exp(time nu (L_x + L_y))` applied to any grid field (the exact propagator of a perturbation)."
function exact_propagate(problem, nu, time, field)
    propagator = problem.axis.vectors * Diagonal(exp.(time * nu .* problem.axis.values)) * problem.axis.vectors'
    return propagator * field * transpose(propagator)
end

"The QTT linear flow of `A = nu (L_x + L_y)`."
heat_flow(problem, nu) = LinearFlow(
    qtt_op(problem.grid, [
        (nu, qtt_d(problem.grid, :x, 2; bc = :periodic), nothing),
        (nu, nothing, qtt_d(problem.grid, :y, 2; bc = :periodic)),
    ]),
    1.0,
)

"The stiffness `Lambda = 8 nu / dx^2` (the largest |eigenvalue| of A)."
heat_stiffness(problem, nu) = 8 * nu / problem.grid.dx^2
