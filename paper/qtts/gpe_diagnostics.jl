# Discrete diagnostics of the damped Gross-Pitaevskii runs (plan §6.1, §6.4), on grid fields, with the
# SAME finite-difference operator the QTT model and the dense reference use (`gp_sparse_linear`,
# benchmarks/QTTS/common.jl, which must be included first). Grid fields are vectors on the index
# ix + 1 + Nx iy (`grid_vec`) or the matching Nx x Ny matrices.
#
#   d_t psi = s H[psi, t] psi,  s = -i - gamma,  H = H_lin(t) + g |psi|^2,  H_lin = -Delta_h/2 + V(t) - mu
#   G(t)   = cell [ <psi, H_lin(t) psi> + (g/2) sum |psi|^4 ]                  (grand canonical)
#   dG/dt  = -2 gamma cell ||H psi||^2 + P_ext,   P_ext = cell sum |psi|^2 d_t V    (§6.4)
# The integrated balance defect D(t) = G(t) - G(0) + 2 gamma int ||H psi||^2 cell dt - int P_ext dt is
# accumulated by the trapezoidal rule over the steps of a run (`BalanceLedger`); its quadrature error
# is O(h^2) and is checked on the reference trajectory at two samplings.

using LinearAlgebra, SparseArrays

"The pointwise potential W(t) = V_pad(t) - mu on the grid (Nx x Ny matrix)."
function pointwise_potential(model, time)
    xs, ys = qtt_coords(model.grid)
    potential = fill(-model.mu, length(xs), length(ys))
    if model.paddle !== nothing
        amplitude, centre = paddle_state(model.paddle, time)
        if amplitude != 0
            paddle = model.paddle
            potential .+= amplitude .* (QTTS._box.(xs .- centre, paddle.width_x, paddle.smooth) .*
                                        transpose(QTTS._box.(ys .- paddle.y_c, paddle.width_y, paddle.smooth)))
        end
    end
    return potential
end

"d_t V(t) on the grid by a central difference (one-sided at t = 0; exact for the piecewise-linear drive away from switches)."
function potential_rate(model, time; increment = 1e-6)
    model.paddle === nothing && return zeros(2^model.grid.nx, 2^model.grid.ny)
    earlier = max(time - increment, 0.0)
    return (pointwise_potential(model, time + increment) .- pointwise_potential(model, earlier)) ./ (time + increment - earlier)
end

"`H[psi, t] psi` on a grid vector."
hamiltonian_action(model, field::AbstractVector, time) =
    gp_sparse_linear(model, time) * field .+ model.g .* abs2.(field) .* field

"The discrete energy terms of a grid vector at `time` (cell-weighted)."
function gp_energy_terms(model, field::AbstractVector, time)
    cell = model.grid.dx * model.grid.dy
    linear = gp_sparse_linear(model, time)
    density = abs2.(field)
    action = linear * field .+ model.g .* density .* field
    rate = vec(potential_rate(model, time))
    kinetic_operator = gp_sparse_linear(model_without_potential(model), time)
    return (
        mass = cell * sum(density),
        kinetic = cell * real(dot(field, kinetic_operator * field)) + model.mu * cell * sum(density),
        interaction = cell * model.g / 2 * sum(density .^ 2),
        paddle = cell * sum(density .* (vec(pointwise_potential(model, time)) .+ model.mu)),
        grand_canonical = cell * (real(dot(field, linear * field)) + model.g / 2 * sum(density .^ 2)),
        action_norm2 = cell * sum(abs2, action),            # cell ||H psi||^2
        external_power = cell * sum(density .* rate),
    )
end

"The model with the paddle removed (its linear operator is -Delta_h/2 - mu: the kinetic part)."
model_without_potential(model) = gp_model(model.grid; gnl = model.g, gamma = model.gamma, mu = model.mu, omega = 0.0)

"""
The energy-balance ledger of one trajectory: `record!(ledger, time, terms)` after every step (and at
t = 0) integrates `2 gamma cell ||H psi||^2` and `P_ext` by the trapezoidal rule; `defect(ledger,
terms)` is G(t) - G(0) + dissipation - work.
"""
mutable struct BalanceLedger
    gamma::Float64
    start_energy::Float64
    last_time::Float64
    last_dissipation_rate::Float64
    last_power::Float64
    dissipated::Float64
    work::Float64
end
BalanceLedger(gamma, start_terms) = BalanceLedger(gamma, start_terms.grand_canonical, 0.0,
    2 * gamma * start_terms.action_norm2, start_terms.external_power, 0.0, 0.0)

function record!(ledger::BalanceLedger, time, terms)
    interval = time - ledger.last_time
    rate = 2 * ledger.gamma * terms.action_norm2
    ledger.dissipated += interval * (rate + ledger.last_dissipation_rate) / 2
    ledger.work += interval * (terms.external_power + ledger.last_power) / 2
    ledger.last_time, ledger.last_dissipation_rate, ledger.last_power = time, rate, terms.external_power
    return ledger
end
balance_defect(ledger::BalanceLedger, terms) = terms.grand_canonical - ledger.start_energy + ledger.dissipated - ledger.work

"""
    vortex_census(field, spacing; window_length = 1.0, mask = 0.05) -> (n_plus, n_minus, cores)

Signed phase winding around every plaquette of the PERIODIC grid (boundary plaquettes included),
with the condensate mask of `vortex_count` calibrated in PHYSICAL units (§6.4): a plaquette counts
when the largest density within `window_length` (default one healing length 1/sqrt(g n0) = 1 for
g = mu = 1) of each corner is at least `mask` times the maximum density. The window in points is
`round(window_length / spacing)`, so the rule is the same physical rule on every grid.
"""
function vortex_census(field::AbstractMatrix, spacing; window_length = 1.0, mask = 0.05)
    nx, ny = size(field)
    density = abs2.(field)
    threshold = mask * maximum(density)
    window = max(1, round(Int, window_length / spacing))
    # the periodic running maximum over the window (separable: rows, then columns)
    along_x = [maximum(density[mod1(row + offset, nx), col] for offset = -window:window) for row = 1:nx, col = 1:ny]
    envelope = [maximum(along_x[row, mod1(col + offset, ny)] for offset = -window:window) for row = 1:nx, col = 1:ny]
    wrap(difference) = mod(difference + pi, 2pi) - pi
    n_plus, n_minus, cores = 0, 0, Tuple{Int,Int,Int}[]
    for i = 1:nx, j = 1:ny
        next_i, next_j = mod1(i + 1, nx), mod1(j + 1, ny)
        min(envelope[i, j], envelope[next_i, j], envelope[next_i, next_j], envelope[i, next_j]) < threshold && continue
        corners = (field[i, j], field[next_i, j], field[next_i, next_j], field[i, next_j])
        winding = sum(wrap(angle(corners[mod1(k + 1, 4)]) - angle(corners[k])) for k = 1:4)
        charge = round(Int, winding / 2pi)
        charge == 0 && continue
        push!(cores, (i, j, charge))
        charge > 0 ? (n_plus += charge) : (n_minus -= charge)
    end
    return n_plus, n_minus, cores
end
