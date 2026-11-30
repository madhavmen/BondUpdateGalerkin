
using LinearAlgebra, SparseArrays, Random
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QTTS, BondUpdateGalerkin.Baselines
set_symmetry!(:none) # no symmetry enforced for PDE problems.

env_string(key, default) = get(ENV, key, default)
env_int(key, default) = parse(Int, env_string(key, string(default)))
env_float(key, default) = parse(Float64, env_string(key, string(default)))
env_list(key, default) =
    [parse(Float64, item) for item in split(env_string(key, default), ",") if !isempty(item)]

"""saving to csv file"""
function write_csv(path, rows)
    isempty(rows) && return
    columns = collect(keys(rows[1]))
    for row in rows, key in keys(row)
        key in columns || push!(columns, key)
    end
    quoted(value) = (text = string(value); occursin(',', text) ? "\"" * text * "\"" : text)
    open(path, "w") do io
        println(io, join(columns, ","))
        for row in rows
            println(io, join((quoted(get(row, key, "")) for key in columns), ","))
        end
    end
end

"""
The sparse `N x N` finite-difference matrix of derivative order `order` (1 or 2) with spacing `h`
and boundary condition `bc` (`:periodic`, `:dirichlet0`, `:onesided`), row by row.
"""
# build a finite difference MPO
function sparse_stencil(N::Int, h::Real, order::Int, bc::Symbol)
    rows, cols, weights = Int[], Int[], Float64[]
    # central difference stencil 
    central =
        order == 1 ? ((1, 1 / (2h)), (-1, -1 / (2h))) : ((1, 1 / h^2), (0, -2 / h^2), (-1, 1 / h^2))
    onesided_first = order == 1 ? [-3, 4, -1] ./ (2h) : [2, -5, 4, -1] ./ h^2
    for row = 1:N
        if bc === :onesided && (row == 1 || row == N)
            # second-order one-sided rows: the stencil reversed (and mirrored in sign for d/dx) at the end
            for (offset, weight) in enumerate(onesided_first)
                col = row == 1 ? offset : N - offset + 1
                push!(rows, row), push!(cols, col)
                push!(weights, row == 1 || order == 2 ? weight : -weight)
            end
            continue
        end
        for (offset, weight) in central
            col = row + offset
            if bc === :periodic
                col = mod1(col, N)
            elseif !(1 <= col <= N)
                continue
            end
            push!(rows, row), push!(cols, col), push!(weights, weight)
        end
    end
    return sparse(rows, cols, weights, N, N)
end

"`Ax (x) Ay` on the grid index `ix + 1 + Nx iy` (`nothing` = identity)."
grid_kron(g, Ax, Ay) = kron(
    Ay === nothing ? sparse(1.0I, 2^g.ny, 2^g.ny) : Ay,
    Ax === nothing ? sparse(1.0I, 2^g.nx, 2^g.nx) : Ax,
)

"Sparse GP linear operator `-Delta/2 + V_trap - mu - Omega L_z` (+ the paddle at `t`)."
function gp_sparse_linear(m::GPModel, t::Real)
    g = m.grid
    xs, ys = qtt_coords(g)
    second_x, second_y =
        sparse_stencil(2^g.nx, g.dx, 2, :periodic), sparse_stencil(2^g.ny, g.dy, 2, :periodic)
    X, Y = spdiagm(0 => collect(xs)), spdiagm(0 => collect(ys))
    H =
        -0.5 * (grid_kron(g, second_x, nothing) + grid_kron(g, nothing, second_y)) +
        (m.omega^2 / 2) * (grid_kron(g, X^2, nothing) + grid_kron(g, nothing, Y^2)) - m.mu * I
    if m.Omega != 0
        first_x, first_y =
            sparse_stencil(2^g.nx, g.dx, 1, :periodic), sparse_stencil(2^g.ny, g.dy, 1, :periodic)
        H = H + 1im * m.Omega * (grid_kron(g, X, first_y) - grid_kron(g, first_x, Y))
    end
    if m.paddle !== nothing
        amplitude, centre = paddle_state(m.paddle, t)
        if amplitude != 0
            p = m.paddle
            box_x = QTTS._box.(xs .- centre, p.width_x, p.smooth)
            box_y = QTTS._box.(ys .- p.y_c, p.width_y, p.smooth)
            H = H + amplitude * spdiagm(0 => vec(box_x * transpose(box_y)))
        end
    end
    return complex(H)
end

"Dense RK4 of `d_t v = (-i - gamma)(H(t) v + g |v|^2 v)` on the grid: the GP time reference."
function gp_dense_rk4(m::GPModel, v0::AbstractVector, t0::Real, T::Real; dt::Real = 1e-4)
    v = ComplexF64.(v0)
    pref = -1im - m.gamma
    nsteps = max(1, round(Int, (T - t0) / dt))
    h = (T - t0) / nsteps
    static_operator = m.paddle === nothing ? gp_sparse_linear(m, t0) : nothing
    field(t, w) =
        pref .* (
            (static_operator === nothing ? gp_sparse_linear(m, t) : static_operator) * w .+
            m.g .* abs2.(w) .* w
        )
    t = Float64(t0)
    for _ = 1:nsteps
        k1 = field(t, v)
        k2 = field(t + h / 2, v .+ h / 2 .* k1)
        k3 = field(t + h / 2, v .+ h / 2 .* k2)
        k4 = field(t + h, v .+ h .* k3)
        v = v .+ h / 6 .* (k1 .+ 2k2 .+ 2k3 .+ k4)
        t += h
    end
    return v
end

"""
    exp_midpoint_step!(psi, flow, t, h; kwargs...) -> NamedTuple

One second-order step of a nonlinear `flow` with Arnoldi exponential roots only (no Newton, no
GMRES): the exponential midpoint rule as a predictor-corrector of two BUG steps of frozen flows
(`frozen_flow`, the density held fixed through a step):

1. predictor: `psi_half`, an order-1 BUG step of `h / 2` under `H[psi_n, t_n]`;
2. corrector: the step `h` from `psi_n` under `H[psi_half, t_n + h / 2]`, order-2 BUG basis.

Both are `qtt_bug_step!` on a linear flow with `root = :exp`, i.e. the engine's own root: the
substepped Arnoldi exponential of the Galerkin operator. The predictor's O(h^2) error enters the
corrector through the density only, multiplied by h, so the local error is O(h^3) and the method
is second order; a step with the density frozen at `t_n` (the predictor alone) is first order
(the damped plane-wave test in test/QTTS/Tooling/test_nonlinear_step.jl). `kwargs` (tolerances,
`maxdim`, `parallel`) go to both steps, the tolerances in the units of this step
([`composite_step_keywords`](@ref), `step_tolerances`). `predictor`: the frozen flow of the
predictor if already built (`cf_magnus_step!`'s nodes share `H[psi_n, t_n]`). `linear_step`: the
integrator of the two frozen linear flows (default [`bug_linear_step`](@ref);
[`tdvp2_linear_step`](@ref) gives the same scheme with TDVP2 sweeps). Returns the corrector's
report (with a non-default `linear_step`, its `A_max` is the largest over both sub-steps).
"""
function exp_midpoint_step!(
    psi,
    flow,
    t,
    h;
    step_tolerances::Symbol = :composite,
    predictor = nothing,
    linear_step = nothing,
    kwargs...,
)
    keywords = composite_step_keywords(h, 2, step_tolerances; kwargs...)
    substep! = something(linear_step, bug_linear_step(keywords))
    half = copy(psi)
    predictor_report = substep!(
        half,
        predictor === nothing ? frozen_flow(flow, qtt_cores(psi), t) : predictor,
        t,
        h / 2,
        1,
    )
    report = substep!(psi, frozen_flow(flow, qtt_cores(half), t + h / 2), t, h, 2)
    return linear_step === nothing ? report : with_largest_amplification(report, predictor_report)
end

"""
    bug_linear_step(keywords) -> (psi, linear_flow, t, h, order) -> report

The composites' default linear sub-step: [`qtt_bug_step!`](@ref) of a frozen linear flow with the
engine's own Arnoldi exponential root (`root = :exp`), BUG basis order `order`, and `keywords`
(tolerances, `maxdim`, `parallel`, `expansion`).
"""
bug_linear_step(keywords) =
    (psi, linear_flow, t, h, order) ->
        qtt_bug_step!(psi, linear_flow, t, h; order = order, root = :exp, keywords...)

"""
    tdvp2_linear_step(; maxdim = 128, tol_trunc = 1e-8) -> (psi, linear_flow, t, h, order) -> report

The TDVP2 linear sub-step of the composites: one symmetric two-site projector-splitting step of the
frozen linear flow ([`qtt_tdvp2_step!`](@ref): left-to-right and right-to-left half-sweeps of
`h/2`), every cut at `tol_trunc` (shared over the cuts as in the lagged TDVP2 arm) and `maxdim`.
With it, `exp_midpoint_step!` and `cf_magnus_step!` treat the nonlinearity exactly as the BUG arms
do and differ from them only in the integrator of each frozen linear flow. `order` (the BUG basis
order) does not apply.
"""
tdvp2_linear_step(; maxdim = 128, tol_trunc = 1e-8) =
    (psi, linear_flow, t, h, _) ->
        qtt_tdvp2_step!(psi, linear_flow, t, h; maxdim = maxdim, tol_trunc = tol_trunc)

"`report` with `A_max` the largest TDVP2 backward amplification of `report` and `others`."
with_largest_amplification(report, others...) = merge(
    report,
    (A_max = maximum(entry -> report_field(entry, :A_max, 1.0), (report, others...)),),
)

"""
    composite_step_keywords(h, order, step_tolerances; tol_basis = 1e-6, tol_trunc = 1e-8,
                            tol_stage = 1e-10, tol_scaling = :order, tol_h_ref = 0.1, kwargs...)
        -> NamedTuple

The keywords of the BUG sub-steps of ONE composite step (`exp_midpoint_step!`, `cf_magnus_step!`)
of size `h` and temporal order `order`. `qtt_bug_step!` scales its tolerances by its own step and
order ([`qtt_step_tolerance`](@ref)); a sub-step of length `c h` would therefore be solved
`(c h / h_ref)^(p_sub + 1)` tighter than the composite step's error needs (bug3 at h = 0.1: the
factors at 6e-8 / 6e-10, the first node at 1e-8 / 1e-10 instead of 1e-6 / 1e-8), which widens the
frames and the kept rank. `step_tolerances = :composite` scales `tol_basis`, `tol_trunc`,
`tol_stage` (and a passed `tol_krylov`) once, by the composite `h` and `order`, and passes them to
every sub-step as fixed (`tol_scaling = :fixed`), so nested composites keep the outer step's units.
`:substep` passes the keywords unchanged (each sub-step scaled by its own length and order).
"""
function composite_step_keywords(
    h,
    order,
    step_tolerances::Symbol;
    tol_basis = 1e-6,
    tol_trunc = 1e-8,
    tol_stage = 1e-10,
    tol_scaling = :order,
    tol_h_ref = 0.1,
    kwargs...,
)
    step_tolerances in (:composite, :substep) || throw(
        ArgumentError("step_tolerances must be :composite or :substep, got :$step_tolerances"),
    )
    rest = Base.structdiff(values(kwargs), NamedTuple{(:tol_krylov,)})
    if step_tolerances === :substep || tol_scaling === :fixed
        scaled = identity
    else
        scaled = tol -> qtt_step_tolerance(tol, h, order; scaling = tol_scaling, h_ref = tol_h_ref)
    end
    krylov =
        haskey(kwargs, :tol_krylov) ? (tol_krylov = scaled(kwargs[:tol_krylov]),) : NamedTuple()
    return (;
        rest...,
        krylov...,
        tol_basis = scaled(tol_basis),
        tol_trunc = scaled(tol_trunc),
        tol_stage = scaled(tol_stage),
        tol_scaling = step_tolerances === :substep ? tol_scaling : :fixed,
        tol_h_ref = tol_h_ref,
    )
end

"Gauss nodes of the commutator-free step and the weights of its two factors (early, late)."
const CF_NODES = (0.5 - sqrt(3) / 6, 0.5 + sqrt(3) / 6)
const CF_EARLY_WEIGHT, CF_LATE_WEIGHT = 0.25 + sqrt(3) / 6, 0.25 - sqrt(3) / 6

"""
    cf_magnus_step!(psi, flow, t, h; order, kwargs...) -> NamedTuple

One step of order `order` (3 or 4) of a nonlinear `flow` with Arnoldi exponential roots only: the
fourth-order commutator-free Magnus scheme (Blanes & Moan 2006) for `d_t psi = A(t, psi) psi`,

    psi_{n+1} = exp(h (a H_1 + b H_2) pref) exp(h (b H_1 + a H_2) pref) psi_n,
    a = 1/4 - sqrt(3)/6, b = 1/4 + sqrt(3)/6,   H_i = H[psi(t_n + c_i h), t_n + c_i h],

`c_{1,2} = 1/2 -+ sqrt(3)/6` (the right factor acts first and weights the early node; its two
commutator terms reproduce the fourth-order Magnus term `-(sqrt(3)/12) h^2 [H_1, H_2]`). The
quasilinear `H_i` need the state at the nodes: an error `O(h^q)` there costs `O(h^(q+1))` per step,
so `order = 3` predicts them with [`exp_midpoint_step!`](@ref) (local `O(h^3)`) and `order = 4` with
this scheme at order 3 (local `O(h^4)`). Each factor is `qtt_bug_step!` of the linear flow of the
operator combination (`op_lincomb`, weights rescaled to sum to one over `h/2`) with `root = :exp`
and basis order `order`. Exponentials per step: 6 (order 3), 14 (order 4). Measured on a dense
32-point damped GP (benchmarks: scratch order check): orders 3.03 and 4.03; the factors swapped
drop to 2.00. `kwargs` (tolerances, `maxdim`, `parallel`, `expansion`) go to every step, the
tolerances in the units of this step (`step_tolerances`, [`composite_step_keywords`](@ref)); the
order-3 nodes share one predictor flow `H[psi_n, t_n]`. `linear_step` integrates every frozen
linear flow (nodes and factors; default [`bug_linear_step`](@ref), [`tdvp2_linear_step`](@ref) for
the TDVP2 counterpart). Returns the last factor's report (with a non-default `linear_step`, its
`A_max` is the largest over all sub-steps).
"""
function cf_magnus_step!(
    psi,
    flow,
    t,
    h;
    order::Int,
    step_tolerances::Symbol = :composite,
    linear_step = nothing,
    kwargs...,
)
    order in (3, 4) || throw(ArgumentError("cf_magnus_step! has orders 3 and 4, got $order"))
    keywords = composite_step_keywords(h, order, step_tolerances; kwargs...)
    substep! = something(linear_step, bug_linear_step(keywords))
    # both nodes start from psi_n: their predictors share the frozen H[psi_n, t_n]
    predictor = order == 3 ? frozen_flow(flow, qtt_cores(psi), t) : nothing
    node_reports = Any[]
    node_operators = map(CF_NODES) do node
        stage = copy(psi)
        node_report =
            order == 3 ?
            exp_midpoint_step!(
                stage,
                flow,
                t,
                node * h;
                step_tolerances = step_tolerances,
                predictor = predictor,
                linear_step = linear_step,
                keywords...,
            ) :
            cf_magnus_step!(
                stage,
                flow,
                t,
                node * h;
                order = 3,
                step_tolerances = step_tolerances,
                linear_step = linear_step,
                keywords...,
            )
        push!(node_reports, node_report)
        first(flow_op(flow, qtt_cores(stage), t + node * h))
    end
    # exp(h pref (w1 H1 + w2 H2)) with w1 + w2 = 1/2 is the step h/2 of the average 2 w1 H1 + 2 w2 H2
    early_operator =
        op_lincomb([(2CF_EARLY_WEIGHT, node_operators[1]), (2CF_LATE_WEIGHT, node_operators[2])])
    late_operator =
        op_lincomb([(2CF_LATE_WEIGHT, node_operators[1]), (2CF_EARLY_WEIGHT, node_operators[2])])
    factor_step(operator, start) =
        substep!(psi, LinearFlow(operator, flow.pref), start, h / 2, order)
    early_report = factor_step(early_operator, t)
    report = factor_step(late_operator, t + h / 2)
    return linear_step === nothing ? report :
           with_largest_amplification(report, early_report, node_reports...)
end

"""
    grid_to_qtt(field, g; tol) -> TT

The QTT (site order of `g`) of a grid field flattened as `grid_vec` (`ix + 1 + Nx iy`), by TT-SVD at
relative Frobenius tolerance `tol`: the minimal ranks an exact field needs at that accuracy.
Fixture sizes only (dense).
"""
function grid_to_qtt(field::AbstractVector, g; tol::Real)
    permutation = qtt_site_permutation(g)
    samples = Array{eltype(field)}(undef, ntuple(_ -> 2, qtt_length(g)))
    for site_index in eachindex(permutation)
        samples[site_index] = field[permutation[site_index]]
    end
    return tt_from_dense(samples; tol = tol)
end

"A field of a step report, or `default` when the arm does not report it (NaN keeps a CSV column numeric)."
report_field(report, key, default = NaN) =
    hasproperty(report, key) ? getproperty(report, key) : default

"""
    basis_stages(basis_log) -> String

Where a BUG step's frame width comes from, per stage of its last basis build: one
`stage:cbe:krylov:width:ceiling` entry per stage (`0` = the half-sweeps, `j` = the closure frontier
sweeps of degree `j`): the directions its bond expansions and local Krylov chains added (summed over
its bonds), the widest frame it left and how many of its bonds stopped at the work ceiling.
"""
function basis_stages(basis_log)
    basis_log === nothing && return ""
    stages = Dict{Int,Vector{Int}}()
    for entry in basis_log.bond_log
        totals = get!(stages, get(entry, :frontier, 0), [0, 0, 0, 0])
        totals[1] += entry.n_selected
        totals[2] += entry.n_krylov
        totals[3] = max(totals[3], entry.width)
        totals[4] += entry.workcap === true
    end
    return join(
        ("$stage:$(totals[1]):$(totals[2]):$(totals[3]):$(totals[4])" for
         (stage, totals) in sort(collect(stages); by = first)),
        ";",
    )
end

"""
    step_evidence(report) -> NamedTuple

The ledger evidence of one `qtt_bug_step!` (NaN / 0 for an arm without it, e.g. TDVP2): the largest
root-solve residual and the summed root Krylov iterations over the step's stages, the directions
the DD expansion selected with its largest sampled residual (left or right side), and the frame
audits: the largest isometry defect of the frame cores and the share of the step input outside them;
`basis_stages` is where the frame width came from ([`basis_stages`](@ref)). Where a step's seconds
go: setup, the basis build (`t_basis`, of it the bond expansions `t_cbe` and the closure frontier
sweeps' leak measurement / enrichment / frame carry `t_closure_*`), the root and the truncation.
"""
function step_evidence(report)
    stats = report_field(report, :stats, nothing)
    dd = report_field(report, :dd, nothing)
    basis_log = report_field(report, :basis_log, nothing)
    closure_log = basis_log === nothing ? Any[] : basis_log.closure_log
    closure_seconds(key) = sum(entry -> report_field(entry, key, 0.0), closure_log; init = 0.0)
    return (
        t_setup = report_field(report, :t_setup),
        t_basis = report_field(report, :t_basis),
        t_cbe = dd === nothing ? NaN : dd.t_cbe,
        t_closure_measure = closure_seconds(:t_measure),
        t_closure_enrich = closure_seconds(:t_enrich),
        t_closure_carry = closure_seconds(:t_carry),
        t_root = report_field(report, :t_root),
        t_trunc = report_field(report, :t_trunc),
        basis_stages = basis_stages(report_field(report, :basis_log, nothing)),
        frame_defect = report_field(report, :frame_defect),
        miss_input = report_field(report, :miss_input),
        root_residual = stats === nothing ? NaN :
                        maximum(entry -> report_field(entry, :residual), stats; init = 0.0),
        root_krylov = stats === nothing ? 0 : sum(entry -> report_field(entry, :krylov, 0), stats),
        dd_selected = dd === nothing ? 0 : dd.selected,
        dd_residual = dd === nothing ? NaN : max(dd.resid_left, dd.resid_right),
    )
end

"""
    gp_shedding_problem(bits, box; gamma, relax_time = 2.0, maxdim = 128, relax_solver = :newton_gmres)
        -> (grid, model, start_cores)

The vortex-shedding fixture: a homogeneous condensate (g = 1, mu = 1, no trap) in a periodic
`box x box` square of `2^bits` points per axis, a paddle swept along x at speed 1.5 and ramped down
(`GPPaddle`), damping `gamma`. The start is the uniform condensate n = mu / g relaxed in imaginary
time for `relax_time` (step 0.1) around the resting paddle, with its initial norm restored:
`relax_solver = :newton_gmres` by `gp_ground_state!` (order 2, energy-accepted steps),
`:arnoldi` by `exp_midpoint_step!` on the imaginary-time flow (Arnoldi exponential roots only,
every step accepted, the same basis tolerances 1e-8 / 1e-10).
"""
function gp_shedding_problem(
    bits::Int,
    box::Real;
    gamma::Real,
    relax_time::Real = 2.0,
    maxdim::Int = 128,
    relax_solver::Symbol = :newton_gmres,
)
    relax_solver in (:newton_gmres, :arnoldi) ||
        throw(ArgumentError("relax_solver must be :newton_gmres or :arnoldi, got :$relax_solver"))
    grid = qtt_grid(bits, bits; x = (-box / 2, box / 2), y = (-box / 2, box / 2))
    paddle = GPPaddle(10.0, -box / 4, 1.5, box / 3 / 1.5, 2.0, 1.0, box / 6, 0.0, 0.5)
    model = gp_model(grid; gnl = 1.0, gamma = gamma, mu = 1.0, omega = 0.0, paddle = paddle)
    psi_start = qtt_mps(qtt_separable(grid, x -> 1.0 + 0im, y -> 1.0 + 0im))
    resting_paddle = GPPaddle(
        paddle.height,
        paddle.x_start,
        0.0,
        1e9,
        0.0,
        paddle.width_x,
        paddle.width_y,
        paddle.y_c,
        paddle.smooth,
    )
    relaxation_model =
        gp_model(grid; gnl = 1.0, gamma = 0.0, mu = 1.0, omega = 0.0, paddle = resting_paddle)
    start_norm = qtt_l2norm(psi_start, grid)^2
    relax_steps = round(Int, relax_time / 0.1)
    if relax_time > 0 && relax_solver === :newton_gmres
        gp_ground_state!(
            psi_start,
            relaxation_model,
            uniform_schedule(0.1, relax_steps);
            order = 2,
            maxdim = maxdim,
        )
    elseif relax_time > 0
        relaxation_flow = GPFlow(relaxation_model; imaginary = true)
        for step = 0:(relax_steps-1)
            exp_midpoint_step!(
                psi_start,
                relaxation_flow,
                0.1 * step,
                0.1;
                maxdim = maxdim,
                tol_basis = 1e-8,
                tol_trunc = 1e-10,
                tol_scaling = :fixed,
            )
        end
    end
    qtt_normalize!(psi_start, grid; N = start_norm)
    return grid, model, qtt_cores(psi_start)
end

"A grid field of TT cores, flattened on the grid index."
grid_vec(A, g) = vec(qtt_values(A, g))

"The n-th harmonic-oscillator eigenfunction by the three-term recurrence."
phi_osc(n::Int, x) =
    n == 0 ? pi^(-0.25) * exp(-x^2 / 2) :
    n == 1 ? sqrt(2) * x * phi_osc(0, x) :
    (sqrt(2 / n) * x * phi_osc(n - 1, x) - sqrt((n - 1) / n) * phi_osc(n - 2, x))

"A rank-rich oscillator superposition: a nontrivial, entangled start."
function rank_rich_state(g; nmax = 4, seed = 1)
    rng = MersenneTwister(seed)
    terms = Any[]
    for mx = 0:nmax, my = 0:nmax
        coefficient = (randn(rng) + 1im * randn(rng)) / (1 + mx + my)^2
        push!(terms, (coefficient, qtt_separable(g, x -> phi_osc(mx, x), y -> phi_osc(my, y))))
    end
    return tt_lincomb(terms; tol = 1e-13)
end
