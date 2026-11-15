# The 1D heat equation on a reflection-parity (Z2) quantics tensor train: how many two-site TDVP steps
# match the accuracy BUG reaches with a large step (dt = 0.1), in a weakly dissipative regime.
#
# Problem:  d_t u = nu d_xx u on x in (-1, 1), 2^n cell-centred points x_j = -1 + (j + 1/2) h,
#           h = 2 / 2^n, zero Dirichlet data outside the box (`qtt_derivative(...; bc = :dirichlet0)`).
#           The three-point Laplacian commutes with the reflection j -> 2^n - 1 - j (x -> -x), which
#           flips every quantics bit, so an even field lives in the Z2 charge-0 sector of
#           `qtt_parity_mps` and the Laplacian is a charge-0 `qtt_parity_mpo`.
# Time:     REAL-time dissipative flow u(t) = exp(t nu L) u0, stepped as `tau = +dt` (the engine's step
#           is exp(tau H)); L is symmetric negative definite, so `hermitian = true`.
# Regime:   TDVP2's backward one-site substep integrates the flow BACKWARD over dt/2, so components at
#           |lambda| grow by ~exp(nu |lambda| dt / 2), up to |lambda_max| ~ 4 / h^2. At nu = 1 this is
#           e^300 per substep at n = 10 and TDVP2 diverges at any affordable step. The default nu = 1e-4
#           keeps the growth at BUG's dt = 0.1 near e^5 while the dynamics stay dissipative where it
#           matters: the cos(64 pi x) mode decays by e^-4 over T = 1, grid-scale modes are wiped out.
# Comparison: BUG (orders HP_ORDERS) at dt = HP_BUG_DT; TDVP2 on a halving ladder of steps until its
#           error reaches each BUG error. Both arms: same Z2 state and MPO, same discard rule
#           (`weight_tol` = BUG's `tol_trunc`), same maxdim, the same adaptive Saad-converged local
#           exponential (`conv_tol`, `substeps = 0`). BUG's Z2 runs are repeated under `:none` as a
#           control. The measured backward growth of every TDVP2 run is reported.
# Reference: the exact semi-discrete solution from the eigendecomposition of the dense tridiagonal
#           Laplacian, so the error is time-step + rank-truncation error only (no spatial
#           discretisation error enters).
# Metric:   relative discrete L2 error at the final time (the cell weight h cancels).
# Timing:   compilation excluded (one untimed step per arm and symmetry first); one run per point, so
#           wall times are indicative only.
#
# Environment knobs (defaults in brackets): HP_N bits [10], HP_T final time [1.0], HP_NU [1e-4],
# HP_BUG_DT BUG step [0.1], HP_ORDERS BUG orders [1,2], HP_TDVP_STEPS TDVP2 step counts
# [10,20,40,80,160,320,640], HP_TOLB tol_basis [1e-8], HP_TOLT tol_trunc / TDVP2 weight_tol [1e-10],
# HP_MAXDIM [64], HP_OUT results directory for CSV [none].

include(joinpath(@__DIR__, "common.jl"))   # write_csv, sparse_stencil, env_* (sets :none)
using Printf

const NBITS = env_int("HP_N", 10)
const FINAL_TIME = env_float("HP_T", 1.0)
const DIFFUSIVITY = env_float("HP_NU", 1e-4)
const BUG_TIME_STEP = env_float("HP_BUG_DT", 0.1)
const BUG_ORDERS = Int.(env_list("HP_ORDERS", "1,2"))
const TDVP_STEP_COUNTS = Int.(env_list("HP_TDVP_STEPS", "10,20,40,80,160,320,640"))
const TOL_BASIS = env_float("HP_TOLB", 1e-8)
const TOL_TRUNC = env_float("HP_TOLT", 1e-10)
const MAXDIM = env_int("HP_MAXDIM", 64)
const OUT_DIR = env_string("HP_OUT", "")

const BUG_STEP_COUNT = round(Int, FINAL_TIME / BUG_TIME_STEP)
isapprox(BUG_STEP_COUNT * BUG_TIME_STEP, FINAL_TIME; rtol = 1e-12) ||
    error("HP_T must be a multiple of HP_BUG_DT")
const NPOINTS = 2^NBITS
const SPACING = 2.0 / NPOINTS
const XS = [-1.0 + (index + 0.5) * SPACING for index = 0:(NPOINTS-1)]
const ORDERING = QTTOrdering((NBITS,))

"An even initial field with several scales: a broad bump, two narrow side peaks and a fast mode."
initial_profile(x) =
    exp(-x^2 / 0.02) +
    0.5 * cos(64pi * x) * exp(-x^2 / 0.2) +
    0.3 * (exp(-(x - 0.6)^2 / 0.002) + exp(-(x + 0.6)^2 / 0.002))

const U0 = initial_profile.(XS)
const U0_CORES = tt_from_samples(U0; tol = 1e-14)
const LAPLACIAN_CORES =
    op_scale(qtt_derivative(NBITS, SPACING; order = 2, bc = :dirichlet0), DIFFUSIVITY)

# ── exact semi-discrete reference ────────────────────────────────────────────────────────────────
const DENSE_LAPLACIAN = DIFFUSIVITY * Matrix(sparse_stencil(NPOINTS, SPACING, 2, :dirichlet0))
const EIGEN = eigen(Symmetric(DENSE_LAPLACIAN))
exact_solution(t) = EIGEN.vectors * (exp.(t .* EIGEN.values) .* (EIGEN.vectors' * U0))
const U_EXACT = exact_solution(FINAL_TIME)
const LAMBDA_MAX = maximum(abs, EIGEN.values)
"Largest bond of the exact field's QTT at the run's truncation tolerance: the rank a method needs."
optimal_rank(field) = maximum(tt_ranks(tt_from_samples(field; tol = TOL_TRUNC)))

relative_error(field, reference) = norm(field - reference) / norm(reference)
dense_field(cores) = real.(vec(tt_dense(cores)))

# ── checks that the parity adapter is right before anything is timed ─────────────────────────────
function check_parity_adapter()
    set_symmetry!(:Z2)
    # the Laplacian the MPO cores encode is the dense stencil the reference uses
    laplacian_error =
        norm(real.(op_dense(LAPLACIAN_CORES)) - DENSE_LAPLACIAN) / norm(DENSE_LAPLACIAN)
    @printf("check  Laplacian cores vs dense stencil         rel. diff %.2e\n", laplacian_error)
    @assert laplacian_error < 1e-12

    weights = qtt_parity_weights(U0_CORES, ORDERING)
    @printf(
        "check  initial field parity weights              even %.3e  odd %.3e\n",
        weights[(0,)],
        weights[(1,)]
    )
    operator_weights = qtt_parity_weights(LAPLACIAN_CORES, ORDERING; operator = true)
    @printf(
        "check  Laplacian parity-change weights           keep %.3e  flip %.3e\n",
        operator_weights[(0,)],
        operator_weights[(1,)]
    )
    @assert operator_weights[(1,)] <= 1e-20 * operator_weights[(0,)]

    psi = qtt_parity_mps(U0_CORES, ORDERING)
    roundtrip_error = relative_error(dense_field(qtt_parity_cores(psi)), U0)
    @printf(
        "check  state encode/decode round trip           rel. diff %.2e  bonds %s (QTT ranks %s)\n",
        roundtrip_error,
        string(bond_dims(psi)),
        string(tt_ranks(U0_CORES))
    )
    @assert roundtrip_error < 1e-12

    mpo = qtt_parity_mpo(LAPLACIAN_CORES, ORDERING)
    mpo_roundtrip =
        norm(op_dense(qtt_parity_mpo_cores(mpo)) - op_dense(LAPLACIAN_CORES)) /
        norm(op_dense(LAPLACIAN_CORES))
    @printf("check  MPO encode/decode round trip             rel. diff %.2e\n", mpo_roundtrip)
    @assert mpo_roundtrip < 1e-12

    # the engine's own MPO product on the charged tensors equals the dense action
    applied = first(apply_mpo(mpo, psi; tol_trunc = 1e-13, maxdim = 10_000))
    action_error = relative_error(dense_field(qtt_parity_cores(applied)), DENSE_LAPLACIAN * U0)
    @printf("check  apply_mpo on Z2 tensors vs dense L u0    rel. diff %.2e\n", action_error)
    @assert action_error < 1e-9

    # an odd-contaminated field is refused unless projected on purpose
    asymmetric = tt_from_samples(U0 .+ 0.1 .* XS .* exp.(-XS .^ 2); tol = 1e-14)
    refused = try
        qtt_parity_mps(asymmetric, ORDERING)
        false
    catch error
        error isa ArgumentError
    end
    println("check  mixed-parity field refused (strict)       ", refused)
    @assert refused
end

# ── one run ──────────────────────────────────────────────────────────────────────────────────────
"Build the start state and MPO under `symmetry` (`:Z2` parity sectors or the `:none` control)."
function build_problem(symmetry::Symbol)
    set_symmetry!(symmetry)
    if symmetry === :Z2
        return qtt_parity_mps(U0_CORES, ORDERING),
        qtt_parity_mpo(LAPLACIAN_CORES, ORDERING),
        qtt_parity_cores
    end
    return qtt_mps(U0_CORES), qtt_to_mpo(LAPLACIAN_CORES), qtt_cores
end

"""
One step of `method` (`:bug` with `order`, or `:tdvp2`). TDVP2 pushes the norm ratio of every
backward one-site substep into `backward_norms`.
"""
function step_function(method::Symbol, order::Int, backward_norms::Vector{Float64})
    method === :bug && return (psi, mpo, tau) -> cbe_bug_step!(
        psi,
        mpo,
        tau;
        order = order,
        tol_basis = TOL_BASIS,
        tol_trunc = TOL_TRUNC,
        maxdim = MAXDIM,
        hermitian = true,
    )
    # TDVP2 gets the BUG's per-cut discard rule (`weight_tol`) and the BUG root's local exponential
    # (Saad estimate with the adaptive substep split, `substeps = 0`), so neither arm has a better
    # exponential than the other.
    return (psi, mpo, tau) -> tdvp2_step!(
        psi,
        mpo,
        tau;
        maxdim = MAXDIM,
        weight_tol = TOL_TRUNC,
        hermitian = true,
        maxiter = 60,
        conv_tol = 1e-12,
        substeps = 0,
        backward_norms = backward_norms,
    )
end

"Evolve to `FINAL_TIME` in `step_count` steps; return error, ranks, backward growth and wall time."
function run_arm(method::Symbol, order::Int, symmetry::Symbol, step_count::Int)
    psi, mpo, decode = build_problem(symmetry)
    backward_norms = Float64[]
    step! = step_function(method, order, backward_norms)
    tau = ComplexF64(FINAL_TIME / step_count)
    peak_bond = maximum(bond_dims(psi))
    failed = ""
    start = time_ns()
    for _ = 1:step_count
        try
            step!(psi, mpo, tau)
        catch error
            failed = first(split(sprint(showerror, error), '\n'))
            break
        end
        peak_bond = max(peak_bond, maximum(bond_dims(psi)))
        isfinite(norm(psi)) || (failed = "non-finite state"; break)
    end
    seconds = (time_ns() - start) / 1e9
    field = isempty(failed) ? dense_field(decode(psi)) : fill(NaN, NPOINTS)
    final_error = isempty(failed) ? relative_error(field, U_EXACT) : Inf
    return (
        method = method === :bug ? "bug$order" : "tdvp2",
        symmetry = symmetry,
        steps = step_count,
        dt = FINAL_TIME / step_count,
        rel_error = final_error,
        peak_bond = peak_bond,
        final_bond = isempty(failed) ? maximum(bond_dims(psi)) : -1,
        backward_growth = isempty(backward_norms) ? NaN : maximum(backward_norms),
        seconds = seconds,
        failed = failed,
        field = field,
    )
end

print_row(row) = @printf(
    "%-6s %-5s %6d %9.2e %11.3e %6d %6d %11.2e %8.2f  %s\n",
    row.method,
    row.symmetry,
    row.steps,
    row.dt,
    row.rel_error,
    row.peak_bond,
    row.final_bond,
    row.backward_growth,
    row.seconds,
    row.failed
)

# ── driver ───────────────────────────────────────────────────────────────────────────────────────
println(
    "heat equation, Z2 reflection-parity QTT: n = $NBITS bits ($NPOINTS points), nu = ",
    DIFFUSIVITY,
    ", T = $FINAL_TIME, |lambda_max| = ",
    @sprintf("%.2e", LAMBDA_MAX),
    ", |lambda_max| T = ",
    @sprintf("%.1e", LAMBDA_MAX * FINAL_TIME)
)
@printf(
    "TDVP2 backward growth bound exp(|lambda_max| dt / 2) at BUG's dt = %.2g: %.2e\n",
    BUG_TIME_STEP,
    exp(LAMBDA_MAX * BUG_TIME_STEP / 2)
)
println("tol_basis $TOL_BASIS, tol_trunc $TOL_TRUNC, maxdim $MAXDIM, threads $(Threads.nthreads())")
check_parity_adapter()
@printf(
    "ranks  exact QTT rank at tol_trunc: t = 0 -> %d, t = T -> %d\n",
    optimal_rank(U0),
    optimal_rank(U_EXACT)
)

# warm-up (compilation), one step of every arm and symmetry, not recorded
for order in BUG_ORDERS, symmetry in (:Z2, :none)
    run_arm(:bug, order, symmetry, 1)
end
run_arm(:tdvp2, 0, :Z2, 1)

rows = Any[]
@printf(
    "\n%-6s %-5s %6s %9s %11s %6s %6s %11s %8s  %s\n",
    "method",
    "sym",
    "steps",
    "dt",
    "rel.err",
    "peakD",
    "finD",
    "back.grow",
    "sec",
    "note"
)
bug_rows = Dict{Int,Any}()
for order in BUG_ORDERS
    row = run_arm(:bug, order, :Z2, BUG_STEP_COUNT)
    control = run_arm(:bug, order, :none, BUG_STEP_COUNT)
    print_row(row)
    print_row(control)
    @printf(
        "       Z2 vs :none final field: rel. diff %.2e\n",
        relative_error(row.field, control.field)
    )
    bug_rows[order] = row
    push!(rows, row, control)
    flush(stdout)
end

# TDVP2 ladder, stopped once it matches the most accurate BUG run (or past the last count)
finite_bug_errors = [row.rel_error for row in values(bug_rows) if isfinite(row.rel_error)]
strictest_target = isempty(finite_bug_errors) ? 0.0 : minimum(finite_bug_errors)
tdvp_rows = Any[]
for step_count in TDVP_STEP_COUNTS
    row = run_arm(:tdvp2, 0, :Z2, step_count)
    print_row(row)
    push!(rows, row)
    push!(tdvp_rows, row)
    flush(stdout)
    row.rel_error <= strictest_target && break
end

println("\nmatched accuracy (Z2): TDVP2 steps to reach each BUG error at dt = $BUG_TIME_STEP")
for order in BUG_ORDERS
    target = bug_rows[order].rel_error
    matching = [row for row in tdvp_rows if row.rel_error <= target]
    if !isfinite(target)
        println("  bug$order: failed ($(bug_rows[order].failed))")
    elseif isempty(matching)
        @printf(
            "  bug%d  %d steps, error %.3e, %.2f s | TDVP2 not matched within %d steps (best %.3e)\n",
            order,
            BUG_STEP_COUNT,
            target,
            bug_rows[order].seconds,
            maximum(TDVP_STEP_COUNTS),
            minimum(row.rel_error for row in tdvp_rows)
        )
    else
        best = first(sort(matching; by = row -> row.steps))
        @printf(
            "  bug%d  %d steps, error %.3e, %.2f s | TDVP2 %d steps (%.0fx), error %.3e, %.2f s, backward growth %.2e\n",
            order,
            BUG_STEP_COUNT,
            target,
            bug_rows[order].seconds,
            best.steps,
            best.steps / BUG_STEP_COUNT,
            best.rel_error,
            best.seconds,
            best.backward_growth
        )
    end
end

isempty(OUT_DIR) || (
    mkpath(OUT_DIR);
    write_csv(
        joinpath(OUT_DIR, "heat_parity.csv"),
        [Base.structdiff(row, (field = nothing,)) for row in rows],
    )
)
