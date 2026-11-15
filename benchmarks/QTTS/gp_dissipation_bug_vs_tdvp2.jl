# Damped Gross-Pitaevskii vortex shedding: how many two-site TDVP steps match the accuracy BUG reaches
# with a large step (h = 0.1), as the damping gamma grows, with the error growth, the bond growth and
# the observables of every run in time. The GP counterpart of `heat_parity_bug_vs_tdvp2.jl`; no
# symmetry (`:none` QTT states).
#
# Problem:  d_t psi = (-i - gamma) H[psi, t] psi, H = -Delta/2 + V_paddle(t) - mu + g |psi|^2 (g = 1,
#           mu = 1, no trap), periodic box, 2^n points per axis, grouped QTT ordering, a paddle swept
#           along x and ramped down (`gp_shedding_problem` in common.jl, the fixture of
#           vortex_shedding.jl). Start: the uniform condensate relaxed around the resting paddle.
#           NONLINEAR: H is rebuilt from the state at every evaluation except where an arm lags it.
# Regime:   gamma = 0 is the unitary flow; gamma > 0 makes the flow dissipative with the rate
#           gamma lambda on a kinetic mode lambda (up to ~4 / dx^2). TDVP2's backward one-site
#           substep integrates the damping backward over h/2, so those modes grow by
#           ~exp(gamma lambda h / 2): the GP analogue of the heat equation's exp(nu lambda h / 2).
# Arms (each at its own step h; per gamma):
#   bug1    BUG order 1: the density frozen at H[psi_n, t_n] for the step (`frozen_flow`), the
#           engine's exponential root of that linear flow (`root = :exp`) -- lagged like TDVP2.
#   bug2    BUG order 2: trapezoid root, Newton-GMRES with the density rebuilt at every stage,
#           one basis correction (`qtt_bug_step!` defaults).
#   tdvp2   two-site TDVP, lagged density (`qtt_tdvp2_step!`), halving ladder of steps from
#           GD_TDVP_HS, stopped once it matches every BUG error of that gamma.
#   All arms: same maxdim and truncation tolerance (`tol_trunc`; BUG's tolerances scale with h as
#   `qtt_step_tolerance`, reference step 0.1).
# Reference: dense RK4 of the same finite-difference system (`gp_dense_rk4`, independent code) at
#           step GD_REFDT, one trajectory per gamma through the snapshot times. Its N, grand-canonical
#           F and vortex charges are computed densely (`reference_observables`), not via QTT code.
# Metric:   relative L2 state error and density error at every snapshot (every GD_SNAP); the
#           matched-accuracy summary uses the final time GD_T.
# Output (GD_OUT):
#   gp_steps.csv      one row per step: bond dimension, BUG frame widths (W, Z at the root bond),
#                     Newton / GMRES counts, TDVP2 backward amplification, discarded weight, wall
#   gp_snapshots.csv  one row per snapshot: errors, bond profile, observables (N, energies, F_gc,
#                     P_ext, vortex charges) next to the reference's N, F_gc and vortex charges
#   gp_reference.csv  the reference observables per (gamma, t), including t = 0
#   gp_dissipation.csv one row per run at the final time (the matched-accuracy table)
#   Plots: benchmarks/QTTS/plot_gp_dissipation.py <GD_OUT>.
# Timing:   the first step of every arm compiles; GD_WARMUP=1 runs one untimed step per arm first.
#           One run per point: wall times are indicative.
#
# ENV: GD_OUT (output directory, required), GD_N (bits per axis, 8 = L 16 = 256^2), GD_BOX (64),
#      GD_T (12.0), GD_SNAP (0.5, snapshots at 0, GD_SNAP, ..., GD_T), GD_GAMMAS ("0,0.1,1"), GD_BUG_H (0.1), GD_ORDERS ("1,2"),
#      GD_TDVP_HS ("0.1,0.05,0.025,0.0125,0.00625"), GD_MAXDIM (128), GD_TOLB (1e-6),
#      GD_TOLT (1e-8), GD_REFDT (1e-3), GD_RELAX (2.0), GD_WARMUP (1).

include(joinpath(@__DIR__, "common.jl"))
using Printf

haskey(ENV, "GD_OUT") || error("set GD_OUT to the output directory")
const OUTPUT_DIR = ENV["GD_OUT"]
const BITS = env_int("GD_N", 8)
const BOX = env_float("GD_BOX", 64.0)
const FINAL_TIME = env_float("GD_T", 12.0)
const SNAPSHOT_EVERY = env_float("GD_SNAP", 0.5)
const GAMMAS = env_list("GD_GAMMAS", "0,0.1,1")
const BUG_STEP = env_float("GD_BUG_H", 0.1)
const ORDERS = round.(Int, env_list("GD_ORDERS", "1,2"))
const TDVP_STEPS = env_list("GD_TDVP_HS", "0.1,0.05,0.025,0.0125,0.00625")
const MAXDIM = env_int("GD_MAXDIM", 128)
const TOL_BASIS = env_float("GD_TOLB", 1e-6)
const TOL_TRUNC = env_float("GD_TOLT", 1e-8)
const REFERENCE_STEP = env_float("GD_REFDT", 1e-3)
const RELAX_TIME = env_float("GD_RELAX", 2.0)
const WARMUP = env_int("GD_WARMUP", 1) == 1
# vortex charges are counted on at most 256 points per axis (as vortex_shedding.jl)
const VORTEX_STRIDE = max(1, 2^BITS ÷ 256)
mkpath(OUTPUT_DIR)

# every step size must land on the snapshot grid, so that snapshots are taken without a short step
for h in (BUG_STEP, TDVP_STEPS...)
    ratio = SNAPSHOT_EVERY / h
    abs(ratio - round(ratio)) < 1e-9 ||
        error("GD_SNAP = $SNAPSHOT_EVERY is not a multiple of h = $h")
end
# t = 0 is a snapshot too: every run's curves start from the shared initial state
const SNAPSHOT_TIMES = collect(0.0:SNAPSHOT_EVERY:(FINAL_TIME+1e-12))

"One step of arm `name` (`:bug1`, `:bug2`, `:tdvp2`) of the damped GP flow of `model`."
function arm_step(name::Symbol, model)
    flow = GPFlow(model)
    name === :bug1 && return (psi, t, h) -> qtt_bug_step!(
        psi,
        frozen_flow(flow, qtt_cores(psi), t),
        t,
        h;
        order = 1,
        root = :exp,
        maxdim = MAXDIM,
        tol_basis = TOL_BASIS,
        tol_trunc = TOL_TRUNC,
    )
    name === :bug2 && return (psi, t, h) -> qtt_bug_step!(
        psi,
        flow,
        t,
        h;
        order = 2,
        maxdim = MAXDIM,
        tol_basis = TOL_BASIS,
        tol_trunc = TOL_TRUNC,
    )
    name === :tdvp2 && return (psi, t, h) ->
        qtt_tdvp2_step!(psi, flow, t, h; maxdim = MAXDIM, tol_trunc = TOL_TRUNC)
    throw(ArgumentError("unknown arm $name"))
end

"A field of the step report, or `default` when the arm does not report it (NaN keeps a CSV column numeric)."
report_field(report, key, default = NaN) =
    hasproperty(report, key) ? getproperty(report, key) : default

"Vortex charges (n_plus, n_minus) of a grid field (flattened on `ix + 1 + Nx iy`), subsampled."
function vortex_charges(field::AbstractVector)
    grid_field = reshape(field, 2^BITS, 2^BITS)[1:VORTEX_STRIDE:end, 1:VORTEX_STRIDE:end]
    plus, minus, _ = vortex_count(grid_field)
    return plus, minus
end

"""
N, the grand-canonical F = <psi|H_lin(t)|psi> dx dy + g/2 sum |psi|^4 dx dy (H_lin includes the
paddle and -mu, as `gp_observables`' F_gc) and the vortex charges of the dense field `field`.
"""
function reference_observables(model, grid, field::AbstractVector, t::Real)
    cell = grid.dx * grid.dy
    linear = gp_sparse_linear(model, t)
    free_energy = cell * (real(dot(field, linear * field)) + model.g / 2 * sum(abs2, abs2.(field)))
    plus, minus = vortex_charges(field)
    return (
        N = cell * sum(abs2, field),
        F_gc = free_energy,
        vortices_plus = plus,
        vortices_minus = minus,
    )
end

"""
The dense reference through the snapshot times from `start_cores`: the states and their observables
by snapshot time; every observable row is also appended to `reference_table`.
"""
function reference_trajectory!(reference_table, gamma, model, grid, start_cores)
    states = Dict{Float64,Vector{ComplexF64}}()
    observables = Dict{Float64,NamedTuple}()
    state = grid_vec(start_cores, grid)
    time = 0.0
    for snapshot in SNAPSHOT_TIMES
        snapshot > time && (state = gp_dense_rk4(model, state, time, snapshot; dt = REFERENCE_STEP))
        time = snapshot
        states[snapshot] = copy(state)
        observables[snapshot] = reference_observables(model, grid, state, snapshot)
        push!(reference_table, merge((gamma = gamma, t = snapshot), observables[snapshot]))
    end
    return states, observables
end

"""
Run `name` at step `h` through the snapshot times from `start_cores`. Every step goes to
`step_rows`, every snapshot (errors against `references[t]`, observables) to `snapshot_rows`.
Returns the final-time row.
"""
function run_arm!(
    step_rows,
    snapshot_rows,
    gamma,
    name::Symbol,
    h::Real,
    model,
    grid,
    start_cores,
    references,
    reference_rows,
)
    step! = arm_step(name, model)
    psi = qtt_mps(start_cores)
    t, steps, wall, peak_chi, backward_max = 0.0, 0, 0.0, maximum(bond_dims(psi)), 1.0
    failed = ""
    labels = (gamma = gamma, arm = String(name), h = h)
    last_snapshot = nothing
    for snapshot in SNAPSHOT_TIMES
        while t < snapshot - 1e-9
            report = nothing
            seconds = @elapsed try
                report = step!(psi, t, h)
            catch error
                failed = first(split(sprint(showerror, error), '\n'))
            end
            isempty(failed) || break
            backward_max = max(backward_max, report_field(report, :A_max, 1.0))
            wall += seconds
            t += h
            steps += 1
            chi = maximum(bond_dims(psi))
            peak_chi = max(peak_chi, chi)
            # BUG: the frame widths at the root bond (W, Z) and the root solve; TDVP2: A_max
            frame = report_field(report, :frame_width, (NaN, NaN))
            push!(
                step_rows,
                merge(
                    labels,
                    (
                        step = steps,
                        t = t,
                        chi = chi,
                        frame_W = frame[1],
                        frame_Z = frame[2],
                        discarded = report_field(report, :discarded),
                        A_max = report_field(report, :A_max),
                        newton = report_field(report, :newton),
                        gmres = report_field(report, :gmres),
                        converged = report_field(report, :converged, ""),
                        wall_step = seconds,
                    ),
                ),
            )
            isfinite(norm(psi)) || (failed = "non-finite state at t = $t"; break)
        end
        isempty(failed) || break
        cores = qtt_cores(psi)
        field = grid_vec(cores, grid)
        reference = references[snapshot]
        observed = gp_observables(model, cores, snapshot; residual = false)
        plus, minus = vortex_charges(field)
        expected = reference_rows[snapshot]
        last_snapshot = merge(
            labels,
            (
                t = snapshot,
                steps = steps,
                err_state = norm(field - reference) / norm(reference),
                err_density = norm(abs2.(field) - abs2.(reference)) / norm(abs2.(reference)),
                chi = maximum(bond_dims(psi)),
                chi_peak = peak_chi,
                chi_profile = join(bond_dims(psi), ";"),
                N = observed.N,
                E_kin = observed.E_kin,
                E_int = observed.E_int,
                E_pad = observed.E_pad,
                F_gc = observed.F_gc,
                P_ext = observed.P_ext,
                vortices_plus = plus,
                vortices_minus = minus,
                ref_N = expected.N,
                ref_F_gc = expected.F_gc,
                ref_vortices_plus = expected.vortices_plus,
                ref_vortices_minus = expected.vortices_minus,
                A_max = backward_max,
                wall = wall,
            ),
        )
        push!(snapshot_rows, last_snapshot)
    end
    reached_end =
        isempty(failed) && last_snapshot !== nothing && last_snapshot.t >= FINAL_TIME - 1e-9
    return merge(
        labels,
        (
            steps = steps,
            err_state = reached_end ? last_snapshot.err_state : Inf,
            err_density = reached_end ? last_snapshot.err_density : Inf,
            chi_peak = peak_chi,
            chi_final = reached_end ? last_snapshot.chi : -1,
            A_max = backward_max,
            wall = wall,
            failed = failed,
        ),
    )
end

print_row(row) = @printf(
    "gamma %-5g %-6s h %-8g steps %5d  err %.3e  rho err %.3e  chi %4d/%4d  A_max %.2e  %8.1f s  %s\n",
    row.gamma,
    row.arm,
    row.h,
    row.steps,
    row.err_state,
    row.err_density,
    row.chi_peak,
    row.chi_final,
    row.A_max,
    row.wall,
    row.failed
)

println(
    "damped GP vortex shedding: 2^$BITS x 2^$BITS (L = $(2BITS)), box $BOX, T = $FINAL_TIME, ",
    "snapshots every $SNAPSHOT_EVERY, gammas $GAMMAS, BUG h = $BUG_STEP, maxdim $MAXDIM, ",
    "tol_basis $TOL_BASIS, tol_trunc $TOL_TRUNC, threads $(Threads.nthreads())",
)
final_rows, step_rows, snapshot_rows, reference_table =
    NamedTuple[], NamedTuple[], NamedTuple[], NamedTuple[]
"Write every table so far (the job can be read while it runs)."
function write_tables()
    write_csv(joinpath(OUTPUT_DIR, "gp_dissipation.csv"), final_rows)
    write_csv(joinpath(OUTPUT_DIR, "gp_steps.csv"), step_rows)
    write_csv(joinpath(OUTPUT_DIR, "gp_snapshots.csv"), snapshot_rows)
    write_csv(joinpath(OUTPUT_DIR, "gp_reference.csv"), reference_table)
end
summary_lines = String[]
for gamma in GAMMAS
    grid, model, start_cores =
        gp_shedding_problem(BITS, BOX; gamma = gamma, relax_time = RELAX_TIME, maxdim = MAXDIM)
    kinetic_max = 2 / grid.dx^2 + 2 / grid.dy^2       # largest eigenvalue of -Delta/2 (stencil)
    @printf(
        "\ngamma %g: start chi %d, kinetic lambda_max %.1f, TDVP2 backward bound exp(gamma lambda h/2) at h = %g: %.2e\n",
        gamma,
        maximum(tt_ranks(start_cores)),
        kinetic_max,
        BUG_STEP,
        exp(gamma * kinetic_max * BUG_STEP / 2)
    )
    reference_seconds = @elapsed references, reference_rows =
        reference_trajectory!(reference_table, gamma, model, grid, start_cores)
    @printf("reference (dense RK4, dt %g) in %.1f s\n", REFERENCE_STEP, reference_seconds)
    write_tables()
    flush(stdout)
    if WARMUP           # compile every arm once on a short step, not recorded
        for name in (Symbol.("bug" .* string.(ORDERS))..., :tdvp2)
            arm_step(name, model)(qtt_mps(start_cores), 0.0, 1e-3)
        end
    end
    bug_errors = Dict{Int,Float64}()
    for order in ORDERS
        row = run_arm!(
            step_rows,
            snapshot_rows,
            gamma,
            Symbol("bug$order"),
            BUG_STEP,
            model,
            grid,
            start_cores,
            references,
            reference_rows,
        )
        print_row(row)
        push!(final_rows, row)
        bug_errors[order] = row.err_state
        write_tables()
        flush(stdout)
    end
    finite_errors = filter(isfinite, collect(values(bug_errors)))
    strictest = isempty(finite_errors) ? 0.0 : minimum(finite_errors)
    tdvp_rows = NamedTuple[]
    for h in TDVP_STEPS
        row = run_arm!(
            step_rows,
            snapshot_rows,
            gamma,
            :tdvp2,
            h,
            model,
            grid,
            start_cores,
            references,
            reference_rows,
        )
        print_row(row)
        push!(final_rows, row)
        push!(tdvp_rows, row)
        write_tables()
        flush(stdout)
        row.err_state <= strictest && break
    end
    for order in ORDERS
        target = bug_errors[order]
        matching =
            sort([row for row in tdvp_rows if row.err_state <= target]; by = row -> row.steps)
        bug_steps = round(Int, FINAL_TIME / BUG_STEP)
        line =
            !isfinite(target) ? @sprintf("gamma %g bug%d failed", gamma, order) :
            isempty(matching) ?
            @sprintf(
                "gamma %g bug%d: %d steps, err %.3e | TDVP2 not matched down to h = %g (best %.3e)",
                gamma,
                order,
                bug_steps,
                target,
                minimum(TDVP_STEPS),
                minimum(row.err_state for row in tdvp_rows)
            ) :
            @sprintf(
                "gamma %g bug%d: %d steps, err %.3e | TDVP2 %d steps (%.0fx, h = %g), err %.3e, A_max %.2e",
                gamma,
                order,
                bug_steps,
                target,
                first(matching).steps,
                first(matching).steps / bug_steps,
                first(matching).h,
                first(matching).err_state,
                first(matching).A_max
            )
        push!(summary_lines, line)
    end
end
println("\nmatched accuracy: TDVP2 steps to reach each BUG error at h = $BUG_STEP")
foreach(println, summary_lines)
println("GP-DISSIPATION-DONE")
