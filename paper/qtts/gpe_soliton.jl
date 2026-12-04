# Paper driver, Figure 6 (QTT side, plan §6.2): the conservative traveling bright soliton of the
# focusing GPE as a nonlinear sanity test, BUG orders 2-4 and the TDVP2 baselines.
#
# Equation: d_t psi = -i H[psi] psi, H = -Delta/2 + g |psi|^2, g = -1, gamma = 0, mu = 0, no trap,
#   no paddle (`gp_model(...; gnl = -1, gamma = 0, mu = 0, omega = 0)`), on the periodic box
#   [-32, 32) x [-Ly/2, Ly/2) with 2^nx x 2^ny points, grouped QTT ordering. The start is uniform in y
#   (2^ny = 4 points by default), so the y Laplacian annihilates it and the dynamics is the 1D
#   equation exactly: a y-uniform embedding of a 1D test, NOT a 2D localised soliton (§6.2).
# Start: psi(x, 0) = a sech(a (x - x0)) exp(i v x), a = 1, v = 1, x0 = -8; continuum solution
#   psi(x, t) = a sech(a (x - x0 - v t)) exp(i (v x + (a^2 - v^2) t / 2)) on the real line (the box
#   tails are ~e^-24, below every reported error; checked by the continuum error column).
# Reference (temporal error): the SAME semidiscrete system (FD Laplacian, same grid) by dense RK4 at
#   PS_REF_DT (`gp_dense_rk4`, benchmarks/QTTS/common.jl), its error estimated by a run at half the step
#   (`reference_error_estimate`).
# Methods: bugP `qtt_bug_step!(GPFlow)` (nonlinear stages, the order's default root); tdvp2_lagged
#   (`qtt_tdvp2_step!`, density held at t_n: the ablation); tdvp2_mid (exponential midpoint
#   predictor-corrector with TDVP2 sub-steps: temporally consistent, order 2); tdvp2_cf3 / tdvp2_cf4
#   (commutator-free Magnus with TDVP2 sub-steps); split_tdvp; and the full-grid split_step,
#   split_step4, cn_newton, cn_newton_dense, cn_newton_gmres (paper/classical/gpe_classical.jl;
#   all methods: gpe_methods.jl). Snapshots also record the compressed density's rank and its
#   nonlinear action error (§6.1, `gp_density_audit`).
# Observables per observation time: relative complex-field error against the reference (the main
#   error, no phase removed), density error, phase-aligned field error, continuum error against the
#   analytic soliton; mass N, energy E = int |psi_x|^2/2 + g |psi|^4 / 2, momentum, centre, rms width,
#   peak density (discrete, on the same FD operator).
# Output (PS_OUT): runs.csv (§8), steps.csv, snapshots.csv, profiles.csv (Fig. 6a), metadata.txt.
# ENV: PS_OUT PS_BITS_X ("10") PS_BITS_Y (2) PS_T (16) PS_OBS (2) PS_HS ("0.2,0.1,0.05")
#      PS_METHODS ("bug2,bug3,bug4,tdvp2_lagged,tdvp2_mid,tdvp2_cf4") PS_TOL_BASIS (1e-6)
#      PS_TOL_TRUNC (1e-8) PS_TOL_STAGE (1e-10) PS_TDVP_TRUNC (1e-10) PS_TDVP_KRYLOV (1e-12)
#      PS_MAXDIM (128) PS_REF_DT (1e-4) PS_RUN_TIMEOUT (86400) PS_PROFILE_H (largest h: the step
#      whose density profiles go to profiles.csv, with the reference's and the analytic soliton's)
#      PS_KRYLOV_MODE (arnoldi: the local Krylov recurrence of every BUG arm (paper/common/bug_options.jl, USER 12-03))

include(joinpath(@__DIR__, "..", "..", "benchmarks", "QTTS", "common.jl"))
include(joinpath(@__DIR__, "..", "common", "records.jl"))
include(joinpath(@__DIR__, "..", "common", "bug_options.jl"))
include(joinpath(@__DIR__, "qtt_runner.jl"))
include(joinpath(@__DIR__, "gpe_diagnostics.jl"))
include(joinpath(@__DIR__, "gpe_methods.jl"))
using Printf

float_list(name, default) = [parse(Float64, strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]
string_list(name, default) = [String(strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]

haskey(ENV, "PS_OUT") || error("set PS_OUT")
const OUTPUT_DIR = ENV["PS_OUT"]
const BITS_X_LIST = [parse(Int, item) for item in string_list("PS_BITS_X", "10")]
const BITS_Y = parse(Int, get(ENV, "PS_BITS_Y", "2"))
const FINAL_TIME = parse(Float64, get(ENV, "PS_T", "16"))
const OBSERVATION_INTERVAL = parse(Float64, get(ENV, "PS_OBS", "2"))
const STEP_SIZES = float_list("PS_HS", "0.2,0.1,0.05")
const METHODS = string_list("PS_METHODS", "bug2,bug3,bug4,tdvp2_lagged,tdvp2_mid,tdvp2_cf4")
const TOL_BASIS = parse(Float64, get(ENV, "PS_TOL_BASIS", "1e-6"))
const TOL_TRUNC = parse(Float64, get(ENV, "PS_TOL_TRUNC", "1e-8"))
const TOL_STAGE = parse(Float64, get(ENV, "PS_TOL_STAGE", "1e-10"))
const TDVP_TRUNC = parse(Float64, get(ENV, "PS_TDVP_TRUNC", "1e-10"))
const TDVP_KRYLOV = parse(Float64, get(ENV, "PS_TDVP_KRYLOV", "1e-12"))
const MAXDIM = parse(Int, get(ENV, "PS_MAXDIM", "128"))
const REFERENCE_STEP = parse(Float64, get(ENV, "PS_REF_DT", "1e-4"))
const RUN_TIMEOUT = parse(Float64, get(ENV, "PS_RUN_TIMEOUT", "86400"))
# Fig. 6(a): density profiles along x (the y-uniform field averaged over y) of every method at ONE step
# size, with the reference and the analytic soliton, at every observation time (profiles.csv)
const PROFILE_STEP = parse(Float64, get(ENV, "PS_PROFILE_H", string(maximum(STEP_SIZES))))
const AMPLITUDE, VELOCITY, START_CENTRE, COUPLING = 1.0, 1.0, -8.0, -1.0
const BOX_X, BOX_Y = (-32.0, 32.0), (-1.0, 1.0)

"The continuum soliton at `(x, t)` (§6.2)."
soliton(x, time) = AMPLITUDE * sech(AMPLITUDE * (x - START_CENTRE - VELOCITY * time)) *
                   cis(VELOCITY * x + (AMPLITUDE^2 - VELOCITY^2) * time / 2)

"One grid: model, start samples and QTT, FD operators for the observables."
function soliton_problem(bits_x)
    grid = qtt_grid(bits_x, BITS_Y; x = BOX_X, y = BOX_Y)
    model = gp_model(grid; gnl = COUPLING, gamma = 0.0, mu = 0.0, omega = 0.0)
    xs, ys = qtt_coords(grid)
    start = ComplexF64[soliton(x, 0.0) for x in xs, _ in ys]
    cores = grid_to_qtt(vec(start), grid; tol = 1e-13)
    return (
        bits_x = bits_x, grid = grid, model = model, xs = collect(xs), start = start, cores = cores,
        fit_error = norm(qtt_values(cores, grid) - start) / norm(start),
        second_x = sparse_stencil(2^bits_x, grid.dx, 2, :periodic),
        second_y = sparse_stencil(2^BITS_Y, grid.dy, 2, :periodic),
        first_x = sparse_stencil(2^bits_x, grid.dx, 1, :periodic), cell = qtt_cell(grid),
    )
end

"The discrete physical observables of a grid field (same FD operator as the model)."
function soliton_observables(problem, field)
    density = abs2.(field)
    laplacian = problem.second_x * field + field * transpose(problem.second_y)
    mass = problem.cell * sum(density)
    weights = vec(sum(density; dims = 2)) ./ sum(density)
    centre = sum(weights .* problem.xs)
    return (
        mass = mass,
        energy = problem.cell * (0.5 * real(sum(conj.(field) .* (-laplacian))) + COUPLING / 2 * sum(density .^ 2)),
        momentum = problem.cell * imag(sum(conj.(field) .* (problem.first_x * field))),
        centre = centre, width = sqrt(sum(weights .* (problem.xs .- centre) .^ 2)),
        peak_density = maximum(density),
    )
end

# the methods (QTT steppers, classical names, the full-grid march): gpe_methods.jl
const KRYLOV_MODE = paper_krylov_mode("PS_KRYLOV_MODE", "arnoldi")
const SETTINGS = (maxdim = MAXDIM, tol_basis = TOL_BASIS, tol_trunc = TOL_TRUNC, tol_stage = TOL_STAGE,
                  tdvp_trunc = TDVP_TRUNC, tdvp_krylov = TDVP_KRYLOV,
                  variant_keywords = bug_variant("default"; krylov_mode = KRYLOV_MODE))
any(in(CLASSICAL_METHOD_NAMES), METHODS) && include(joinpath(@__DIR__, "..", "classical", "gpe_classical.jl"))

"""
One full-grid arm (`classical_march`): one untimed step first (compilation), then the timed march
through the observation times; the §8 row records setup (plans, first factorisation), wall, memory and
the Newton / linear iterations.
"""
function run_classical_arm(method, problem, step_size, observation_times, observe_field, reference_error, setup_seconds)
    _, order = parse_gpe_method(method)
    run_id = run_identifier("soliton", method, order, step_size, (problem.bits_x, BITS_Y, FINAL_TIME), 0)
    PROFILE_RUN[] = isapprox(step_size, PROFILE_STEP) ? (run_id, method, step_size) : nothing
    summary, failure = guarded(() -> classical_march(method, problem.model, problem.start, step_size, observation_times,
                                                     observe_field, tables.snapshots, run_id))
    PROFILE_RUN[] = nothing
    row = merge(provenance(), Dict{Symbol,Any}(
        :run_id => run_id, :model => "gpe_soliton", :method => method, :order => order, :symmetry => "none",
        :N_x => 2^problem.bits_x, :N_y => 2^BITS_Y, :T => FINAL_TIME, :h => step_size, :gamma => 0.0,
        :g => COUPLING, :mu => 0.0, :initial_state_id => "sech_a1_v1_x0m8", :seed => 0,
        :reference_id => "rk4_dt$(REFERENCE_STEP)_N$(2^problem.bits_x)x$(2^BITS_Y)",
        :reference_error_estimate => reference_error, :completed => failure == "", :failure_reason => failure,
        :error_metric => "E_field", :n_steps => round(Int, FINAL_TIME / step_size),
        :root_tol => startswith(method, "cn_newton") ? 1e-12 : nothing,
    ))
    if summary !== nothing
        row[:error_final], row[:error_max], row[:wall_seconds] = summary.error_final, summary.error_max, summary.wall
        row[:setup_seconds], row[:peak_memory_bytes] = summary.setup, summary.memory
        row[:timing_breakdown] = "newton_iterations=$(summary.newton);linear_iterations=$(summary.solves)"
    end
    write_row(tables.runs, row)
    @printf("ARM %s completed=%s err=%s wall=%s\n", run_id, failure == "",
            summary === nothing ? "-" : @sprintf("%.3e", summary.error_final),
            summary === nothing ? failure : @sprintf("%.2f", summary.wall))
end

const SNAPSHOT_FIELDS = [
    :run_id, :time, :error_field, :error_density, :error_phase_aligned, :error_continuum, :mass,
    :mass_drift, :energy, :energy_drift, :momentum, :centre, :centre_exact, :width, :peak_density,
    :max_bond, :bond_profile, :density_rank, :density_action_error,
]
const PROFILE_FIELDS = [:run_id, :method, :h, :N_x, :time, :x_first, :dx, :density]
# (run_id, method, h) of the arm whose profiles are being recorded (nothing: none, e.g. a warm-up)
const PROFILE_RUN = Ref{Any}(nothing)

"Append the y-averaged density along x of `field` at `time` to profiles.csv."
function write_profile(problem, run_id, method, step_size, time, field)
    write_row(tables.profiles, Dict{Symbol,Any}(
        :run_id => run_id, :method => method, :h => step_size, :N_x => 2^problem.bits_x, :time => time,
        :x_first => problem.xs[1], :dx => problem.grid.dx, :density => vec(sum(abs2.(field); dims = 2)) ./ 2^BITS_Y,
    ))
end

mkpath(OUTPUT_DIR)
write_metadata(OUTPUT_DIR, Dict(
    "PS_BITS_X" => BITS_X_LIST, "PS_BITS_Y" => BITS_Y, "PS_T" => FINAL_TIME, "PS_OBS" => OBSERVATION_INTERVAL,
    "PS_HS" => STEP_SIZES, "PS_METHODS" => METHODS, "PS_TOL_BASIS" => TOL_BASIS, "PS_TOL_TRUNC" => TOL_TRUNC,
    "PS_TOL_STAGE" => TOL_STAGE, "PS_TDVP_TRUNC" => TDVP_TRUNC, "PS_TDVP_KRYLOV" => TDVP_KRYLOV,
    "PS_MAXDIM" => MAXDIM, "PS_REF_DT" => REFERENCE_STEP, "PS_KRYLOV_MODE" => KRYLOV_MODE,
))
tables = (
    runs = run_table(OUTPUT_DIR),
    steps = CsvTable(joinpath(OUTPUT_DIR, "steps.csv"), QTT_STEP_FIELDS),
    snapshots = CsvTable(joinpath(OUTPUT_DIR, "snapshots.csv"), SNAPSHOT_FIELDS),
    profiles = CsvTable(joinpath(OUTPUT_DIR, "profiles.csv"), PROFILE_FIELDS),
)
observation_times = collect(OBSERVATION_INTERVAL:OBSERVATION_INTERVAL:(FINAL_TIME+1e-12))
for step_size in STEP_SIZES
    ratio = OBSERVATION_INTERVAL / step_size
    abs(ratio - round(ratio)) < 1e-9 || error("PS_OBS is not a multiple of h = $step_size")
end
warmed = Set{Tuple}()
for bits_x in BITS_X_LIST
    setup_seconds = @elapsed problem = soliton_problem(bits_x)
    initial = soliton_observables(problem, problem.start)
    # the semidiscrete reference at every observation time, and its error at T by halving its step
    reference_seconds = @elapsed begin
        references = Dict{Float64,Matrix{ComplexF64}}()
        state, previous = vec(problem.start), 0.0
        for time in observation_times
            state = gp_dense_rk4(problem.model, state, previous, time; dt = REFERENCE_STEP)
            references[round(time; digits = 10)] = reshape(copy(state), size(problem.start))
            previous = time
        end
        halved = gp_dense_rk4(problem.model, vec(problem.start), 0.0, FINAL_TIME; dt = REFERENCE_STEP / 2)
        final_reference = references[round(observation_times[end]; digits = 10)]
        reference_error = norm(vec(final_reference) - halved) / norm(halved)
    end
    @printf("GRID %d x %d dx %.4g fit %.2e start rank %d reference %.1fs (error estimate %.2e) N %.12f E %.12f\n",
            2^bits_x, 2^BITS_Y, problem.grid.dx, problem.fit_error, maximum(tt_ranks(problem.cores)), reference_seconds,
            reference_error, initial.mass, initial.energy)
    # the reference and analytic profiles at t = 0 and every observation time (Fig. 6a)
    for time in [0.0; observation_times]
        exact = ComplexF64[soliton(x, time) for x in problem.xs, _ = 1:2^BITS_Y]
        write_profile(problem, "exact_Nx$(2^bits_x)", "exact", 0.0, time, exact)
        time > 0 && write_profile(problem, "reference_Nx$(2^bits_x)", "reference", REFERENCE_STEP, time,
                                  references[round(time; digits = 10)])
    end
    flow = GPFlow(problem.model)
    # §6.1: the compressed density's rank and its nonlinear action error |g| ||(rho_QTT - |psi|^2) psi|| / ||psi||
    function observe(psi, time)
        error_now, row = observe_field(qtt_values(qtt_cores(psi), problem.grid), time, bond_dims(psi))
        density, _ = gp_density(problem.model, qtt_cores(psi))
        row[:density_rank] = maximum(tt_ranks(density); init = 1)
        row[:density_action_error] = gp_density_audit(problem.model, qtt_cores(psi))
        return error_now, row
    end
    function observe_field(field, time, bonds = Int[])
        reference = references[round(time; digits = 10)]
        exact = ComplexF64[soliton(x, time) for x in problem.xs, _ = 1:2^BITS_Y]
        values = soliton_observables(problem, field)
        PROFILE_RUN[] === nothing || write_profile(problem, PROFILE_RUN[]..., time, field)
        error_field = norm(field - reference) / norm(reference)
        aligned = norm(field - cis(angle(dot(reference, field))) * reference) / norm(reference)
        return error_field, Dict{Symbol,Any}(
            :error_field => error_field, :error_density => norm(abs2.(field) - abs2.(reference)) / norm(abs2.(reference)),
            :error_phase_aligned => aligned, :error_continuum => norm(field - exact) / norm(exact),
            :mass => values.mass, :mass_drift => values.mass - initial.mass, :energy => values.energy,
            :energy_drift => values.energy - initial.energy, :momentum => values.momentum,
            :centre => values.centre, :centre_exact => START_CENTRE + VELOCITY * time,
            :width => values.width, :peak_density => values.peak_density,
            :max_bond => isempty(bonds) ? nothing : maximum(bonds), :bond_profile => isempty(bonds) ? nothing : bonds,
        )
    end
    for entry in METHODS, step_size in STEP_SIZES
        if entry in CLASSICAL_METHOD_NAMES
            run_classical_arm(entry, problem, step_size, observation_times, observe_field, reference_error, setup_seconds)
            continue
        end
        method, order = parse_gpe_method(entry)
        is_bug = method in ("bug", "bug_frozen")        # bug_frozen: the §6.1 frozen-density ablation
        configuration = (bits_x, BITS_Y, FINAL_TIME, TOL_BASIS, TOL_TRUNC, TOL_STAGE, TDVP_TRUNC, TDVP_KRYLOV, MAXDIM)
        run_id = run_identifier("soliton", method, order, step_size, configuration, 0)
        arm_stepper = gpe_stepper(method, order, flow, problem.model, SETTINGS)
        if !((entry, bits_x) in warmed)
            # a failed warm-up (a diverging first step) must not end the job: the next step size warms
            # the method instead (pf4order 18365279_5 died in an unguarded TDVP2 warm-up)
            _, warmup_failure = guarded(() -> run_qtt_arm(nothing, run_id, problem.cores, arm_stepper, step_size, FINAL_TIME, observation_times, observe; is_bug = is_bug))
            isempty(warmup_failure) ? push!(warmed, (entry, bits_x)) : println("WARMUP-FAILED $run_id: $warmup_failure")
        end
        PROFILE_RUN[] = isapprox(step_size, PROFILE_STEP) ? (run_id, entry, step_size) : nothing
        summary, failure = guarded(() -> run_qtt_arm(
            tables, run_id, problem.cores, arm_stepper, step_size, FINAL_TIME, observation_times, observe;
            is_bug = is_bug, timeout = RUN_TIMEOUT, divergence_norm = 1e3 * norm(problem.start)))
        PROFILE_RUN[] = nothing
        row = merge(provenance(), Dict{Symbol,Any}(
            :run_id => run_id, :model => "gpe_soliton", :method => method, :order => order,
            :symmetry => "none", :N_x => 2^bits_x, :N_y => 2^BITS_Y, :T => FINAL_TIME, :h => step_size,
            :gamma => 0.0, :g => COUPLING, :mu => 0.0, :initial_state_id => "sech_a1_v1_x0m8",
            :seed => 0, :basis_tol => is_bug ? TOL_BASIS : nothing,
            :trunc_tol => is_bug ? TOL_TRUNC : TDVP_TRUNC, :stage_tol => is_bug ? TOL_STAGE : nothing,
            :root_tol => is_bug ? nothing : TDVP_KRYLOV, :maxdim => MAXDIM,
            :reference_id => "rk4_dt$(REFERENCE_STEP)_N$(2^bits_x)x$(2^BITS_Y)",
            :reference_error_estimate => reference_error, :setup_seconds => setup_seconds,
            :completed => failure == "", :failure_reason => failure, :error_metric => "E_field",
            :density_tol => problem.model.rho_tol,
        ))
        is_bug ? merge!(row, bug_option_record("default", order; krylov_mode = KRYLOV_MODE)) :
            (row[:expansion_mode] = entry; row[:root_method] = "dense_expv")
        is_bug && (row[:root_method] = string(qtt_root_for_order(order)))
        method == "bug_frozen" && (row[:expansion_mode] = "frozen_density;" * row[:expansion_mode])
        summary_into_row!(row, summary)
        write_row(tables.runs, row)
        @printf("ARM %s completed=%s err=%s wall=%s\n", run_id, failure == "",
                summary === nothing ? "-" : @sprintf("%.3e", summary[:error_final]),
                summary === nothing ? failure : @sprintf("%.1f", summary[:wall_seconds]))
    end
end
println("PAPER-SOLITON-DONE")
