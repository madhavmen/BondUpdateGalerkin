# Paper driver, Figures 4-5 (QTT side): the periodic 2D heat equation, BUG orders 1-4 (the heat
# basis setting, paper/common/bug_options.jl) and two-site TDVP, per diffusivity, grid and step.
#
# Problem (§5.1): d_t u = A u, A = nu (L_x (x) I + I (x) L_y), the centred three-point Laplacian on
#   the periodic square [-1, 1)^2 (length 2), N = 2^n points per axis, dx = 2 / N, grouped QTT
#   ordering (`qtt_grid`, `qtt_d(...; bc = :periodic)`). Linear, real, A = A' <= 0, eigenvalues
#   lambda_kl = -(4 nu / dx^2)(sin^2(pi k/N) + sin^2(pi l/N)), Lambda = 8 nu / dx^2.
# Start (PH_INIT): `multiscale` (two Gaussian blobs, a ring and an oscillating packet: smooth,
#   nonseparable), `localized` (a narrow Gaussian and a smoothed square, sharper), `mode` (one
#   Fourier mode, operator sanity only). The same physical function on every grid; the initial QTT is
#   the TT-SVD of the grid samples at 1e-12 (its fit error recorded; dense samples, so grids up to
#   2^11 per axis).
# Reference: the exact semidiscrete propagator, per axis exp(t nu L_1D) from the eigendecomposition
#   of the dense periodic 1D Laplacian (the Fourier multiplier exp(t lambda_kl) on the same grid).
# Methods: bugP `qtt_bug_step!` of `LinearFlow(A)`, exponential root (`root = :exp`), tolerances
#   step-scaled by `qtt_step_tolerance`; tdvp2 `qtt_tdvp2_step!`, its own per-cut truncation and
#   local exponential tolerance, recording every backward substep's amplification
#   ||M_after|| / ||M_before|| (§5.2 item 2).
# Errors: E_u = ||u - u_ref|| / ||u_ref|| at every observation time; error_final at T, error_max
#   over the observation times (trajectory error); mass (zero mode), L2 norm, minimum (positivity).
# Output (PH_OUT): runs.csv (§8), steps.csv, snapshots.csv, reference.csv, metadata.txt.
#
# ENV: PH_OUT (required) PH_BITS ("8") PH_NUS ("1e-2") PH_INIT (multiscale) PH_T (1) PH_OBS (0.25)
#      PH_METHODS ("bug1,bug2,bug3,bug4,tdvp2") PH_HS ("0.25,0.125") PH_TDVP_HS (= PH_HS)
#      PH_TOL_BASIS (1e-6) PH_TOL_TRUNC (1e-8) PH_TDVP_TRUNC (1e-10) PH_TDVP_KRYLOV (1e-10)
#      PH_MAXDIM (128) PH_VARIANTS (the heat setting `problem_variant(:heat)`, "fixed_cbe_w4_r2_k0":
#      a capped Krylov chain costs this stiff problem its order, paper/common/bug_options.jl)
#      PH_RUN_TIMEOUT (86400) PH_WARMUP (1)
#      PH_TOL_SCALING (order | fixed: `qtt_bug_step!(tol_scaling)`; order multiplies BUG's tolerances by
#      (h/0.1)^(p+1) for the order tests, fixed keeps them constant in h as TDVP2's are -- the timed
#      comparisons, USER 12-03)
#      PH_KRYLOV_MODE (arnoldi: the local Krylov recurrence of every BUG arm (paper/common/bug_options.jl, USER 12-03))

include(joinpath(@__DIR__, "..", "..", "benchmarks", "QTTS", "common.jl"))
include(joinpath(@__DIR__, "..", "common", "records.jl"))
include(joinpath(@__DIR__, "..", "common", "bug_options.jl"))
include(joinpath(@__DIR__, "heat_problem.jl"))
using Printf

float_list(name, default) = [parse(Float64, strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]
int_list(name, default) = [parse(Int, strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]
string_list(name, default) = [String(strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]

haskey(ENV, "PH_OUT") || error("set PH_OUT to the output directory")
const OUTPUT_DIR = ENV["PH_OUT"]
const BITS_LIST = int_list("PH_BITS", "8")
const DIFFUSIVITIES = float_list("PH_NUS", "1e-2")
const INITIAL_ID = get(ENV, "PH_INIT", "multiscale")
const FINAL_TIME = parse(Float64, get(ENV, "PH_T", "1"))
const OBSERVATION_INTERVAL = parse(Float64, get(ENV, "PH_OBS", "0.25"))
const METHODS = string_list("PH_METHODS", "bug1,bug2,bug3,bug4,tdvp2")
const BUG_STEPS = float_list("PH_HS", "0.25,0.125")
const TDVP_STEPS = float_list("PH_TDVP_HS", get(ENV, "PH_HS", "0.25,0.125"))
const TOL_BASIS = parse(Float64, get(ENV, "PH_TOL_BASIS", "1e-6"))
const TOL_TRUNC = parse(Float64, get(ENV, "PH_TOL_TRUNC", "1e-8"))
const TDVP_TRUNC = parse(Float64, get(ENV, "PH_TDVP_TRUNC", "1e-10"))
const TDVP_KRYLOV = parse(Float64, get(ENV, "PH_TDVP_KRYLOV", "1e-10"))
const MAXDIM = parse(Int, get(ENV, "PH_MAXDIM", "128"))
const VARIANTS = string_list("PH_VARIANTS", problem_variant(:heat))   # K = 0, reason in bug_options.jl
const RUN_TIMEOUT = parse(Float64, get(ENV, "PH_RUN_TIMEOUT", "86400"))
const WARMUP = get(ENV, "PH_WARMUP", "1") == "1"
const KRYLOV_MODE = paper_krylov_mode("PH_KRYLOV_MODE", "arnoldi")
const TOL_SCALING = Symbol(get(ENV, "PH_TOL_SCALING", "order"))
TOL_SCALING in (:order, :fixed) || error("PH_TOL_SCALING must be order or fixed, got $TOL_SCALING")

# the problem (initial fields, operator, exact propagator): heat_problem.jl

"Stored QTT coefficients `sum_j 2 chi_(j-1) chi_j` (§2.3)."
qtt_coefficients(psi) = sum(length, qtt_cores(psi))

"`(method, order)` of a PH_METHODS entry."
parse_method(entry) = entry == "tdvp2" ? ("tdvp2", 2) : ("bug", parse(Int, entry[4:end]))

"One step of an arm as a closure `(psi, t, h) -> report`."
function arm_stepper(method, order, variant, flow, step_size)
    if method == "tdvp2"
        return (psi, time, size) -> qtt_tdvp2_step!(psi, flow, time, size; maxdim = MAXDIM, tol_trunc = TDVP_TRUNC, tol_krylov = TDVP_KRYLOV)
    end
    variant_keywords = bug_variant(variant; krylov_mode = KRYLOV_MODE)
    return (psi, time, size) -> qtt_bug_step!(
        psi, flow, time, size;
        order = order, root = :exp, maxdim = MAXDIM, tol_basis = TOL_BASIS, tol_trunc = TOL_TRUNC,
        tol_scaling = TOL_SCALING,
        variant_keywords...,
    )
end

const STEP_FIELDS = [
    :run_id, :step, :time, :wall, :bytes, :D_ret, :D_work, :frame_W, :frame_Z, :stored_coefficients,
    :discarded, :A_max_step, :applications, :converged, :root_residual, :root_krylov, :dd_selected,
    :basis_stages, :t_setup, :t_basis, :t_cbe, :t_closure_measure, :t_closure_enrich,
    :t_closure_carry, :t_root, :t_trunc,
]
const SNAPSHOT_FIELDS = [:run_id, :time, :error_u, :error_abs, :mass, :mass_ref, :l2, :l2_ref, :minimum, :max_bond, :bond_profile]
const REFERENCE_FIELDS = [:bits, :nu, :initial_state_id, :time, :mass, :l2, :minimum, :chi_exact_1e4, :chi_exact_1e6, :chi_exact_1e8, :fit_error]

"Evolve one arm, writing step and snapshot rows (none when `tables === nothing`: the warm-up)."
function evolve_arm(tables, run_id, problem, nu, method, order, variant, step_size, exact_fields)
    flow = heat_flow(problem, nu)
    step! = arm_stepper(method, order, variant, flow, step_size)
    psi = qtt_mps(problem.cores)
    step_count = round(Int, FINAL_TIME / step_size)
    tables === nothing && (step_count = min(step_count, 2))
    summary = Dict{Symbol,Any}(
        :wall_seconds => 0.0, :max_retained_rank => maximum(bond_dims(psi)), :max_working_rank => 0,
        :max_backward_amplification => 1.0, :error_max => 0.0, :error_final => NaN,
        :max_stored_coefficients => qtt_coefficients(psi), :H1_calls => 0, :tolerance_met => true,
        :timers => Dict{Symbol,Float64}(),
    )
    run_start = time()
    for step = 1:step_count
        current_time = (step - 1) * step_size
        timed = @timed step!(psi, current_time, step_size)
        tables === nothing && continue
        report = timed.value
        state_norm = norm(psi)
        isfinite(state_norm) || error("nonfinite state at step $step")
        # the exact L2 norm never grows under the heat flow: 1e3 x the start is a divergence
        state_norm > 1e3 * norm(problem.start) && error("diverged: norm $(state_norm) at step $step")
        bonds = bond_dims(psi)
        frames = report_field(report, :frame_width, (0, 0))
        working = method == "bug" ? max(frames..., maximum(bonds)) : maximum(bonds) * 2
        evidence = step_evidence(report)
        summary[:wall_seconds] += timed.time
        summary[:max_retained_rank] = max(summary[:max_retained_rank], maximum(bonds))
        summary[:max_working_rank] = max(summary[:max_working_rank], working)
        summary[:max_stored_coefficients] = max(summary[:max_stored_coefficients], qtt_coefficients(psi))
        summary[:max_backward_amplification] = max(summary[:max_backward_amplification], report_field(report, :A_max, 1.0))
        summary[:H1_calls] += Int(report_field(report, :applications, 0))
        report_field(report, :converged, true) === false && (summary[:tolerance_met] = false)
        for key in (:t_setup, :t_basis, :t_cbe, :t_closure_measure, :t_closure_enrich, :t_closure_carry, :t_root, :t_trunc)
            value = getproperty(evidence, key)
            isfinite(value) && (summary[:timers][key] = get(summary[:timers], key, 0.0) + value)
        end
        write_row(tables.steps, merge(Dict{Symbol,Any}(
            :run_id => run_id, :step => step, :time => step * step_size, :wall => timed.time,
            :bytes => timed.bytes, :D_ret => maximum(bonds), :D_work => working,
            :frame_W => frames[1], :frame_Z => frames[2], :stored_coefficients => qtt_coefficients(psi),
            :discarded => report_field(report, :discarded), :A_max_step => report_field(report, :A_max),
            :applications => report_field(report, :applications), :converged => report_field(report, :converged, ""),
        ), Dict{Symbol,Any}(key => getproperty(evidence, key) for key in (:root_residual, :root_krylov, :dd_selected, :basis_stages, :t_setup, :t_basis, :t_cbe, :t_closure_measure, :t_closure_enrich, :t_closure_carry, :t_root, :t_trunc))))
        physical_time = step * step_size
        if abs(physical_time / OBSERVATION_INTERVAL - round(physical_time / OBSERVATION_INTERVAL)) < 1e-9 || step == step_count
            # output reconstruction (§5.3): timed apart from the compressed stepping (`wall_seconds`)
            output_seconds = @elapsed field = qtt_grid_values(qtt_cores(psi), problem.grid)   # any size (heat_problem.jl)
            summary[:timers][:t_output] = get(summary[:timers], :t_output, 0.0) + output_seconds
            exact = exact_fields[round(physical_time; digits = 10)]
            error_u = norm(field - exact) / norm(exact)
            summary[:error_max] = max(summary[:error_max], error_u)
            summary[:error_final] = error_u
            write_row(tables.snapshots, Dict{Symbol,Any}(
                :run_id => run_id, :time => physical_time, :error_u => error_u,
                :error_abs => norm(field - exact) / norm(problem.start),
                :mass => problem.cell * real(sum(field)), :mass_ref => problem.cell * real(sum(exact)),
                :l2 => sqrt(problem.cell) * norm(field), :l2_ref => sqrt(problem.cell) * norm(exact),
                :minimum => minimum(real, field), :max_bond => maximum(bonds), :bond_profile => bonds,
            ))
            @printf("RUN %s t=%.4g err=%.3e chi=%d work=%d A=%.3g wall=%.1fs\n", run_id, physical_time, error_u, maximum(bonds), working, summary[:max_backward_amplification], summary[:wall_seconds])
        end
        time() - run_start > RUN_TIMEOUT && error("timeout after $(round(time() - run_start)) s at step $step")
    end
    return summary
end

mkpath(OUTPUT_DIR)
for step_size in vcat(BUG_STEPS, TDVP_STEPS)
    ratio = OBSERVATION_INTERVAL / step_size
    abs(ratio - round(ratio)) < 1e-9 || error("PH_OBS = $OBSERVATION_INTERVAL is not a multiple of h = $step_size")
end
settings = Dict(
    "PH_BITS" => BITS_LIST, "PH_NUS" => DIFFUSIVITIES, "PH_INIT" => INITIAL_ID, "PH_T" => FINAL_TIME,
    "PH_OBS" => OBSERVATION_INTERVAL, "PH_METHODS" => METHODS, "PH_HS" => BUG_STEPS,
    "PH_TDVP_HS" => TDVP_STEPS, "PH_TOL_BASIS" => TOL_BASIS, "PH_TOL_TRUNC" => TOL_TRUNC,
    "PH_TDVP_TRUNC" => TDVP_TRUNC, "PH_TDVP_KRYLOV" => TDVP_KRYLOV, "PH_MAXDIM" => MAXDIM,
    "PH_VARIANTS" => VARIANTS, "PH_KRYLOV_MODE" => KRYLOV_MODE, "PH_TOL_SCALING" => TOL_SCALING,
    # §5.1 "Record ... whether initial data can be generated without allocating the full grid"
    "initial_data" => "dense grid samples, TT-SVD at 1e-12 (the full grid IS allocated)",
)
write_metadata(OUTPUT_DIR, settings)
tables = (
    runs = run_table(OUTPUT_DIR),
    steps = CsvTable(joinpath(OUTPUT_DIR, "steps.csv"), STEP_FIELDS),
    snapshots = CsvTable(joinpath(OUTPUT_DIR, "snapshots.csv"), SNAPSHOT_FIELDS),
    reference = CsvTable(joinpath(OUTPUT_DIR, "reference.csv"), REFERENCE_FIELDS),
)
println("SETTINGS ", join(("$key=$value" for (key, value) in sort!(collect(settings); by = first)), " "))
observation_times = collect(OBSERVATION_INTERVAL:OBSERVATION_INTERVAL:(FINAL_TIME+1e-12))
warmed = Set{Tuple}()
for bits in BITS_LIST
    setup_seconds = @elapsed problem = heat_problem(bits; initial_id = INITIAL_ID)
    @printf("GRID %d^2 start rank %d fit error %.2e setup %.1fs\n", 2^bits, maximum(tt_ranks(problem.cores)), problem.fit_error, setup_seconds)
    for nu in DIFFUSIVITIES
        lambda_max = 8 * nu / problem.grid.dx^2
        exact_fields = Dict(round(time; digits = 10) => exact_field(problem, nu, time) for time in observation_times)
        for time in observation_times
            exact = exact_fields[round(time; digits = 10)]
            ranks = [maximum(tt_ranks(grid_field_to_qtt(vec(exact), problem.grid; tol = tolerance)); init = 1) for tolerance in (1e-4, 1e-6, 1e-8)]
            write_row(tables.reference, Dict{Symbol,Any}(
                :bits => bits, :nu => nu, :initial_state_id => INITIAL_ID, :time => time,
                :mass => problem.cell * real(sum(exact)), :l2 => sqrt(problem.cell) * norm(exact),
                :minimum => minimum(real, exact), :chi_exact_1e4 => ranks[1], :chi_exact_1e6 => ranks[2],
                :chi_exact_1e8 => ranks[3], :fit_error => problem.fit_error,
            ))
        end
        for entry in METHODS, variant in VARIANTS
            method, order = parse_method(entry)
            method == "tdvp2" && variant != VARIANTS[1] && continue
            for step_size in (method == "tdvp2" ? TDVP_STEPS : BUG_STEPS)
                configuration = (bits, nu, INITIAL_ID, FINAL_TIME, variant, TOL_BASIS, TOL_TRUNC, TDVP_TRUNC, TDVP_KRYLOV, MAXDIM)
                run_id = run_identifier("heat", method, order, step_size, configuration, 0)
                key = (method, order, variant, bits)
                if WARMUP && !(key in warmed)
                    # the warm-up runs at the arm's FIRST step, the one most likely to diverge (TDVP2's
                    # backward substep at large Lambda h, pf4order 18365279_5: NaN in the local exponential);
                    # a failed warm-up must not end the job: the next step size warms the method instead
                    _, warmup_failure = guarded(() -> evolve_arm(nothing, run_id, problem, nu, method, order, variant, step_size, exact_fields))
                    isempty(warmup_failure) ? push!(warmed, key) : println("WARMUP-FAILED $run_id: $warmup_failure")
                end
                summary, failure = guarded(() -> evolve_arm(tables, run_id, problem, nu, method, order, variant, step_size, exact_fields))
                row = merge(provenance(), Dict{Symbol,Any}(
                    :run_id => run_id, :model => "heat2d", :method => method, :order => order,
                    :symmetry => "none", :N_x => 2^bits, :N_y => 2^bits, :T => FINAL_TIME, :h => step_size,
                    :nu => nu, :initial_state_id => INITIAL_ID, :seed => 0,
                    :basis_tol => method == "bug" ? TOL_BASIS : nothing,
                    :trunc_tol => method == "bug" ? TOL_TRUNC : TDVP_TRUNC,
                    :root_tol => method == "bug" ? nothing : TDVP_KRYLOV, :maxdim => MAXDIM,
                    :reference_id => "fourier_axis_eigen_$(INITIAL_ID)_N$(2^bits)",
                    :reference_error_estimate => problem.fit_error, :n_steps => round(Int, FINAL_TIME / step_size),
                    :completed => failure == "", :failure_reason => failure, :error_metric => "E_u",
                    :setup_seconds => setup_seconds, :max_mpo_rank => maximum(size(core, 4) for core in heat_flow(problem, nu).H[1:(end-1)]),
                ))
                method == "bug" ? merge!(row, bug_option_record(variant, order; krylov_mode = KRYLOV_MODE)) :
                    (row[:expansion_mode] = "tdvp2:tol_krylov=$(TDVP_KRYLOV)"; row[:root_method] = "dense_expv")
                if summary !== nothing
                    for key in (:error_final, :error_max, :max_retained_rank, :max_working_rank, :wall_seconds,
                                :max_backward_amplification, :max_stored_coefficients, :H1_calls, :tolerance_met)
                        row[key] = summary[key]
                    end
                    row[:timing_breakdown] = join(("$(key)=$(@sprintf("%.4g", value))" for (key, value) in sort!(collect(summary[:timers]); by = first)), ";")
                end
                write_row(tables.runs, row)
                @printf("ARM %s nu=%g Lambda*h=%.3g completed=%s err=%s wall=%s\n", run_id, nu, lambda_max * step_size, failure == "",
                        summary === nothing ? "-" : @sprintf("%.3e", summary[:error_final]),
                        summary === nothing ? failure : @sprintf("%.1f", summary[:wall_seconds]))
            end
        end
    end
end
println("PAPER-HEAT-DONE")
