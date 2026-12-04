# Paper driver, Figure 7 (plan §6.3-6.5): damped Gross-Pitaevskii vortex shedding behind a moving
# paddle, BUG orders 2-4 against the TDVP2 baselines and full-grid classical solvers, per damping.
#
# Problem: the repository fixture `gp_shedding_problem` (benchmarks/QTTS/common.jl): periodic box
#   [-L/2, L/2)^2, 2^n points per axis, g = 1, mu = 1, paddle height 10, speed 1.5, start x = -L/4,
#   width_x 1, width_y L/6, edge 0.5, y_c = 0, stop at t_stop = L / (3 * 1.5), ramp-down 2. The start
#   is the uniform condensate relaxed in imaginary time around the resting paddle (gamma-independent),
#   computed ONCE per grid and shared by every method and every gamma (start_N*.jls); the damped flow
#   d_t psi = (-i - gamma) H[psi, t] psi. PW_T past t_stop + 2 shows the post-drive relaxation (§6.3:
#   the original T = 12 ends before the drive does).
# Reference: dense RK4 of the same semidiscrete system at PW_REF_DT (`gp_dense_rk4`); its error at T
#   by a run at half the step (PW_REF_CHECK = 1). The energy balance (§6.4) of the reference is
#   integrated at two samplings (0.01 and 0.02) to show the quadrature converged.
# Methods (gpe_methods.jl): bugP, tdvp2_lagged, tdvp2_mid, tdvp2_cf3/4, split_tdvp; full grid
#   split_step, split_step4, cn_newton, cn_newton_dense, cn_newton_gmres.
# Per observation time: complex-field and density errors against the reference, mass, kinetic,
#   interaction and paddle energy, grand-canonical G, cell ||H psi||^2, P_ext, the integrated balance
#   defect D(t) (trapezoid over every step of the run), vortex counts by `vortex_census` (periodic
#   plaquettes, window in physical units) for the run and the reference, the compressed density's
#   rank and nonlinear action error (QTT arms), the bond profile. Density / phase maps of selected
#   runs and of the reference are written as raw Float32 (maps/, header in maps/index.csv).
# Order fits must use the smooth interval t < t_stop (the drive switches at t_stop and t_stop + 2;
#   metadata records both): `error_field` is recorded at every observation time.
#
# ENV: PW_OUT (required) PW_BITS ("8") PW_BOX (64) PW_GAMMAS ("0.1") PW_T (24) PW_OBS (2)
#      PW_HS ("0.1,0.05,0.025") PW_METHODS ("bug2,bug3,bug4,tdvp2_lagged,tdvp2_mid,tdvp2_cf4,split_tdvp")
#      PW_TOL_BASIS (1e-6) PW_TOL_TRUNC (1e-8) PW_TOL_STAGE (1e-10) PW_TDVP_TRUNC (1e-8)
#      PW_TDVP_KRYLOV (1e-12) PW_MAXDIM (128) PW_REF_DT (1e-3) PW_REF_CHECK (1) PW_RELAX (2)
#      PW_MAP_METHODS ("bug2,tdvp2_mid,split_step") PW_MAP_H (largest h) PW_RUN_TIMEOUT (518400)
#      PW_VORTEX_WINDOW (1.0) PW_VORTEX_MASK (0.05) PW_RELAX_MAXDIM (= PW_MAXDIM)
#      PW_START_CACHE (= PW_OUT; a shared directory gives separate jobs the identical relaxed start)
#      PW_KRYLOV_MODE (arnoldi: the local Krylov recurrence of every BUG arm (paper/common/bug_options.jl, USER 12-03))

include(joinpath(@__DIR__, "..", "..", "benchmarks", "QTTS", "common.jl"))
include(joinpath(@__DIR__, "..", "common", "records.jl"))
include(joinpath(@__DIR__, "..", "common", "bug_options.jl"))
include(joinpath(@__DIR__, "qtt_runner.jl"))
include(joinpath(@__DIR__, "gpe_diagnostics.jl"))
include(joinpath(@__DIR__, "gpe_methods.jl"))
using Printf, Serialization

float_list(name, default) = [parse(Float64, strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]
string_list(name, default) = [String(strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]

haskey(ENV, "PW_OUT") || error("set PW_OUT")
const OUTPUT_DIR = ENV["PW_OUT"]
const BITS_LIST = [round(Int, value) for value in float_list("PW_BITS", "8")]
const BOX = parse(Float64, get(ENV, "PW_BOX", "64"))
const GAMMAS = float_list("PW_GAMMAS", "0.1")
const FINAL_TIME = parse(Float64, get(ENV, "PW_T", "24"))
const OBSERVATION_INTERVAL = parse(Float64, get(ENV, "PW_OBS", "2"))
const STEP_SIZES = float_list("PW_HS", "0.1,0.05,0.025")
const METHODS = string_list("PW_METHODS", "bug2,bug3,bug4,tdvp2_lagged,tdvp2_mid,tdvp2_cf4,split_tdvp")
const KRYLOV_MODE = paper_krylov_mode("PW_KRYLOV_MODE", "arnoldi")
const SETTINGS = (
    maxdim = parse(Int, get(ENV, "PW_MAXDIM", "128")), tol_basis = parse(Float64, get(ENV, "PW_TOL_BASIS", "1e-6")),
    tol_trunc = parse(Float64, get(ENV, "PW_TOL_TRUNC", "1e-8")), tol_stage = parse(Float64, get(ENV, "PW_TOL_STAGE", "1e-10")),
    tdvp_trunc = parse(Float64, get(ENV, "PW_TDVP_TRUNC", "1e-8")), tdvp_krylov = parse(Float64, get(ENV, "PW_TDVP_KRYLOV", "1e-12")),
    variant_keywords = bug_variant("default"; krylov_mode = KRYLOV_MODE),
)
const REFERENCE_STEP = parse(Float64, get(ENV, "PW_REF_DT", "1e-3"))
const REFERENCE_CHECK = get(ENV, "PW_REF_CHECK", "1") == "1"
const RELAX_TIME = parse(Float64, get(ENV, "PW_RELAX", "2"))
# the relaxation's own rank cap and cache directory: fixed across a maxdim scan / a gamma split
const RELAX_MAXDIM = parse(Int, get(ENV, "PW_RELAX_MAXDIM", string(SETTINGS.maxdim)))
const START_CACHE = get(ENV, "PW_START_CACHE", OUTPUT_DIR)
const MAP_METHODS = string_list("PW_MAP_METHODS", "bug2,tdvp2_mid,split_step")
const MAP_STEP = parse(Float64, get(ENV, "PW_MAP_H", string(maximum(STEP_SIZES))))
const RUN_TIMEOUT = parse(Float64, get(ENV, "PW_RUN_TIMEOUT", "518400"))
const VORTEX_WINDOW = parse(Float64, get(ENV, "PW_VORTEX_WINDOW", "1.0"))
const VORTEX_MASK = parse(Float64, get(ENV, "PW_VORTEX_MASK", "0.05"))
any(in(CLASSICAL_METHOD_NAMES), METHODS) && include(joinpath(@__DIR__, "..", "classical", "gpe_classical.jl"))

const SNAPSHOT_FIELDS = [
    :run_id, :time, :error_field, :error_density, :mass, :kinetic, :interaction, :paddle, :grand_canonical,
    :action_norm2, :external_power, :balance_defect, :vortex_plus, :vortex_minus, :ref_vortex_plus,
    :ref_vortex_minus, :density_rank, :density_action_error, :max_bond, :bond_profile,
]
const REFERENCE_FIELDS = [:bits, :gamma, :time, :mass, :grand_canonical, :balance_defect_fine,
                          :balance_defect_coarse, :vortex_plus, :vortex_minus, :reference_error_estimate]
const MAP_FIELDS = [:file, :run_id, :method, :h, :gamma, :bits, :time, :points_x, :points_y]

"""
The relaxed start of one grid, computed once and cached in `START_CACHE` (gamma-independent: the
relaxation is undamped; keyed by grid, box, relaxation time and relaxation rank cap, so a maxdim scan
or a gamma split over separate jobs starts every run from the SAME field).
"""
function shared_start(bits)
    mkpath(START_CACHE)
    path = joinpath(START_CACHE, "start_N$(2^bits)_box$(BOX)_relax$(RELAX_TIME)_chi$(RELAX_MAXDIM).jls")
    isfile(path) && return deserialize(path)
    seconds = @elapsed grid, model, cores = gp_shedding_problem(bits, BOX; gamma = 0.0, relax_time = RELAX_TIME,
                                                               maxdim = RELAX_MAXDIM)
    start = (grid = grid, paddle = model.paddle, cores = cores, relax_seconds = seconds)
    temporary = path * ".tmp$(getpid())"
    serialize(temporary, start)
    mv(temporary, path; force = true)
    return start
end

"Write a density / phase map (raw Float32, column-major Nx x Ny, density then phase) and index it."
function write_map(maps, run_id, method, step_size, gamma, bits, time, field)
    name = "$(run_id)_t$(round(time; digits = 3)).bin"
    open(joinpath(OUTPUT_DIR, "maps", name), "w") do io
        write(io, Float32.(abs2.(field)))
        write(io, Float32.(angle.(field)))
    end
    write_row(maps, Dict{Symbol,Any}(:file => name, :run_id => run_id, :method => method, :h => step_size,
                                     :gamma => gamma, :bits => bits, :time => time, :points_x => size(field, 1),
                                     :points_y => size(field, 2)))
end

mkpath(joinpath(OUTPUT_DIR, "maps"))
write_metadata(OUTPUT_DIR, Dict(
    "PW_BITS" => BITS_LIST, "PW_BOX" => BOX, "PW_GAMMAS" => GAMMAS, "PW_T" => FINAL_TIME, "PW_OBS" => OBSERVATION_INTERVAL,
    "PW_HS" => STEP_SIZES, "PW_METHODS" => METHODS, "settings" => SETTINGS, "PW_REF_DT" => REFERENCE_STEP,
    "PW_RELAX" => RELAX_TIME, "PW_RELAX_MAXDIM" => RELAX_MAXDIM, "PW_START_CACHE" => START_CACHE, "PW_VORTEX_WINDOW" => VORTEX_WINDOW, "PW_VORTEX_MASK" => VORTEX_MASK,
    "PW_KRYLOV_MODE" => KRYLOV_MODE, "t_stop" => BOX / 3 / 1.5, "t_ramp_end" => BOX / 3 / 1.5 + 2.0,
))
tables = (
    runs = run_table(OUTPUT_DIR),
    steps = CsvTable(joinpath(OUTPUT_DIR, "steps.csv"), QTT_STEP_FIELDS),
    snapshots = CsvTable(joinpath(OUTPUT_DIR, "snapshots.csv"), SNAPSHOT_FIELDS),
    reference = CsvTable(joinpath(OUTPUT_DIR, "reference.csv"), REFERENCE_FIELDS),
    maps = CsvTable(joinpath(OUTPUT_DIR, "maps", "index.csv"), MAP_FIELDS),
)
observation_times = collect(OBSERVATION_INTERVAL:OBSERVATION_INTERVAL:(FINAL_TIME+1e-12))
for step_size in STEP_SIZES
    ratio = OBSERVATION_INTERVAL / step_size
    abs(ratio - round(ratio)) < 1e-9 || error("PW_OBS is not a multiple of h = $step_size")
end
warmed = Set{Tuple}()

for bits in BITS_LIST
    start = shared_start(bits)
    grid = start.grid
    start_field = qtt_values(start.cores, grid)
    points = size(start_field)
    @printf("GRID %d^2 box %g dx %.4g start rank %d relax %.1fs\n", 2^bits, BOX, grid.dx, maximum(tt_ranks(start.cores)), start.relax_seconds)
    for gamma in GAMMAS
        model = gp_model(grid; gnl = 1.0, gamma = gamma, mu = 1.0, omega = 0.0, paddle = start.paddle)
        # ── the reference trajectory, its balance at two samplings, its vortex counts ──
        reference_seconds = @elapsed begin
            references = Dict{Float64,Matrix{ComplexF64}}()
            start_terms = gp_energy_terms(model, vec(start_field), 0.0)
            fine_ledger, coarse_ledger = BalanceLedger(gamma, start_terms), BalanceLedger(gamma, start_terms)
            state, current, sample = vec(start_field), 0.0, 0
            fine_interval = 0.01
            while current < FINAL_TIME - 1e-12
                state = gp_dense_rk4(model, state, current, current + fine_interval; dt = REFERENCE_STEP)
                current += fine_interval
                sample += 1
                terms = gp_energy_terms(model, state, current)
                record!(fine_ledger, current, terms)
                iseven(sample) && record!(coarse_ledger, current, terms)
                on_observation = any(time -> isapprox(time, current; atol = 1e-9), observation_times)
                if on_observation
                    field = reshape(copy(state), points)
                    references[round(current; digits = 10)] = field
                    plus, minus, _ = vortex_census(field, grid.dx; window_length = VORTEX_WINDOW, mask = VORTEX_MASK)
                    write_row(tables.reference, Dict{Symbol,Any}(
                        :bits => bits, :gamma => gamma, :time => current, :mass => terms.mass,
                        :grand_canonical => terms.grand_canonical, :balance_defect_fine => balance_defect(fine_ledger, terms),
                        :balance_defect_coarse => iseven(sample) ? balance_defect(coarse_ledger, terms) : nothing,
                        :vortex_plus => plus, :vortex_minus => minus,
                    ))
                    write_map(tables.maps, "reference_g$(gamma)_N$(2^bits)", "reference", REFERENCE_STEP, gamma, bits, current, field)
                end
            end
            reference_error = if REFERENCE_CHECK
                halved = gp_dense_rk4(model, vec(start_field), 0.0, FINAL_TIME; dt = REFERENCE_STEP / 2)
                norm(vec(references[round(observation_times[end]; digits = 10)]) - halved) / norm(halved)
            else
                nothing
            end
        end
        write_row(tables.reference, Dict{Symbol,Any}(:bits => bits, :gamma => gamma, :time => FINAL_TIME,
                                                     :reference_error_estimate => reference_error))
        @printf("REFERENCE N=%d gamma=%g %.0fs error estimate %s\n", 2^bits, gamma, reference_seconds, string(reference_error))
        reference_census = Dict(time => vortex_census(field, grid.dx; window_length = VORTEX_WINDOW, mask = VORTEX_MASK)
                                for (time, field) in references)
        flow = GPFlow(model)

        # the observation of a grid field at `time` (with the run's balance ledger)
        function observe_field(field, time, ledger; bonds = Int[], cores = nothing)
            reference = references[round(time; digits = 10)]
            terms = gp_energy_terms(model, vec(field), time)
            plus, minus, _ = vortex_census(field, grid.dx; window_length = VORTEX_WINDOW, mask = VORTEX_MASK)
            reference_plus, reference_minus, _ = reference_census[round(time; digits = 10)]
            error_field = norm(field - reference) / norm(reference)
            row = Dict{Symbol,Any}(
                :error_field => error_field, :error_density => norm(abs2.(field) - abs2.(reference)) / norm(abs2.(reference)),
                :mass => terms.mass, :kinetic => terms.kinetic, :interaction => terms.interaction, :paddle => terms.paddle,
                :grand_canonical => terms.grand_canonical, :action_norm2 => terms.action_norm2,
                :external_power => terms.external_power, :balance_defect => balance_defect(ledger, terms),
                :vortex_plus => plus, :vortex_minus => minus, :ref_vortex_plus => reference_plus,
                :ref_vortex_minus => reference_minus,
                :max_bond => isempty(bonds) ? nothing : maximum(bonds), :bond_profile => isempty(bonds) ? nothing : bonds,
            )
            if cores !== nothing
                density, _ = gp_density(model, cores)
                row[:density_rank] = maximum(tt_ranks(density); init = 1)
                row[:density_action_error] = gp_density_audit(model, cores)
            end
            return error_field, row
        end

        for entry in METHODS, step_size in STEP_SIZES
            method, order = parse_gpe_method(entry)
            classical = entry in CLASSICAL_METHOD_NAMES
            is_bug = method in ("bug", "bug_frozen")    # bug_frozen: the §6.1 frozen-density ablation
            configuration = (bits, BOX, gamma, FINAL_TIME, RELAX_TIME, SETTINGS)
            run_id = run_identifier("shedding", method, order, step_size, configuration, 0)
            ledger = Ref{Any}(nothing)
            start_ledger() = (ledger[] = BalanceLedger(gamma, gp_energy_terms(model, vec(start_field), 0.0)))
            mapped = entry in MAP_METHODS && isapprox(step_size, MAP_STEP; rtol = 1e-9)
            balance_max = Ref(0.0)
            function observe_and_map(field, time; kwargs...)
                error_now, row = observe_field(field, time, ledger[]; kwargs...)
                balance_max[] = max(balance_max[], abs(row[:balance_defect]))
                mapped && write_map(tables.maps, run_id, entry, step_size, gamma, bits, time, field)
                return error_now, row
            end
            summary, failure = if classical
                start_ledger()
                guarded(() -> classical_march(entry, model, start_field, step_size, observation_times,
                    (field, time) -> observe_and_map(field, time), tables.snapshots, run_id;
                    after_step = (field, time) -> record!(ledger[], time, gp_energy_terms(model, vec(field), time))))
            else
                stepper = gpe_stepper(method, order, flow, model, SETTINGS)
                if !((entry, bits) in warmed)
                    _, warmup_failure = guarded(() -> run_qtt_arm(nothing, run_id, start.cores, stepper, step_size, FINAL_TIME,
                                                                  observation_times, (psi, time) -> (0.0, Dict{Symbol,Any}()); is_bug = is_bug))
                    isempty(warmup_failure) ? push!(warmed, (entry, bits)) : println("WARMUP-FAILED $run_id: $warmup_failure")
                end
                start_ledger()
                guarded(() -> run_qtt_arm(tables, run_id, start.cores, stepper, step_size, FINAL_TIME, observation_times,
                    (psi, time) -> observe_and_map(qtt_values(qtt_cores(psi), grid), time; bonds = bond_dims(psi), cores = qtt_cores(psi));
                    is_bug = is_bug, timeout = RUN_TIMEOUT, divergence_norm = 1e3 * norm(start_field),
                    after_step = (psi, time) -> record!(ledger[], time, gp_energy_terms(model, vec(qtt_values(qtt_cores(psi), grid)), time))))
            end
            row = merge(provenance(), Dict{Symbol,Any}(
                :run_id => run_id, :model => "gpe_shedding", :method => method, :order => order, :symmetry => "none",
                :N_x => 2^bits, :N_y => 2^bits, :T => FINAL_TIME, :h => step_size, :gamma => gamma, :g => 1.0, :mu => 1.0,
                :initial_state_id => "relaxed_paddle_box$(BOX)_relax$(RELAX_TIME)", :seed => 0,
                :reference_id => "rk4_dt$(REFERENCE_STEP)_N$(2^bits)", :reference_error_estimate => reference_error,
                :completed => failure == "", :failure_reason => failure, :error_metric => "E_field",
                :energy_balance_error => balance_max[], :maxdim => SETTINGS.maxdim, :n_steps => round(Int, FINAL_TIME / step_size),
                :density_tol => model.rho_tol,
            ))
            if classical
                if summary !== nothing
                    row[:error_final], row[:error_max], row[:wall_seconds] = summary.error_final, summary.error_max, summary.wall
                    row[:setup_seconds], row[:peak_memory_bytes] = summary.setup, summary.memory
                    row[:timing_breakdown] = "newton_iterations=$(summary.newton);linear_iterations=$(summary.solves)"
                end
            else
                is_bug ? merge!(row, bug_option_record("default", order; krylov_mode = KRYLOV_MODE)) : (row[:expansion_mode] = entry; row[:root_method] = "dense_expv")
                is_bug && (row[:root_method] = string(qtt_root_for_order(order)))
                method == "bug_frozen" && (row[:expansion_mode] = "frozen_density;" * row[:expansion_mode])
                row[:basis_tol] = is_bug ? SETTINGS.tol_basis : nothing
                row[:trunc_tol] = is_bug ? SETTINGS.tol_trunc : SETTINGS.tdvp_trunc
                row[:stage_tol] = is_bug ? SETTINGS.tol_stage : nothing
                summary_into_row!(row, summary)
            end
            write_row(tables.runs, row)
            final_error = summary === nothing ? "-" : @sprintf("%.3e", classical ? summary.error_final : summary[:error_final])
            @printf("ARM %s gamma=%g completed=%s err=%s balance=%.2e\n", run_id, gamma, failure == "", final_error, balance_max[])
        end
    end
end
println("PAPER-SHEDDING-DONE")
