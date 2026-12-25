# Diagnostic driver (USER 12-25): why the fixed-sketch default (w4 r2 k2) loses the heat accuracy
# that the certified selection (rank_adaptive) keeps. The same periodic 2D heat problem and BUG step
# as heat2d.jl (Figures 4-5), but every step is graded against the exact propagator, and every
# bond's basis build is written out, so the Krylov depth and the CBE sketch can be told apart:
#
#   steps.csv  one row per step: error_u vs the exact field, retained bond profile, root-link frame
#              widths (W, Z), discarded weight, share of the input outside the frames, step verdict,
#              and per-step totals over the bond log (CBE directions, Krylov directions, bonds whose
#              chain was cut with weight left, unmet reasons).
#   bonds.csv  one row per bond-log entry of the LAST basis build of the step (stage 0 = the
#              half-sweeps, j > 0 = the closure frontier of degree j): the enlarged frame width, the
#              bond rank before / after the step, its discarded norm, the CBE and Krylov directions
#              it added, the Test C/D residuals, whether the chain was capped and which checks failed.
#
# Step 1 starts from the 1e-12 fit of the exact field, so its error is the local (one-step) error.
#
# ENV: PD_OUT (required) PD_BITS ("6") PD_NUS ("0.1") PD_ORDERS ("1,2,4") PD_HS
#      ("0.25,0.125,0.0625,0.03125,0.015625") PD_VARIANTS (see DEFAULT_VARIANTS) PD_T (1)
#      PD_TOL_BASIS (1e-8) PD_TOL_TRUNC (1e-10) PD_MAXDIM (128) PD_TOL_SCALING (order)
#      PD_KRYLOV_MODE (arnoldi) PD_INIT (multiscale)

include(joinpath(@__DIR__, "..", "..", "benchmarks", "QTTS", "common.jl"))
include(joinpath(@__DIR__, "..", "common", "records.jl"))
include(joinpath(@__DIR__, "..", "common", "bug_options.jl"))
include(joinpath(@__DIR__, "heat_problem.jl"))
using Printf

# Depth alone (sketch held at w4 r2), sketch alone (depth held at 2), both widened, the certified
# selection with a capped chain, and the certified selection itself.
const DEFAULT_VARIANTS = join([
    "default", "fixed_cbe_w4_r2_k0", "fixed_cbe_w4_r2_k4", "fixed_cbe_w4_r2_k8", "fixed_cbe_w4_r2_k16",
    "fixed_cbe_w8_r4_k2", "fixed_cbe_w16_r8_k2", "fixed_cbe_w32_r16_k2", "fixed_cbe_w16_r8_k0",
    "krylov_depth2", "krylov_depth8", "rank_adaptive",
], ",")

parse_list(parser, name, default) =
    [parser(strip(item)) for item in split(get(ENV, name, default), ",") if !isempty(strip(item))]

haskey(ENV, "PD_OUT") || error("set PD_OUT to the output directory")
const OUTPUT_DIR = ENV["PD_OUT"]
const BITS_LIST = parse_list(item -> parse(Int, item), "PD_BITS", "6")
const DIFFUSIVITIES = parse_list(item -> parse(Float64, item), "PD_NUS", "0.1")
const ORDERS = parse_list(item -> parse(Int, item), "PD_ORDERS", "1,2,4")
const STEP_SIZES = parse_list(item -> parse(Float64, item), "PD_HS", "0.25,0.125,0.0625,0.03125,0.015625")
const VARIANTS = parse_list(String, "PD_VARIANTS", DEFAULT_VARIANTS)
const FINAL_TIME = parse(Float64, get(ENV, "PD_T", "1"))
const TOL_BASIS = parse(Float64, get(ENV, "PD_TOL_BASIS", "1e-8"))
const TOL_TRUNC = parse(Float64, get(ENV, "PD_TOL_TRUNC", "1e-10"))
const MAXDIM = parse(Int, get(ENV, "PD_MAXDIM", "128"))
const TOL_SCALING = Symbol(get(ENV, "PD_TOL_SCALING", "order"))
const KRYLOV_MODE = paper_krylov_mode("PD_KRYLOV_MODE", "arnoldi")
const INITIAL_ID = get(ENV, "PD_INIT", "multiscale")

const STEP_FIELDS = [
    :bits, :nu, :order, :h, :variant, :step, :time, :wall, :error_u, :D_ret, :bond_profile,
    :frame_W, :frame_Z, :discarded, :miss_input, :converged, :n_cbe, :n_krylov, :n_capped_bonds,
    :n_unmet_bonds, :max_width, :unmet, :root_residual,
]
const BOND_FIELDS = [
    :bits, :nu, :order, :h, :variant, :step, :stage, :bond, :side, :width, :r_old, :r_final,
    :discarded, :n_selected, :n_krylov, :krylov_c, :krylov_d, :capped, :met, :unmet,
]

"A bond-log field, or `default` for an entry that does not carry it (frontier entries, `exact`)."
entry_field(entry, key, default = "") = hasproperty(entry, key) ? getproperty(entry, key) : default

"The unmet check names of a ledger or bond entry, joined (`\"\"` when every check passed)."
unmet_names(reasons) = join(sort!(string.(collect(reasons))), "+")

"Evolve one arm to FINAL_TIME, writing a step row and the step's bond rows each step."
function diagnose_arm(tables, problem, nu, order, variant, step_size)
    flow = heat_flow(problem, nu)
    variant_keywords = bug_variant(variant; krylov_mode = KRYLOV_MODE)
    psi = qtt_mps(problem.cores)
    labels = Dict{Symbol,Any}(:bits => problem.bits, :nu => nu, :order => order, :h => step_size, :variant => variant)
    final_error = NaN
    for step = 1:round(Int, FINAL_TIME / step_size)
        timed = @timed qtt_bug_step!(
            psi, flow, (step - 1) * step_size, step_size;
            order = order, root = :exp, maxdim = MAXDIM, tol_basis = TOL_BASIS, tol_trunc = TOL_TRUNC,
            tol_scaling = TOL_SCALING, variant_keywords...,
        )
        report = timed.value
        bonds = bond_dims(psi)
        field = qtt_grid_values(qtt_cores(psi), problem.grid)
        exact = exact_field(problem, nu, step * step_size)
        final_error = norm(field - exact) / norm(exact)
        isfinite(final_error) || error("nonfinite field at step $step")
        basis_log = report_field(report, :basis_log, nothing)
        bond_log = basis_log === nothing ? Any[] : basis_log.bond_log
        frames = report_field(report, :frame_width, (0, 0))
        evidence = step_evidence(report)
        reasons = Set{Symbol}()
        foreach(entry -> union!(reasons, entry_field(entry, :unmet, Symbol[])), bond_log)
        write_row(tables.steps, merge(labels, Dict{Symbol,Any}(
            :step => step, :time => step * step_size, :wall => timed.time, :error_u => final_error,
            :D_ret => maximum(bonds), :bond_profile => join(bonds, " "),
            :frame_W => frames[1], :frame_Z => frames[2],
            :discarded => report_field(report, :discarded), :miss_input => report_field(report, :miss_input),
            :converged => report_field(report, :converged, ""),
            :n_cbe => sum(entry -> entry_field(entry, :n_selected, 0), bond_log; init = 0),
            :n_krylov => sum(entry -> entry_field(entry, :n_krylov, 0), bond_log; init = 0),
            :n_capped_bonds => count(entry -> entry_field(entry, :workcap, false) === true, bond_log),
            :n_unmet_bonds => count(entry -> entry_field(entry, :met, true) === false, bond_log),
            :max_width => maximum(entry -> entry_field(entry, :width, 0), bond_log; init = 0),
            :unmet => unmet_names(reasons), :root_residual => evidence.root_residual,
        )))
        for entry in bond_log
            write_row(tables.bonds, merge(labels, Dict{Symbol,Any}(
                :step => step, :stage => get(entry, :frontier, 0), :bond => entry.bond, :side => entry.side,
                :width => entry_field(entry, :width), :r_old => entry_field(entry, :r_old),
                :r_final => entry_field(entry, :r_final), :discarded => entry_field(entry, :discarded),
                :n_selected => entry_field(entry, :n_selected), :n_krylov => entry_field(entry, :n_krylov),
                :krylov_c => entry_field(entry, :krylov_c), :krylov_d => entry_field(entry, :krylov_d),
                :capped => entry_field(entry, :workcap), :met => entry_field(entry, :met),
                :unmet => unmet_names(entry_field(entry, :unmet, Symbol[])),
            )))
        end
    end
    return final_error
end

mkpath(OUTPUT_DIR)
settings = Dict(
    "PD_BITS" => BITS_LIST, "PD_NUS" => DIFFUSIVITIES, "PD_ORDERS" => ORDERS, "PD_HS" => STEP_SIZES,
    "PD_VARIANTS" => VARIANTS, "PD_T" => FINAL_TIME, "PD_TOL_BASIS" => TOL_BASIS,
    "PD_TOL_TRUNC" => TOL_TRUNC, "PD_MAXDIM" => MAXDIM, "PD_TOL_SCALING" => TOL_SCALING,
    "PD_KRYLOV_MODE" => KRYLOV_MODE, "PD_INIT" => INITIAL_ID,
)
write_metadata(OUTPUT_DIR, settings)
println("SETTINGS ", join(("$key=$value" for (key, value) in sort!(collect(settings); by = first)), " "))
tables = (
    steps = CsvTable(joinpath(OUTPUT_DIR, "steps.csv"), STEP_FIELDS),
    bonds = CsvTable(joinpath(OUTPUT_DIR, "bonds.csv"), BOND_FIELDS),
)
for bits in BITS_LIST
    problem = heat_problem(bits; initial_id = INITIAL_ID)
    for nu in DIFFUSIVITIES, order in ORDERS, variant in VARIANTS, step_size in STEP_SIZES
        arm_start = time()
        final_error, failure = guarded(() -> diagnose_arm(tables, problem, nu, order, variant, step_size))
        arm_seconds = time() - arm_start
        @printf("ARM N%d nu=%g bug%d %s h=%g err=%s wall=%.1fs %s\n", 2^bits, nu, order, variant, step_size,
                final_error === nothing ? "-" : @sprintf("%.3e", final_error), arm_seconds,
                isempty(failure) ? "" : "FAILED: $failure")
    end
end
println("HEAT-DIAGNOSTICS-DONE")
