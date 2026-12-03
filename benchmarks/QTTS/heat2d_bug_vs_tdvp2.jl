# The 2D heat equation on a quantics tensor train, no symmetry: BUG at a large step (orders 1-4,
# Arnoldi exponential roots, half-sweeps or K/L/S parallel) against two-site TDVP over a ladder of
# steps, per diffusivity. Error growth against the exact solution, rank growth against the exact
# field's minimal rank, and the damping observables of every run in time. The 2D, no-symmetry
# counterpart of `heat_parity_bug_vs_tdvp2.jl`.
#
# Problem:  d_t u = nu (d_xx + d_yy) u on the periodic box [-1, 1)^2, 2^n points per axis
#           (x_j = -1 + j dx, dx = 2 / 2^n), grouped QTT ordering, the three-point Laplacian per axis
#           (`qtt_d(...; bc = :periodic)`). LINEAR, real: d_t u = H u with H = nu Delta symmetric
#           negative semi-definite (`LinearFlow(H, 1)`).
# Start:    a multi-scale, non-separable field: two Gaussian blobs, a ring and a fast oscillating
#           packet (cos 40 pi x cos 24 pi y, which diffusion wipes out first).
# Regime:   TDVP2's backward one-site substep integrates the flow BACKWARD over h/2, so components at
#           eigenvalue lambda grow by ~exp(nu |lambda| h / 2), |lambda| up to 8 / dx^2 (2^(2n+1)):
#           at nu = 1e-3 and h = 0.1 that is e^6.6 at n = 8 and e^26 at n = 9. BUG has no backward
#           substep.
# Arms (each at its own step; per nu), HD_ARMS as `name[:parallel mode]`:
#   bugP    BUG order P (1-4): `qtt_bug_step!` of the linear flow, the engine's Arnoldi exponential
#           root (`root = :exp`, exact in the frames) on order-P frames. The flow is linear, so P is
#           the basis order. Modes as the GP driver: serial, half_sweeps (-t 2), full (K/L/S, -t 3).
#   tdvp2   two-site TDVP (`qtt_tdvp2_step!`), the steps HD_TDVP_HS (one job per step).
#   All arms: the same maxdim and truncation tolerance; BUG tolerances scale as `qtt_step_tolerance`.
# Exact:    the semi-discrete solution u(t) = E_x(t) U0 E_y(t)^T, E(t) = exp(t nu D_1D) from the
#           eigendecomposition of the dense periodic 1D Laplacian, so the error is time-step + basis +
#           truncation error only (the spatial discretisation is common to every arm).
# Metric:   relative L2 error at every snapshot (HD_SNAP); the matched-accuracy table at HD_T.
# Observables (run and exact): total heat sum(u) dA (conserved by the periodic flow), the energy
#           sum(u^2) dA (decays), the peak max(u) (decays); the exact field's minimal QTT rank at
#           relative accuracy 1e-4 and 1e-6 (TT-SVD), against which the runs' bond growth is judged.
# Output (HD_OUT): heat_steps.csv (per step: bond, BUG frames and where their width comes from
#           (`basis_stages`, common.jl), discarded weight, TDVP2 backward growth, wall and, for
#           BUG, where it went: setup / basis (CBE, closure) / root / truncation, `step_evidence`),
#           heat_snapshots.csv (per snapshot: errors, observables, bond profile),
#           heat_reference.csv (exact observables and ranks), heat_dissipation.csv (final rows),
#           heat_fields.csv + fields/*.f32 (u images at HD_FIELD_TIMES, at most 256^2, Float32, x
#           fastest). Plots: benchmarks/QTTS/plot_heat2d.py <HD_OUT>.
# Timing:   GD-style: one untimed warm-up step per arm (HD_WARMUP); parallel jobs => indicative.
#
# ENV: HD_OUT (required), HD_N (bits per axis, 8 = L 16), HD_T (10.0), HD_SNAP (0.5), HD_NUS
#      ("1e-4,1e-3,1e-2"), HD_BUG_H (0.1), HD_ARMS ("bug1,bug2,tdvp2"), HD_TDVP_HS
#      ("0.1,0.05,0.025,0.0125,0.00625"), HD_MAXDIM (128), HD_TOLB (1e-6), HD_TOLT (1e-8), HD_RSVD
#      ("rank_adaptive"), HD_KRYLOV ("lanczos"), HD_KRYLOV_RANK_RATIO (1.0; 0 = sequential Krylov
#      selection), HD_KRYLOV_WEIGHT ("unit"; "propagated" = the experimental local stopping
#      weight), HD_KRYLOV_CANDIDATES ("chain"; "trajectory" = the experimental ranked candidates),
#      HD_KRYLOV_FRONTIER_CANDIDATES (the same for the closure frontiers' chains), HD_ACCEPT (1.0), HD_HOLDOUT (4), HD_TAIL (0.10) (as
#      GD_*), HD_CAPSEL ("storage"), HD_CEIL ("" = engine default 1.2), HD_TDVP_KRYLOV_TOL
#      (1e-12, TDVP2's local exponential tolerance), HD_TDVP_TOLT (= HD_TOLT, TDVP2's per-cut
#      truncation), HD_FACTORIZATION ("auto" = the rank-revealing QR; "svd" = the former SVD step,
#      `cbe_bug_step!(factorization)`), HD_TOL_SCALING ("order"; "fixed" = HD_TOLB / HD_TOLT at
#      every h, `qtt_bug_step!(tol_scaling)`), HD_WARMUP (1),
#      HD_FIELD_TIMES ("" = none).

include(joinpath(@__DIR__, "common.jl"))
using Printf, Profile

# HD_PROFILE=1: every arm (BUG and each TDVP2 step) runs under the sampling profiler (5 ms) and
# writes its flat profile to HD_OUT/profile_<arm>_nu<nu>_h<h>.txt and its call tree to
# profile_tree_<arm>_nu<nu>_h<h>.txt; its wall times are then not timings.
const PROFILE_RUN = env_int("HD_PROFILE", 0) == 1
PROFILE_RUN && Profile.init(n = 10_000_000, delay = 0.005)
# HD_ALLOC_RATE > 0: every arm runs under the allocation profiler at that sampling rate instead and
# writes HD_OUT/allocs_<arm>_nu<nu>_h<h>.txt: the sampled bytes and counts (scaled by 1/rate) per
# innermost BondUpdateGalerkin source line and per innermost Telum line. Where the garbage
# collector's time is spent says nothing of who allocates; this does. Walls are then not timings.
const ALLOC_RATE = env_float("HD_ALLOC_RATE", 0.0)

"`(bytes, count)` per site, scaled by 1/rate, for the innermost frame in a `marker` source tree."
function allocation_sites(allocations, marker::String, rate::Float64)
    sites = Dict{String,Tuple{Float64,Float64}}()
    for allocation in allocations
        frame_index = findfirst(frame -> occursin(marker, string(frame.file)), allocation.stacktrace)
        site =
            frame_index === nothing ? "(none)" :
            let frame = allocation.stacktrace[frame_index]
                string(basename(string(frame.file)), ":", frame.line, " ", frame.func)
            end
        bytes, count = get(sites, site, (0.0, 0.0))
        sites[site] = (bytes + allocation.size / rate, count + 1 / rate)
    end
    return sort!(collect(sites); by = entry -> -entry[2][1])
end

"Write the allocation report of one profiled run (see `HD_ALLOC_RATE`)."
function write_allocation_report(path::String, rate::Float64)
    allocations = Profile.Allocs.fetch().allocs
    total = sum(allocation.size for allocation in allocations; init = 0) / rate
    open(path, "w") do io
        @printf(io, "sampled %d allocations at rate %g: %.3g GB estimated\n", length(allocations), rate, total / 1e9)
        # the package's own sources, and the vendored Telum's (deps/Telum/src, outside src/)
        package_root = pkgdir(parentmodule(BUG))
        markers = (
            (joinpath(package_root, "src") * "/", "BondUpdateGalerkin"),
            (joinpath(package_root, "deps", "Telum", "src") * "/", "Telum"),
        )
        for (marker, heading) in markers
            println(io, "== by innermost ", heading, " line (GB, millions of allocations, share)")
            for (site, (bytes, count)) in first(allocation_sites(allocations, marker, rate), 40)
                @printf(io, "%9.3f %9.3f %6.1f%%  %s\n", bytes / 1e9, count / 1e6, 100 * bytes / total, site)
            end
        end
    end
end

haskey(ENV, "HD_OUT") || error("set HD_OUT to the output directory")
const OUTPUT_DIR = ENV["HD_OUT"]
const BITS = env_int("HD_N", 8)
const FINAL_TIME = env_float("HD_T", 10.0)
const SNAPSHOT_EVERY = env_float("HD_SNAP", 0.5)
const DIFFUSIVITIES = env_list("HD_NUS", "1e-4,1e-3,1e-2")
const BUG_STEP = env_float("HD_BUG_H", 0.1)
const TDVP_STEPS = env_list("HD_TDVP_HS", "0.1,0.05,0.025,0.0125,0.00625")
const MAXDIM = env_int("HD_MAXDIM", 128)
const TOL_BASIS = env_float("HD_TOLB", 1e-6)
const TOL_TRUNC = env_float("HD_TOLT", 1e-8)
# The basis settings (USER 11-28: the RSVD is the adaptive ranked RSVD and the local Krylov the
# ranked adaptive residual Krylov): `mode = :rank_adaptive`, and the Krylov directions ranked at
# `krylov_rank_tol = HD_KRYLOV_RANK_RATIO * tol_basis` in the step's own units (the step-scaled
# `tol_basis` of `qtt_step_tolerance`, as `qtt_bug_step!` scales it). HD_KRYLOV_RANK_RATIO=0 selects
# sequentially; HD_RSVD=adaptive is the holdout-certified controller of the 11-16 runs.
const RSVD_MODE = Symbol(env_string("HD_RSVD", "rank_adaptive"))
const KRYLOV_MODE = Symbol(env_string("HD_KRYLOV", "lanczos"))
const KRYLOV_RANK_RATIO = env_float("HD_KRYLOV_RANK_RATIO", 1.0)
# The local Krylov stopping weight (`DDQRExpansion(krylov_weight)`): "unit" (the engine default) or
# the experimental "propagated" estimate.
const KRYLOV_WEIGHT = Symbol(env_string("HD_KRYLOV_WEIGHT", "unit"))
# What the ranked local Krylov stage ranks (`DDQRExpansion(krylov_candidates)`): "chain" (the
# engine default, the chain's vectors) or the experimental "trajectory" (the principal directions
# of the local solution the chain converged to).
const KRYLOV_CANDIDATES = Symbol(env_string("HD_KRYLOV_CANDIDATES", "chain"))
# The same for the order-p closure frontiers' chains (`DDQRExpansion(krylov_frontier_candidates)`).
const KRYLOV_FRONTIER_CANDIDATES = Symbol(env_string("HD_KRYLOV_FRONTIER_CANDIDATES", "chain"))
# HD_LANCZOS_PERIODIC=1: the Lanczos chains also reorthogonalise every other vector past depth 20, on
# top of the partial reorthogonalisation (`DDQRExpansion(lanczos_periodic_reorth)`); unset = the
# engine default (off since USER 12-02).
const LANCZOS_PERIODIC_REORTH =
    env_int("HD_LANCZOS_PERIODIC", DDQRExpansion().lanczos_periodic_reorth ? 1 : 0) == 1
# the selection's acceptance as a share of the bond's sample allowance (DDQRExpansion's defaults)
const EXPANSION = DDQRExpansion(;
    mode = RSVD_MODE,
    krylov_mode = KRYLOV_MODE,
    krylov_weight = KRYLOV_WEIGHT,
    krylov_candidates = KRYLOV_CANDIDATES,
    krylov_frontier_candidates = KRYLOV_FRONTIER_CANDIDATES,
    lanczos_periodic_reorth = LANCZOS_PERIODIC_REORTH,
    acceptance_factor = env_float("HD_ACCEPT", 1.0),
    holdout_width = env_int("HD_HOLDOUT", 4),
    tail_factor = env_float("HD_TAIL", 0.10),
    cap_selection = Symbol(env_string("HD_CAPSEL", "storage")),
)
"""
The BUG arms' `krylov` column: the local recurrence, then the stopping weight and the candidates
only where they leave the engine defaults, so a default table is unchanged.
"""
function krylov_label()
    parts = [String(KRYLOV_MODE)]
    EXPANSION.krylov_weight === :unit || push!(parts, String(EXPANSION.krylov_weight))
    EXPANSION.krylov_candidates === :chain || push!(parts, String(EXPANSION.krylov_candidates))
    EXPANSION.krylov_frontier_candidates === :chain ||
        push!(parts, "frontier-$(EXPANSION.krylov_frontier_candidates)")
    EXPANSION.lanczos_periodic_reorth == DDQRExpansion().lanczos_periodic_reorth ||
        push!(parts, EXPANSION.lanczos_periodic_reorth ? "periodic-reorth" : "partial-reorth")
    return join(parts, "/")
end
# `cbe_bug_step!`'s `bond_ceiling_factor` ("" = the engine default 1.2): each bond's frame may grow to
# this multiple of its rank. The expansion and the order-p closure frontiers share that room.
const CEILING_FACTOR = let value = env_string("HD_CEIL", "")
    isempty(value) ? nothing : parse(Float64, value)
end
# TDVP2's local Krylov tolerance (`qtt_tdvp2_step!(tol_krylov)`, the relative a-posteriori tail of
# every local exponential); 1e-12 = the step's default.
const TDVP_KRYLOV_TOL = env_float("HD_TDVP_KRYLOV_TOL", 1e-12)
# TDVP2's own per-cut truncation (USER 11-16: BUG compresses once per step, TDVP2 cuts every bond
# twice per step, so the two never share a truncation); unset = HD_TOLT.
const TDVP_TOL_TRUNC = env_float("HD_TDVP_TOLT", TOL_TRUNC)
# Every split, orthonormalisation and rank decision of the BUG step (`cbe_bug_step!(factorization)`):
# "auto" the sectorwise rank-revealing QR, "svd" the former SVD step. TDVP2 keeps its SVD.
const FACTORIZATION = Symbol(env_string("HD_FACTORIZATION", "auto"))
# `qtt_bug_step!(tol_scaling)`: "order" (default) holds HD_TOLB / HD_TOLT at h = 0.1 and scales them
# by (h / 0.1)^(order + 1) below it, so a small step is also a stricter one; "fixed" uses them as
# given at every h, as TDVP2 uses its own (for a comparison at the same step and tolerances).
const TOL_SCALING = Symbol(env_string("HD_TOL_SCALING", "order"))
const WARMUP = env_int("HD_WARMUP", 1) == 1
const FIELD_TIMES = env_list("HD_FIELD_TIMES", "")
const IMAGE_STRIDE = max(1, 2^BITS ÷ 256)
mkpath(OUTPUT_DIR)

"One arm of HD_ARMS: `bugP` (P = 1-4) or `tdvp2`, the BUG parallel mode and the table label."
function parse_arm(spec::AbstractString)
    parts = split(strip(spec), ":")
    name = parts[1]
    order = startswith(name, "bug") ? parse(Int, name[4:end]) : 0
    (name == "tdvp2" || 1 <= order <= 4) || error("HD_ARMS: unknown arm $name")
    mode = length(parts) > 1 ? Symbol(parts[2]) : :serial
    mode in (:serial, :half_sweeps, :full) || error("HD_ARMS: $spec: unknown mode")
    name == "tdvp2" && mode !== :serial && error("HD_ARMS: tdvp2 has no parallel mode")
    return (
        name = name,
        order = order,
        mode = mode,
        label = mode === :serial ? name : "$name-$mode",
    )
end
const ARMS = [
    parse_arm(spec) for
    spec in split(env_string("HD_ARMS", "bug1,bug2,tdvp2"), ",") if !isempty(strip(spec))
]
const BUG_ARMS = filter(arm -> arm.order > 0, ARMS)
const RUN_TDVP = any(arm -> arm.name == "tdvp2", ARMS)

for h in (BUG_STEP, TDVP_STEPS...)
    ratio = SNAPSHOT_EVERY / h
    abs(ratio - round(ratio)) < 1e-9 ||
        error("HD_SNAP = $SNAPSHOT_EVERY is not a multiple of h = $h")
end
const SNAPSHOT_TIMES = collect(0.0:SNAPSHOT_EVERY:(FINAL_TIME+1e-12))

# ── the problem ──────────────────────────────────────────────────────────────────────────────────
const GRID = qtt_grid(BITS, BITS; x = (-1.0, 1.0), y = (-1.0, 1.0))
const POINTS = 2^BITS
const CELL = GRID.dx * GRID.dy
const XS, YS = qtt_coords(GRID)

"The start: two Gaussian blobs, a ring and an oscillating packet (all negligible at the box edge)."
initial_field(x, y) =
    exp(-((x - 0.3)^2 + (y + 0.2)^2) / 0.01) +
    0.7 * exp(-((x + 0.4)^2 + (y - 0.35)^2) / 0.002) +
    0.5 * exp(-(sqrt(x^2 + y^2) - 0.5)^2 / 0.003) +
    0.3 * cos(40pi * x) * cos(24pi * y) * exp(-(x^2 + y^2) / 0.05)

const U0 = ComplexF64[initial_field(x, y) for x in XS, y in YS]          # M[ix + 1, iy + 1]
const U0_CORES = grid_to_qtt(vec(U0), GRID; tol = 1e-12)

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
const AXIS_EIGEN = eigen(periodic_laplacian(POINTS, GRID.dx))   # dx == dy

"The exact semi-discrete field at time `t` for diffusivity `nu` (a matrix on the grid)."
function exact_field(nu, t)
    propagator =
        AXIS_EIGEN.vectors * Diagonal(exp.(t * nu .* AXIS_EIGEN.values)) * AXIS_EIGEN.vectors'
    return propagator * U0 * transpose(propagator)
end

"The flow nu (d_xx + d_yy) as a linear QTT flow."
heat_flow(nu) = LinearFlow(
    qtt_op(
        GRID,
        [
            (nu, qtt_d(GRID, :x, 2; bc = :periodic), nothing),
            (nu, nothing, qtt_d(GRID, :y, 2; bc = :periodic)),
        ],
    ),
    1.0,
)

"Total heat, energy and peak of a grid field."
heat_observables(field) =
    (heat = CELL * real(sum(field)), energy = CELL * sum(abs2, field), peak = maximum(real, field))

"One step of `arm` under the linear flow `flow`."
function arm_step(arm, flow)
    arm.name == "tdvp2" && return (psi, t, h) -> qtt_tdvp2_step!(
        psi,
        flow,
        t,
        h;
        maxdim = MAXDIM,
        tol_trunc = TDVP_TOL_TRUNC,
        tol_krylov = TDVP_KRYLOV_TOL,
    )
    parallel = arm.mode === :serial ? false : arm.mode
    return (psi, t, h) -> qtt_bug_step!(
        psi,
        flow,
        t,
        h;
        order = arm.order,
        root = :exp,
        maxdim = MAXDIM,
        tol_basis = TOL_BASIS,
        tol_trunc = TOL_TRUNC,
        parallel = parallel,
        expansion = EXPANSION,
        bond_ceiling_factor = CEILING_FACTOR,
        # forwarded unscaled to cbe_bug_step!, so scaled here like the step's tol_basis
        krylov_rank_tol = KRYLOV_RANK_RATIO *
                          qtt_step_tolerance(TOL_BASIS, h, arm.order; scaling = TOL_SCALING),
        factorization = FACTORIZATION,
        tol_scaling = TOL_SCALING,
    )
end


const FIELD_ROWS = NamedTuple[]
saves_field(t) = any(time -> isapprox(time, t; atol = 1e-9), FIELD_TIMES)

"Save the real field `field` (a grid matrix), subsampled to at most 256^2, as Float32 under fields/."
function save_field!(field, labels, t)
    image = Float32.(real.(field[1:IMAGE_STRIDE:end, 1:IMAGE_STRIDE:end]))
    mkpath(joinpath(OUTPUT_DIR, "fields"))
    name = @sprintf("%s_nu%g_h%g_t%g.f32", labels.arm, labels.nu, labels.h, t)
    write(joinpath(OUTPUT_DIR, "fields", name), image)
    push!(
        FIELD_ROWS,
        (
            nu = labels.nu,
            arm = labels.arm,
            h = labels.h,
            t = t,
            nx = size(image, 1),
            ny = size(image, 2),
            file = "fields/" * name,
        ),
    )
end

"Run `arm` at step `h` for diffusivity `nu`; every step to `step_rows`, every snapshot to `snapshot_rows`."
function run_arm!(step_rows, snapshot_rows, nu, arm, h, exact_fields)
    flow = heat_flow(nu)
    step! = arm_step(arm, flow)
    psi = qtt_mps(U0_CORES)
    t, steps, wall, peak_chi, backward_max = 0.0, 0, 0.0, maximum(bond_dims(psi)), 1.0
    failed = ""
    is_bug = arm.order > 0
    labels = (
        nu = nu,
        arm = arm.label,
        h = h,
        threads = Threads.nthreads(),
        rsvd = is_bug ? String(RSVD_MODE) : "",
        krylov = is_bug ? krylov_label() : "",
    )
    last_snapshot = nothing
    for snapshot in SNAPSHOT_TIMES
        while t < snapshot - 1e-9
            report = nothing
            seconds = @elapsed try
                report = step!(psi, t, h)
            catch error
                failed = first(split(sprint(showerror, error), '\n'))
                @printf("%s step %d (t = %g) failed:\n", arm.label, steps + 1, t)
                showerror(stdout, error, catch_backtrace())
                println()
                flush(stdout)
            end
            isempty(failed) || break
            backward_max = max(backward_max, report_field(report, :A_max, 1.0))
            wall += seconds
            t += h
            steps += 1
            chi = maximum(bond_dims(psi))
            peak_chi = max(peak_chi, chi)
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
                        converged = report_field(report, :converged, ""),
                        wall_step = seconds,
                    ),
                    step_evidence(report),
                ),
            )
            # a run that diverged, or collapsed to (near) zero although the exact heat is conserved
            state_norm = norm(psi)
            isfinite(state_norm) || (failed = "non-finite state at t = $t"; break)
            state_norm < 1e-6 * norm(U0) && (failed = "state collapsed at t = $t"; break)
        end
        isempty(failed) || break
        field = qtt_values(qtt_cores(psi), GRID)
        saves_field(snapshot) && save_field!(field, labels, snapshot)
        exact = exact_fields[snapshot]
        observed = heat_observables(field)
        last_snapshot = merge(
            labels,
            (
                t = snapshot,
                steps = steps,
                err_state = norm(field - exact) / norm(exact),
                chi = maximum(bond_dims(psi)),
                chi_peak = peak_chi,
                chi_profile = join(bond_dims(psi), ";"),
                heat = observed.heat,
                energy = observed.energy,
                peak = observed.peak,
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
            chi_peak = peak_chi,
            chi_final = reached_end ? last_snapshot.chi : -1,
            A_max = backward_max,
            wall = wall,
            failed = failed,
        ),
    )
end

print_row(row) = @printf(
    "nu %-7g %-16s h %-8g steps %5d  err %.3e  chi %4d/%4d  A_max %.2e  %8.1f s  %s\n",
    row.nu,
    row.arm,
    row.h,
    row.steps,
    row.err_state,
    row.chi_peak,
    row.chi_final,
    row.A_max,
    row.wall,
    row.failed
)

println(
    "2D heat: 2^$BITS x 2^$BITS (L = $(2BITS)), T = $FINAL_TIME, snapshots every $SNAPSHOT_EVERY, ",
    "nus $DIFFUSIVITIES, BUG h = $BUG_STEP, maxdim $MAXDIM, tol_basis $TOL_BASIS, tol_trunc ",
    "$TOL_TRUNC, threads $(Threads.nthreads()), arms ",
    join([arm.label for arm in ARMS], ", "),
    RUN_TDVP ?
    ", TDVP2 steps $TDVP_STEPS (tol_krylov $TDVP_KRYLOV_TOL, tol_trunc $TDVP_TOL_TRUNC)" : "",
    ", BUG expansion rsvd $RSVD_MODE / local Krylov $KRYLOV_MODE (weight ",
    "$(EXPANSION.krylov_weight), candidates $(EXPANSION.krylov_candidates), frontier candidates ",
    "$(EXPANSION.krylov_frontier_candidates)",
    EXPANSION.lanczos_periodic_reorth ? "" : ", partial reorthogonalisation only",
    ") ranked at ",
    "$(KRYLOV_RANK_RATIO) x tol_basis (acceptance ",
    "$(EXPANSION.acceptance_factor), holdout $(EXPANSION.holdout_width), tail ",
    "$(EXPANSION.tail_factor), cap selection $(EXPANSION.cap_selection), ceiling factor ",
    "$(something(CEILING_FACTOR, "default"))), factorization $FACTORIZATION, tolerance scaling ",
    "$TOL_SCALING",
)
@printf("start rank %d\n", maximum(tt_ranks(U0_CORES)))
flush(stdout)
final_rows, step_rows, snapshot_rows, reference_rows =
    NamedTuple[], NamedTuple[], NamedTuple[], NamedTuple[]
function write_tables()
    write_csv(joinpath(OUTPUT_DIR, "heat_dissipation.csv"), final_rows)
    write_csv(joinpath(OUTPUT_DIR, "heat_steps.csv"), step_rows)
    write_csv(joinpath(OUTPUT_DIR, "heat_snapshots.csv"), snapshot_rows)
    write_csv(joinpath(OUTPUT_DIR, "heat_reference.csv"), reference_rows)
    write_csv(joinpath(OUTPUT_DIR, "heat_fields.csv"), FIELD_ROWS)
end
summary_lines = String[]
for nu in DIFFUSIVITIES
    lambda_max = 8 / GRID.dx^2
    @printf(
        "\nnu %g: lambda_max %.3g, TDVP2 backward bound exp(nu lambda h/2) at h = %g: %.2e\n",
        nu,
        lambda_max,
        BUG_STEP,
        exp(nu * lambda_max * BUG_STEP / 2)
    )
    exact_seconds = @elapsed begin
        exact_fields = Dict(t => exact_field(nu, t) for t in SNAPSHOT_TIMES)
        for t in SNAPSHOT_TIMES
            exact_ranks = map((1e-4, 1e-6)) do tol
                maximum(tt_ranks(grid_to_qtt(vec(exact_fields[t]), GRID; tol = tol)); init = 1)
            end
            push!(
                reference_rows,
                merge(
                    (nu = nu, t = t),
                    heat_observables(exact_fields[t]),
                    (chi_exact_1e4 = exact_ranks[1], chi_exact_1e6 = exact_ranks[2]),
                ),
            )
            saves_field(t) && save_field!(exact_fields[t], (nu = nu, arm = "exact", h = 0.0), t)
        end
    end
    @printf("exact fields and ranks in %.1f s\n", exact_seconds)
    write_tables()
    flush(stdout)
    if WARMUP
        for arm in ARMS
            arm_step(arm, heat_flow(nu))(qtt_mps(U0_CORES), 0.0, 1e-3)
        end
    end
    # one arm at step `h`, under the sampling profiler when HD_PROFILE=1
    function measured_run(arm, h)
        if ALLOC_RATE > 0
            Profile.Allocs.clear()
            profiled = Profile.Allocs.@profile sample_rate = ALLOC_RATE run_arm!(
                step_rows,
                snapshot_rows,
                nu,
                arm,
                h,
                exact_fields,
            )
            write_allocation_report(
                joinpath(OUTPUT_DIR, @sprintf("allocs_%s_nu%g_h%g.txt", arm.label, nu, h)),
                ALLOC_RATE,
            )
            return profiled
        end
        PROFILE_RUN || return run_arm!(step_rows, snapshot_rows, nu, arm, h, exact_fields)
        Profile.clear()
        profiled = Profile.@profile run_arm!(step_rows, snapshot_rows, nu, arm, h, exact_fields)
        open(joinpath(OUTPUT_DIR, @sprintf("profile_%s_nu%g_h%g.txt", arm.label, nu, h)), "w") do io
            Profile.print(
                IOContext(io, :displaysize => (100000, 250)),
                format = :flat,
                sortedby = :count,
                noisefloor = 2,
                C = false,
            )
        end
        # the call tree: which caller owns a hot kernel (frames under 20 samples = 0.1 s dropped)
        open(joinpath(OUTPUT_DIR, @sprintf("profile_tree_%s_nu%g_h%g.txt", arm.label, nu, h)), "w") do io
            Profile.print(
                IOContext(io, :displaysize => (100000, 400)),
                format = :tree,
                mincount = 20,
                noisefloor = 2,
                C = false,
            )
        end
        return profiled
    end
    bug_rows = Dict{String,NamedTuple}()
    for arm in BUG_ARMS
        row = measured_run(arm, BUG_STEP)
        print_row(row)
        push!(final_rows, row)
        bug_rows[arm.label] = row
        write_tables()
        flush(stdout)
    end
    RUN_TDVP || continue
    finite_errors = filter(isfinite, [row.err_state for row in values(bug_rows)])
    strictest = isempty(finite_errors) ? 0.0 : minimum(finite_errors)
    tdvp_rows = NamedTuple[]
    for h in TDVP_STEPS
        row = measured_run(parse_arm("tdvp2"), h)
        print_row(row)
        push!(final_rows, row)
        push!(tdvp_rows, row)
        write_tables()
        flush(stdout)
        row.err_state <= strictest && break
    end
    # matched accuracy: the cheapest TDVP2 run (by wall) whose error is within the BUG arm's
    for (label, bug) in sort(collect(bug_rows); by = first)
        matching = sort(
            [row for row in tdvp_rows if row.err_state <= bug.err_state];
            by = row -> row.wall,
        )
        push!(
            summary_lines,
            isempty(matching) ?
            @sprintf(
                "nu %g %s: err %.3e, %.1f s | TDVP2 not matched",
                nu,
                label,
                bug.err_state,
                bug.wall
            ) :
            @sprintf(
                "nu %g %s: %d steps, err %.3e, %.1f s | TDVP2 h = %g: %d steps (%.0fx), err %.3e, %.1f s (wall %.1fx)",
                nu,
                label,
                bug.steps,
                bug.err_state,
                bug.wall,
                first(matching).h,
                first(matching).steps,
                first(matching).steps / max(bug.steps, 1),
                first(matching).err_state,
                first(matching).wall,
                first(matching).wall / max(bug.wall, eps())
            ),
        )
    end
end
if !isempty(summary_lines)
    println("\nmatched accuracy: TDVP2 steps to reach each BUG error at h = $BUG_STEP")
    foreach(println, summary_lines)
end
println("HEAT2D-DONE")
