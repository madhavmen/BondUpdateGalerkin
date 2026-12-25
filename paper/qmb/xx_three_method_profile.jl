# Profile of the three timed solvers on the XX domain wall (USER 12-23: "profile all three solvers to
# pinpoint where the hotspots are"): BUG1 and BUG2 (`cbe_bug_step!`, engine defaults + Lanczos; USER 12-23:
# BUG1 is the fair global-error partner, O(h^2) like both TDVPs), one-site CBE-TDVP (`tdvp1_cbe_step!`) and
# two-site TDVP (`tdvp2_step!`), at the uniform paper setting (tol_trunc 1e-12,
# tol_basis 1e-10, h = 0.05). All three start from ONE state: the domain wall evolved by TDVP2 to
# PF_T0 (so the ranks are developed, as in the late part of a production run). Per solver: PF_WARM
# untimed steps (compilation), then PF_STEPS profiled steps (Profile, flat by inclusive count and by
# self "overhead", plus a tree), then the same number of steps unprofiled for the wall the paper would
# time, with allocations and GC time. BUG2 also prints its own stage timers.
# ENV: PF_L (30) PF_MAXDIM (120) PF_H (0.05) PF_T0 (15) PF_WARM (2) PF_STEPS (10) PF_MINCOUNT (20)
#      PF_METHODS (bug1,bug2,tdvp1cbe,tdvp2) PF_TRUNC (1e-12) PF_BASIS (1e-10)
#      PF_BUG_VARIANT (default | any paper/common/bug_options.jl arm)
#      PF_TDVP1_EXPANSION (default | rank_adaptive | fixed_cbe_wW_rR) PF_TDVP1_REORTH (false)

using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB, BondUpdateGalerkin.Baselines
using LinearAlgebra, Printf, Random, Profile
import BondUpdateGalerkin.Baselines: default_tdvp1_expansion
include(joinpath(@__DIR__, "..", "common", "bug_options.jl"))
include(joinpath(@__DIR__, "references.jl"))

const CHAIN_LENGTH = parse(Int, get(ENV, "PF_L", "30"))
const MAXDIM = parse(Int, get(ENV, "PF_MAXDIM", "120"))
const STEP_SIZE = parse(Float64, get(ENV, "PF_H", "0.05"))
const START_TIME = parse(Float64, get(ENV, "PF_T0", "15"))
const WARM_STEPS = parse(Int, get(ENV, "PF_WARM", "2"))
const PROFILED_STEPS = parse(Int, get(ENV, "PF_STEPS", "10"))
const MINIMUM_COUNT = parse(Int, get(ENV, "PF_MINCOUNT", "20"))
const METHODS = split(get(ENV, "PF_METHODS", "bug1,bug2,tdvp1cbe,tdvp2"), ",")
const TRUNCATION = parse(Float64, get(ENV, "PF_TRUNC", "1e-12"))
const BASIS = parse(Float64, get(ENV, "PF_BASIS", "1e-10"))
# USER 12-25: BUG2 with the engine default (a fixed sketch, Krylov depth 2) is the timed partner, and
# TDVP1-CBE's default is a fixed sketch with TDVP2's unreorthogonalised Lanczos; the arms parse as in
# xx_dynamics.
const BUG_VARIANT = get(ENV, "PF_BUG_VARIANT", "default")
const BUG_KEYWORDS = bug_variant(BUG_VARIANT; krylov_mode = :lanczos)
const TDVP1_EXPANSION_NAME = get(ENV, "PF_TDVP1_EXPANSION", "default")
const TDVP1_EXPANSION = TDVP1_EXPANSION_NAME == "default" ? default_tdvp1_expansion() :
                        bug_variant(TDVP1_EXPANSION_NAME).expansion
const TDVP1_REORTH_TEXT = get(ENV, "PF_TDVP1_REORTH", "false")
TDVP1_REORTH_TEXT in ("true", "false") || error("PF_TDVP1_REORTH must be true or false")
const TDVP1_REORTH = TDVP1_REORTH_TEXT == "true"
println("PF-SETTINGS bug_variant=", BUG_VARIANT, " tdvp1_expansion=", TDVP1_EXPANSION_NAME,
        " (mode ", TDVP1_EXPANSION.mode, ") tdvp1_reorth=", TDVP1_REORTH)

BLAS.set_num_threads(1)
set_symmetry!(:U1)
hamiltonian = xxz_mpo(CHAIN_LENGTH; J = 1.0, delta = 0.0)
tau = ComplexF64(-im * STEP_SIZE)

# the shared starting state: TDVP2 at the same step, maxdim and per-cut threshold
start_state = initial_mps("dw", CHAIN_LENGTH)
preparation_seconds = @elapsed for _ = 1:round(Int, START_TIME / STEP_SIZE)
    tdvp2_step!(start_state, hamiltonian, tau; maxdim = MAXDIM, weight_tol = TRUNCATION, conv_tol = 1e-12)
end
@printf("START-STATE L=%d t0=%.2f maxdim=%d bonds %s (%.1f s)\n", CHAIN_LENGTH, START_TIME, MAXDIM,
        string(bond_dims(start_state)), preparation_seconds)

"One step of `method` on `psi`; returns the step's info."
function solver_step!(method, psi, random_stream)
    startswith(method, "bug") && return cbe_bug_step!(psi, hamiltonian, tau; order = parse(Int, method[4:end]), maxdim = MAXDIM, tol_basis = BASIS,
                                             tol_trunc = TRUNCATION, tol_root = 1e-12, rng = random_stream,
                                             BUG_KEYWORDS...)
    method == "tdvp1cbe" && return tdvp1_cbe_step!(psi, hamiltonian, tau; maxdim = MAXDIM, weight_tol = TRUNCATION,
                                                   tol_basis = BASIS, conv_tol = 1e-12, expansion = TDVP1_EXPANSION,
                                                   reorth = TDVP1_REORTH, rng = random_stream)
    method == "tdvp2" && return tdvp2_step!(psi, hamiltonian, tau; maxdim = MAXDIM, weight_tol = TRUNCATION, conv_tol = 1e-12)
    error("unknown method $method")
end

"The per-step counters a method reports (rank work and operator applications)."
function step_counters(method, info)
    startswith(method, "bug") && return @sprintf("D_stage %d root %d n_one_site %d n_root %d probes %d selected %d krylov %d",
                                        info.record.D_stage, info.root_right, info.record.counters.n_one_site,
                                        info.record.counters.n_root, info.ledger.n_probes, info.ledger.n_selected,
                                        info.ledger.n_krylov)
    method == "tdvp1cbe" && return @sprintf("max_expanded %d one_site %d zero_site %d krylov_dims %d probes %d new %d",
                                            info.max_expanded, info.one_site_calls, info.zero_site_calls,
                                            info.krylov_dims, info.ledger.n_probes, sum(info.n_new))
    return @sprintf("krylov_dims %d peak_elements %d", info.krylov_dims, info.peak_elements)
end

for method in METHODS
    psi = deepcopy(start_state)   # `copy(::SymMPS)` shares the tensors; no solver may touch the shared start
    random_stream = MersenneTwister(1)
    for _ = 1:WARM_STEPS
        solver_step!(method, psi, random_stream)
    end
    stage_timers = zeros(8)
    Profile.clear()
    profiled_seconds = @elapsed Profile.@profile for _ = 1:PROFILED_STEPS
        info = solver_step!(method, psi, random_stream)
        startswith(method, "bug") && (stage_timers .+= [info.t_cbe, info.t_kry, info.t_frame, info.t_env, info.t_root,
                                               info.t_trunc, info.ledger.t_closure, info.t_step])
    end
    # the same number of steps without the profiler: wall, allocations, GC
    last_info = nothing
    timed = @timed for _ = 1:PROFILED_STEPS
        last_info = solver_step!(method, psi, random_stream)
    end
    @printf("METHOD %s bonds_after %s\n", method, string(bond_dims(psi)))
    @printf("UNPROFILED %s per step %.4f s alloc %.1f MB gc %.1f%% (profiled %.4f s)\n", method,
            timed.time / PROFILED_STEPS, timed.bytes / PROFILED_STEPS / 2^20, 100 * timed.gctime / timed.time,
            profiled_seconds / PROFILED_STEPS)
    println("COUNTERS ", method, " ", step_counters(method, last_info))
    startswith(method, "bug") && @printf("STAGE-TIMERS %s per step: cbe %.4f krylov %.4f frame %.4f env %.4f root %.4f trunc %.4f closure %.4f step %.4f\n",
                                         method, (stage_timers ./ PROFILED_STEPS)...)
    io = IOContext(stdout, :displaysize => (4000, 260))
    println("FLAT-INCLUSIVE ", method, " (mincount $MINIMUM_COUNT)")
    Profile.print(io; format = :flat, sortedby = :count, mincount = MINIMUM_COUNT, noisefloor = 1.0, C = false)
    println("FLAT-SELF ", method)
    Profile.print(io; format = :flat, sortedby = :overhead, mincount = MINIMUM_COUNT, C = true)
    println("TREE ", method, " (mincount $(4MINIMUM_COUNT))")
    Profile.print(io; format = :tree, maxdepth = 45, mincount = 4MINIMUM_COUNT, noisefloor = 2.0, C = false)
    println("END-METHOD ", method)
end
println("PROFILE-DONE")
