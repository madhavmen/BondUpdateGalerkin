# Profile of one BUG step under SU(2) against the same step under U(1) (USER 12-03: "make sure we are able
# to expand the basis in SU(2) efficiently"). pzval 18435369: at L = 12 (power law alpha = 2, relaxed work
# ceiling) SU(2) BUG2 took 79 s against 3.4 s under U(1) (23x), while TDVP2 took 31 s against 4.6 s
# (6.7x); the order-p closure alone was 30 s of the SU(2) step against 1.2 s. This runs the quench a few
# steps untimed (compilation, sector caches), then profiles PD_STEPS steps (Profile, flat, by count) and
# prints the step's own stage timers and Telum's call counts where available.
# ENV: PD_SYMMETRY (SU2) PD_L (12) PD_ALPHA (2) PD_ORDER (2) PD_H (0.1) PD_WARM (4) PD_STEPS (6) PD_MINCOUNT (25)

using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB
using LinearAlgebra, Printf, Random, Profile
include(joinpath(@__DIR__, "heisenberg_references.jl"))

const SYMMETRY = Symbol(get(ENV, "PD_SYMMETRY", "SU2"))
const CHAIN_LENGTH = parse(Int, get(ENV, "PD_L", "12"))
const ALPHA = parse(Float64, get(ENV, "PD_ALPHA", "2"))
const ORDER = parse(Int, get(ENV, "PD_ORDER", "2"))
const STEP_SIZE = parse(Float64, get(ENV, "PD_H", "0.1"))
const WARM_STEPS = parse(Int, get(ENV, "PD_WARM", "4"))
const PROFILED_STEPS = parse(Int, get(ENV, "PD_STEPS", "6"))
const MINIMUM_COUNT = parse(Int, get(ENV, "PD_MINCOUNT", "25"))

set_symmetry!(SYMMETRY)
couplings = heisenberg_couplings(CHAIN_LENGTH, "power_law"; alpha = ALPHA)
hamiltonian = heisenberg_mpo(couplings)
psi, _ = cut_ground_state(couplings; tol_basis = 1e-8, tol_trunc = 1e-10, maxdim = 64, beta_max = 40.0)
tau = ComplexF64(-im * STEP_SIZE)
step_settings = (order = ORDER, maxdim = 256, tol_basis = 1e-8, tol_trunc = 1e-10, tol_root = 1e-13,
                 work_ceiling_rule = :maxdim, expansion = DDQRExpansion(krylov_mode = :lanczos))
random_stream = MersenneTwister(1)
step!(state) = cbe_bug_step!(state, hamiltonian, tau; step_settings..., rng = random_stream)

for _ = 1:WARM_STEPS
    step!(psi)
end

# LurCGT's in-memory symbol caches (pzprof 18435945: 94% of an SU(2) step was SQLite lookups behind them):
# entries and bytes held, so a cache that thrashes or never fills shows against the profile
import LurCGT
"One line per LurCGT LRU cache: entries / bytes held / byte limit."
function print_symbol_caches(label)
    for name in names(LurCGT; all = true)
        endswith(string(name), "_CACHE") || continue
        cache = getfield(LurCGT, name)
        hasproperty(cache, :maxsize) || continue
        @printf("LURCGT-CACHE %s %-18s entries %7d bytes %11d / %11d\n", label, name, length(cache),
                hasproperty(cache, :currentsize) ? cache.currentsize : -1, cache.maxsize)
    end
end
println("LURCGT mode=", get(ENV, "LURCGT_RUN_MODE", "local"), " local=", get(ENV, "LURCGT_LOCALDB_DIR_NODE", "-"),
        " global=", get(ENV, "LURCGT_GLOBALDB_DIR_NODE", "-"))
print_symbol_caches("before")
@printf("PROFILE %s L=%d alpha=%.1f p=%d h=%.2f bonds (multiplets) %s states %s\n", SYMMETRY, CHAIN_LENGTH, ALPHA, ORDER,
        STEP_SIZE, string(bond_dims(psi)), string(state_bond_dims(psi)))
timers = zeros(8)
Profile.clear()
total = @elapsed Profile.@profile for _ = 1:PROFILED_STEPS
    info = step!(psi)
    timers .+= [info.t_cbe, info.t_kry, info.t_frame, info.t_env, info.t_root, info.t_trunc, info.ledger.t_closure, info.t_step]
end
@printf("STEP-TIMERS per step: cbe %.3f krylov %.3f frame %.3f env %.3f root %.3f trunc %.3f closure %.3f step %.3f (wall %.3f)\n",
        (timers ./ PROFILED_STEPS)..., total / PROFILED_STEPS)
print_symbol_caches("after")
# the same steps once more without the profiler: the wall the paper would time
unprofiled = @elapsed for _ = 1:PROFILED_STEPS
    step!(psi)
end
@printf("UNPROFILED-WALL per step %.3f s\n", unprofiled / PROFILED_STEPS)
println("FLAT-PROFILE (by count, mincount $MINIMUM_COUNT)")
Profile.print(IOContext(stdout, :displaysize => (2000, 250)); format = :flat, sortedby = :count, mincount = MINIMUM_COUNT, noisefloor = 1.0)
println("TREE-PROFILE (mincount $(4MINIMUM_COUNT))")
Profile.print(IOContext(stdout, :displaysize => (2000, 250)); format = :tree, maxdepth = 40, mincount = 4MINIMUM_COUNT, noisefloor = 2.0)
println("PROFILE-DONE")
