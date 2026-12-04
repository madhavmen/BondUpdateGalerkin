# Diagnostic (pzval 18422027 tasks 3-4): under SU(2) the BUG orders 2-4 lose the state (norm^2 -> 0 by
# t = 0.5, closure time dominating), BUG1 and TDVP2 do not, and under U(1) every order keeps its norm.
# This prints, step by step, <psi|psi> and the fidelity with a TDVP2 run of the same quench, for each
# order and for one engine knob changed at a time, so the stage that destroys the norm is isolated.
# ENV: PD_SYMMETRY (SU2) PD_L (8) PD_START (cut | dimer) PD_STEPS (5) PD_H (0.1) PD_ORDERS ("1,2,3,4")
#      PD_KNOBS (all: default, lanczos, closure_checks, maxdim_ceiling, fixed_both, rank_tail, exact_dd, svd)

using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB, BondUpdateGalerkin.Baselines
using LinearAlgebra, Printf, Random
include(joinpath(@__DIR__, "heisenberg_references.jl"))

const SYMMETRY = Symbol(get(ENV, "PD_SYMMETRY", "SU2"))
const CHAIN_LENGTH = parse(Int, get(ENV, "PD_L", "8"))
const START = get(ENV, "PD_START", "cut")
const STEP_COUNT = parse(Int, get(ENV, "PD_STEPS", "5"))
const STEP_SIZE = parse(Float64, get(ENV, "PD_H", "0.1"))
const ORDERS = [parse(Int, item) for item in split(get(ENV, "PD_ORDERS", "1,2,3,4"), ",")]
const KNOBS = split(get(ENV, "PD_KNOBS", "default,lanczos,closure_checks,maxdim_ceiling,fixed_both,rank_tail,exact_dd,svd"), ",")

"The keywords one knob adds to the default step."
function knob_keywords(knob)
    knob == "default" && return (;)
    knob == "lanczos" && return (expansion = DDQRExpansion(krylov_mode = :lanczos),)
    knob == "closure_checks" && return (closure_checks = true,)
    knob == "maxdim_ceiling" && return (work_ceiling_rule = :maxdim,)
    knob == "fixed_both" && return (expansion = DDQRExpansion(mode = :fixed, fixed_width = 8, fixed_rank = 4, krylov_fixed_depth = 8),)
    knob == "rank_tail" && return (expansion = DDQRExpansion(mode = :rank_tail),)
    knob == "exact_dd" && return (exact = true,)
    knob == "svd" && return (factorization = :svd,)
    error("unknown knob $knob")
end

set_symmetry!(SYMMETRY)
couplings = heisenberg_couplings(CHAIN_LENGTH, "nn")
hamiltonian = heisenberg_mpo(couplings)
start = if START == "cut"
    first(cut_ground_state(couplings; tol_basis = 1e-8, tol_trunc = 1e-10, maxdim = 64, beta_max = 40.0))
else
    relaxation_start(CHAIN_LENGTH)
end
normalize_state!(start)
tau = ComplexF64(-im * STEP_SIZE)

# the TDVP2 trajectory to compare with (second order, same h)
comparison = [copy(start)]
for step = 1:STEP_COUNT
    state = copy(comparison[end])
    tdvp2_step!(state, hamiltonian, tau; maxdim = 256, weight_tol = 1e-12, conv_tol = 1e-13)
    push!(comparison, state)
end
@printf("SETUP %s L=%d start=%s h=%.3f <start|start>=%.15f E0=%.12f bonds=%s\n", SYMMETRY, CHAIN_LENGTH, START, STEP_SIZE,
        real(overlap(start, start)), real(mpo_energy(start, hamiltonian)), string(bond_dims(start)))

for order in ORDERS, knob in KNOBS
    psi = copy(start)
    line = @sprintf("p=%d %-15s", order, knob)
    failure = ""
    for step = 1:STEP_COUNT
        try
            info = cbe_bug_step!(psi, hamiltonian, tau; order = order, maxdim = 256, tol_basis = 1e-8, tol_trunc = 1e-10,
                                 tol_root = 1e-13, rng = MersenneTwister(1), knob_keywords(knob)...)
            norm2 = real(overlap(psi, psi))
            fidelity = abs(overlap(comparison[step+1], psi)) / sqrt(norm2 * real(overlap(comparison[step+1], comparison[step+1])))
            line *= @sprintf(" | s%d n2=%.3e F=%.6f D=%d %s", step, norm2, fidelity, maximum(bond_dims(psi)),
                             join(string.(info.ledger.unmet), "+"))
        catch error
            failure = first(sprint(showerror, error), 200)
            break
        end
    end
    println(line, isempty(failure) ? "" : " | FAILED: $failure")
end
println("DIAGNOSTIC-DONE")
