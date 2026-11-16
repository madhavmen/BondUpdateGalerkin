# The ranked Lanczos chain with and without the CBE inside the chain, against TDVP2, on the U(1)
# XX chain (spin 1/2) from a Neel state and from a domain wall. Every BUG arm uses the rank-adaptive
# RSVD (`DDQRExpansion(mode = :rank_adaptive)`, its ranks by the rank-revealing QR) and the
# adaptive local Lanczos chain:
#   - `lanczos`: the chain's directions appended in chain order (reference, order 2 only);
#   - `ranked_lanczos`: the ranked Krylov rule (`krylov_rank_tol = tol_basis`);
#   - `cbe_lanczos`: randomised QR and Krylov steps alternate, each on the other's output
#     (`krylov_cbe = true, krylov_cbe_forward = true`): the state's RSVD step (with its partner)
#     gives the space of the first Krylov step; while a Krylov direction's weight is above the
#     Krylov allowance, the same RSVD step runs on it, and the next Krylov step is taken in the
#     space it grew (Arnoldi with full reorthogonalisation, since the operator changes);
#   - `ranked_cbe_lanczos`: that, with the ranked Krylov rule's weighted tolerance; the ranked
#     directions are taken outside the frame the in-chain RSVD steps grew.
# The ranked and CBE arms run at order 1 and 2. TDVP2 runs at dt, dt/2 and dt/4 with the BUG's
# per-cut allowance (`weight_tol = tol_trunc`), so its error can be matched by a smaller step.
#
# Graded against free fermions: the worst over t = 0.5, 1.0, ..., T of max_i |<S^z_i> - exact|.
# Wall = the summed step times (grading excluded); every arm runs REPEATS times in a row in one
# process after a warm-up of every arm at L = 8, so the walls are comparable and the smaller one
# is read.
#
# Usage (repository root): SCAN_CASE=neel|domain_wall julia --project
#     benchmarks/XXT5/xx_ranked_cbe_lanczos.jl
# Rows: `RCBE case=... arm=... order=... tol=... dt=... repeat=... error=... wall=... ...`.

using LinearAlgebra, Random, Printf
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB, BondUpdateGalerkin.Baselines
include(joinpath(@__DIR__, "..", "..", "test", "common", "free_fermion.jl"))

const BASIS_TOLS = [1e-3, 1e-4]
# tol_trunc / tol_basis, the branch convention of xx_large_rsvd_audit.jl; TDVP2 gets the same cut.
const TRUNC_RATIO = 1e-3
const MAXDIM = 256
const TIME_STEP = 0.1
const SAMPLE_INTERVAL = 0.5
const TDVP2_SUBDIVISIONS = [1, 2, 4]
const REPEATS = 2

# (name, order, ranked, in-chain CBE)
const BUG_ARMS = [
    ("lanczos", 2, false, false),
    ("ranked_lanczos", 1, true, false),
    ("ranked_lanczos", 2, true, false),
    ("cbe_lanczos", 1, false, true),
    ("cbe_lanczos", 2, false, true),
    ("ranked_cbe_lanczos", 1, true, true),
    ("ranked_cbe_lanczos", 2, true, true),
]

# The CBE arms feed each in-chain RSVD step forward; the chain then runs as Arnoldi (the
# operator changes with the space), so `krylov_mode = :lanczos` holds for the other arms only.
arm_expansion(in_chain_cbe) = DDQRExpansion(
    mode = :rank_adaptive,
    krylov_mode = :lanczos,
    krylov_cbe = in_chain_cbe,
    krylov_cbe_forward = in_chain_cbe,
)

"The case: start state, sites starting up (= occupied), length, final time, work ceiling."
function case_settings(case)
    case == "neel" && return (
        chain_length = 32,
        final_time = 2.0,
        start = neel_state,
        occupied = length -> 1:2:length,
        # The per-bond ceiling starves a bulk quench from a product state (README "Defaults").
        ceiling = (work_ceiling_rule = :maxdim,),
    )
    case == "domain_wall" && return (
        chain_length = 64,
        final_time = 5.0,
        start = domain_wall_state,
        occupied = length -> 1:(length÷2),
        ceiling = (work_ceiling_rule = :bond, bond_ceiling_factor = 1.2),
    )
    error("SCAN_CASE must be neel or domain_wall, got '$case'")
end

normalised_sz(psi) = real.(magnetisation(copy(psi))) ./ real(overlap(psi, psi))

"Run `step!` for `step_count` steps of `time_step`; worst S^z error over the sample times."
function run_graded(step!, psi, step_count, time_step, exact_at)
    wall, worst_error = 0.0, 0.0
    sample_every = round(Int, SAMPLE_INTERVAL / time_step)
    for step = 1:step_count
        wall += @elapsed step!(psi)
        if step % sample_every == 0
            worst_error =
                max(worst_error, maximum(abs.(normalised_sz(psi) .- exact_at(step * time_step))))
        end
    end
    return wall, worst_error
end

function bug_run(
    settings,
    chain_length,
    step_count,
    basis_tol,
    order,
    ranked,
    in_chain_cbe,
    exact_at,
)
    psi = settings.start(chain_length)
    hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
    rng = MersenneTwister(7)
    totals = Dict{Symbol,Float64}(
        key => 0 for key in (:t_cbe, :t_kry, :steps, :unmet, :selected, :rebases)
    )
    expansion = arm_expansion(in_chain_cbe)
    function step!(state)
        result = cbe_bug_step!(
            state,
            hamiltonian,
            ComplexF64(-im * TIME_STEP);
            order = order,
            tol_basis = basis_tol,
            tol_trunc = TRUNC_RATIO * basis_tol,
            maxdim = MAXDIM,
            krylov_rank_tol = ranked ? basis_tol : 0.0,
            expansion = expansion,
            rng = rng,
            settings.ceiling...,
        )
        totals[:t_cbe] += result.t_cbe
        totals[:t_kry] += result.t_kry
        totals[:steps] += result.ledger.n_h1 + result.ledger.n_h1_closure
        totals[:selected] += result.ledger.n_selected
        # how often a fed-forward chain moved into the space its CBE grew (zero on the other arms)
        totals[:rebases] += result.ledger.n_rebase
        totals[:unmet] += budget_status(result.ledger) === :met ? 0 : 1
    end
    wall, worst_error = run_graded(step!, psi, step_count, TIME_STEP, exact_at)
    return (
        wall = wall,
        error = worst_error,
        max_bond = maximum(bond_dims(psi)),
        t_cbe = totals[:t_cbe],
        t_kry = totals[:t_kry],
        steps = round(Int, totals[:steps]),
        selected = round(Int, totals[:selected]),
        unmet = round(Int, totals[:unmet]),
        rebases = round(Int, totals[:rebases]),
    )
end

function tdvp2_run(settings, chain_length, step_count, basis_tol, time_step, exact_at)
    psi = settings.start(chain_length)
    hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
    step!(state) = tdvp2_step!(
        state,
        hamiltonian,
        ComplexF64(-im * time_step);
        maxdim = MAXDIM,
        weight_tol = TRUNC_RATIO * basis_tol,
    )
    wall, worst_error = run_graded(step!, psi, step_count, time_step, exact_at)
    return (wall = wall, error = worst_error, max_bond = maximum(bond_dims(psi)))
end

function scan(case)
    set_symmetry!(:U1)
    settings = case_settings(case)
    chain_length = settings.chain_length
    occupied = settings.occupied(chain_length)
    exact_at = time -> xx_free_fermion_sz(chain_length, time; J = 1.0, occupied = occupied)
    # Compile every arm on a short chain first.
    warm_exact = time -> xx_free_fermion_sz(8, time; J = 1.0, occupied = settings.occupied(8))
    for (_, order, ranked, in_chain_cbe) in BUG_ARMS
        bug_run(settings, 8, 5, 1e-3, order, ranked, in_chain_cbe, warm_exact)
    end
    tdvp2_run(settings, 8, 5, 1e-3, TIME_STEP, warm_exact)
    step_count = round(Int, settings.final_time / TIME_STEP)
    for basis_tol in BASIS_TOLS
        for (name, order, ranked, in_chain_cbe) in BUG_ARMS, repeat = 1:REPEATS
            run = bug_run(
                settings,
                chain_length,
                step_count,
                basis_tol,
                order,
                ranked,
                in_chain_cbe,
                exact_at,
            )
            @printf(
                "RCBE case=%s arm=%s order=%d tol=%.0e dt=%.4f repeat=%d error=%.4e wall=%.3f t_cbe=%.3f t_kry=%.3f max_bond=%d steps=%d selected=%d unmet=%d rebases=%d\n",
                case,
                name,
                order,
                basis_tol,
                TIME_STEP,
                repeat,
                run.error,
                run.wall,
                run.t_cbe,
                run.t_kry,
                run.max_bond,
                run.steps,
                run.selected,
                run.unmet,
                run.rebases,
            )
            flush(stdout)
        end
        for subdivision in TDVP2_SUBDIVISIONS, repeat = 1:REPEATS
            time_step = TIME_STEP / subdivision
            run = tdvp2_run(
                settings,
                chain_length,
                step_count * subdivision,
                basis_tol,
                time_step,
                exact_at,
            )
            @printf(
                "RCBE case=%s arm=tdvp2 order=2 tol=%.0e dt=%.4f repeat=%d error=%.4e wall=%.3f t_cbe=0 t_kry=0 max_bond=%d steps=0 selected=0 unmet=0 rebases=0\n",
                case,
                basis_tol,
                time_step,
                repeat,
                run.error,
                run.wall,
                run.max_bond,
            )
            flush(stdout)
        end
    end
end

const CASE = get(ENV, "SCAN_CASE", "")
println("RCBE-CASE ", CASE, " threads=", Threads.nthreads())
scan(CASE)
println("RCBE-DONE")
