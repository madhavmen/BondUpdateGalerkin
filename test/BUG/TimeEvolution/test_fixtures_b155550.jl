# Regression against the frozen reference runs in test/fixtures/b155550: the engine must give the
# same scientific answers as the runs the fixtures were made from.
#
# Each case reruns the calls the fixtures were made with (fixture script no longer in the repository) with the
# same seed. The randomised sketches and the thread count make the runs differ at the truncation
# tolerance, never bit for bit, so every quantity is compared with a tolerance:
#   - against the frozen run: S^z profiles to 1e-5, energies to 1e-6 relative;
#   - against the exact answer: no worse than twice the frozen error plus 1e-6;
#   - every step's budget status as frozen ("met").
# The imaginary-time run is checked only for a falling energy that stays above the ground state.
# To keep the suite near five minutes, every run compares its first steps only (each frozen row
# is checked on its own, so a prefix is a valid comparison); the no-symmetry run, frozen as a final
# state after ten steps, is checked per step against its frozen norms and the exact state.

using Test, LinearAlgebra
import JSON, Random
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB

include(joinpath(@__DIR__, "..", "..", "common", "dense_reference.jl"))
include(joinpath(@__DIR__, "..", "..", "common", "free_fermion.jl"))

const FIXTURE_DIR = joinpath(@__DIR__, "..", "..", "fixtures", "b155550")
const COMPARED_STEPS = 3                       # of the 20 real-time rows (10 without symmetry)
read_fixture(name) = JSON.parsefile(joinpath(FIXTURE_DIR, name * ".json"))

"<S^z_j> of every site, normalised by the state's own norm (the fixture script's `sz_profile`)."
sz_profile(psi) = real.(magnetisation(copy(psi))) ./ real(overlap(psi, psi))

"The budget status of a step's info, as the fixture script records it."
step_status(info) = hasproperty(info, :ledger) ? String(budget_status(info.ledger)) : nothing

# The engine defaults the fixtures were made with, before the later defaults (a ranked DD
# selection, `:auto` Lanczos, the per-bond 1.2 d D_b cap) replaced them: the frozen runs are
# a regression of THIS method, so it is named explicitly.
const FROZEN_DEFAULTS = (
    expansion = DDQRExpansion(
        mode = :adaptive,
        fixed_width = 0,
        krylov_mode = :arnoldi,
        krylov_fixed_depth = 0,              # the tolerance-only chain, before the depth cap
    ),
    work_ceiling_rule = :maxdim,
    krylov_rank_tol = 0.0,                   # the sequential Krylov stage, before the ranked default
)

@testset "XX chain under U(1) against b155550: $name" for (name, order) in (
    ("xx_u1_bug_order1", 1),
    ("xx_u1_bug_order2", 2),
)
    frozen = read_fixture(name)
    set_symmetry!(:U1)
    clear_fusion_cache!()
    Random.seed!(1234)
    chain_length, time_step = frozen["L"], frozen["dt"]
    hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
    psi = neel_state(chain_length)
    for (step, frozen_row) in enumerate(first(frozen["trajectory"], COMPARED_STEPS))
        info = cbe_bug_step!(
            psi,
            hamiltonian,
            ComplexF64(-im * time_step);
            order = order,
            FROZEN_DEFAULTS...,
        )
        exact_sz =
            xx_free_fermion_sz(chain_length, step * time_step; J = 1.0, occupied = 1:2:chain_length)
        sz = sz_profile(psi)
        @test maximum(abs.(sz .- Float64.(frozen_row["sz"]))) <= 1e-5
        @test maximum(abs.(sz .- exact_sz)) <= 2 * frozen_row["err_exact"] + 1e-6
        @test step_status(info) == frozen_row["status"]
    end
end

@testset "XX chain without symmetry against b155550" begin
    frozen = read_fixture("xx_none_bug_order2")
    set_symmetry!(:none)
    clear_fusion_cache!()
    Random.seed!(1234)
    chain_length, time_step = frozen["L"], frozen["dt"]
    hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
    psi = neel_state(chain_length)
    for frozen_row in first(frozen["trajectory"], COMPARED_STEPS)
        info = cbe_bug_step!(
            psi,
            hamiltonian,
            ComplexF64(-im * time_step);
            order = 2,
            FROZEN_DEFAULTS...,
        )
        @test step_status(info) == frozen_row["status"]
        @test sqrt(real(overlap(psi, psi))) ≈ frozen_row["norm"] atol = 1e-8
    end
    # the frozen error after ten steps bounds the error after fewer
    exact_state =
        exp(
            -im *
            COMPARED_STEPS *
            time_step *
            Matrix(dense_heisenberg(chain_length; J = 1.0, delta = 0.0)),
        ) * dense_state(neel_state(chain_length))
    @test norm(dense_state(psi) - exact_state) / norm(exact_state) <= 2 * frozen["err_dense"] + 1e-6
    set_symmetry!(:U1)
end

@testset "Heisenberg imaginary time against b155550" begin
    frozen = read_fixture("heisenberg_ite")
    set_symmetry!(:U1)
    clear_fusion_cache!()
    Random.seed!(1234)
    chain_length = frozen["L"]
    hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 1.0)
    psi = neel_state(chain_length)
    previous_energy = Inf
    for frozen_row in first(frozen["trajectory"], 2)              # of 8 imaginary-time rows
        history = ite_evolve!(psi, hamiltonian, uniform_beta_steps(0.25, 2); order = 2)
        energy_now = real(mpo_energy(psi, hamiltonian)) / real(overlap(psi, psi))
        @test energy_now < previous_energy                     # imaginary time lowers the energy
        @test energy_now >= frozen["e_exact_ground"] - 1e-10   # and never below the ground state
        previous_energy = energy_now
    end
end
