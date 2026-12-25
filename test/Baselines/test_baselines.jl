# The comparison methods: each baseline against an independent reference on the same problem the
# BUG tests use -- TDVP2 on the XX chain against its frozen run and free fermions, and a QTT TDVP2
# step against the dense exponential.

using Test, LinearAlgebra
import JSON, Random
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB, BondUpdateGalerkin.QTTS
using BondUpdateGalerkin.Baselines
import BondUpdateGalerkin.Baselines: _dense_expv

include(joinpath(@__DIR__, "..", "common", "dense_reference.jl"))
include(joinpath(@__DIR__, "..", "common", "free_fermion.jl"))
include(joinpath(@__DIR__, "..", "common", "qtt_fixtures.jl"))

const FIXTURE_DIR = joinpath(@__DIR__, "..", "fixtures", "b155550")
# the first rows of the 20-step frozen TDVP2 run (each row is checked on its own), to keep the
# suite near five minutes
const COMPARED_STEPS = 3

"<S^z_j> of every site, normalised by the state's own norm (the fixture script's `sz_profile`)."
sz_profile(psi) = real.(magnetisation(copy(psi))) ./ real(overlap(psi, psi))

@testset "baselines" begin
    @testset "TDVP2 on the XX chain against b155550 and free fermions" begin
        frozen = JSON.parsefile(joinpath(FIXTURE_DIR, "baseline_tdvp2_xx.json"))
        set_symmetry!(:U1)
        clear_fusion_cache!()
        chain_length, time_step = frozen["L"], frozen["dt"]
        hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
        psi = neel_state(chain_length)
        for (step, frozen_row) in enumerate(first(frozen["trajectory"], COMPARED_STEPS))
            tdvp2_step!(
                psi,
                hamiltonian,
                ComplexF64(-im * time_step);
                maxdim = 64,
                trunc_thresh = 1e-12,
            )
            exact_sz = xx_free_fermion_sz(
                chain_length,
                step * time_step;
                J = 1.0,
                occupied = 1:2:chain_length,
            )
            sz = sz_profile(psi)
            @test maximum(abs.(sz .- Float64.(frozen_row["sz"]))) <= 1e-5
            @test maximum(abs.(sz .- exact_sz)) <= 2 * frozen_row["err_exact"] + 1e-6
        end
    end

    @testset "one-site CBE-TDVP on the XX chain against free fermions" begin
        # From the Neel product state (every bond 1) a one-site update alone cannot open a bond, so
        # the bond expansion supplies every direction. Error at T = 0.4 for two steps; the
        # projector splitting is exact once the bonds are complete, so the order is only read
        # off an error above roundoff.
        set_symmetry!(:U1)
        clear_fusion_cache!()
        chain_length, final_time = 8, 0.4
        hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
        exact_sz = xx_free_fermion_sz(chain_length, final_time; J = 1.0, occupied = 1:2:chain_length)
        function neel_run(step_size)
            psi = neel_state(chain_length)
            random_stream = Random.MersenneTwister(1)
            first_bond = 0
            for step = 1:round(Int, final_time / step_size)
                info = tdvp1_cbe_step!(
                    psi,
                    hamiltonian,
                    ComplexF64(-im * step_size);
                    maxdim = 16,
                    trunc_thresh = 1e-12,
                    tol_basis = 1e-10,
                    rng = random_stream,
                )
                step == 1 && (first_bond = info.max_bond)
            end
            return (
                error = maximum(abs.(sz_profile(psi) .- exact_sz)),
                norm_drift = abs(real(overlap(psi, psi)) - 1),
                first_bond = first_bond,
            )
        end
        coarse, fine = neel_run(0.1), neel_run(0.05)
        println("CBE1-XX dt=0.1 ", coarse, " dt=0.05 ", fine)
        @test coarse.first_bond > 1 && fine.first_bond > 1
        @test fine.error <= 1e-3
        @test fine.norm_drift <= 1e-8
        @test coarse.error < 1e-8 || coarse.error / fine.error >= 2.5
    end

    @testset "one-site CBE-TDVP with the reference's 1.1 D expansion growth" begin
        # expansion_growth = g holds each expansion of a bond D_b wide to max(ceil(g D_b), D_b + 1).
        # A bond is expanded once per half-sweep, so after one step no expansion is wider than
        # bound(bound(M)) for the widest bond M before the step. From the same state the default
        # (fill to the 1.2 d D_b ceiling) must expand wider, which shows the keyword reaches the
        # expansion; the capped run is still graded against free fermions.
        set_symmetry!(:U1)
        clear_fusion_cache!()
        chain_length, step_size, final_time, growth = 8, 0.05, 0.4, 1.1
        hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
        growth_bound(width) = max(ceil(Int, round(growth * width; digits = 9)), width + 1)
        cbe_step!(psi, random_stream; keywords...) = tdvp1_cbe_step!(
            psi,
            hamiltonian,
            ComplexF64(-im * step_size);
            maxdim = 16,
            trunc_thresh = 1e-12,
            tol_basis = 1e-10,
            rng = random_stream,
            keywords...,
        )
        @test_throws ArgumentError cbe_step!(neel_state(chain_length), Random.MersenneTwister(3); expansion_growth = 1.0)

        psi = neel_state(chain_length)
        random_stream = Random.MersenneTwister(3)
        for _ = 1:round(Int, final_time / step_size)
            widest_before = maximum(bond_dims(psi))
            info = cbe_step!(psi, random_stream; expansion_growth = growth)
            @test info.max_expanded <= growth_bound(growth_bound(widest_before))
        end
        exact_sz = xx_free_fermion_sz(chain_length, final_time; J = 1.0, occupied = 1:2:chain_length)
        capped_error = maximum(abs.(sz_profile(psi) .- exact_sz))

        # one step from a state whose bonds are a few wide, capped and uncapped
        start = neel_state(chain_length)
        warmup_stream = Random.MersenneTwister(4)
        for _ = 1:3
            cbe_step!(start, warmup_stream)
        end
        widest_start = maximum(bond_dims(start))
        capped = cbe_step!(copy(start), Random.MersenneTwister(5); expansion_growth = growth)
        uncapped = cbe_step!(copy(start), Random.MersenneTwister(5))
        println(
            "CBE1-GROWTH error=", capped_error, " widest_start=", widest_start,
            " capped_expanded=", capped.max_expanded, " uncapped_expanded=", uncapped.max_expanded,
        )
        @test capped.max_expanded <= growth_bound(growth_bound(widest_start))
        @test uncapped.max_expanded > capped.max_expanded
        @test capped_error <= 1e-3
    end

    @testset "one-site CBE-TDVP on the Heisenberg chain against the dense exponential" begin
        # Interacting (Delta = 1), so no free-fermion shortcut: the dense propagator of the same
        # Hamiltonian; phase-free state error at T = 0.3, complete bonds allowed (maxdim 8).
        set_symmetry!(:U1)
        clear_fusion_cache!()
        chain_length, step_size, final_time = 6, 0.05, 0.3
        hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 1.0)
        psi = neel_state(chain_length)
        initial = dense_state(psi)
        random_stream = Random.MersenneTwister(2)
        for _ = 1:round(Int, final_time / step_size)
            tdvp1_cbe_step!(
                psi,
                hamiltonian,
                ComplexF64(-im * step_size);
                maxdim = 8,
                trunc_thresh = 1e-12,
                tol_basis = 1e-10,
                rng = random_stream,
            )
        end
        exact = dense_exact_propagate(dense_heisenberg(chain_length; J = 1.0, delta = 1.0), initial, final_time)
        evolved = dense_state(psi)
        fidelity = abs(dot(exact, evolved)) / (norm(exact) * norm(evolved))
        state_error = sqrt(max(2 * (1 - fidelity), 0.0))
        println("CBE1-HEIS state_error=", state_error)
        @test state_error <= 1e-3
    end

    @testset "backward substeps under dephasing: never contracting, exp bound, measurement only" begin
        # XX + bulk dephasing as an MPDO (weak U(1)). In the Hilbert-Schmidt inner product -i[H, .]
        # is anti-Hermitian and gamma D[n] is Hermitian with eigenvalues -gamma (n_a - n_b)^2 / 2 in
        # [-gamma/2, 0] per site, so the generator's Hermitian part lies in [-gamma L / 2, 0], and so
        # does that of its projection onto an orthonormal tangent space. A backward substep
        # exp(-h/2 K) therefore never shrinks the norm, grows it by at most exp(h gamma L / 4), and
        # at gamma = 0 preserves it. This is the step-size limit of the projector splitting on a
        # damping generator, which the BUG (no backward substep) does not have.
        set_symmetry!(:U1)
        clear_fusion_cache!()
        chain_length, step_size, step_count = 4, 0.25, 3
        liouville = liouville_space([1, -1]; sym = :weak)
        occupied = ComplexF64[1 0; 0 0]
        raising, lowering = ComplexF64[0 1; 0 0], ComplexF64[0 0; 1 0]
        couplings = zeros(chain_length, chain_length)
        foreach(site -> couplings[site, site+1] = 1.0, 1:(chain_length-1))
        generator(gamma) = lindblad_mpo(
            liouville, chain_length;
            pairs = Any[(raising, lowering, couplings), (lowering, raising, couplings)],
            jumps = Any[(occupied, gamma)],
        )
        initial() = mpdo_product_state(liouville, [isodd(site) ? occupied : I - occupied for site = 1:chain_length])
        tdvp1(rho, mpo, seed; keywords...) = tdvp1_cbe_step!(
            rho, mpo, ComplexF64(step_size);
            maxdim = 16, trunc_thresh = 1e-12, tol_basis = 1e-10, hermitian = false,
            rng = Random.MersenneTwister(seed), keywords...,
        )
        tdvp2(rho, mpo; keywords...) =
            tdvp2_step!(rho, mpo, ComplexF64(step_size); maxdim = 16, trunc_thresh = 1e-12, hermitian = false, keywords...)
        for gamma in (0.0, 2.0)
            mpo = generator(gamma)
            upper_bound = exp(step_size * gamma * chain_length / 4)
            # substeps per step: TDVP1-CBE one zero-site substep per bond and half-sweep, TDVP2 one
            # one-site substep per interior site and half-sweep
            for (name, step!, substeps_per_step) in (
                ("tdvp1cbe", (rho, seed, norms) -> tdvp1(rho, mpo, seed; backward_norms = norms), 2 * (chain_length - 1)),
                ("tdvp2", (rho, seed, norms) -> tdvp2(rho, mpo; backward_norms = norms), 2 * (chain_length - 2)),
            )
                rho = initial()
                all_norms = Float64[]
                for step = 1:step_count
                    step_norms = Float64[]
                    step!(rho, step, step_norms)
                    @test length(step_norms) == substeps_per_step
                    append!(all_norms, step_norms)
                end
                println("BACKWARD $name gamma=$gamma min=", minimum(all_norms), " max=", maximum(all_norms), " bound=", upper_bound)
                @test minimum(all_norms) >= 1 - 1e-9
                @test maximum(all_norms) <= upper_bound * (1 + 1e-9)
                iszero(gamma) ? (@test maximum(all_norms) <= 1 + 1e-9) : (@test maximum(all_norms) > 1 + 1e-6)
            end
            # measurement only: the same seeded step with and without the recording vector
            recorded, plain = initial(), initial()
            for step = 1:step_count
                tdvp1(recorded, mpo, step; backward_norms = Float64[])
                tdvp1(plain, mpo, step)
            end
            @test dense_state(recorded) == dense_state(plain)
        end
    end

    @testset "QTT TDVP2 at full rank is the exact flow" begin
        set_symmetry!(:none)
        clear_fusion_cache!()
        g = qtt_grid(3, 3; x = (-5.0, 5.0), y = (-5.0, 5.0))
        m = gp_model(g; gnl = 0.0, gamma = 0.1, mu = 0.0, omega = 1.0)
        # complete bonds [2, 4, 8, 4, 2]: the tangent-space projector is the identity
        initial = _random_tt(_tt_ranks(6, 64); rng = Random.MersenneTwister(5))
        psi = qtt_mps(initial)
        flow = GPFlow(m)
        for k = 0:3
            qtt_tdvp2_step!(psi, flow, 0.05k, 0.05; maxdim = 64, tol_trunc = 1e-14)
        end
        exact = exp(0.2 * (-1im - m.gamma) * op_dense(m.H0)) * vec(tt_dense(initial))
        @test _relerr(vec(tt_dense(qtt_cores(psi))), exact) < 1e-8
    end

    @testset "stiff decay: the dense expv tail is measured against the answer" begin
        # depth 1 sees exp(0.1 <v, A v>) ~ 1e-153: an absolute tail test stops there and returns
        # ~0, while the slow mode survives with weight exp(-0.1) / sqrt(6)
        rates = [1.0, 10.0, 100.0, 1e3, 1e4, 1e4]
        generator = Diagonal(-rates)
        start = fill(1 / sqrt(6), 6) .+ 0im
        evolved, _ = _dense_expv(x -> generator * x, start, 0.1; tol = 1e-12)
        @test _relerr(evolved, exp.(-0.1 .* rates) .* start) < 1e-10
    end
end
