# The local Krylov exponential and the root methods' stability functions.

using Test, LinearAlgebra, LurCGT, Telum
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB

# Direct-sum two product states of equal total Sz to get a bond that carries
# more than one charge sector (as in test/BUG/Core/Sweeps/test_frames.jl).
function mps_sum(a::SymMPS, b::SymMPS)
    L = length(a)
    ts = Any[]
    for i = 1:L
        dims = i == 1 ? (3,) : (i == L ? (1,) : (1, 3))
        push!(ts, TLArray(oplus(a[i], b[i], dims)))
    end
    return SymMPS(ts, L)
end

# A generator that is diagonal in the charge sectors of leg 3 but NOT a
# multiple of the identity. Hermitian iff every scale is real. Its exponential
# is known in closed form, which gives expv an exact reference to hit -- and,
# unlike `A = c*I`, it spans a Krylov space of dimension > 1.
sector_parts(v) = [
    (s, getsub(v, 3, q -> q == s ? Colon() : nothing; preserve_space = true)) for
    (s, _) in Telum.spaces(v)[3]
]

diag_apply(scale) = v -> TLArray(reduce(+, (scale(s) * p for (s, p) in sector_parts(v))))
diag_exact(scale, tau, v) =
    TLArray(reduce(+, (exp(tau * scale(s)) * p for (s, p) in sector_parts(v))))

@testset "Gram-Schmidt in one sum (_minus_combination)" begin
    # `vector - sum_k c_k basis_k` in one n-ary sum equals the running pairwise sum it replaced
    # (a reordering: equal to rounding), on block-sparse tensors with more than one sector and
    # on plain vectors; CGS2 leaves no component along the basis
    state = mps_sum(domain_wall_state(4), neel_state(4))
    canonical!(state, 1)
    frame = bond_frame(state, 1)
    vector = TLArray(frame.U0 * frame.S0)
    # sector-dependent scales, so the basis is not parallel to `vector`
    basis = [
        TLArray(diag_apply(sector -> offset + hash(sector) % 5)(vector)) for offset in (0.3, -1.1)
    ]
    basis = [TLArray(basis_vector / norm(basis_vector)) for basis_vector in basis]
    coefficients = [0.4 - 0.2im, 1.3 + 0.1im]
    pairwise = TLArray(vector - (coefficients[1] * basis[1] + coefficients[2] * basis[2]))
    combined = TLArray(BUG._minus_combination(vector, basis, coefficients))
    @test norm(TLArray(combined - pairwise)) <= 1e-14 * norm(pairwise)
    dense_basis = [ComplexF64[1, 0, 0], ComplexF64[0, 1, 0]]
    @test BUG._minus_combination(ComplexF64[2, 3, 4], dense_basis, coefficients) ≈
          ComplexF64[2, 3, 4] - coefficients[1] * dense_basis[1] - coefficients[2] * dense_basis[2]
    orthonormal = [TLArray(vector / norm(vector))]
    other = TLArray(vector + 0.5 * basis[2])
    orthogonalised = BUG._cgs2_against(other, orthonormal)
    @test abs(tensor_inner(orthonormal[1], orthogonalised)) <= 1e-13 * norm(other)
end

@testset "expv" begin

    psi = domain_wall_state(4)
    canonical!(psi, 1)
    f = bond_frame(psi, 1)
    x = TLArray(f.U0 * f.S0)

    @testset "identity generator reproduces exp(tau)*x" begin
        y = expv(v -> v, -1.0 + 0.0im, x; hermitian = true)
        @test isapprox(norm(y - exp(-1.0) * x), 0.0; atol = 1e-12)
    end

    @testset "zero generator is the identity map" begin
        y = expv(v -> 0.0 * v, -0.1im, x; hermitian = true)
        @test isapprox(norm(y - x), 0.0; atol = 1e-14)
    end

    @testset "hermitian generator preserves norm under imaginary rotation" begin
        y = expv(v -> 2.0 * v, -0.3im, x; hermitian = true)
        @test isapprox(norm(y), norm(x); atol = 1e-12)
    end

    @testset "arnoldi path matches lanczos on a hermitian generator" begin
        yl = expv(v -> 2.0 * v, -0.2im, x; hermitian = true)
        ya = expv(v -> 2.0 * v, -0.2im, x; hermitian = false)
        @test isapprox(norm(yl - ya), 0.0; atol = 1e-11)
    end

    # ---- generators whose Krylov space is bigger than one dimension ----
    # Everything above terminates after a single Lanczos step, so none of it
    # actually exercises the recurrence.

    ent = mps_sum(product_state([:up, :down, :up, :down]), product_state([:down, :up, :up, :down]))
    canonical!(ent, 1)
    fe = bond_frame(ent, 1)
    xe = TLArray(fe.U0 * fe.S0)
    charges = [s[1][1] for (s, _) in Telum.spaces(xe)[3]]

    @testset "the multi-sector fixture really is multi-sector" begin
        @test length(Telum.spaces(xe)[3]) > 1
    end

    @testset "hermitian: matches the closed-form sector-diagonal exponential" begin
        scale = s -> 0.5 * s[1][1] + 1.0            # distinct real value per sector
        for tau in (-0.4 + 0.0im, -0.7im, 0.25 + 0.3im)
            y = expv(diag_apply(scale), tau, xe; hermitian = true)
            @test isapprox(norm(y - diag_exact(scale, tau, xe)), 0.0; atol = 1e-11)
        end
    end

    @testset "arnoldi: matches the same closed form" begin
        scale = s -> 0.5 * s[1][1] + 1.0
        for tau in (-0.4 + 0.0im, -0.7im)
            y = expv(diag_apply(scale), tau, xe; hermitian = false)
            @test isapprox(norm(y - diag_exact(scale, tau, xe)), 0.0; atol = 1e-11)
        end
    end

    @testset "rational roots unshifted: R(tau G) itself, its decay kept" begin
        # A linear PDE flow (Heston, real time only): `rational_shift = false` is R(tau G) per
        # sector, on both recurrences and through radau2_gmres; the default shifted root drops the
        # scale (it normalises the extreme Ritz value), so it is not
        scale = s -> 0.5 * s[1][1] + 1.0
        root_exact(root, tau) = TLArray(
            reduce(+, (root_stability(root, tau * scale(s)) * p for (s, p) in sector_parts(xe))),
        )
        for tau in (0.3 + 0.0im, -0.3 + 0.0im), root in (:trapezoid, :radau2, :radau3)
            want = root_exact(root, tau)
            for hermitian in (true, false)
                unshifted = expv(
                    diag_apply(scale),
                    tau,
                    xe;
                    hermitian = hermitian,
                    root_method = root,
                    rational_shift = false,
                )
                @test norm(unshifted - want) < 1e-10 * norm(want)
            end
            shifted = expv(diag_apply(scale), tau, xe; hermitian = false, root_method = root)
            @test norm(shifted - want) > 1e-6 * norm(want)
        end
        unshifted_gmres = expv(
            diag_apply(scale),
            -0.3 + 0.0im,
            xe;
            hermitian = false,
            root_method = :radau2_gmres,
            conv_tol = 1e-12,
            rational_shift = false,
        )
        @test norm(unshifted_gmres - root_exact(:radau2, -0.3 + 0.0im)) <
              1e-9 * norm(root_exact(:radau2, -0.3 + 0.0im))
    end

    @testset "stiff decay: the convergence test is measured against the answer" begin
        # One slow and one fast decaying sector: the first Ritz value is their weighted mean, deep
        # in the decay, so exp(tau T_1) e_1 and Saad's tail are both tiny. Judged against the
        # input, depth 1 "converged" and returned exp(tau <A>) x, practically zero (the stiff heat
        # Laplacian case); judged against the answer, the recurrence runs on to the slow sector.
        slow_charge = first(charges)
        scale = s -> s[1][1] == slow_charge ? -1.0 : -1e4
        tau = 0.1 + 0.0im
        exact = diag_exact(scale, tau, xe)
        for hermitian in (true, false), substeps in (1, 0)
            y = expv(diag_apply(scale), tau, xe; hermitian, conv_tol = 1e-12, substeps)
            @test norm(y - exact) < 1e-10 * norm(exact)
        end
    end

    @testset "reorth=true spans the same space as the bare recurrence" begin
        scale = s -> 0.5 * s[1][1] + 1.0
        y0 = expv(diag_apply(scale), -0.5im, xe; hermitian = true, reorth = false)
        y1 = expv(diag_apply(scale), -0.5im, xe; hermitian = true, reorth = true)
        @test isapprox(norm(y0 - y1), 0.0; atol = 1e-11)
    end

    # ---- the reason both paths exist ----

    @testset "arnoldi terminates on a non-hermitian generator; lanczos does not" begin
        # Complex sector scales => complex eigenvalues, so the Lanczos
        # assumption alpha in R is false. This is the situation the K/L
        # generators are in once P_perp = I - U0 U0' is applied before the
        # exponential.
        #
        # NOTE: on this particular generator Lanczos still lands on the right
        # NUMBER (measured, job 93396) -- the operator is normal and the true
        # Krylov space is only 2-dimensional. So the defensible failure is not
        # "wrong answer", it is cost and conditioning: Lanczos never breaks
        # down, burns the full maxiter budget, and builds a tridiagonal whose
        # off-diagonal diverges. Nothing guarantees the number stays right.
        scale = s -> (0.5 * s[1][1] + 1.0) + 0.3im * s[1][1]
        tau = -0.35 + 0.0im
        exact = diag_exact(scale, tau, xe)
        nsectors = length(Telum.spaces(xe)[3])

        enable_krylov_log()
        ya = expv(diag_apply(scale), tau, xe; hermitian = false, maxiter = 60)
        arnoldi_depth = get_krylov_log()[end]

        yl = expv(diag_apply(scale), tau, xe; hermitian = true, maxiter = 60)
        lanczos_depth = get_krylov_log()[end]
        disable_krylov_log()

        @test isapprox(norm(ya - exact), 0.0; atol = 1e-12)
        @test arnoldi_depth == nsectors        # stops at the true Krylov dimension
        @test lanczos_depth == 60              # runs the budget out instead
        @test lanczos_depth > arnoldi_depth
    end

    @testset "arnoldi terminates at the true Krylov dimension when hermitian too" begin
        scale = s -> 0.5 * s[1][1] + 1.0
        enable_krylov_log()
        expv(diag_apply(scale), -0.3im, xe; hermitian = false)
        d = get_krylov_log()[end]
        disable_krylov_log()
        @test d == length(Telum.spaces(xe)[3])
    end

    @testset "a large generator still stops at the true Krylov dimension" begin
        # ||A|| ~ 1e6 (a fine-grid Laplacian): past the invariant subspace the residual is roundoff
        # on the scale of ||A v||, ~1e-10, which an absolute 1e-13 floor took for a new direction
        scale = s -> 1e6 * (0.5 * s[1][1] + 1.0)
        tau = 1e-6 + 0.0im
        for hermitian in (true, false)
            enable_krylov_log()
            y = expv(diag_apply(scale), tau, xe; hermitian = hermitian)
            depth = get_krylov_log()[end]
            disable_krylov_log()
            @test depth == length(Telum.spaces(xe)[3])
            @test norm(y - diag_exact(scale, tau, xe)) < 1e-10 * norm(xe)
        end
    end

    @testset "zero input returns zero" begin
        z = TLArray(0.0 * xe)
        @test isapprox(norm(expv(v -> 2.0 * v, -0.1im, z; hermitian = true)), 0.0; atol = 1e-15)
        @test isapprox(norm(expv(v -> 2.0 * v, -0.1im, z; hermitian = false)), 0.0; atol = 1e-15)
    end

    @testset "tensor_inner is zero, not an error, when no charge blocks match" begin
        # preserve_space=true keeps both leg-3 spaces identical (contract
        # asserts equal spaces) while the STORED sectors stay disjoint -- that
        # is the structurally-zero case krylov.py::tensor_inner guards.
        s1 = first(Telum.spaces(xe)[3])[1]
        a = getsub(xe, 3, q -> q == s1 ? Colon() : nothing; preserve_space = true)
        b = getsub(xe, 3, q -> q == s1 ? nothing : Colon(); preserve_space = true)
        @test Telum.spaces(a)[3] == Telum.spaces(b)[3]
        @test tensor_inner(a, b) == 0.0 + 0.0im
        @test tensor_inner(a, a) != 0.0 + 0.0im
    end
end

@testset "tensor_inner: the block dot equals the contraction" begin
    # Telum._dot_aligned (concrete tensors, no w-matrices) against the full contraction of
    # `conj(bra)` with `ket` it replaces, at U(1) and no symmetry; a lazy view contracts
    contracted(bra, ket) = begin
        legs = ntuple(identity, length(Telum.inds(bra)))
        product = contract(bra', legs, ket, legs)
        length(product) == 0 ? 0.0 + 0.0im : ComplexF64(product[])
    end
    for symmetry in (:U1, :none)
        set_symmetry!(symmetry)
        state = mps_sum(domain_wall_state(4), neel_state(4))
        canonical!(state, 2)
        frame = bond_frame(state, 2)
        first_vector = TLArray(frame.U0 * frame.S0)
        second_vector =
            TLArray(diag_apply(sector -> 0.7 - 0.3im + hash(sector) % 4)(first_vector))
        materialised = (
            (first_vector, second_vector),
            (TLArray((0.2 + 1.1im) * first_vector), second_vector),
            (second_vector, TLArray((-0.4im) * second_vector)),
        )
        for (bra, ket) in materialised
            @test Telum._dot_aligned(bra, ket) !== nothing
        end
        # and an unmaterialised scaled view, whichever path it takes
        for (bra, ket) in (materialised..., ((1.5 - 0.5im) * first_vector, second_vector))
            reference = contracted(bra, ket)
            @test abs(tensor_inner(bra, ket) - reference) <= 1e-13 * max(abs(reference), 1.0)
        end
        # A conjugated view has its arrows flipped, so it is no bra of `second_vector`'s leg
        # structure: the block dot must decline it rather than return a number, and the contraction
        # it falls back to refuses the flipped arrows (as the reference contraction does).
        conjugated = conj(first_vector)
        @test Telum._dot_aligned(conjugated, second_vector) === nothing
        @test_throws AssertionError contracted(conjugated, second_vector)
        @test_throws AssertionError tensor_inner(conjugated, second_vector)
    end
    set_symmetry!(:U1)                       # the mode is global: leave the suite's default
end

@testset "TLArray sums: the block sum equals the general sum" begin
    # Telum._sum_blocks_aligned (concrete tensors, no w-matrices) against the sector-table sum it
    # bypasses, at U(1) and no symmetry: scaled views, a sector in one input only, an exact
    # cancellation (dropped), a lone block (passed through unscaled, scaled otherwise)
    general_sum(terms) = begin
        parameters = typeof(first(terms)).parameters        # T, QD, N, RD, QT, PS, M, RMT
        element = promote_type((Telum._tlarray_eltype(term) for term in terms)...)
        Telum._sum_tlarrays_aligned(
            Telum._align_sum_inputs(terms),
            element,
            Val(parameters[2]),
            Val(parameters[3]),
            parameters[5],
            parameters[6],
            Val(parameters[7]),
            Val(parameters[4]),
        )
    end
    blocks(tensor) = Dict(
        key => Telum.stored_scale(tensor) .* tensor.RMTs[slot] for
        (slot, key) in enumerate(Telum.stored_qlabels(tensor)) if
        tensor.isdefined[slot] && !tensor.iszero[slot]
    )
    for symmetry in (:U1, :none)
        set_symmetry!(symmetry)
        state = mps_sum(domain_wall_state(4), neel_state(4))
        canonical!(state, 2)
        frame = bond_frame(state, 2)
        first_vector = TLArray(frame.U0 * frame.S0)
        second_vector =
            TLArray(diag_apply(sector -> 0.7 - 0.3im + hash(sector) % 4)(first_vector))
        one_sector = first(Telum.spaces(first_vector)[3])[1]
        upper = getsub(first_vector, 3, q -> q == one_sector ? Colon() : nothing; preserve_space = true)
        lower = getsub(second_vector, 3, q -> q == one_sector ? nothing : Colon(); preserve_space = true)
        cases = (
            Telum.AbstractTLArray[first_vector, 0.3 * second_vector, (-1.2im) * first_vector],
            Telum.AbstractTLArray[TLArray(upper), (0.5 + 0.5im) * TLArray(lower), second_vector],
            Telum.AbstractTLArray[first_vector, -1 * first_vector],
            Telum.AbstractTLArray[second_vector],
            Telum.AbstractTLArray[(2.0 - 1.0im) * second_vector],
        )
        for terms in cases
            fast = Telum._sum_blocks_aligned(terms)
            @test fast !== nothing
            reference = general_sum(terms)
            @test Telum.stored_qlabels(fast) == Telum.stored_qlabels(reference)
            fast_blocks, reference_blocks = blocks(fast), blocks(reference)
            @test keys(fast_blocks) == keys(reference_blocks)
            scale = max(norm(reference), 1.0)
            for key in keys(reference_blocks)
                @test norm(fast_blocks[key] - reference_blocks[key]) <= 1e-14 * scale
            end
            @test Telum.inds(fast) == Telum.inds(reference)
            @test Telum.spaces(fast) == Telum.spaces(reference)
        end
        @test isempty(Telum.stored_qlabels(Telum._sum_blocks_aligned(cases[3])))
        # a lone block is the input's own storage exactly when the general sum passes it through
        # (unscaled, same element type), and a copy otherwise
        passthrough, general = Telum._sum_blocks_aligned(cases[4]), general_sum(cases[4])
        source_slot(key) = findfirst(==(key), Telum.stored_qlabels(second_vector))
        @test all(
            (passthrough.RMTs[slot] === second_vector.RMTs[source_slot(key)]) ==
            (general.RMTs[slot] === second_vector.RMTs[source_slot(key)]) for
            (slot, key) in enumerate(Telum.stored_qlabels(passthrough))
        )
        # a conjugated (arrows flipped) or lazy input takes the general path
        @test Telum._sum_blocks_aligned(Telum.AbstractTLArray[first_vector, conj(first_vector)]) ===
              nothing
        lazy = frame.U0 * frame.S0
        lazy isa Telum.TLArray ||
            @test Telum._sum_blocks_aligned(Telum.AbstractTLArray[first_vector, lazy]) === nothing
    end
    set_symmetry!(:U1)
end

@testset "relabel without block copies; contraction scratch reuse" begin
    # `_unprime` on a concrete tensor relabels around its own blocks (Telum._relabel, deep = false):
    # the indices and values of `prime(...; inc = -1)`, the input's labels untouched. A contraction's
    # streamed operand goes through a task-local scratch vector: results equal with an empty pool and
    # with a stale, smaller buffer in it (the stiff heat step itself is graded in the timing jobs).
    for symmetry in (:U1, :none)
        set_symmetry!(symmetry)
        state = mps_sum(domain_wall_state(4), neel_state(4))
        canonical!(state, 2)
        frame = bond_frame(state, 2)
        site_tensor = TLArray(frame.U0 * frame.S0)
        primed = prime(site_tensor, 1)
        original_inds = Telum.inds(primed)
        relabelled = BUG._unprime(primed, 1)
        reference = prime(primed, 1; inc = -1)
        @test Telum.inds(relabelled) == Telum.inds(reference)
        @test Telum.inds(primed) == original_inds
        @test norm(TLArray(relabelled - reference)) == 0
        @test all(
            relabelled.RMTs[slot] === primed.RMTs[slot] for
            slot in eachindex(primed.RMTs) if primed.isdefined[slot]
        )
        pool() = get(task_local_storage(), :telum_stream_buffers, nothing)
        contracted() = TLArray(contract(site_tensor', (1, 2), site_tensor, (1, 2)))
        pool() === nothing || empty!(pool())
        fresh = contracted()
        pool() === nothing || (pool()[ComplexF64] = zeros(ComplexF64, 1))   # stale and too small
        reused = contracted()
        again = contracted()
        @test norm(TLArray(reused - fresh)) == 0 && norm(TLArray(again - fresh)) == 0
    end
    set_symmetry!(:U1)
end

@testset "root stability functions: A-stability, L-stability, classical order" begin
    # the negative real axis from -1e-3 to -1e8; `-10.0 .^ x` would raise the literal -10.0
    zs = vcat(-(10.0 .^ range(-3, 8; length = 60)), 0.0)
    for m in (:trapezoid, :radau2, :radau3)
        @test all(abs(root_stability(m, z)) <= 1 + 1e-14 for z in zs)          # z <= 0
        @test all(abs(root_stability(m, 1im * y)) <= 1 + 1e-12 for y = -50:0.5:50)
        q = root_order(m)
        e(z) = abs(root_stability(m, z) - exp(z))
        @test log2(e(-0.1) / e(-0.05)) ≈ q + 1 atol = 0.25                      # order q
    end
    @test abs(root_stability(:radau2, -1e8)) < 1e-6                            # L-stable
    @test abs(root_stability(:radau3, -1e8)) < 1e-6
    @test abs(root_stability(:trapezoid, -1e8) + 1) < 1e-6                     # A- not L-
    @test root_stability(:exp, -0.3) ≈ exp(-0.3)
    @test_throws ArgumentError root_order(:euler)
    # stiff scalar y' = -lambda y over h: the implicit roots damp, never amplify
    for m in (:trapezoid, :radau2, :radau3), lh in (0.1, 10.0, 1e4)
        @test abs(root_stability(m, -lh)) < 1
    end
end
