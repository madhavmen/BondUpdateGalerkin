# The Arnoldi recurrence of the local Krylov enrichment (`_krylov_basis`, `krylov_recurrence.jl`):
# full CGS2 orthogonalisation, valid for any one-site generator. `cbe_bug_step!` uses it when the
# step is not Hermitian (`hermitian = false`: Lindbladians, non-Hermitian H_eff), on request, and
# whenever the chain's space grows while it runs (`rebase`).

"""
    _arnoldi_chain(unit_seed, applyH, tau, allowance, score; maxdepth, amp, state_seed, fixed_depth,
                   rebase) -> (basis, weights, n_h1, closed, capped, hessenberg)

Arnoldi from the unit seed `unit_seed`: each new vector is orthogonalised against EVERY previous
one (CGS2), weighed by `amp` times its residual integral (`_kry_weight`) and offered to `score`;
the stop is `_krylov_stop`'s.

`rebase() -> nothing or (embed, apply)`, when given, is asked after every step that does not stop:
a space grown by `score` (the in-chain CBE fed forward) returns the isometric `embed` of the old
space into the new one and the operator `apply` on the new one. Every vector is embedded and the
next steps apply the new operator. An isometry keeps the vectors orthonormal, so the full
orthogonalisation stays exact; the earlier Hessenberg columns are those of the operators they were
taken with (an inexact Arnoldi relation), which only the weights read.

`weight_rule = :propagated` scores a direction of a non-unitary step one step later, once its
column completes `H_{k+1}` ([`_defers_weight`](@ref), [`_kry_weight`](@ref)); no `rebase` then.
"""
function _arnoldi_chain(
    unit_seed,
    applyH,
    tau::ComplexF64,
    allowance::Float64,
    score;
    maxdepth::Int = _KRY_MAXDEPTH,
    amp::Float64 = 1.0,
    state_seed::Bool = true,
    fixed_depth::Int = 0,
    rebase = nothing,
    weight_rule::Symbol = :unit,
)
    weight_rule === :propagated &&
        rebase !== nothing &&
        throw(ArgumentError("krylov_weight = :propagated does not combine with a rebasing chain"))
    nh, capped, closed = 0, false, false
    vs, ws = Any[unit_seed], Float64[amp]
    pending = false                              # the newest direction awaits its weight
    Hm = zeros(ComplexF64, maxdepth + 1, maxdepth + 1)
    for krylov_step = 1:maxdepth
        image = applyH(vs[end])
        image_norm = norm(image)
        nh += 1
        # CGS2 against EVERY previous vector, the correction subtracted in ONE sum per pass
        # (`_minus_combination`): one materialisation per pass, not one per vector (a per-vector
        # update allocated 28.6 GiB per step at L=20, chi=32, d=4). Classical Gram-Schmidt
        # repeated twice is as stable as modified ("twice is enough"); the coefficients
        # accumulate across both passes, so column `krylov_step` of `Hm` is the true projection
        # of `H v_k`.
        for _pass = 1:2
            coefficients = [_kinner(basis_vector, image) for basis_vector in vs]
            for row in eachindex(coefficients)
                Hm[row, krylov_step] += coefficients[row]
            end
            image = _kconc(_minus_combination(image, vs, coefficients))
        end
        # a deferred direction (`_defers_weight`): v_k, born last step, has H_k complete now
        if pending
            pending = false
            weight =
                amp * _kry_weight(
                    Hm,
                    krylov_step - 1,
                    tau;
                    state_seed = state_seed,
                    propagated = true,
                )
            push!(ws, weight)
            score(vs[krylov_step], weight, krylov_step == 2) || (capped = true; break)
            stop, closed = _krylov_stop(weight, allowance, krylov_step - 1, fixed_depth)
            stop && break
        end
        residual_norm = norm(image)
        # Invariant subspace: nothing further exists.
        _krylov_breakdown(residual_norm, image_norm, _KRY_BREAKDOWN) && (closed = true; break)
        Hm[krylov_step+1, krylov_step] = residual_norm
        new_vector = _kconc((1.0 / residual_norm) * image)
        push!(vs, new_vector)
        # scored at the next step's column when the propagated weight needs it
        _defers_weight(weight_rule, Hm, krylov_step, tau) && (pending = true; continue)
        weight = amp * _kry_weight(Hm, krylov_step, tau; state_seed = state_seed)
        push!(ws, weight)
        score(new_vector, weight, krylov_step == 1) || (capped = true; break)
        stop, closed = _krylov_stop(weight, allowance, krylov_step, fixed_depth)
        stop && break
        change = rebase === nothing ? nothing : rebase()
        if change !== nothing
            vs = Any[change.embed(vector) for vector in vs]
            applyH = change.apply
        end
    end
    # the depth bound with a direction still waiting: scored by the unit weight, which caps the
    # propagated one, so the frame still sees it
    if pending
        pending_closed = _score_pending_at_depth!(
            ws,
            vs,
            Hm,
            tau,
            allowance,
            score;
            maxdepth = maxdepth,
            amp = amp,
            state_seed = state_seed,
            fixed_depth = fixed_depth,
        )
        pending_closed === nothing ? (capped = true) : (closed = pending_closed)
    end
    closed || (capped = true)                    # depth bound with weight left
    # every step completes its column: H_{nh} (a rebased chain's mixes the operators it ran on)
    return (
        basis = vs,
        weights = ws,
        n_h1 = nh,
        closed = closed,
        capped = capped,
        hessenberg = Hm[1:nh, 1:nh],
    )
end
