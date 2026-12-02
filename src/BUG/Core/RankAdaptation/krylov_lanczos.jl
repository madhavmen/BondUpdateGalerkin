# The Lanczos recurrence of the local Krylov enrichment (`_krylov_basis`, `krylov_recurrence.jl`):
# three-term, for HERMITIAN one-site generators only. `cbe_bug_step!` uses it by default when the
# step is Hermitian (`hermitian = true`, every closed-system real- or imaginary-time step). Measured
# on the XX domain wall at L = 64 (benchmarks/XXT5/results/dw_L64): the same directions, error and
# chi as Arnoldi at ~0.74x the Krylov-stage time.

"""
    _lanczos_chain(unit_seed, applyH, tau, allowance, score; maxdepth, amp, state_seed, fixed_depth)
        -> (basis, weights, n_h1, closed, capped, hessenberg)

Three-term Hermitian Lanczos from the unit seed `unit_seed`, for the one-site effective H. The
DD/frame projector is applied in `score`, not in `applyH`, so it does not break the Hermitian
recurrence. Each direction gets the same residual-integral weight and the same frame scoring as
[`_arnoldi_chain`](@ref); the stop is `_krylov_stop`'s. A complex diagonal element (a
non-Hermitian generator) throws. At any depth, Simon's estimate of the loss of orthogonality to
converged Ritz directions ([`_lanczos_omega`](@ref)) triggers a full CGS2 pass of the new vector
and of the next one once it passes `sqrt(eps)` (partial reorthogonalisation). `periodic_reorth =
true` (this function's default) also reorthogonalises every other column past depth 20 against the
whole basis, the safeguard that predates the estimate; the estimate does not see that pass, so
partial reorthogonalisation fires at the same points either way. A step passes
`DDQRExpansion(lanczos_periodic_reorth)`, false by default.
`weight_rule = :propagated` scores a direction of a non-unitary step one step later, once its
diagonal completes `H_{k+1}` ([`_defers_weight`](@ref), [`_kry_weight`](@ref)).
"""
function _lanczos_chain(
    unit_seed,
    applyH,
    tau::ComplexF64,
    allowance::Float64,
    score;
    maxdepth::Int = _KRY_MAXDEPTH,
    amp::Float64 = 1.0,
    state_seed::Bool = true,
    fixed_depth::Int = 0,
    weight_rule::Symbol = :unit,
    periodic_reorth::Bool = true,
)
    vs, weights = Any[unit_seed], Float64[amp]
    pending = false                              # the newest direction awaits its weight
    Hm = zeros(ComplexF64, maxdepth + 1, maxdepth + 1)
    closed, capped, n_h1 = false, false, 0
    previous_beta = 0.0
    # Simon's orthogonality estimates <v_j, v_k> of the current and previous vector, and the
    # running ||H|| estimate they are measured in
    omega_current, omega_previous = [1.0], Float64[]
    operator_norm = 0.0
    reorthogonalize_next = false
    for lanczos_step = 1:maxdepth
        image = applyH(vs[lanczos_step])
        image_norm = norm(image)
        n_h1 += 1
        # alpha = <v_k, H v_k - beta v_{k-1}>, by linearity (the <v_k, v_{k-1}> term kept), so both
        # subtractions are one sum (`_minus_combination`)
        alpha = _kinner(vs[lanczos_step], image)
        lanczos_step > 1 &&
            (alpha -= previous_beta * _kinner(vs[lanczos_step], vs[lanczos_step-1]))
        abs(imag(alpha)) <= 1e-9 * max(abs(alpha), 1.0) || throw(
            ArgumentError("Lanczos needs a Hermitian one-site generator (imag alpha = $alpha)"),
        )
        Hm[lanczos_step, lanczos_step] = real(alpha)
        # a deferred direction (`_defers_weight`): v_k, born last step, has H_k complete now
        if pending
            pending = false
            weight =
                amp * _kry_weight(
                    Hm,
                    lanczos_step - 1,
                    tau;
                    state_seed = state_seed,
                    propagated = true,
                )
            push!(weights, weight)
            score(vs[lanczos_step], weight, lanczos_step == 2) || (capped = true; break)
            stop, closed = _krylov_stop(weight, allowance, lanczos_step - 1, fixed_depth)
            stop && break
        end
        image =
            lanczos_step > 1 ?
            _kconc(
                _minus_combination(
                    image,
                    (vs[lanczos_step-1], vs[lanczos_step]),
                    (previous_beta, real(alpha)),
                ),
            ) : _kconc(_minus_combination(image, (vs[lanczos_step],), (real(alpha),)))
        # Very long Hermitian recurrences lose orthogonality to converged Ritz directions ("ghost"
        # Lanczos vectors). Correcting every other column past depth 20 avoids that without CGS2's
        # O(m^2) cost at small depths; a numerical safeguard, not a change of the tolerance. The
        # partial reorthogonalisation below guards the same loss on its own; dropping this pass
        # (`periodic_reorth = false`, the step's default) made stiff heat BUG4 3-10% faster.
        if periodic_reorth && lanczos_step >= 20 && iseven(lanczos_step)
            # one classical Gram-Schmidt pass, subtracted in one sum (`_minus_combination`)
            coefficients = [_kinner(basis_vector, image) for basis_vector in vs]
            image = _kconc(_minus_combination(image, vs, coefficients))
        end
        beta = norm(image)
        operator_norm = max(operator_norm, abs(real(alpha)) + beta + previous_beta)
        omega_next =
            _lanczos_omega(omega_current, omega_previous, Hm, lanczos_step, beta, operator_norm)
        if reorthogonalize_next || maximum(abs, view(omega_next, 1:lanczos_step)) > sqrt(eps())
            # the loss of orthogonality reached semi-orthogonality: CGS2 against the whole basis,
            # then once more on the next vector, which inherits the leak through the recurrence
            image = _cgs2_against(image, vs; inner = _kinner, materialize = _kconc)
            beta = norm(image)
            omega_next[1:lanczos_step] .= eps()
            reorthogonalize_next = !reorthogonalize_next
        end
        omega_previous, omega_current = omega_current, omega_next
        image, beta = _reorthogonalize_near_breakdown(
            image,
            beta,
            image_norm,
            vs;
            inner = _kinner,
            materialize = _kconc,
        )
        _krylov_breakdown(beta, image_norm, _KRY_BREAKDOWN) && (closed = true; break)
        Hm[lanczos_step+1, lanczos_step] = beta
        Hm[lanczos_step, lanczos_step+1] = beta
        new_vector = _kconc((1.0 / beta) * image)
        push!(vs, new_vector)
        previous_beta = beta
        # scored at the next step's diagonal when the propagated weight needs it
        _defers_weight(weight_rule, Hm, lanczos_step, tau) && (pending = true; continue)
        weight = amp * _kry_weight(Hm, lanczos_step, tau; state_seed = state_seed)
        push!(weights, weight)
        score(new_vector, weight, lanczos_step == 1) || (capped = true; break)
        stop, closed = _krylov_stop(weight, allowance, lanczos_step, fixed_depth)
        stop && break
    end
    # the depth bound with a direction still waiting: scored by the unit weight, which caps the
    # propagated one, so the frame still sees it
    if pending
        pending_closed = _score_pending_at_depth!(
            weights,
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
    # every step completes its diagonal (and the tridiagonal entries above it): H_{n_h1}
    return (
        basis = vs,
        weights = weights,
        n_h1 = n_h1,
        closed = closed,
        capped = capped,
        hessenberg = Hm[1:n_h1, 1:n_h1],
    )
end

"""
    _lanczos_omega(omega_current, omega_previous, Hm, step, beta, operator_norm) -> omega_next

Simon's recurrence (H. D. Simon, Math. Comp. 42, 115 (1984)) for the loss of orthogonality
`omega_next[j] ~ <v_j, v_{step+1}>` of the three-term recurrence, from its coefficients alone:
with `H v_j = beta_{j-1} v_{j-1} + alpha_j v_j + beta_j v_{j+1}`,

    beta_k w_{k+1,j} = beta_j w_{k,j+1} + (alpha_j - alpha_k) w_{k,j} + beta_{j-1} w_{k,j-1}
                       - beta_{k-1} w_{k-1,j},

each term enlarged by the rounding `eps ||H||` it carries; `w_{k+1,k} = eps ||H|| / beta_k` and
`w_{k+1,k+1} = 1`. `omega_current` holds `w_{k, 1:k}`, `omega_previous` `w_{k-1, 1:k-1}`; the
`alpha_j` and `beta_j` (`j < k`) are read off the tridiagonal `Hm`, `beta = beta_k`. An estimate,
not a measurement: it costs O(k) scalars where measuring costs k inner products.
"""
function _lanczos_omega(
    omega_current::Vector{Float64},
    omega_previous::Vector{Float64},
    Hm::AbstractMatrix,
    step::Int,
    beta::Real,
    operator_norm::Real,
)
    omega_next = zeros(step + 1)
    beta > 0 || return fill!(omega_next, Inf)          # breakdown: the closure test decides
    rounding = eps() * operator_norm
    alpha_step = real(Hm[step, step])
    beta_before = step > 1 ? real(Hm[step, step-1]) : 0.0
    for index = 1:(step-1)
        coupling =
            real(Hm[index+1, index]) * omega_current[index+1] +
            (real(Hm[index, index]) - alpha_step) * omega_current[index] -
            beta_before * omega_previous[index]
        index > 1 && (coupling += real(Hm[index, index-1]) * omega_current[index-1])
        omega_next[index] = (coupling + copysign(2rounding, coupling)) / beta
    end
    omega_next[step] = rounding / beta
    omega_next[step+1] = 1.0
    return omega_next
end
