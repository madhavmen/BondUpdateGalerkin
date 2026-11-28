# Matrix-free exp(tau*A)*x for Telum tensors,  Arnoldi serves the non-Hermitian K and L generators, where P_perp breaks
# Hermiticity.

const KRYLOV_LOG = Int[]
const _KRYLOV_RECORD = Ref(false)
# The parallel K/L/S step runs three `expv` solves at once; a racy `push!` would
# silently drop entries rather than fail.
const _KRYLOV_LOCK = ReentrantLock()

# Switch the log on (clearing it) or off, and return a copy of what it holds.
enable_krylov_log() = (_KRYLOV_RECORD[] = true; empty!(KRYLOV_LOG); nothing)
disable_krylov_log() = (_KRYLOV_RECORD[] = false; nothing)
get_krylov_log() = copy(KRYLOV_LOG)
# Append one solve's Krylov dimension to the log when recording is on; returns `nothing`.
_record_krylov(krylov_dim::Int) =
    (_KRYLOV_RECORD[] && lock(() -> push!(KRYLOV_LOG, krylov_dim), _KRYLOV_LOCK); nothing)

"""
Largest `|Re(tau*lambda)|` tolerated inside one substep's matrix exponential.

`exp(60)` is `1e26` -- large, but 280 orders of magnitude clear of the Float64 ceiling, so the
small coefficients keep their relative accuracy. This is the target the adaptive substep search
aims at when `conv_tol` is off and the only thing bounding the step is representability.
"""
const _EXPV_SAFE_EXPONENT = 60.0

"Exponent past which the spectral shift switches on. Below it the shift is exactly `0`, so short
steps reproduce the unshifted arithmetic bit for bit and nothing already measured moves."
const _EXPV_SHIFT_TRIGGER = 30.0

"""
    _krylov_breakdown(residual_norm, image_norm, threshold) -> Bool

Whether the Krylov space has closed: the orthogonalised residual is below `threshold` relative to
the image `||A v||` it came from (absolute while `||A v|| <= 1`). Past an invariant subspace the
residual is roundoff on the scale of `||A v||`. An absolute floor takes that noise for a new
direction when `||A||` is large, and normalising it gives a vector far from orthogonal to the basis:
on a 2-dimensional Z2 sector of the 2^10-point heat Laplacian (`||A v|| ~ 1e6`) the residual was
1e-10 and the next Lanczos vector 0.9 parallel to the last.
"""
_krylov_breakdown(residual_norm::Real, image_norm::Real, threshold::Real) =
    residual_norm <= threshold * max(1.0, image_norm)

"Lanczos residuals below this fraction of `||A v||` are reorthogonalised before the breakdown test."
const _NEAR_BREAKDOWN = 1e-6

"""
    _reorthogonalize_near_breakdown(residual, residual_norm, image_norm, basis;
                                    inner = tensor_inner, materialize = TLArray)
        -> (residual, residual_norm)

The three-term recurrence keeps the residual orthogonal to the last two vectors only, and its loss
of orthogonality to the rest grows like `eps ||A|| / beta`. Near an invariant subspace the residual
is then mostly roundoff along the basis, too large for [`_krylov_breakdown`](@ref) to recognise:
an 8-dimensional Z2 sector of the heat Laplacian closed at depth 8 with `beta / ||A v||` up to 1e-9,
and the normalised residual was 0.9 parallel to the basis. Below [`_NEAR_BREAKDOWN`] the residual is
orthogonalised twice against the whole basis (CGS2), so a genuine closure drops to roundoff and a
genuine direction is kept orthogonal. Above it the residual is returned unchanged.
"""
function _reorthogonalize_near_breakdown(
    residual,
    residual_norm::Real,
    image_norm::Real,
    basis;
    inner = tensor_inner,
    materialize = TLArray,
)
    residual_norm < _NEAR_BREAKDOWN * max(1.0, image_norm) || return residual, residual_norm
    residual = _cgs2_against(residual, basis; inner = inner, materialize = materialize)
    return residual, norm(residual)
end

"""
    _minus_combination(vector, basis, coefficients)

`vector - sum_k coefficients[k] basis[k]` as ONE n-ary Telum sum: each `coefficient * tensor` is
a view (the factor is stored, nothing is copied), while Telum's `+` and `-` are eager, so a running
`correction + coefficient * basis_vector` materialised a full tensor per term (`m` per Gram-Schmidt
pass instead of one). The same sum in another order, so equal up to rounding. Plain vectors (the
recurrences' matrix tests) take the dense update.
"""
function _minus_combination(vector, basis, coefficients)
    terms = Vector{Telum.AbstractTLArray}(undef, length(basis) + 1)
    terms[1] = vector
    for (slot, basis_vector) in enumerate(basis)
        terms[slot+1] = (-coefficients[slot]) * basis_vector
    end
    return sum(terms)
end
_minus_combination(vector::Vector{<:Number}, basis, coefficients) =
    vector - sum(coefficients[slot] * basis[slot] for slot in eachindex(basis))

"`residual` orthogonalised twice against every vector of the orthonormal `basis` (CGS2)."
function _cgs2_against(residual, basis; inner = tensor_inner, materialize = TLArray)
    isempty(basis) && return residual
    for _pass = 1:2
        # classical Gram-Schmidt: every coefficient against the same `residual`
        coefficients = [inner(basis_vector, residual) for basis_vector in basis]
        residual = materialize(_minus_combination(residual, basis, coefficients))
    end
    return residual
end

"Promote a tensor to ComplexF64 so real inputs can take a complex `tau`."
_as_complex(tensor) = TLArray(tensor * (1.0 + 0.0im))

"""
    _shift(vals, tau) -> Float64

The spectral shift that keeps `exp(tau*(lambda - sigma))` representable: the eigenvalue whose
exponent `Re(tau*lambda)` is largest, so every shifted exponent is `<= 0`.

Returns `0.0` while the largest exponent is below [`_EXPV_SHIFT_TRIGGER`], so ordinary short
steps are untouched and stay bit-identical to the unshifted code.
"""
# this is for imaginary time evolution
function _shift(vals::AbstractVector, tau::ComplexF64)
    isempty(vals) && return 0.0
    # an explicit vector, not a generator: `argmax` over a generator has no well-defined index
    ex = [real(tau * ComplexF64(value)) for value in vals]
    top_index = argmax(ex)
    return ex[top_index] > _EXPV_SHIFT_TRIGGER ? real(vals[top_index]) : 0.0
end

"""
    hermitian_tridiagonal_exp_coeffs(alpha, beta, tau) -> Vector{ComplexF64}

Krylov coefficients of `exp(tau*T)e_1` for the Hermitian tridiagonal `T`.
Ports `krylov.py::hermitian_tridiagonal_exp_coeffs`.
"""
function hermitian_tridiagonal_exp_coeffs(
    alpha::Vector{Float64},
    beta::Vector{Float64},
    tau::ComplexF64,
)
    isempty(alpha) && return ComplexF64[]
    vals, vecs = _tridiag_eigen(alpha, beta)
    coeff, ls = _coeffs_from_eigen(vals, vecs, tau)
    # this entry point's contract is the FULL coefficients, so the factored scale goes back in
    # here; an unrepresentable one is inherent to asking for them, and the substepping path
    # exists precisely so the integrators never do
    return coeff .* exp(ls)
end

"""
Eigendecomposition of the leading tridiagonal, done ONCE so the substep search can evaluate
`exp(tau'*tridiagonal)e_1` for any trial `tau'` at a cost quadratic in the basis size instead of
re-exponentiating the matrix.
"""
function _tridiag_eigen(alpha::Vector{Float64}, beta::Vector{Float64})
    # a NaN/Inf here comes from the input vector or the operator, not from the eigensolver: say so
    # instead of letting LAPACK report a convergence failure
    (all(isfinite, alpha) && all(isfinite, beta)) || throw(
        ArgumentError(
            "Lanczos tridiagonal has non-finite entries ($(count(!isfinite, alpha)) of " *
            "$(length(alpha)) alpha, $(count(!isfinite, beta)) of $(length(beta)) beta): the " *
            "input vector or the operator is not finite",
        ),
    )
    tridiagonal =
        isempty(beta) ? Matrix{Float64}(reshape(alpha, 1, 1)) : Matrix(SymTridiagonal(alpha, beta))
    try
        return eigen(Symmetric(tridiagonal))       # LAPACK syevr (MRRR): the fast default
    catch err
        err isa LinearAlgebra.LAPACKException || rethrow()
        # MRRR can fail to converge on a finite tridiagonal (an XX L = 20 TDVP2 reference died in
        # syevr info 1); the implicit QR algorithm (syev) is slower but always converges
        eigenvalues, eigenvectors = LinearAlgebra.LAPACK.syev!('V', 'U', copy(tridiagonal))
        return LinearAlgebra.Eigen(eigenvalues, eigenvectors)
    end
end

"""
    _coeffs_from_eigen(vals, vecs, tau) -> (coeff, logscale)

`exp(tau*T)e_1` split into a SHIFTED coefficient vector and the LOG of the scalar that was
factored out, `logscale = tau*sigma`. Keeping them apart is what lets the caller carry a huge
imaginary-time scale in log space rather than overflowing it into the vector.

The log is returned, not the scalar, and that is the whole point. Returning `exp(tau*sigma)`
for the caller to `log` again would overflow to `Inf` FIRST -- at exactly the large `tau` the
shift exists to survive -- and `log(Inf)` is `Inf`, so the accumulated scale would be destroyed
by the very round trip meant to preserve it.
"""
function _coeffs_from_eigen(vals, vecs, tau::ComplexF64)
    sigma = _shift(vals, tau)
    # e_1 in the eigenbasis (first row of `vecs`), each component times its shifted exponential
    eigen_weights = exp.(tau .* (ComplexF64.(vals) .- sigma)) .* ComplexF64.(vecs[1, :])
    return ComplexF64.(vecs) * eigen_weights, tau * sigma
end

"""
    lanczos_expv(apply, tau, vector; tol=1e-13, maxiter=60, reorth=false,
                 conv_tol=0.0, substeps=1)

`exp(tau*A)*vector` for a **Hermitian** action `apply(v) = A*v`. Three-term recurrence with a
breakdown-only exit, matching `krylov.py::tensor_lanczos_expv` and its defaults. `reorth=true`
orthogonalises twice against the whole basis: more stable, but not what the reference kernel does.
`conv_tol > 0` adds Saad's convergence estimate; `substeps != 1` splits `tau`.
"""
function lanczos_expv(
    apply,
    tau::ComplexF64,
    vector;
    tol::Float64 = 1e-13,
    maxiter::Int = 60,
    reorth::Bool = false,
    conv_tol::Float64 = 0.0,
    substeps::Int = 1,
    report::Union{Nothing,Base.RefValue} = nothing,
    root_method::Symbol = :exp,
    rational_shift::Bool = true,
)
    # GMRES needs the full orthogonalisation whatever `B` is: the shifted stage systems are
    # complex non-Hermitian even for a Hermitian generator
    root_method === :radau2_gmres && return radau2_gmres_expv(
        apply,
        tau,
        vector;
        tol = tol,
        maxiter = maxiter,
        conv_tol = conv_tol,
        report = report,
        rational_shift = rational_shift,
    )
    root_method in ROOT_METHODS || _bad_root(root_method)
    # An implicit root takes the WHOLE step in one stage -- that is what it is for -- so the
    # exponential's substep split does not apply to it.
    root_method === :exp || (substeps = 1)
    # Krylov coefficients of the root's step over `trial_tau` from the tridiagonal's eigenpairs.
    coeffs(vals, vecs, trial_tau) =
        root_method === :exp ? _coeffs_from_eigen(vals, vecs, trial_tau) :
        _rational_coeffs(vals, vecs, trial_tau, root_method, rational_shift)
    xc = _as_complex(vector)
    beta0 = norm(xc)
    if beta0 == 0
        _record_krylov(0)
        _report!(report, 0, 0, 0.0)
        return xc
    end

    cur = xc
    tau_rem = tau
    logscale = 0.0 + 0.0im         # imaginary-time growth carried in log space, never overflowed
    total = 0
    nsub = 0
    err = 0.0

    while true
        nsub += 1
        cur_norm = norm(cur)
        cur_norm == 0 && break
        basis_vector = TLArray((1.0 / cur_norm) * cur)
        basis = Any[basis_vector]
        alpha = Float64[]
        betas = Float64[]

        # `residual` starts as the image `A v` and is orthogonalised in place into the Lanczos
        # residual; `diag_entry` and `offdiag_entry` are the tridiagonal's alpha and beta
        residual = apply(basis_vector)
        image_norm = norm(residual)
        total += 1
        diag_entry = real(tensor_inner(basis_vector, residual))
        push!(alpha, diag_entry)
        residual = TLArray(residual + (-diag_entry) * basis_vector)

        # the step this basis will actually take; set once the loop ends (or converges early)
        for _ = 2:maxiter
            offdiag_entry = norm(residual)
            residual, offdiag_entry =
                _reorthogonalize_near_breakdown(residual, offdiag_entry, image_norm, basis)
            # genuine breakdown: the space is exhausted
            _krylov_breakdown(offdiag_entry, image_norm, tol) && break
            if conv_tol > 0                        # genuine convergence: the answer stopped moving
                vals, vecs = _tridiag_eigen(alpha, betas)
                trial_tail = _tail_sup(
                    trial_tau -> coeffs(vals, vecs, trial_tau),
                    tau_rem,
                    offdiag_entry;
                    above = conv_tol,
                )
                trial_tail < conv_tol && break
            end
            push!(betas, offdiag_entry)
            basis_vector = TLArray((1.0 / offdiag_entry) * residual)
            push!(basis, basis_vector)
            residual = apply(basis_vector)
            image_norm = norm(residual)
            total += 1
            diag_entry = real(tensor_inner(basis_vector, residual))
            push!(alpha, diag_entry)
            # The three-term update in one sum (one materialised tensor, `_minus_combination`).
            residual = TLArray(
                _minus_combination(
                    residual,
                    (basis_vector, basis[end-1]),
                    (diag_entry, offdiag_entry),
                ),
            )
            # One materialisation per pass: every inner product is against the same `residual`,
            # so the pass is classical Gram-Schmidt, applied twice (as stable as MGS).
            reorth && (residual = _cgs2_against(residual, basis))
        end

        vals, vecs = _tridiag_eigen(alpha, betas)
        # coefficients for any trial step, from the eigenpairs above: no further applications
        evalcoeff(trial_tau) = coeffs(vals, vecs, ComplexF64(trial_tau))
        betak = norm(residual)

        tau_s = if substeps == 1
            tau_rem                                # single shot: exactly the old behaviour
        elseif substeps > 1
            tau_rem / (substeps - nsub + 1)        # fixed, equal split of what is left
        else
            _pick_tau(evalcoeff, tau_rem, betak, conv_tol)   # adaptive, free of extra matvecs
        end

        coeff, ls = evalcoeff(tau_s)
        err += _tail_sup(evalcoeff, tau_s, betak) * cur_norm / beta0
        cur = _combine(coeff, basis, cur_norm)
        logscale += ls                 # already a log: never round-trips through a huge scalar
        tau_rem -= tau_s
        (substeps == 1 || abs(tau_rem) <= 1e-14 * max(abs(tau), 1.0)) && break
        nsub >= 10_000 && error("expv: substep search failed to advance (tau_rem = $tau_rem)")
    end

    _record_krylov(total)
    _report!(report, total, nsub, err)
    return _apply_scale(cur, logscale)
end

"""
    _report!(report, iterations, substeps, err)

Hand a solve's own account back to a caller that passed `report = Ref{Any}()`:
`(iterations, substeps, err)`. `err` is Saad's a-posteriori estimate summed over the substeps,
relative to `||x||` -- exact bookkeeping in REAL time, where every substep's propagator is
unitary so the local errors cannot grow; in imaginary time the shift makes it a per-substep
relative figure. It is what `tol_expv` is checked against.
"""
_report!(::Nothing, ::Int, ::Int, ::Float64) = nothing
_report!(report::Base.RefValue, total::Int, nsub::Int, err::Float64) =
    (report[] = (iterations = total, substeps = nsub, err = err); nothing)

"""
Largest norm a returned state may carry. The limit is `sqrt(floatmax)`, not `floatmax`: tensor-level
routines form unscaled sums of squares (inner products, the Gram products in the splitting SVD),
which overflow while entries are still finite. Julia's plain-array `norm` rescales and is safe. The
constant (1e150) sits below that limit.
"""
const _EXPV_MAX_NORM = 1e150

"""
    _apply_scale(cur, logscale) -> tensor

Put the factored scale back, unless doing so would push the state past [`_EXPV_MAX_NORM`].

When it is dropped the direction is right and the norm is not. That is safe for IMAGINARY
time, where the norm grows like `exp(-tau*E_0)`, is not physical, and every caller renormalises.
In REAL time `logscale` is imaginary, `|sc| = 1` exactly, and this can never trigger -- so a
real-time norm, which IS physics, is never silently rescaled.
"""
function _apply_scale(cur, logscale::ComplexF64)
    sc = exp(logscale)
    (isfinite(abs(sc)) && sc != 0) || return cur
    cur_norm = norm(cur)
    (isfinite(cur_norm) && cur_norm > 0 && abs(sc) * cur_norm > _EXPV_MAX_NORM) && return cur
    return TLArray(sc * cur)
end

"Recombine `out = beta0 * sum_column coeff[column] * basis[column]`."
function _combine(coeff, basis, beta0::Float64)
    out = (coeff[1] * beta0) * basis[1]
    for column = 2:length(coeff)
        out = out + (coeff[column] * beta0) * basis[column]
    end
    return TLArray(out)
end

"""
    _cgs2!(hess_matrix, column, basis, vector) -> vector

`vector` orthogonalised against `basis` by classical Gram-Schmidt applied twice, the coefficients
added to column `column` of `hess_matrix`. One materialisation per pass (`_minus_combination`),
every inner product against the same concrete `vector`.
"""
function _cgs2!(hess_matrix::AbstractMatrix{ComplexF64}, column::Int, basis, vector)
    isempty(basis) && return vector
    for _pass = 1:2
        coefficients = [tensor_inner(basis_vector, vector) for basis_vector in basis]
        for row in eachindex(coefficients)
            hess_matrix[row, column] += coefficients[row]
        end
        vector = TLArray(_minus_combination(vector, basis, coefficients))
    end
    return vector
end

"""
    arnoldi_expv(apply, tau, vector; tol=1e-13, maxiter=60, conv_tol=0.0, substeps=1)

`exp(tau*A)*vector` for a **non-Hermitian** action, via the upper-Hessenberg Arnoldi
factorisation. This is the path for the K and L generators, where `P_perp = I - U0 U0'` breaks
Hermiticity and Lanczos is invalid. Each vector is orthogonalised twice against the full basis,
since one MGS pass loses orthogonality once the Krylov vectors align. `conv_tol` and `substeps`
are as for [`lanczos_expv`](@ref).
"""
function arnoldi_expv(
    apply,
    tau::ComplexF64,
    vector;
    tol::Float64 = 1e-13,
    maxiter::Int = 60,
    conv_tol::Float64 = 0.0,
    substeps::Int = 1,
    report::Union{Nothing,Base.RefValue} = nothing,
    root_method::Symbol = :exp,
    rational_shift::Bool = true,
)
    root_method === :radau2_gmres && return radau2_gmres_expv(
        apply,
        tau,
        vector;
        tol = tol,
        maxiter = maxiter,
        conv_tol = conv_tol,
        report = report,
        rational_shift = rational_shift,
    )
    root_method in ROOT_METHODS || _bad_root(root_method)
    root_method === :exp || (substeps = 1)     # an implicit root takes the whole step at once
    # Krylov coefficients of the root's step over `trial_tau` on the leading Hessenberg block.
    hcoeffs(Hm, trial_tau) =
        root_method === :exp ? _hess_coeffs(Hm, trial_tau) :
        _hess_rational(Hm, trial_tau, root_method, rational_shift)
    xc = _as_complex(vector)
    beta0 = norm(xc)
    if beta0 == 0
        _record_krylov(0)
        _report!(report, 0, 0, 0.0)
        return xc
    end

    cur = xc
    tau_rem = tau
    logscale = 0.0 + 0.0im
    total = 0
    nsub = 0
    err = 0.0

    while true
        nsub += 1
        cur_norm = norm(cur)
        cur_norm == 0 && break
        basis_vector = TLArray((1.0 / cur_norm) * cur)
        basis = Any[basis_vector]
        hess_matrix = zeros(ComplexF64, maxiter + 1, maxiter)
        basis_dim = 0                      # columns of `hess_matrix` filled so far
        betak = 0.0

        for krylov_step = 1:maxiter
            image = apply(basis[krylov_step])
            image_norm = norm(image)
            residual = _cgs2!(hess_matrix, krylov_step, basis, image)
            total += 1
            basis_dim = krylov_step
            residual_norm = norm(residual)
            betak = residual_norm
            _krylov_breakdown(residual_norm, image_norm, tol) && break
            if conv_tol > 0
                leading_block = hess_matrix[1:basis_dim, 1:basis_dim]
                trial_tail = _tail_sup(
                    trial_tau -> hcoeffs(leading_block, trial_tau),
                    tau_rem,
                    residual_norm;
                    above = conv_tol,
                )
                trial_tail < conv_tol && break
            end
            hess_matrix[krylov_step+1, krylov_step] = residual_norm
            krylov_step == maxiter && break
            push!(basis, TLArray((1.0 / residual_norm) * residual))
        end

        Hm = hess_matrix[1:basis_dim, 1:basis_dim]
        # coefficients for any trial step on the fixed Hessenberg block: no further applications
        evalcoeff(trial_tau) = hcoeffs(Hm, ComplexF64(trial_tau))

        tau_s = if substeps == 1
            tau_rem
        elseif substeps > 1
            tau_rem / (substeps - nsub + 1)
        else
            _pick_tau(evalcoeff, tau_rem, betak, conv_tol)
        end

        coeff, ls = evalcoeff(tau_s)
        err += _tail_sup(evalcoeff, tau_s, betak) * cur_norm / beta0
        cur = _combine(coeff, basis[1:basis_dim], cur_norm)
        logscale += ls                 # already a log: never round-trips through a huge scalar
        tau_rem -= tau_s
        (substeps == 1 || abs(tau_rem) <= 1e-14 * max(abs(tau), 1.0)) && break
        nsub >= 10_000 && error("expv: substep search failed to advance (tau_rem = $tau_rem)")
    end

    _record_krylov(total)
    _report!(report, total, nsub, err)
    return _apply_scale(cur, logscale)
end
