# One-site TDVP with controlled bond expansion (CBE-TDVP), the one-site comparison method for
# CBE-BUG.
#
# Ported from BUG-Julia's `tdvp_cbe1s_step!` (itself a port of the reference sweep
# `TDVPSweepCBE1Si.m`, Li, Gleis and von Delft), on this package's environments, effective
# operators and Krylov exponential. The bond expansion is the package's own `BasisExpansion`
# (`DDQRExpansion`, the same randomised CBE the BUG step uses), so a CBE-TDVP vs BUG
# comparison differs in the integrator and not in how the bonds were expanded.
#
# Per bond of the left-to-right half-sweep (centre on site i):
#   1. expand the right frame of bond (i, i+1) (lossless: the new columns carry no amplitude);
#   2. forward one-site update of site i over +tau/2;
#   3. split site i (the step's only rank decision at this bond: `trunc_thresh` or `weight_tol`);
#   4. backward zero-site update of the bond core over -tau/2, in the expanded frames;
#   5. absorb the core into site i+1.
# The closing site L gets a one-site update without split; the right-to-left half-sweep mirrors.
# Each half-sweep carries tau/2, so the step is the symmetric, second-order projector splitting.
#
# A one-site update cannot change a bond dimension, so step 1 is the only source of new rank, and a
# direction the expansion does not admit at a bond is not evolved in this step.

"""
    TDVP1CBEInfo

Per-step record of [`tdvp1_cbe_step!`](@ref).

  - `max_bond`: largest bond after the step; `max_expanded`: widest bond an expansion produced
    before its split (compare the two to see whether expansion or truncation limits the rank).
  - `n_new`: directions admitted per bond, summed over both half-sweeps.
  - `err_pre`, `err_fnl`: largest weight the expansion's preselection / final selection declined.
  - `discarded`: largest relative weight one split threw away; `cumulative`: the relative
    discarded norm over the step, accounted as in `TDVP2Info.cumulative`.
  - `one_site_calls`, `zero_site_calls`: effective-operator applications of the one-site and
    zero-site exponentials; `krylov_dims` is their sum (the counting rule of `TDVP2Info`).
  - `peak_elements`: the working set (stored state plus the largest live transient), as for
    `TDVP2Info.peak_elements`.
  - `ledger`: the expansion's account (probe and holdout columns, unmet basis checks).
"""
struct TDVP1CBEInfo
    max_bond::Int
    max_expanded::Int
    n_new::Vector{Int}
    err_pre::Float64
    err_fnl::Float64
    discarded::Float64
    cumulative::Float64
    one_site_calls::Int
    zero_site_calls::Int
    krylov_dims::Int
    peak_elements::Int
    ledger::AdaptiveLedger
end

"What every split of one step shares: the rank rule and the accumulated discarded weights."
mutable struct _SplitAccount
    discarded::Float64          # worst relative weight of one split
    forward_weight::Float64     # sum of squared discarded weights, left-to-right half-sweep
    backward_weight::Float64    # the same, right-to-left half-sweep
    norm_squared::Float64       # largest ||M||^2 split (the state's norm squared)
end

"""
Split the one-site tensor `site_tensor` over `split` legs with `tdvp2_step!`'s two rank rules:
Telum's relative singular-value `cutoff` (`weight_tol === nothing`), or the BUG's budgeted cut
(`_budget_svd`, allowance `weight_tol ||M|| / weight_divisor`).
"""
function _tdvp1_split(site_tensor, split, maxdim, trunc_thresh, weight_tol, weight_divisor)
    weight_tol === nothing && return svd(
        site_tensor,
        split;
        cutoff = max(trunc_thresh, 1e-14),
        Nkeep = maxdim,
        get_lists = true,
    )
    return first(
        _budget_svd(site_tensor, split, maxdim, norm2 -> weight_tol * sqrt(norm2) / weight_divisor),
    )
end

"""
    _growth_ceiling(work_ceiling, bond_rank, expansion_growth) -> Int

The ceiling of one expansion of a bond currently `bond_rank` wide: `work_ceiling` alone without a
growth factor, else also at most `max(ceil(expansion_growth * bond_rank), bond_rank + 1)`, so a
bond of any width can still grow by one direction. The product is rounded to nine digits before
`ceil`, as in `bond_work_ceilings`, so 1.1 * 10 is 11 and not 12.
"""
_growth_ceiling(work_ceiling::Int, bond_rank::Int, ::Nothing) = work_ceiling
_growth_ceiling(work_ceiling::Int, bond_rank::Int, expansion_growth::Real) = min(
    work_ceiling,
    max(ceil(Int, round(expansion_growth * bond_rank; digits = 9)), bond_rank + 1),
)

"""
    _retag_link(environment::MPOLink, tag) -> MPOLink

`environment` with its bra and ket legs (1 and 3) carrying `tag`: the environment pushed through a
site tensor before its link leg was retagged to `tag`, equal to the push through the retagged tensor
(only the tag differs; `contract` checks tags).
"""
_retag_link(environment::MPOLink, tag) = MPOLink(TLArray(setitag(environment.E, (1, 3), tag)))

"""
    default_tdvp1_expansion() -> DDQRExpansion

The default bond expansion of [`tdvp1_cbe_step!`](@ref): an 8-column fixed sketch, its 4 strongest
directions admitted per expansion, no holdout.
"""
default_tdvp1_expansion() = DDQRExpansion(mode = :fixed, fixed_width = 8, fixed_rank = 4)

"Record one split's discarded weight in `account` (`forward` picks the half-sweep)."
function _record_split!(account::_SplitAccount, split_result, forward::Bool)
    account.discarded = max(account.discarded, _trunc_weight(split_result))
    weight = _sq_weight(split_result.trunc_list)
    forward ? (account.forward_weight += weight) : (account.backward_weight += weight)
    account.norm_squared = max(
        account.norm_squared,
        _sq_weight(split_result.kept_list) + _sq_weight(split_result.trunc_list),
    )
    return account
end

"""
    tdvp1_cbe_step!(psi, h, tau; kwargs...) -> TDVP1CBEInfo

One symmetric second-order step of one-site TDVP with controlled bond expansion, in place.
`tau = -im*dt` is real time; `h` is an `MPO`, so every model the BUG runs is accepted.

Keywords:
  - `maxdim`, `trunc_thresh`, `weight_tol`: the rank rule of every split, as in
    [`tdvp2_step!`](@ref) (`weight_tol = nothing` uses `trunc_thresh`). There are `2(L-1)` splits
    per step, against the BUG's one compression.
  - `expansion` (`default_tdvp1_expansion()` = `DDQRExpansion(mode = :fixed, fixed_width = 8,
    fixed_rank = 4)`: an 8-column
    sketch, its 4 strongest directions admitted per expansion, no holdout; the width and the
    retention are tuning parameters per problem), `tol_basis` (1e-10): the bond expansion and the
    tolerance a holdout-tested mode (`:rank_adaptive`, `:adaptive`) is allotted from
    (`basis_allocation` over the `2(L-1)` expansions of a step, at the residual scale `|tau/2|`).
    The one-site step has no Krylov enrichment stage, so `krylov_fixed_depth` plays no role here.
    At matched error the fixed sketch was the faster setting (XX L = 30, maxdim 120, h = 0.05:
    the same maximal error as the holdout-ranked mode, December 2026). `bond_ceiling_factor` (1.2): the expanded bond is held to
    `bond_work_ceilings(bonds, d, maxdim; factor)`, frozen at the start of the step, the BUG's
    default ceiling at orders 1-2. The expansion is the only source of new rank here, so it may fill
    the whole ceiling. `expansion_growth` (`nothing`): with a value `g`, each expansion is also held
    to `max(ceil(g D_b), D_b + 1)` for the bond's current dimension `D_b`, the reference CBE-TDVP's
    expanded dimension `D + D~` with `D~ ~ D/10` at `g = 1.1` (Li, Gleis and von Delft). At the
    BUG's 1.2 d D_b ceiling the one-site tensor reaches the size of TDVP2's two-site tensor
    (`D x d x 2D` against `D x d x d x D` at d = 2), which is what made the one-site method no
    cheaper than TDVP2 (XX L = 30, maxdim 120: expanded bonds 228-240).
  - `maxiter`, `tol`, `conv_tol`, `substeps`, `reorth`, `hermitian`: every one- and zero-site
    exponential (`expv`). `reorth = false` by default: full reorthogonalisation of the local
    Lanczos basis left the error unchanged to nine digits (XX L = 30, maxdim 80 and 120, T = 30)
    at about 1.6 times the cost; set `reorth = true` where the local chain loses orthogonality
    (BUG-Julia saw norm loss without it on an L = 8 XX chain).
  - `rng`: the expansion's random stream.
  - `backward_norms` (`nothing`): a vector that receives every backward zero-site substep's raw
    amplification `||core_after|| / ||core_before||`, as `tdvp2_step!(...; backward_norms)` does for
    its backward one-site substeps. Under a damping generator this substep integrates backwards in
    time and can amplify the damped modes by up to `exp(gamma |tau| / 2)`, the step-size limit
    of the projector splitting. Measurement only: the evolved state is unchanged.
"""
function tdvp1_cbe_step!(
    psi::SymMPS,
    h::MPO,
    tau::ComplexF64;
    maxdim::Int = 200,
    trunc_thresh::Float64 = 1e-12,
    weight_tol::Union{Nothing,Float64} = nothing,
    expansion::BasisExpansion = default_tdvp1_expansion(),
    tol_basis::Float64 = 1e-10,
    bond_ceiling_factor::Real = 1.2,
    expansion_growth::Union{Nothing,Real} = nothing,
    maxiter::Int = 30,
    tol::Float64 = 1e-15,
    conv_tol::Float64 = 0.0,
    substeps::Int = 1,
    reorth::Bool = false,
    hermitian::Bool = true,
    rng::AbstractRNG = MersenneTwister(0x5EED),
    backward_norms::Union{Nothing,Vector{Float64}} = nothing,
)
    site_count = length(psi)
    site_count >= 2 || throw(ArgumentError("tdvp1_cbe_step! needs at least two sites"))
    length(h) == site_count ||
        throw(DimensionMismatch("chain has $(length(h)) sites, state has $site_count"))
    weight_tol === nothing ||
        weight_tol >= 0 ||
        throw(ArgumentError("weight_tol must be non-negative, got $weight_tol"))
    tol_basis > 0 || throw(ArgumentError("tol_basis must be positive, got $tol_basis"))
    expansion_growth === nothing ||
        expansion_growth > 1 ||
        throw(ArgumentError("expansion_growth must be greater than 1, got $expansion_growth"))

    half = tau / 2
    bond_count = site_count - 1
    canonical!(psi, 1)
    # Only `basis` is read by the allocation; the truncation and exponential tolerances are the
    # keywords above.
    allocation = basis_allocation(
        AdaptiveBudget(tol_basis, 0.0, 1.0),
        2 * bond_count;
        tau = half,
        nrm = norm(psi[1]),
    )
    work_ceilings = bond_work_ceilings(
        bond_dims(psi),
        local_dim(psi),
        maxdim;
        factor = bond_ceiling_factor,
    )
    ledger = AdaptiveLedger()
    counters = KernelCounters()
    weight_divisor = _cut_divisor(site_count, _bug_root_link(site_count) + 1)
    account = _SplitAccount(0.0, 0.0, 0.0, 0.0)
    admitted = zeros(Int, bond_count)
    max_expanded = 0
    err_pre = 0.0
    err_fnl = 0.0
    one_site_calls = 0
    zero_site_calls = 0
    peak = 0
    record_peak!(transient) =
        (peak = max(peak, _state_stored(psi) + tensor_elements(transient)))

    exponential(apply, step, operand) = expv(
        apply,
        step,
        operand;
        hermitian = hermitian,
        maxiter = maxiter,
        tol = tol,
        conv_tol = conv_tol,
        substeps = substeps,
        reorth = reorth,
    )
    function forward_one_site(site, left_env, right_env)
        effective_h = one_site_h(h, site, left_env, right_env)
        return exponential(
            vector -> (one_site_calls += 1; apply_one_site(effective_h, vector)),
            half,
            psi[site],
        )
    end
    # The zero-site operator is the two environments of the bond core. Both are pushes the sweep
    # makes anyway (one feeds the forward update, the other the next bond), so they are passed in
    # rather than rebuilt by `zero_site_h`: the same contractions, two fewer per bond.
    function backward_zero_site(bond_left_env, bond_right_env, core)
        effective_h = MPOZeroSiteH(bond_left_env.E, bond_right_env.E)
        norm_before = backward_norms === nothing ? 0.0 : norm(core)
        evolved_core = exponential(
            vector -> (zero_site_calls += 1; apply_zero_site(effective_h, vector)),
            -half,
            core,
        )
        backward_norms === nothing || push!(backward_norms, norm(evolved_core) / norm_before)
        return evolved_core
    end
    # Grow `side`'s frame of bond (bond, bond+1); the state is unchanged (the expansion is lossless).
    function expand!(bond, left_env, right_env, side)
        frame = _frame_from(psi[bond], psi[bond+1])
        result = expand_frame(
            expansion,
            frame,
            h,
            bond,
            left_env,
            right_env,
            side;
            alloc = allocation,
            ledger = ledger,
            workcap = _growth_ceiling(work_ceilings[bond], leg_dim(psi[bond], 3), expansion_growth),
            rng = rng,
            kc = counters,
            version = bond,
        )
        side === :right ? _absorb_right!(psi, bond, result.V_ex) :
        _absorb_left!(psi, bond, result.U_ex)
        admitted[bond] += side === :right ? result.n_new_r : result.n_new_l
        err_pre = max(err_pre, result.err_pre)
        err_fnl = max(err_fnl, result.err_fnl)
        max_expanded = max(max_expanded, leg_dim(psi[bond], 3))
        return nothing
    end

    # ── left to right: the right stack stays valid, this sweep only rewrites sites <= i+1 ──
    right_stack = right_env_stack(psi, h; downto = 3)
    left_env = boundary_channels(h)
    for bond = 1:bond_count
        far_right = right_channels(right_stack, bond + 2)            # link bond+2
        expand!(bond, left_env, far_right, :right)                   # centre -> bond
        near_right = push_right_channels(far_right, h, psi[bond+1], bond + 1)
        evolved = forward_one_site(bond, left_env, near_right)
        record_peak!(evolved)
        split_result = _tdvp1_split(evolved, (1, 2), maxdim, trunc_thresh, weight_tol, weight_divisor)
        _record_split!(account, split_result, true)
        tag = Telum.inds(psi[bond])[3].itags
        psi[bond] = TLArray(split_result.U)
        # legs (new bond, expanded bond): the frame `psi[bond+1]` still carries `tag`
        core = TLArray(split_result.S * split_result.Vd)
        # the left environment of the new bond: the core's left half now, the next bond's after retagging
        new_left_env = push_left_channels(left_env, h, psi[bond], bond)
        core = backward_zero_site(new_left_env, near_right, core)
        # Retag both ends of the bond after the contraction, so no tensor ever holds `tag` twice.
        psi[bond+1] = TLArray(setitag(TLArray(contract(core, (2,), psi[bond+1], (1,))), 1, tag))
        psi[bond] = TLArray(setitag(psi[bond], 3, tag))
        psi.center = bond + 1
        left_env = _retag_link(new_left_env, tag)
    end
    psi[site_count] = forward_one_site(site_count, left_env, boundary_channels(h))
    psi.center = site_count

    # ── right to left: the left stack stays valid, this sweep only rewrites sites >= i ──
    left_stack = left_env_stack(psi, h; upto = site_count - 2)
    right_env = boundary_channels(h)
    for bond = bond_count:-1:1
        far_left = left_channels(left_stack, bond)                   # link bond
        expand!(bond, far_left, right_env, :left)                    # centre -> bond+1
        near_left = push_left_channels(far_left, h, psi[bond], bond)
        evolved = forward_one_site(bond + 1, near_left, right_env)
        record_peak!(evolved)
        split_result = _tdvp1_split(evolved, (1,), maxdim, trunc_thresh, weight_tol, weight_divisor)
        _record_split!(account, split_result, false)
        tag = Telum.inds(psi[bond])[3].itags
        psi[bond+1] = TLArray(split_result.Vd)
        # legs (expanded bond, new bond): the frame `psi[bond]` still carries `tag`
        core = TLArray(split_result.U * split_result.S)
        # the right environment of the new bond: the core's right half now, the next bond's after retagging
        new_right_env = push_right_channels(right_env, h, psi[bond+1], bond + 1)
        core = backward_zero_site(near_left, new_right_env, core)
        psi[bond] = TLArray(setitag(TLArray(contract(psi[bond], (3,), core, (1,))), 3, tag))
        psi[bond+1] = TLArray(setitag(psi[bond+1], 1, tag))
        psi.center = bond
        right_env = _retag_link(new_right_env, tag)
    end
    psi[1] = forward_one_site(1, boundary_channels(h), right_env)
    psi.center = 1

    cumulative =
        account.norm_squared > 0 ?
        (sqrt(account.forward_weight) + sqrt(account.backward_weight)) / sqrt(account.norm_squared) :
        0.0
    return TDVP1CBEInfo(
        maximum(bond_dims(psi); init = 0),
        max_expanded,
        admitted,
        err_pre,
        err_fnl,
        account.discarded,
        cumulative,
        one_site_calls,
        zero_site_calls,
        one_site_calls + zero_site_calls,
        peak,
        ledger,
    )
end

# Any numeric `tau` is promoted to the `ComplexF64` the main method takes.
tdvp1_cbe_step!(psi::SymMPS, h::MPO, tau::Number; kwargs...) =
    tdvp1_cbe_step!(psi, h, ComplexF64(tau); kwargs...)
