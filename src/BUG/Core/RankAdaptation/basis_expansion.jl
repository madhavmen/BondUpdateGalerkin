# The basis-selection strategy the Core sweeps call.
#
# Core never names a sketch. The half-sweeps and the frontier sweeps receive a `BasisExpansion` and
# call only the four functions below on it; `BUG/Randomised` defines the strategies and adds their
# methods. CBE is therefore a strategy, not a fork of the sweeps: another basis selection adds its
# own subtype and methods without touching `Core/Sweeps`.

"""
    BasisExpansion

A basis-selection (enrichment) strategy for the bond frames of a BUG sweep. A subtype implements
[`expand_frame`](@ref), [`sketch_closures`](@ref), [`folded_sketch_closures`](@ref) and
[`sampled_leak`](@ref). `BUG/Randomised` provides `DDQRExpansion`, the default of
`cbe_bug_step!`.
"""
abstract type BasisExpansion end

# The local Krylov recurrence (`krylov_recurrence.jl`) is orthogonal to the basis-selection policy.
# A strategy that names none gets full Arnoldi, valid for any generator.
krylov_controls(::BasisExpansion) = (
    recurrence = :arnoldi,
    fixed_depth = 0,
    weight_rule = :unit,
    candidate_rule = :chain,
    frontier_candidate_rule = :chain,
    periodic_reorth = false,
)

"""
    resolve_krylov_recurrence(strategy, hermitian) -> BasisExpansion

`strategy` with its local Krylov recurrence fixed for one step: a strategy whose recurrence is
`:auto` (the `DDQRExpansion` default) takes Lanczos when the step is Hermitian and Arnoldi when it
is not. `cbe_bug_step!` calls it once, from its `hermitian` keyword, before any sweep.
"""
resolve_krylov_recurrence(strategy::BasisExpansion, ::Bool) = strategy

"""
    expands_krylov_directions(strategy) -> Bool

Whether the half-sweeps run `strategy`'s [`expand_frame`](@ref) on every local Krylov direction
that carries weight, not only on the state. The bond's CBE grows one frame from the state's
two-site action `H Theta`. The Krylov chain after it then runs on the one-site operator, whose
opposite isometry that CBE never widens (`V_ex = V0` on the left). Without this, a direction that
`H^k Theta` (k >= 2) needs beyond `V0` cannot reach the frame. Off for every strategy unless the
strategy says so.
"""
expands_krylov_directions(::BasisExpansion) = false

"""
    batches_krylov_directions(strategy) -> Bool

With [`expands_krylov_directions`](@ref): whether the half-sweeps collect the chain's directions and
grow the frame from all of them once per bond, after the chain ([`expand_frame_directions`](@ref)),
instead of one [`expand_frame`](@ref) per direction during it. The chain's one-site operator never
changes while it runs (the per-direction expansion grows only the frame), so the chain is the same
either way; the bond pays for one probe and one rank selection instead of one per direction.
"""
batches_krylov_directions(::BasisExpansion) = false

"""
    expand_frame_directions(strategy, frame, directions, opposite, mpo, bond, lch, rch, side;
                            kwargs...) -> (grown_frame, n_added)

`side`'s frame `frame` at bond `bond` grown by the strategy from the two-site actions of every
lifted Krylov direction in `directions` (one-site tensors on the opposite isometry `opposite`, each
at its size in the step), taken together. The keywords are [`expand_frame`](@ref)'s. Called when
[`batches_krylov_directions`](@ref) holds.
"""
function expand_frame_directions end

"""
    partners_opposite_frame(strategy) -> Bool

Whether the half-sweeps ask the bond's state CBE for the OPPOSITE side of what it selected: the
directions `Q` it adds capture `Q Q' A` of the DD block `A`, and their partner (the rows of `Q' A` on
the left) is where `A` sends them. With it the opposite isometry of the local Krylov chain is
`[V0, V_aug]` (left; `[U0, U_aug]` on the right) instead of `V0`, so the chain's one-site operator
reaches what the CBE found, and `H^k Theta` returns through it. Off for every strategy unless the
strategy says so.
"""
partners_opposite_frame(::BasisExpansion) = false

"""
    forwards_krylov_directions(strategy) -> Bool

With the per-direction [`expands_krylov_directions`](@ref): whether each CBE inside the local
Krylov chain also grows the chain's opposite isometry by its partner, so the next Krylov step is
taken in the space the last CBE found (the chain's vectors embedded in it, its operator rebuilt
there; Arnoldi). The state CBE then partners too ([`partners_opposite_frame`](@ref)), so the first
Krylov step already uses its output.
"""
forwards_krylov_directions(::BasisExpansion) = false

"""
    expand_frame(strategy, frame, mpo, bond, lch, rch, side; kwargs...) -> CBEExpansion

`side`'s frame of the bond frame `frame` at bond `bond` (environments `lch`, `rch`) grown by the
strategy. The keywords are the step's expansion settings (allocation, ledger, RNG, work ceiling,
counters); the result carries the grown frames and the number of directions admitted.
"""
function expand_frame end

"""
    sketch_closures(strategy, frame, build_action) -> (sketch_left, sketch_right)

The two sketch closures of bond frame `frame` on the two-site action that `build_action()` forms.
"""
function sketch_closures end

"""
    folded_sketch_closures(strategy, frame, mpo, bond, lch, rch) -> (sketch_left, sketch_right)

As [`sketch_closures`](@ref), with the probe folded into the environment contractions so the
two-site action is never formed.
"""
function folded_sketch_closures end

"""
    sampled_leak(strategy, frame, sketch_left, sketch_right, side, probe_count, rng) -> Float64

An estimate, from `probe_count` probe columns, of how much of the two-site action `side`'s frame
misses.
"""
function sampled_leak end
