# The batched CBE of a bond's local Krylov directions (`DDQRExpansion(krylov_cbe = true,
# krylov_cbe_batch = true)`): one probe, the probe's half of the stream once, and one
# rank-revealing QR for every direction the chain scored, instead of one full DD-QR CBE each.

"The batched in-chain sketches (`DDQRExpansion(krylov_cbe_sketch)`)."
const KRYLOV_CBE_SKETCHES = (:stacked, :mixed)

_check_krylov_cbe_sketch(sketch::Symbol) =
    sketch in KRYLOV_CBE_SKETCHES ||
    throw(ArgumentError("krylov_cbe_sketch must be :stacked or :mixed, got $sketch"))

"""
    expand_frame_directions(::DDQRExpansion, frame, directions, opposite, mpo, bond, lenv, renv,
                            side; alloc, ledger, workcap, rng, kc, kwargs...) -> (grown, n_added)

The DD-QR CBE of all of a bond's lifted Krylov directions at once. Direction `d_k` spans the
two-site block `B_k = (P_F d_k) opposite`, `P_F` the projector onto `frame` (as in the
per-direction expansion's `_frame_between`), and its DD block is
`A_k = (1 - P_F) H B_k (1 - P_opposite)`. One `fixed_width` Gaussian probe `Om` in `opposite`'s
discarded space ([`_dd_probe`](@ref)) sketches every `A_k` (`A_k Om` is a range sketch of each),
and the probe's half of the stream ([`_stream_left_probe`](@ref) / [`_stream_right_probe`](@ref))
is formed once. The DD-projected sketches are stacked along the probe leg and ONE rank-revealing QR
([`_rrqr_tail_basis`](@ref)) keeps the fewest directions whose tail fits `tail_factor` of the
bond's sample share. The stacked columns count every direction's probe columns, so the tail is
per direction on average: the acceptance each per-direction expansion applied on its own, now
with directions shared between the blocks counted once. The rank pick is this rank-revealing QR
whatever `rank_selection` says; without an allocation every numerically independent direction
is kept (up to the work ceiling). Only `frame` grows: `opposite` and the chain's operator are
untouched. Abelian symmetries only.

With `krylov_cbe_sketch = :mixed` (and more than one direction) probe column `j` sketches the
combination `sum_k c_kj A_k / sqrt(K)` instead, with independent real Gaussian `c_kj`: a
Khatri-Rao test vector `c_j (x) Om_j` on the joint input of `[A_1 ... A_K]`, whose columns span
the joint range as the stacked ones do. The sketch is bilinear in the block and the probe, so
column `j` is the stream of `sum_k c_kj P_F d_k` on `Om_j`: the directions' partials on the
column-weighted probe half are summed and closed once ([`_stream_left_close`](@ref) /
[`_stream_right_close`](@ref)), and `P^D` and the QR see `fixed_width` columns, not
`K fixed_width`. The `1 / sqrt(K)` keeps a column's expected squared norm at the directions'
average, the stacked sketch's per-column scale, so the tail rule reads the same quantity. At most
`fixed_width` directions are kept per bond.
"""
function expand_frame_directions(
    strategy::DDQRExpansion,
    frame,
    directions,
    opposite,
    mpo::MPO,
    bond::Int,
    lenv::MPOLink,
    renv::MPOLink,
    side::Symbol;
    alloc::Union{Nothing,BasisAllocation} = nothing,
    ledger = nothing,
    workcap::Int = 0,
    rng::AbstractRNG = MersenneTwister(0x5EED),
    kc::KernelCounters = KernelCounters(),
    kwargs...,
)
    side in (:left, :right) || throw(ArgumentError("side must be :left or :right"))
    _check_krylov_cbe_sketch(strategy.krylov_cbe_sketch)
    left = side === :left
    # `fl` is the frame's growing leg, `wleg` the probe's width leg.
    fl, wleg = left ? (3, 1) : (1, 3)
    room = workcap > 0 ? workcap - leg_dim(frame, fl) : typemax(Int)
    (room <= 0 || isempty(directions)) && return (frame, 0)
    probe = _dd_probe(opposite, left ? :right : :left, strategy.fixed_width; rng = rng, kc = kc)
    probe === nothing && return (frame, 0)
    ledger === nothing || (ledger.n_probes += leg_dim(probe, wleg))
    mixed = strategy.krylov_cbe_sketch === :mixed && length(directions) > 1
    # A direction's part inside the frame, `P_F d_k`, the amplitude its block streams.
    amplitude(direction) =
        left ? TLArray(frame * TLArray(contract(frame', (1, 2), direction, (1, 2)))) :
        TLArray(TLArray(contract(direction, (2, 3), frame', (2, 3))) * frame)
    # The probe's half of the stream once, then each direction's block on it.
    sketches, dt, db = _measure(
        () -> begin
            probe_half =
                left ? _stream_left_probe(opposite, mpo, bond, renv, probe) :
                _stream_right_probe(opposite, mpo, bond, lenv, probe)
            mixed || return [
                left ?
                _stream_left_finish(amplitude(direction), probe_half, mpo, bond, lenv) :
                _stream_right_finish(amplitude(direction), probe_half, mpo, bond, renv) for
                direction in directions
            ]
            # Direction k on the probe half with column j weighted by c_kj; leg 2 is the width.
            weight_scale = 1 / sqrt(length(directions))
            site_partial = reduce(
                +,
                (
                    TLArray(
                        contract(
                            amplitude(direction),
                            (left ? 3 : 1,),
                            _gaussian_columns(probe_half, 2, rng, weight_scale),
                            (1,),
                        ),
                    ) for direction in directions
                ),
            )
            [
                left ? _stream_left_close(site_partial, mpo, bond, lenv) :
                _stream_right_close(site_partial, mpo, bond, renv),
            ]
        end,
    )
    kc.n_stream += 1
    kc.n_stream_cols += leg_dim(probe, wleg) * length(sketches)
    kc.t_stream += dt
    kc.b_stream += db
    project = left ? perp_component : perp_component_right
    projected, dt, db = _measure(() -> [TLArray(project(frame, sketch)) for sketch in sketches])
    kc.t_output_dd += dt
    kc.b_output_dd += db
    stacked = length(projected) == 1 ? projected[1] : TLArray(oplus(projected, (fl,)))
    norm(stacked) <= _CBE_EPS && return (frame, 0)
    allowance = alloc === nothing ? 0.0 : strategy.tail_factor * alloc.sample / alloc.scale
    selected, _ =
        _rrqr_tail_basis(frame, stacked, side, allowance, min(room, leg_dim(stacked, fl)), kc)
    selected === nothing && return (frame, 0)
    selected = _cap_to_local_room(frame, selected, side)
    selected === nothing && return (frame, 0)
    added = leg_dim(selected, fl)
    ledger === nothing || (ledger.n_selected += added)
    grown =
        TLArray(oplus([frame, TLArray(setitag(selected, fl, Telum.inds(frame)[fl].itags))], (fl,)))
    return (_check_frame(grown, side, "expand_frame_directions"), added)
end

"""
    _gaussian_columns(tensor, leg, rng, scale) -> TLArray

`tensor` with every column of `leg` multiplied by its own real Gaussian weight of standard
deviation `scale`: one weight per column of each charge sector, shared by every block of that
sector, i.e. `tensor` times a random diagonal on `leg`. Abelian symmetries only (plain blocks).
"""
function _gaussian_columns(tensor, leg::Int, rng::AbstractRNG, scale::Float64)
    labels = Telum.logical_qlabels(tensor)
    sector_weights = Dict{Any,Vector{Float64}}()
    kept_slots = Int[]
    kept_labels = similar(labels, 0)
    scaled_blocks = nothing
    for slot in eachindex(labels)
        tensor.isdefined[slot] || continue
        values = _sector_block(tensor, slot)
        weights = get!(
            () -> scale .* randn(rng, size(values, leg)),
            sector_weights,
            labels[slot][leg],
        )
        shape = ntuple(axis -> axis == leg ? length(weights) : 1, ndims(values))
        scaled = values .* reshape(weights, shape)
        scaled_blocks === nothing && (scaled_blocks = typeof(scaled)[])
        push!(scaled_blocks, scaled)
        push!(kept_slots, slot)
        push!(kept_labels, labels[slot])
    end
    scaled_blocks === nothing && return tensor
    wmat_data, wmat_info = Telum._copy_wmat_storage(tensor, kept_slots; deep = true)
    return TLArray(
        symm(tensor),
        kept_labels,
        wmat_data,
        wmat_info,
        scaled_blocks,
        Telum.inds(tensor),
        map(copy, Telum.spaces(tensor)),
    )
end
