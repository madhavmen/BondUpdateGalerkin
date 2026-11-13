# The batched CBE of a bond's local Krylov directions (`DDQRExpansion(krylov_cbe = true,
# krylov_cbe_batch = true)`): one probe, the probe's half of the stream once, and one
# rank-revealing QR for every direction the chain scored, instead of one full DD-QR CBE each.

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
    left = side === :left
    # `fl` is the frame's growing leg, `wleg` the probe's width leg.
    fl, wleg = left ? (3, 1) : (1, 3)
    room = workcap > 0 ? workcap - leg_dim(frame, fl) : typemax(Int)
    (room <= 0 || isempty(directions)) && return (frame, 0)
    probe = _dd_probe(opposite, left ? :right : :left, strategy.fixed_width; rng = rng, kc = kc)
    probe === nothing && return (frame, 0)
    ledger === nothing || (ledger.n_probes += leg_dim(probe, wleg))
    # The probe's half of the stream once, then each direction's block on it.
    sketches, dt, db = _measure(
        () -> begin
            probe_half =
                left ? _stream_left_probe(opposite, mpo, bond, renv, probe) :
                _stream_right_probe(opposite, mpo, bond, lenv, probe)
            [
                left ?
                _stream_left_finish(
                    TLArray(frame * TLArray(contract(frame', (1, 2), direction, (1, 2)))),
                    probe_half,
                    mpo,
                    bond,
                    lenv,
                ) :
                _stream_right_finish(
                    TLArray(TLArray(contract(direction, (2, 3), frame', (2, 3))) * frame),
                    probe_half,
                    mpo,
                    bond,
                    renv,
                ) for direction in directions
            ]
        end,
    )
    kc.n_stream += 1
    kc.n_stream_cols += leg_dim(probe, wleg) * length(directions)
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
    grown = TLArray(
        oplus([frame, TLArray(setitag(selected, fl, Telum.inds(frame)[fl].itags))], (fl,)),
    )
    return (_check_frame(grown, side, "expand_frame_directions"), added)
end
