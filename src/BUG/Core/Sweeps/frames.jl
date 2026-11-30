# Canonical two-site bond snapshot, the input to the K/L/S kernel: two exact, truncation-free
# splits (`_isometry_split`: the sectorwise pivoted QR inside a step that factorises by it, else
# the SVD at `cutoff = 0.0`, whose `U` is the QR's left isometry and `S*Vd` its R factor); all rank
# adaptation belongs to the K/L/S step.

"""
    BondFrame

The canonical snapshot at bond `(bond, bond+1)`, with `theta == U0 * S0 * V0` exactly (no
truncation).
`U0` is a left isometry with legs `(link_l, site_l, bond_u)`, `V0` a right isometry with legs
`(bond_v, site_r, link_r)`, and `S0` the `(bond_u, bond_v)` centre.

`link_*` / `site_*` are `TLIndex` handles. A `TLIndex` carries no dimension, which lives in the
tensor's `spaces`, so `old_rank` and `link_mid_space` are stored separately.
"""
struct BondFrame
    U0::Any
    S0::Any
    V0::Any
    link_l::TLIndex
    site_l::TLIndex
    link_mid::TLIndex
    site_r::TLIndex
    link_r::TLIndex
    old_rank::Int
    link_mid_space::Vector
end

"""
    bond_frame(psi, bond) -> BondFrame

Snapshot bond `(bond, bond+1)`. Requires `psi.center == bond`.

The two SVDs are given **distinct** tag pairs. With Telum's default tags both
`S` factors would emit a `'+'` leg tagged `"svdL"`, and contracting them would
produce a tensor carrying two identical `TLIndex`es -- Telum rejects that with
"Duplicate TLIndex with non-empty itag".
"""
function bond_frame(psi::SymMPS, bond::Int)
    1 <= bond < length(psi) || throw(BoundsError(psi, bond))
    psi.center == bond || throw(
        ArgumentError(
            "bond_frame requires the orthogonality centre on site $bond, got $(psi.center)",
        ),
    )

    left = psi[bond]      # (link_l, site_l, link_mid)
    right = psi[bond+1]   # (link_mid, site_r, link_r)

    # (link_l, site_l, bU,L) -- the frame's U0; (bU,L, link_mid)
    left_isometry, s_left = _isometry_split(left, 3, ("bU,L", "bU,R"))
    # (bV,R, site_r, link_r) -- the frame's V0; (link_mid, bV,R)
    right_isometry, s_right = _isometry_split(right, 1, ("bV,L", "bV,R"))
    centre = TLArray(s_left * s_right)   # (bU,L, bV,R)  -- the frame's S0

    return BondFrame(
        left_isometry,
        centre,
        right_isometry,
        Telum.inds(left)[1],
        Telum.inds(left)[2],
        Telum.inds(left)[3],
        Telum.inds(right)[2],
        Telum.inds(right)[3],
        leg_dim(left_isometry, 3),
        copy(Telum.spaces(left)[3]),
    )
end

"""
    frame_theta(frame) -> TLArray

Reassemble the two-site block `U0 * S0 * V0`, legs
`(link_l, site_l, site_r, link_r)`.
"""
frame_theta(frame::BondFrame) = TLArray((frame.U0 * frame.S0) * frame.V0)

"""
    two_site_block(psi, bond) -> TLArray

The uncontracted two-site block `psi[bond] * psi[bond+1]`, same leg order as
`frame_theta`. Used to check the snapshot is exact.
"""
two_site_block(psi::SymMPS, bond::Int) = TLArray(psi[bond] * psi[bond+1])
