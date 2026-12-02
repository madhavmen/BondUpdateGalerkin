# The factorisation of a BUG step. Under an abelian symmetry every split, orthonormalisation and
# rank decision of a step is a sectorwise Householder QR -- column-pivoted (rank-revealing) wherever
# a rank is chosen or a numerical rank is read (USER 2026-11-30: rank-revealing QR only, no SVD).
# SU(2), whose sector blocks are not plain matrices, keeps the SVD. `cbe_bug_step!(factorization)`
# scopes the choice over the whole step, its parallel tasks included; outside a step (the TDVP2
# baseline, state set-up, observables) it is the SVD, so those are unchanged.

"The accepted `cbe_bug_step!(factorization)` values; `:auto` resolves per symmetry."
const FACTORIZATIONS = (:auto, :rrqr, :svd)

"The factorisation of the running step, `:rrqr` or `:svd`, scoped by `cbe_bug_step!`."
const _FACTORIZATION = ScopedValue(:svd)

"""
    _resolve_factorization(factorization) -> :rrqr or :svd

`:auto` (the default) is the rank-revealing QR, and the SVD under SU(2). An explicit `:rrqr` under
SU(2) is refused; `:svd` is the former step, kept as a knob.
"""
function _resolve_factorization(factorization::Symbol)
    factorization in FACTORIZATIONS || throw(
        ArgumentError("factorization must be one of $FACTORIZATIONS, got $factorization"),
    )
    factorization === :auto && return symmetry_mode() === :SU2 ? :svd : :rrqr
    factorization === :rrqr && _require_abelian_factorization()
    return factorization
end

"Whether the running step factorises by the rank-revealing QR (`_FACTORIZATION`)."
_uses_rrqr() = _FACTORIZATION[] === :rrqr

# The pivoted QR needs plain sector blocks, which SU(2) does not have.
_require_abelian_factorization() =
    symmetry_mode() === :SU2 && throw(
        ArgumentError(
            "factorization = :rrqr needs an abelian symmetry (SU(2) sector blocks are not plain " *
            "matrices); use factorization = :svd",
        ),
    )

# The rank selections of `BUG/Randomised` refuse SU(2) with their own keyword in the message.
_require_abelian_rrqr() =
    symmetry_mode() === :SU2 && throw(
        ArgumentError(
            "rank_selection = :rrqr needs an abelian symmetry (SU(2) sector blocks are not " *
            "plain matrices); use rank_selection = :svd",
        ),
    )

# ── sectorwise Householder QR ─────────────────────────────────────────────────────────────

"Block `rmt` as a `(rows, d_fl)` matrix: every leg but `fl` fused into rows, `fl` the columns."
function _block_matrix(rmt::AbstractArray, perm, rows::Int, dfl::Int)
    return reshape(permutedims(rmt, perm), rows, dfl)
end

"""
    _sector_qr(sketch, fl; pivoted = true) -> sectors or nothing

One Householder QR per charge sector of `sketch`'s leg `fl`, column-pivoted unless `pivoted =
false`: the sector's blocks stacked into one matrix (rows: every other leg; columns: leg `fl`),
sectors in first-seen order. Each entry holds the sector's `charge`, its block `slots`, their
logical `sizes` and `rows`, the leg permutation `perm` of the stacking, the `factorization` and
`pivoted`. `nothing` when no block is defined. Abelian symmetries only: the block of a sector is
then a plain matrix.
"""
function _sector_qr(sketch, fl::Int; pivoted::Bool = true)
    leg_count = length(Telum.inds(sketch))
    others = Tuple(leg for leg = 1:leg_count if leg != fl)
    labels = Telum.logical_qlabels(sketch)
    # Group the defined blocks by their charge on leg `fl`, in first-seen order.
    groups = Dict{Any,Vector{Int}}()
    order = Any[]
    for slot in eachindex(labels)
        sketch.isdefined[slot] || continue
        charge = labels[slot][fl]
        haskey(groups, charge) || (groups[charge] = Int[]; push!(order, charge))
        push!(groups[charge], slot)
    end
    isempty(order) && return nothing
    sectors = []
    for charge in order
        slots = groups[charge]
        # every block in logical leg order (Telum keeps permutation/conjugation/scale deferred)
        blocks = [_sector_block(sketch, slot) for slot in slots]
        block_rank = ndims(first(blocks))
        all(size(first(blocks), axis) == 1 for axis = (leg_count+1):block_rank) || throw(
            ArgumentError(
                "_sector_qr: sector multiplicity axes are not trivial -- non-abelian blocks",
            ),
        )
        # Stack the sector's blocks row-wise into one matrix whose columns are leg `fl`.
        perm = (others..., fl, ((leg_count+1):block_rank)...)
        columns = size(first(blocks), fl)
        matrices = [
            _block_matrix(block, perm, prod(size(block, leg) for leg in others), columns) for
            block in blocks
        ]
        # `permutedims` copied every block, so `stacked` is ours: factorised in place (`qr!`)
        stacked = reduce(vcat, matrices)
        size(stacked, 1) == 0 && continue
        push!(
            sectors,
            (
                charge = charge,
                slots = slots,
                sizes = map(size, blocks),
                rows = map(matrix -> size(matrix, 1), matrices),
                perm = perm,
                factorization = pivoted ? qr!(stacked, ColumnNorm()) : qr!(stacked),
                pivoted = pivoted,
            ),
        )
    end
    return sectors
end

"""
    _qr_columns(sketch, fl, ref, tag, sectors, ranks) -> orthonormal_basis or nothing

The leading `ranks[q]` columns of sector `q`'s `Q` ([`_sector_qr`](@ref)), cut back into
`sketch`'s blocks with leg `fl` replaced by the kept columns. The new leg is built in `ref`'s
arrow convention (`align_charge`), so `[frame | orthonormal_basis]` direct-sums directly. An
unpivoted sector's columns are turned by the phases of `R`'s diagonal, so that `Q` follows the
columns it orthonormalises (`Q ~ sketch` for a nearly orthonormal one); a column with a zero pivot
is zero, as the polar factor keeps an exactly rank-deficient frame so. `keep_leg = true` keeps
`sketch`'s own leg `fl` -- its index and its sectors' order -- for a basis that replaces `sketch`
column for column (every column kept).
"""
function _qr_columns(
    sketch,
    fl::Int,
    ref::TLIndex,
    tag::AbstractString,
    sectors,
    ranks;
    keep_leg::Bool = false,
)
    leg_count = length(Telum.inds(sketch))
    others = Tuple(leg for leg = 1:leg_count if leg != fl)
    symmetries = symm(sketch)
    sketch_dir = Telum.inds(sketch)[fl].dir
    labels = Telum.logical_qlabels(sketch)
    kept_labels = similar(labels, 0)
    kept_slots = Int[]
    kept_blocks = nothing
    space = similar(Telum.spaces(sketch)[fl], 0)
    for (sector, rank_kept) in zip(sectors, ranks)
        rank_kept == 0 && continue
        kept_columns = Matrix(sector.factorization.Q)[:, 1:rank_kept]
        if !sector.pivoted
            pivots = _r_diagonal(sector.factorization)[1:rank_kept]
            phases = [iszero(pivot) ? zero(pivot) : pivot / abs(pivot) for pivot in pivots]
            kept_columns = kept_columns .* transpose(phases)
        end
        charge = align_charge(symmetries, sector.charge, sketch_dir, ref.dir)
        push!(space, (charge, rank_kept))
        # Cut `kept_columns` back into the sector's blocks, row range by row range.
        row = 0
        for (slot, block_size, block_rows) in zip(sector.slots, sector.sizes, sector.rows)
            block = reshape(
                kept_columns[(row+1):(row+block_rows), :],
                (
                    map(leg -> block_size[leg], others)...,
                    rank_kept,
                    block_size[(leg_count+1):end]...,
                ),
            )
            row += block_rows
            logical_block = permutedims(block, invperm(collect(sector.perm)))
            kept_blocks === nothing && (kept_blocks = typeof(logical_block)[])
            push!(kept_blocks, logical_block)
            push!(kept_slots, slot)
            push!(kept_labels, ntuple(leg -> leg == fl ? charge : labels[slot][leg], leg_count))
        end
    end
    kept_blocks === nothing && return nothing
    wmat_data, wmat_info = Telum._copy_wmat_storage(sketch, kept_slots; deep = true)
    if keep_leg
        position = Dict(entry[1] => index for (index, entry) in enumerate(Telum.spaces(sketch)[fl]))
        sort!(space; by = entry -> position[entry[1]])
    end
    new_leg = keep_leg ? Telum.inds(sketch)[fl] : TLIndex(tag, ref.dir, ref.plev, 0, ref.dual)
    inds = ntuple(leg -> leg == fl ? new_leg : Telum.inds(sketch)[leg], leg_count)
    spaces = ntuple(leg -> leg == fl ? space : copy(Telum.spaces(sketch)[leg]), leg_count)
    return TLArray(symmetries, kept_labels, wmat_data, wmat_info, kept_blocks, inds, spaces)
end

"""
    _pivoted_qr_basis(choose_ranks, sketch, fl, ref, tag) -> orthonormal_basis or nothing

The sectorwise column-pivoted Householder QR behind [`_thin_qr`](@ref) and the rank-revealing
selections. Every sector is factorised ([`_sector_qr`](@ref)) before any is cut, because a rank
rule may compare sectors: `choose_ranks(factorizations)` receives the factorisations in sector
order and returns how many leading columns of each `Q` to keep ([`_qr_columns`](@ref)).
"""
function _pivoted_qr_basis(choose_ranks, sketch, fl::Int, ref::TLIndex, tag::AbstractString)
    sectors = _sector_qr(sketch, fl)
    sectors === nothing && return nothing
    ranks = choose_ranks([sector.factorization for sector in sectors])
    return _qr_columns(sketch, fl, ref, tag, sectors, ranks)
end

"""
    _thin_qr(sketch, fl, ref, tag, thr) -> orthonormal_basis or nothing

Orthonormal basis of the span of `sketch`'s leg-`fl` "columns" (fl = 3: columns of the left
matricisation; fl = 1: rows of the right one), by column-pivoted Householder QR per charge
sector of leg `fl`. A direction is kept when its pivot `|R_kk|` exceeds `thr` -- an absolute
linear-dependence floor, not a physics cutoff; nothing is ranked. The new leg is built in `ref`'s
arrow convention.
"""
_thin_qr(sketch, fl::Int, ref::TLIndex, tag::AbstractString, thr::Float64) =
    _pivoted_qr_basis(sketch, fl, ref, tag) do factorizations
        [
            count(pivot -> abs(pivot) > thr, _r_diagonal(factorization)) for
            factorization in factorizations
        ]
    end

# ── rank decisions read off the R factors ──────────────────────────────────────────────────

"""
    _tail_ranks(row_weights, column_counts, eligible, allowance, cap) -> Vector{Int}

The fewest directions, per sector, whose discarded tail fits `allowance`. Sector `q`'s pivoted QR
`Y_q P = Q R` leaves `||Y_q - Q_k Q_k' Y_q||_F^2 = sum_{i > k} ||R[i, :]||^2` when its first `k`
columns are kept: `R` is upper triangular, so rows `i > k` hold the whole trailing block.
`row_weights[q]` lists those `||R[i, :]||^2` and `column_counts[q]` normalises sector `q`'s
weights (the sketch's probe columns `n_q`, so the estimate is `_sample_residual`'s, `sqrt(sum_q
tail_q / n_q)`; `1` for an exact tail). Directions are taken strongest first across sectors (the
largest `row_weight / n_q` next) until the estimate fits `allowance` or `cap` are kept; a sector
offers only its first `eligible[q]` rows (pivots above the numerical floor).

The tail is read off suffix sums accumulated from the smallest row up, never as the total minus
the kept rows: the rows of a graded `R` span many orders, and the difference cancels to roundoff
(~eps times the total) long before the tail is small. MEASURED (stiff 2^8-point heat step, hov10diag2
18328901): the difference reached zero at 8 of 16 rows, so a zero budget cut the bond to 8 and
lost 6e-10 of the state.
"""
function _tail_ranks(
    row_weights::AbstractVector,
    column_counts::AbstractVector,
    eligible::AbstractVector,
    allowance::Float64,
    cap::Int,
)
    # suffixes[q][k]: the weight of sector q's rows k, k+1, ..., summed smallest first
    suffixes = [
        reverse(cumsum(reverse(weights ./ columns))) for
        (weights, columns) in zip(row_weights, column_counts)
    ]
    kept = zeros(Int, length(row_weights))
    tail_beyond(sector) =
        kept[sector] < length(suffixes[sector]) ? suffixes[sector][kept[sector]+1] : 0.0
    remaining() = sum(tail_beyond(sector) for sector in eachindex(suffixes); init = 0.0)
    total = 0
    while remaining() > allowance^2 && total < cap
        best_sector, best_gain = 0, 0.0
        for sector in eachindex(row_weights)
            next_row = kept[sector] + 1
            next_row <= eligible[sector] || continue
            gain = row_weights[sector][next_row] / column_counts[sector]
            gain > best_gain && ((best_sector, best_gain) = (sector, gain))
        end
        best_sector == 0 && break     # no independent direction left
        kept[best_sector] += 1
        total += 1
    end
    return kept
end

# The inputs `_tail_ranks` reads off sectorwise pivoted QRs: each `R`'s squared row norms, the
# sector's column count `n_q`, and how many pivots clear `numerical_floor`.
_rrqr_rank_inputs(factorizations, numerical_floor::Float64) = (
    _row_weights(factorizations),
    [_r_columns(factorization) for factorization in factorizations],
    _eligible_rows(factorizations, numerical_floor),
)

"Each sector's squared `R` row norms: row `i` is the weight direction `i` carries."
_row_weights(factorizations) = [_r_row_weights(factorization) for factorization in factorizations]

"How many leading pivots of each sector exceed `numerical_floor` (a pivoted `R` descends)."
_eligible_rows(factorizations, numerical_floor::Float64) = [
    count(pivot -> abs(pivot) > numerical_floor, _r_diagonal(factorization)) for
    factorization in factorizations
]

"The largest pivot over every sector: the pivoted QR's stand-in for `sigma_max`."
_largest_pivot(factorizations) = maximum(
    factorization -> maximum(abs, _r_diagonal(factorization); init = 0.0),
    factorizations;
    init = 0.0,
)

# `R` read from a LAPACK QR's packed `factors` (its upper triangle): `factorization.R` builds a
# fresh triangle on every access, and the rank rules read it three or four times per sector
# (12% of a stiff heat BUG2 step's bytes, hov15alloc).

"The row count `min(m, n)` of a LAPACK QR's `R`."
_r_rows(factorization) = minimum(size(factorization.factors))

"The column count `n` of a LAPACK QR's `R`."
_r_columns(factorization) = size(factorization.factors, 2)

"The diagonal of a LAPACK QR's `R` (the pivots)."
_r_diagonal(factorization) = diag(factorization.factors)

"""
    _r_row_weights(factorization) -> Vector{Float64}

The squared row norms of a LAPACK QR's `R`, equal to `vec(sum(abs2, factorization.R; dims = 2))`
to the bit: each row summed column by column in order, the zeros left of the diagonal skipped
(adding an exact zero changes nothing).
"""
function _r_row_weights(factorization)
    factors = factorization.factors
    weights = zeros(Float64, _r_rows(factorization))
    for column in axes(factors, 2), row = 1:min(column, length(weights))
        weights[row] += abs2(factors[row, column])
    end
    return weights
end

"""
    _r_leading_rows_adjoint(factorization, rows) -> Matrix

`Matrix(factorization.R[1:rows, :]')` of a LAPACK QR, built from its packed `factors` in one
allocation.
"""
function _r_leading_rows_adjoint(factorization, rows::Int)
    factors = factorization.factors
    adjoint_rows = zeros(eltype(factors), size(factors, 2), rows)
    for row = 1:rows, column = row:size(factors, 2)
        adjoint_rows[column, row] = conj(factors[row, column])
    end
    return adjoint_rows
end

"""
    _exact_tail_ranks(factorizations, scale, allowance, cap; floor = 0.0, keep_one = false)
        -> (ranks, tail)

Test A's rule on a pivoted QR: the fewest rows, strongest first across sectors, whose exact
discarded tail `scale * sqrt(sum of the dropped rows' weights)` fits `allowance`, at most `cap` of
them, only rows whose pivot exceeds `floor`; `tail` is that discarded tail (rows below the floor
included). `keep_one` keeps at least the strongest row (a bond that must not close).
"""
function _exact_tail_ranks(
    factorizations,
    scale::Float64,
    allowance::Float64,
    cap::Int;
    floor::Float64 = 0.0,
    keep_one::Bool = false,
)
    row_weights = _row_weights(factorizations)
    # a zero scale discards everything at no cost
    scale > 0 || return (zeros(Int, length(row_weights)), 0.0)
    eligible = _eligible_rows(factorizations, floor)
    unit_counts = ones(length(row_weights))
    ranks = _tail_ranks(row_weights, unit_counts, eligible, allowance / scale, cap)
    if keep_one && sum(ranks) == 0 && cap > 0
        ranks = _tail_ranks(row_weights, unit_counts, eligible, 0.0, 1)
    end
    tail2 = sum(
        sum(reverse(weights[(rank+1):end]); init = 0.0) for
        (weights, rank) in zip(row_weights, ranks);
        init = 0.0,
    )
    return ranks, scale * sqrt(tail2)
end

# ── splits of one tensor ───────────────────────────────────────────────────────────────────

"Every nonzero pivot of every sector: the lossless split (the SVD's `cutoff = 0.0`)."
_lossless_ranks(factorizations) = _eligible_rows(factorizations, 0.0)

"""
    _qr_split(tensor, fl, tag; ranks = _lossless_ranks, pivoted = true, ref = nothing)
        -> (isometry, carried, kept, discarded) or nothing

`tensor ~ isometry * carried`, leg `fl` (the first or the last) against all the others: one
Householder QR per charge sector of the matricisation whose columns are leg `fl`
([`_sector_qr`](@ref)). `isometry` has `tensor`'s legs with `fl` replaced by the new leg `tag`,
built in `ref`'s arrow convention (default: leg `fl` itself), and is orthonormal over the others;
`carried = isometry' * tensor` over the others, legs `(new, fl)` when `fl` is the last leg and
`(fl, new)` when it is the first, so it plays the SVD's `S Vd` / `U S`. `ranks(factorizations)`
is how many leading columns each sector keeps (default every nonzero pivot: lossless). `kept` and
`discarded` are the squared weights of the kept and the dropped rows of the `R` factors -- exact,
since the dropped rows of an upper-triangular `R` hold the whole projection residual. `carry =
false` skips `carried` (`nothing`) for a caller that wants only the basis; `keep_leg` is
[`_qr_columns`](@ref)'s. `nothing` when no block is defined or nothing is kept.
"""
function _qr_split(
    tensor,
    fl::Int,
    tag::AbstractString;
    ranks = _lossless_ranks,
    pivoted::Bool = true,
    ref::Union{Nothing,TLIndex} = nothing,
    carry::Bool = true,
    keep_leg::Bool = false,
)
    _require_abelian_factorization()
    leg_count = length(Telum.inds(tensor))
    fl in (1, leg_count) || throw(
        ArgumentError("_qr_split splits off the first or the last leg, got $fl of $leg_count"),
    )
    sectors = _sector_qr(tensor, fl; pivoted = pivoted)
    sectors === nothing && return nothing
    factorizations = [sector.factorization for sector in sectors]
    kept_ranks = ranks(factorizations)
    leg_ref = ref === nothing ? Telum.inds(tensor)[fl] : ref
    isometry = _qr_columns(tensor, fl, leg_ref, tag, sectors, kept_ranks; keep_leg = keep_leg)
    isometry === nothing && return nothing
    others = Tuple(leg for leg = 1:leg_count if leg != fl)
    carried =
        !carry ? nothing :
        fl == leg_count ? TLArray(contract(isometry', others, tensor, others)) :
        TLArray(contract(tensor, others, isometry', others))
    row_weights = _row_weights(factorizations)
    kept = sum(
        sum(weights[1:rank]; init = 0.0) for (weights, rank) in zip(row_weights, kept_ranks);
        init = 0.0,
    )
    # the dropped rows summed directly, smallest first: `total - kept` cancels (`_tail_ranks`)
    discarded = sum(
        sum(reverse(weights[(rank+1):end]); init = 0.0) for
        (weights, rank) in zip(row_weights, kept_ranks);
        init = 0.0,
    )
    return (isometry = TLArray(isometry), carried = carried, kept = kept, discarded = discarded)
end

"""
    _qr_basis(tensor, fl, tag, ref, ranks) -> orthonormal basis or nothing

The kept columns of [`_qr_split`](@ref) alone: an orthonormal basis over every leg but `fl`, its new
leg `tag` in `ref`'s arrow convention (a frame's leg, so the basis direct-sums with the frame).
"""
function _qr_basis(tensor, fl::Int, tag::AbstractString, ref::TLIndex, ranks)
    split = _qr_split(tensor, fl, tag; ranks = ranks, ref = ref, carry = false)
    return split === nothing ? nothing : split.isometry
end

"""
    _isometry_split(tensor, fl, tags = nothing) -> (isometry, carried)

The exact split of a step's tensor into an isometry over every leg but `fl` and the factor it
carries on (`tensor = isometry * carried`): a lossless pivoted QR under `factorization = :rrqr`
([`_qr_split`](@ref)), the SVD with `cutoff = 0.0` otherwise (`fl` last: `U` and `S Vd`; `fl =
1`: `Vd` and `U S`). `tags` are the SVD's tag pair (`nothing`: Telum's defaults; the QR then tags
the new leg `"qrL"` / `"qrR"`): the isometry's new leg is `tags[1]` when it keeps the leading legs,
`tags[2]` when it keeps the trailing ones, as the SVD's `U` / `Vd`.
"""
function _isometry_split(tensor, fl::Int, tags = nothing)
    leg_count = length(Telum.inds(tensor))
    keeps_leading = fl == leg_count
    keeps_leading || fl == 1 || throw(
        ArgumentError("_isometry_split splits off the first or the last leg, got $fl"),
    )
    if _uses_rrqr()
        tag = tags === nothing ? (keeps_leading ? "qrL" : "qrR") : tags[keeps_leading ? 1 : 2]
        split = _qr_split(tensor, fl, tag)
        split === nothing &&
            throw(ArgumentError("_isometry_split: the tensor has no nonzero block"))
        return split.isometry, split.carried
    end
    legs = keeps_leading ? Tuple(1:(leg_count-1)) : (1,)
    res =
        tags === nothing ? svd(tensor, legs; cutoff = 0.0) :
        svd(tensor, legs, tags...; cutoff = 0.0)
    keeps_leading && return TLArray(res.U), TLArray(res.S * res.Vd)
    return TLArray(res.Vd), TLArray(res.U * res.S)
end
