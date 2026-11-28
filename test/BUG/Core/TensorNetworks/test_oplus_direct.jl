# Telum's vector direct sum (`oplus(blocks, legs)`), as the ranked local Krylov stage uses it
# (`_append_ranked` stacks one block per Krylov direction along the frame leg). Without stored
# w-matrices (abelian charges, no symmetry; checked at U(1) and none) it fills one block per output sector
# (`_materialize_vector_oplus_direct`); the general path pads each summand to the full output and adds
# (`_materialize_vector_oplus_padded`). The direct fill must give the padded sum exactly:
#   - blocks of different widths and different sector sets on the summed leg (truncated SVDs of
#     random tensors in one frame's fused space), and a two-block sum (the frame growth);
#   - the same tensor, entry for entry (zero difference), and the same leg spaces;
#   - the public `oplus` takes the direct path.
# Seconds.

using Test, LinearAlgebra, Random, Telum
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB
import BondUpdateGalerkin.BUG: _randomize_like

"Spaces of every leg, as sorted (sector, dimension) lists, so sector order does not matter."
sorted_spaces(tensor) = [sort(collect(Telum.spaces(tensor)[leg]); by = string) for leg = 1:3]

@testset "vector oplus: the direct fill equals the padded sum (symmetry $symmetry)" for symmetry in
                                                                                       (:U1, :none)
    set_symmetry!(symmetry)
    clear_fusion_cache!()
    chain_length = 6
    state = neel_state(chain_length)
    hamiltonian = xxz_mpo(chain_length; J = 1.0, delta = 0.0)
    for _ = 1:2
        cbe_bug_step!(state, hamiltonian, ComplexF64(-0.1im); work_ceiling_rule = :maxdim)
    end
    canonical!(state, 3)
    frame = bond_frame(state, 3).U0
    fused = fusion_basis(frame, 1, 2; tag = "cbeG")
    # blocks of widths 1..5 on leg 3, each its own truncated SVD: different sector sets there
    blocks = map(enumerate((1, 3, 2, 5, 4))) do (seed, width)
        random_tensor = _randomize_like(fused, MersenneTwister(seed))
        TLArray(svd(random_tensor, (1, 2), "oplusL", "oplusR"; Nkeep = width).U)
    end
    @test length(unique(Set(first.(Telum.spaces(block)[3])) for block in blocks)) > 1 ||
          symmetry === :none                                  # fixture guard: sector sets differ
    for summands in (blocks, blocks[1:2])
        direct = Telum._materialize_vector_oplus_direct(summands, (3,))
        padded = Telum._materialize_vector_oplus_padded(summands, (3,))
        @test norm(TLArray(direct - padded)) == 0
        @test sorted_spaces(direct) == sorted_spaces(padded)
        @test leg_dim(direct, 3) == sum(leg_dim(block, 3) for block in summands)
        @test norm(TLArray(TLArray(oplus(summands, (3,))) - padded)) == 0
    end
end
set_symmetry!(:U1)                           # the mode is global: leave the suite's default
