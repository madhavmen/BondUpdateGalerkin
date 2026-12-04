# Probe of the SU(2) norm collapse hypothesis (pzval 18422027): `_polar_frame` (Sweeps/frontier_sweeps.jl,
# used by the order-p closure, p >= 2, and taken under SU(2) because RRQR is abelian-only) sets the
# STORED reduced singular values of the SVD to 1. That is the polar factor only if a stored reduced
# element of the rank-2 S tensor equals the singular value. For a left isometry A (singular values all
# 1) the polar factor of 2A must be A itself; this prints, per symmetry and per spin sector, the stored
# S entries of svd(A) and of svd(2A), ||P||^2 against the state rank, and ||P - A||.
using BondUpdateGalerkin.BUG, BondUpdateGalerkin.QMB
using LinearAlgebra, Printf
import Telum
include(joinpath(@__DIR__, "heisenberg_references.jl"))
import BondUpdateGalerkin.BUG: _polar_frame

for symmetry in (:SU2, :U1)
    set_symmetry!(symmetry)
    couplings = heisenberg_couplings(8, "nn")
    psi, _ = cut_ground_state(couplings; tol_basis = 1e-8, tol_trunc = 1e-10, maxdim = 64, beta_max = 20.0)
    canonical!(psi, length(psi))                       # sites 1..L-1 left isometries (l, s, r)
    for site = 2:4
        isometry = psi[site]
        polar = _polar_frame(TLArray(2.0 * isometry), :left)
        rank_states = state_dim(isometry, 3)
        decomposition = Telum.svd(TLArray(2.0 * isometry), (1, 2), "probeA", "probeB"; cutoff = 0.0)
        stored = Float64[]
        for block in eachindex(decomposition.S.RMTs)
            decomposition.S.isdefined[block] || continue
            matrix_block = decomposition.S.RMTs[block]
            append!(stored, matrix_block isa Telum.DiagRMT ? real.(matrix_block.diag) : real.(vec(Matrix(matrix_block))))
        end
        difference2 = real(tensor_inner(polar, polar)) + real(tensor_inner(isometry, isometry)) - 2 * real(tensor_inner(isometry, polar))
        @printf("%s site %d: multiplets %d states %d | ||A||^2 = %.6f ||polar(2A)||^2 = %.6f ||polar(2A) - A|| = %.3e | stored S of svd(2A): %s | sectors %s\n",
                symmetry, site, leg_dim(isometry, 3), rank_states, real(tensor_inner(isometry, isometry)),
                real(tensor_inner(polar, polar)), sqrt(max(difference2, 0.0)), string(round.(stored; digits = 6)),
                string(Telum.spaces(isometry)[3]))
    end
end
println("PROBE-DONE")
