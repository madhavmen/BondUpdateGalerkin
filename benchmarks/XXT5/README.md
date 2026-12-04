# XX T = 5 study (archived results)

The saved results of the U(1) XX factorial study (`results/dw_L64`, `results/dw_branch_claims`)
and their analyses (`analyze_large_rsvd_audit.py`, `analyze_rsvd_krylov_factorial.py`, which read
the saved CSVs only).

The Julia drivers (`xx_large_rsvd_audit.jl`, `xx_policy_specs.jl`, `xx_T5_matched_work.jl`,
`xx_ranked_cbe_lanczos.jl`, `xx_coupled_closure_strict.jl`, `xx_split_frame_root_caps.jl`) ran
arms that used options removed on 2026-12-04 (`:rank_tail`, `:rank_fast`, `acceptance_factor`,
`batch_blocks`, `cap_selection`, the in-chain Krylov CBE, `cbe_bug_coupled_step`, and the former
exact-depth `krylov_fixed_depth`), so they were removed with them. To reproduce a result, check
out commit `e512b00` and run the driver named in the result's README there.
