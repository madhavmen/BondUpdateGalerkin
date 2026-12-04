# The stepping loop shared by the paper's QTT drivers (GPE soliton, vortex shedding): one arm, i.e.
# one stepper at one step size, from a start QTT to the final time, with a step row after every step
# and an observation row (the driver's `observe`) at every observation time, plus the run summary
# for the §8 row. Expects records.jl and benchmarks/QTTS/common.jl (`report_field`, `step_evidence`)
# to be loaded.

using Printf

"Stored QTT coefficients `sum_j 2 chi_(j-1) chi_j` (§2.3)."
qtt_coefficients(psi) = sum(length, qtt_cores(psi))

const QTT_STEP_FIELDS = [
    :run_id, :step, :time, :wall, :bytes, :D_ret, :D_work, :frame_W, :frame_Z, :stored_coefficients,
    :discarded, :A_max_step, :applications, :converged, :newton, :gmres, :root_residual, :root_krylov,
    :dd_selected, :basis_stages, :t_setup, :t_basis, :t_cbe, :t_closure_measure, :t_closure_enrich,
    :t_closure_carry, :t_root, :t_trunc, :t_rho,
]

const TIMER_KEYS = (:t_setup, :t_basis, :t_cbe, :t_closure_measure, :t_closure_enrich, :t_closure_carry, :t_root, :t_trunc)

"""
    run_qtt_arm(tables, run_id, start_cores, stepper, step_size, final_time, observation_times,
                observe; is_bug, start_time = 0.0, timeout = Inf, divergence_norm = Inf) -> Dict

Advance `qtt_mps(start_cores)` with `stepper(psi, t, h) -> report` to `final_time`. After every step
a row goes to `tables.steps`; at every observation time `observe(psi, t)` returns `(error, row)`:
`row` goes to `tables.snapshots` (with `run_id` and `time` added) and `error` enters `error_final` /
`error_max` (the §2.2 trajectory error). `tables === nothing` runs two untimed steps (the warm-up).
A non-finite state, a norm above `divergence_norm` or the timeout raise, so `guarded` records them.
`after_step(psi, t)` (optional) runs after every step, untimed and before the observation (the
vortex driver's energy-balance quadrature).
"""
function run_qtt_arm(tables, run_id, start_cores, stepper, step_size, final_time, observation_times, observe;
                     is_bug::Bool, start_time::Real = 0.0, timeout::Real = Inf, divergence_norm::Real = Inf,
                     after_step = nothing)
    psi = qtt_mps(start_cores)
    step_count = round(Int, (final_time - start_time) / step_size)
    tables === nothing && (step_count = min(step_count, 2))
    summary = Dict{Symbol,Any}(
        :wall_seconds => 0.0, :max_retained_rank => maximum(bond_dims(psi)), :max_working_rank => 0,
        :max_backward_amplification => 1.0, :error_max => 0.0, :error_final => NaN,
        :max_stored_coefficients => qtt_coefficients(psi), :H1_calls => 0, :tolerance_met => true,
        :timers => Dict{Symbol,Float64}(), :n_steps => 0,
    )
    run_start = time()
    for step = 1:step_count
        current_time = start_time + (step - 1) * step_size
        timed = @timed stepper(psi, current_time, step_size)
        tables === nothing && continue
        report = timed.value
        state_norm = norm(psi)
        isfinite(state_norm) || error("nonfinite state at step $step")
        state_norm > divergence_norm && error("diverged: norm $(state_norm) at step $step")
        bonds = bond_dims(psi)
        frames = report_field(report, :frame_width, (0, 0))
        # BUG: the widest frame of the step; TDVP2: the two-site bound 2 chi_max (QTT site dimension 2)
        working = is_bug ? max(frames..., maximum(bonds)) : 2 * maximum(bonds)
        evidence = step_evidence(report)
        summary[:n_steps] = step
        summary[:wall_seconds] += timed.time
        summary[:max_retained_rank] = max(summary[:max_retained_rank], maximum(bonds))
        summary[:max_working_rank] = max(summary[:max_working_rank], working)
        summary[:max_stored_coefficients] = max(summary[:max_stored_coefficients], qtt_coefficients(psi))
        summary[:max_backward_amplification] = max(summary[:max_backward_amplification], report_field(report, :A_max, 1.0))
        summary[:H1_calls] += Int(report_field(report, :applications, 0))
        report_field(report, :converged, true) === false && (summary[:tolerance_met] = false)
        for key in TIMER_KEYS
            value = getproperty(evidence, key)
            isfinite(value) && (summary[:timers][key] = get(summary[:timers], key, 0.0) + value)
        end
        row = Dict{Symbol,Any}(
            :run_id => run_id, :step => step, :time => current_time + step_size, :wall => timed.time,
            :bytes => timed.bytes, :D_ret => maximum(bonds), :D_work => working, :frame_W => frames[1],
            :frame_Z => frames[2], :stored_coefficients => qtt_coefficients(psi),
            :discarded => report_field(report, :discarded), :A_max_step => report_field(report, :A_max),
            :applications => report_field(report, :applications), :converged => report_field(report, :converged, ""),
            :newton => report_field(report, :newton, ""), :gmres => report_field(report, :gmres, ""),
            :t_rho => report_field(report, :t_rho),
        )
        for key in (:root_residual, :root_krylov, :dd_selected, :basis_stages, TIMER_KEYS...)
            row[key] = getproperty(evidence, key)
        end
        write_row(tables.steps, row)
        physical_time = current_time + step_size
        after_step === nothing || after_step(psi, physical_time)
        if any(time -> isapprox(time, physical_time; atol = 1e-9), observation_times) || step == step_count
            error_now, observation = observe(psi, physical_time)
            summary[:error_max] = max(summary[:error_max], error_now)
            summary[:error_final] = error_now
            write_row(tables.snapshots, merge(observation, Dict{Symbol,Any}(:run_id => run_id, :time => physical_time)))
            @printf("RUN %s t=%.4g err=%.3e chi=%d work=%d A=%.3g wall=%.1fs\n", run_id, physical_time, error_now, maximum(bonds), working, summary[:max_backward_amplification], summary[:wall_seconds])
        end
        time() - run_start > timeout && error("timeout after $(round(time() - run_start)) s at step $step")
    end
    return summary
end

"Copy a run summary's measured fields into a §8 run row."
function summary_into_row!(row::AbstractDict, summary)
    summary === nothing && return row
    for key in (:error_final, :error_max, :max_retained_rank, :max_working_rank, :wall_seconds,
                :max_backward_amplification, :max_stored_coefficients, :H1_calls, :tolerance_met, :n_steps)
        row[key] = summary[key]
    end
    row[:timing_breakdown] = join(("$(key)=$(@sprintf("%.4g", value))" for (key, value) in sort!(collect(summary[:timers]); by = first)), ";")
    return row
end
