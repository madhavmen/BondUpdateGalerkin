# The GP methods shared by the paper's soliton (Fig. 6) and vortex-shedding (Fig. 7) drivers (plan
# §2.1, §6.2, §6.3): parsing a method name, the QTT steppers, and the full-grid march. Expects
# benchmarks/QTTS/common.jl, records.jl and qtt_runner.jl to be loaded; the classical methods need
# paper/classical/gpe_classical.jl (FFTW from the stacked paper environment), which the driver
# includes only when one is requested.
#
# QTT methods (nominal orders; every one is MEASURED, §2.1):
#   bugP          `qtt_bug_step!(GPFlow)`: the nonlinear BUG step, the order's default root and stages
#   bugP_frozen   the same step on `frozen_flow(GPFlow, psi_n, t_n)`: H[psi_n, t_n] held through the step
#                 (§6.1 "compare a frozen-density ablation"; first order at best, as the suite's plane wave)
#   tdvp2_lagged  `qtt_tdvp2_step!`: the density held at t_n (ablation, order 1)
#   tdvp2_mid     exponential midpoint predictor-corrector with TDVP2 sub-steps (consistent, order 2)
#   tdvp2_cf3/4   commutator-free Magnus with TDVP2 sub-steps (consistent, orders 3 / 4)
#   split_tdvp    `qtt_split_tdvp_step!`: the split-dissipation TDVP control (§6.4)
# Classical (gpe_classical.jl): split_step, split_step4, cn_newton, cn_newton_dense, cn_newton_gmres.

"Full-grid method names (gpe_classical.jl)."
const CLASSICAL_METHOD_NAMES = ("split_step", "split_step4", "cn_newton", "cn_newton_dense", "cn_newton_gmres")

"`(method, nominal order)` of a QTT method name."
function parse_gpe_method(entry)
    startswith(entry, "bug") && endswith(entry, "_frozen") &&
        return ("bug_frozen", parse(Int, chopsuffix(entry, "_frozen")[4:end]))
    startswith(entry, "bug") && return ("bug", parse(Int, entry[4:end]))
    entry == "tdvp2_lagged" && return (entry, 1)
    entry == "tdvp2_mid" && return (entry, 2)
    entry in ("tdvp2_cf3", "tdvp2_cf4") && return (entry, parse(Int, entry[end:end]))
    entry == "split_tdvp" && return (entry, 2)
    entry in CLASSICAL_METHOD_NAMES && return (entry, entry == "split_step4" ? 4 : 2)
    error("unknown GP method $entry")
end

"""
    gpe_stepper(method, order, flow, model, settings) -> (psi, t, h) -> report

`settings`: `maxdim`, `tol_basis`, `tol_trunc`, `tol_stage`, `tdvp_trunc`, `tdvp_krylov`, and the BUG
ablation keywords `variant_keywords` (NamedTuple, default none).
"""
function gpe_stepper(method, order, flow, model, settings)
    variant = get(settings, :variant_keywords, NamedTuple())
    method == "bug" && return (psi, time, size) -> qtt_bug_step!(
        psi, flow, time, size; order = order, maxdim = settings.maxdim, tol_basis = settings.tol_basis,
        tol_trunc = settings.tol_trunc, tol_stage = settings.tol_stage, variant...,
    )
    method == "bug_frozen" && return (psi, time, size) -> qtt_bug_step!(
        psi, frozen_flow(flow, qtt_cores(psi), time), time, size; order = order, maxdim = settings.maxdim,
        tol_basis = settings.tol_basis, tol_trunc = settings.tol_trunc, tol_stage = settings.tol_stage, variant...,
    )
    method == "tdvp2_lagged" && return (psi, time, size) ->
        qtt_tdvp2_step!(psi, flow, time, size; maxdim = settings.maxdim, tol_trunc = settings.tdvp_trunc,
                        tol_krylov = settings.tdvp_krylov)
    method == "split_tdvp" && return (psi, time, size) ->
        qtt_split_tdvp_step!(psi, model, time, size; maxdim = settings.maxdim, tol_trunc = settings.tdvp_trunc)
    linear = tdvp2_linear_step(; maxdim = settings.maxdim, tol_trunc = settings.tdvp_trunc)
    method == "tdvp2_mid" && return (psi, time, size) -> exp_midpoint_step!(psi, flow, time, size; linear_step = linear)
    method in ("tdvp2_cf3", "tdvp2_cf4") &&
        return (psi, time, size) -> cf_magnus_step!(psi, flow, time, size; order = order, linear_step = linear)
    error("no QTT stepper for $method")
end

"""
    classical_march(method, model, start_field, step_size, observation_times, observe_field,
                    snapshots; after_step = nothing) -> NamedTuple

One full-grid arm: the integrator (`classical_integrator`), one untimed step on a copy (compilation),
then the timed march one step at a time (so `after_step(field, time)` can run between steps, untimed);
at every observation time `observe_field(field, time) -> (error, row)` writes a snapshot row.
"""
function classical_march(method, model, start_field, step_size, observation_times, observe_field, snapshots, run_id;
                         after_step = nothing)
    advance!, setup_seconds, memory = Base.invokelatest(classical_integrator, method, model)
    Base.invokelatest(advance!, copy(start_field), 0.0, step_size, 1)
    field, current, wall, error_max, error_final, counts = copy(start_field), 0.0, 0.0, 0.0, NaN, (newton = 0, solves = 0)
    final_time = maximum(observation_times)
    step_count = round(Int, final_time / step_size)
    for step = 1:step_count
        timed = @timed Base.invokelatest(advance!, field, current, step_size, 1)
        wall += timed.time
        counts = timed.value
        current = step * step_size
        all(isfinite, field) || error("nonfinite field at step $step")
        after_step === nothing || after_step(field, current)
        if any(time -> isapprox(time, current; atol = 1e-9), observation_times)
            error_now, observation = observe_field(field, current)
            error_max, error_final = max(error_max, error_now), error_now
            write_row(snapshots, merge(observation, Dict{Symbol,Any}(:run_id => run_id, :time => current)))
        end
    end
    return (wall = wall, setup = setup_seconds, memory = memory, error_max = error_max, error_final = error_final,
            newton = counts.newton, solves = counts.solves, n_steps = step_count)
end
