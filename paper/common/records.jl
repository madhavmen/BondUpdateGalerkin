# The raw-data layer of the paper campaign (BUG_benchmark_and_figure_plan.md §2.3 and §8): one
# run-level row per configuration in `runs.csv`, and per-step / per-snapshot rows keyed by `run_id`
# in tables each driver declares. Every table is plain CSV with a fixed header, so the plotting
# scripts in `paper/analysis/` read every model the same way. Nothing here depends on the model.

using Printf, Dates, LinearAlgebra

"""
The run-level schema of §8, in the plan's order, followed by the provenance and the
representation-aware storage columns this campaign adds (`delta`, `error_metric`,
`max_stored_coefficients`, `host`, `cpu`, `julia`, `blas_threads`). A driver leaves a field it
does not measure empty; an empty field is "not measured", never zero.
"""
const RUN_FIELDS = [
    :run_id, :model, :commit, :method, :order, :root_method, :symmetry, :N_x, :N_y, :chain_N,
    :T, :h, :nu, :gamma, :g, :mu, :initial_state_id, :seed, :basis_tol, :trunc_tol, :root_tol,
    :density_tol, :stage_tol, :closure_checks, :expansion_mode, :sketch_width, :krylov_rank_tol,
    :workcap, :maxdim, :threads, :reference_id, :reference_error_estimate, :completed,
    :tolerance_met, :failure_reason, :error_final, :error_max, :state_norm_drift,
    :energy_balance_error, :max_retained_rank, :max_working_rank, :max_mpo_rank,
    :max_density_rank, :peak_memory_bytes, :H1_calls, :H2_calls, :probe_columns, :H0_calls,
    :n_steps, :max_backward_amplification, :setup_seconds, :wall_seconds, :timing_breakdown,
    :delta, :error_metric, :max_stored_coefficients, :host, :cpu, :julia, :blas_threads,
]

"""
A CSV file with a fixed header, opened for appending (the header is written once).

The header logic lives in the INNER constructor: an outer `CsvTable(::AbstractString, ...)` is less
specific than the default `CsvTable(::String, ::Vector{Symbol})`, so a `String` path skipped it and
every table up to 12-01 was written without its header line (restored by
`analysis/repair_headers.py` from the drivers' field lists).
"""
struct CsvTable
    path::String
    header::Vector{Symbol}
    function CsvTable(path::AbstractString, header::Vector{Symbol})
        mkpath(dirname(path))
        if !isfile(path) || filesize(path) == 0
            open(io -> println(io, join(string.(header), ",")), path, "w")
        else
            existing = Symbol.(split(strip(readline(path)), ","))
            existing == header || error("$path has another header; write to a fresh directory")
        end
        return new(String(path), header)
    end
end

"One CSV cell: floats in full precision, separators inside a value replaced by `;`."
csv_cell(value::Nothing) = ""
csv_cell(value::Missing) = ""
csv_cell(value::AbstractFloat) = isnan(value) ? "" : (isfinite(value) ? @sprintf("%.10e", value) : string(value))
csv_cell(value::AbstractVector) = join(csv_cell.(value), ";")
csv_cell(value) = replace(string(value), ',' => ';', '\n' => ' ')

"Append one row; `fields` maps column names to values, absent columns are left empty."
function write_row(table::CsvTable, fields::AbstractDict{Symbol})
    unknown = setdiff(keys(fields), table.header)
    isempty(unknown) || error("columns $(collect(unknown)) are not in $(table.path)")
    open(table.path, "a") do io
        println(io, join((csv_cell(get(fields, column, nothing)) for column in table.header), ","))
    end
    return nothing
end
write_row(table::CsvTable, fields::NamedTuple) = write_row(table, Dict(pairs(fields)))

"The run table of an output directory (`runs.csv`, §8 schema)."
run_table(output_dir::AbstractString) = CsvTable(joinpath(output_dir, "runs.csv"), RUN_FIELDS)

"""
The commit the job runs: `PAPER_COMMIT` (set by the job script from the staged tree's
`commit.txt`), else `git rev-parse` in the repository, else "unknown". A result whose commit is
unknown is flagged as such, not guessed.
"""
function campaign_commit()
    haskey(ENV, "PAPER_COMMIT") && return ENV["PAPER_COMMIT"]
    repository = normpath(joinpath(@__DIR__, "..", ".."))
    try
        return strip(read(`git -C $repository rev-parse --short HEAD`, String))
    catch
        return "unknown"
    end
end

"The CPU model of the node (first `model name` of /proc/cpuinfo; `Sys.cpu_info` elsewhere)."
function cpu_model()
    if isfile("/proc/cpuinfo")
        for line in eachline("/proc/cpuinfo")
            startswith(line, "model name") && return strip(split(line, ":"; limit = 2)[2])
        end
    end
    return Sys.cpu_info()[1].model
end

"The provenance columns every run row carries (hardware, threads, BLAS threads, Julia)."
provenance() = Dict{Symbol,Any}(
    :commit => campaign_commit(),
    :threads => Threads.nthreads(),
    :blas_threads => BLAS.get_num_threads(),
    :host => gethostname(),
    :cpu => cpu_model(),
    :julia => string(VERSION),
)

"""
A run identifier unique within a campaign: the model, method, order, step, the remaining
configuration hashed, and the seed. Stable across reruns of the same configuration.
"""
function run_identifier(model, method, order, step_size, configuration, seed)
    digest = string(hash(configuration), base = 16)
    # the order only where it names the method (bugP); tdvp2 carries its own
    label = method == "bug" ? "bug$order" : method
    return @sprintf("%s_%s_h%g_%s_s%d", model, label, step_size, last(digest, 8), seed)
end

"""
    write_metadata(output_dir, settings)

The job-level record next to the tables: commit, hardware, threads, start time and the driver's
settings (key = value lines), so a table is never separated from how it was made.
"""
function write_metadata(output_dir::AbstractString, settings::AbstractDict)
    mkpath(output_dir)
    open(joinpath(output_dir, "metadata.txt"), "a") do io
        println(io, "# ", Dates.format(now(), "yyyy-mm-ddTHH:MM:SS"))
        for (key, value) in sort!(collect(provenance()); by = first)
            println(io, key, " = ", value)
        end
        for (key, value) in sort!(collect(settings); by = first ∘ string)
            println(io, key, " = ", value)
        end
    end
    return nothing
end

"""
`(value, failure)` of a run: `failure` is "" for a completed run, otherwise the reason
(`nonfinite`, `timeout`, or the exception's type and message), so a failed configuration is
recorded as a row with `completed = false`, never dropped (§2.3).
"""
function guarded(run::Function)
    try
        return (run(), "")
    catch error
        error isa InterruptException && rethrow()
        message = sprint(showerror, error)
        return (nothing, first(replace(message, '\n' => ' '), 300))
    end
end

"""
Phase-insensitive error `min_phi ||a - exp(i phi) b||` from the norms and the overlap. It cancels:
its floor is ~sqrt(eps) ~ 1e-8 relative, so errors are summed from amplitude differences where the
amplitudes exist (`state_errors`); this form is a cross-check only.
"""
phase_free_distance(norm2_a::Real, norm2_b::Real, overlap_ab::Number) =
    sqrt(max(norm2_a + norm2_b - 2 * abs(overlap_ab), 0.0))

"""
Observed order for every step `h` whose exact half `h/2` was also run, `log(E(h)/E(h/2)) / log(2)`
(§2.2), largest `h` first; steps without a half are skipped.
"""
function observed_orders(steps::AbstractVector{<:Real}, errors::AbstractVector{<:Real})
    result = Tuple{Float64,Float64,Float64}[]
    for index in sortperm(steps; rev = true)
        half = findfirst(other -> isapprox(other, steps[index] / 2; rtol = 1e-9), steps)
        half === nothing && continue
        push!(result, (steps[index], steps[half], log(errors[index] / errors[half]) / log(2)))
    end
    return result
end
