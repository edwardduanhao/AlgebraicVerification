module RuntimeMetrics

using HomotopyContinuation
using Random

export solve_and_measure, certify_and_measure, record_result!, endpoint_status

const HC = HomotopyContinuation
const PASSED = "endpoint_checks_passed"

empty_starts() = Vector{Vector{ComplexF64}}()
elapsed_seconds(start) = Float64(time_ns() - start) / 1.0e9

function metric_defaults!(record)
    for key in ("solve_wall_s", "certify_wall_s", "query_wall_s", "compile_s")
        get!(record, key, 0.0)
    end
    for key in (
        "certified_endpoints", "certified_distinct_endpoints",
        "certified_real_endpoints", "certified_nonreal_endpoints",
        "uncertified_endpoints", "unresolved_reality_endpoints",
        "distinct_certified", "distinct_real_certified", "distinct_nonreal_certified",
    )
        get!(record, key, 0)
    end
    get!(record, "distance_estimate", nothing)
    record
end

function check_failure!(record, status, phase, message)
    record["status"] = status
    record["error_phase"] = phase
    record["error_type"] = "NumericalCheckFailure"
    record["error_message"] = message
    record["distance_estimate"] = nothing
    record
end

function exception_failure!(record, err, phase)
    record["status"] = "$(phase)_error"
    record["error_phase"] = phase
    record["error_type"] = string(typeof(err))
    record["error_message"] = sprint(showerror, err)
    record["distance_estimate"] = nothing
    record
end

"""
    record_result!(record, result)

Record path costs and numerical endpoint counts. Finite distinct endpoints use
the solver's clustering; they are separate from both path multiplicities and
the certified distinct-root counts recorded after certification.
"""
function record_result!(record::AbstractDict, result)
    paths = HC.path_results(result)
    finite_paths = HC.results(
        result; only_nonsingular=false, only_finite=true, multiple_results=true,
    )
    record["paths_tracked"] = HC.ntracked(result)
    record["stored_path_results"] = length(paths)
    record["finite_endpoint_paths"] = length(finite_paths)
    record["finite_distinct_endpoints"] = length(HC.solutions(
        result; only_nonsingular=false, only_finite=true, multiple_results=false,
    ))
    record["failed_paths"] = HC.nfailed(result)
    record["infinity_paths"] = HC.nat_infinity(result)
    record["excess_paths"] = HC.nexcess_solutions(result)
    record["singular_endpoint_paths"] = count(HC.is_singular, finite_paths)
    record["singular_distinct_endpoints"] = HC.nsingular(result)
    record["accepted_steps"] = sum(HC.accepted_steps, paths; init=0)
    record["rejected_steps"] = sum(HC.rejected_steps, paths; init=0)
    codes = Dict{String,Int}()
    for path in paths
        code = string(path.return_code)
        codes[code] = get(codes, code, 0) + 1
    end
    record["return_codes"] = codes
    record
end

"""
    endpoint_status(certificates; require_real=true, distinct_count=length(certificates))

Check recovered endpoints without making a completeness claim. A false
`is_real` flag does not establish nonreality: real queries require every
certificate to satisfy either `is_real` or `is_complex`. Complex base queries
skip only the reality checks and the requirement of at least one real root.
"""
function endpoint_status(certs::AbstractVector;
    require_real::Bool=true, distinct_count::Integer=length(certs),
)
    isempty(certs) && return "no_finite_endpoints"
    all(HC.is_certified, certs) || return "endpoint_certification_failed"
    distinct_count == length(certs) || return "duplicate_certified_endpoints"
    if require_real
        all(c -> HC.is_real(c) || HC.is_complex(c), certs) ||
            return "endpoint_reality_unresolved"
        any(HC.is_real, certs) || return "no_certified_real_endpoints"
    end
    PASSED
end

function endpoint_status(certification::HC.CertificationResult; require_real::Bool=true)
    endpoint_status(
        HC.certificates(certification);
        require_real=require_real,
        distinct_count=HC.ndistinct_certified(certification),
    )
end

function record_certification!(record, certification)
    certs = HC.certificates(certification)
    record["certified_endpoints"] = HC.ncertified(certification)
    record["certified_distinct_endpoints"] = HC.ndistinct_certified(certification)
    record["certified_real_endpoints"] = HC.nreal_certified(certification)
    record["certified_nonreal_endpoints"] = HC.ncomplex_certified(certification)
    record["uncertified_endpoints"] = count(c -> !HC.is_certified(c), certs)
    record["unresolved_reality_endpoints"] = count(
        c -> HC.is_certified(c) && !HC.is_real(c) && !HC.is_complex(c), certs,
    )
    record["distinct_certified"] = HC.ndistinct_certified(certification)
    record["distinct_real_certified"] = HC.ndistinct_real_certified(certification)
    record["distinct_nonreal_certified"] = HC.ndistinct_complex_certified(certification)
    record
end

"""
    certify_and_measure(F, result, target_parameters; record=Dict(), require_real=true)

Validate all recovered finite endpoints, including singular candidates. Return
`(record, roots)`, where `roots` contains distinct certified complex root
approximations only when the endpoint checks pass. For a real distance query,
the last `size(F, 2)-1` target parameters must be its input coordinates; the
last root coordinate is the multiplier. Distances are numerical estimates.
"""
function certify_and_measure(F, result, target_parameters;
    record=Dict{String,Any}(), require_real::Bool=true,
)
    metric_defaults!(record)
    started = time_ns()
    phase = "result_metrics"
    phase_started = started
    try
        record_result!(record, result)
        if record["failed_paths"] > 0
            check_failure!(
                record, "tracking_failed", "tracking",
                "$(record["failed_paths"]) unresolved homotopy paths; distance is unknown.",
            )
            record["query_wall_s"] = elapsed_seconds(started)
            return record, empty_starts()
        end

        candidates = HC.solutions(result; only_nonsingular=false)
        phase = "certification"
        phase_started = time_ns()
        timed_certification = @timed HC.certify(
            F, candidates, target_parameters; show_progress=false, threading=false,
        )
        record["certify_wall_s"] = timed_certification.time
        record["compile_s"] += timed_certification.compile_time
        certification = timed_certification.value
        phase = "endpoint_checks"
        phase_started = time_ns()
        record_certification!(record, certification)
        status = endpoint_status(certification; require_real=require_real)
        record["status"] = status
        if status != PASSED
            check_failure!(record, status, "endpoint_checks", status)
            record["query_wall_s"] = elapsed_seconds(started)
            return record, empty_starts()
        end

        certs = HC.distinct_certificates(certification)
        roots = [ComplexF64.(HC.solution_approximation(c)) for c in certs]
        all(root -> all(isfinite, root), roots) || throw(ArgumentError(
            "A certified root has a nonfinite numerical approximation.",
        ))
        if require_real
            phase = "distance"
            phase_started = time_ns()
            all(isreal, target_parameters) || throw(ArgumentError(
                "A real distance query requires real model and input parameters.",
            ))
            n = size(F, 2) - 1
            n > 0 && length(target_parameters) >= n || throw(ArgumentError(
                "Target parameters must end with the n input coordinates.",
            ))
            input = real.(target_parameters[end-n+1:end])
            distances = [
                sqrt(sum(abs2(real(root[i]) - input[i]) for i in 1:n))
                for (root, cert) in zip(roots, certs) if HC.is_real(cert)
            ]
            distance = minimum(distances)
            isfinite(distance) || throw(ArgumentError("No finite numerical distance found."))
            record["distance_estimate"] = distance
        end
        record["query_wall_s"] = elapsed_seconds(started)
        return record, roots
    catch err
        err isa InterruptException && rethrow()
        if phase == "certification"
            record["certify_wall_s"] = elapsed_seconds(phase_started)
        end
        exception_failure!(record, err, phase)
        record["query_wall_s"] = elapsed_seconds(started)
        return record, empty_starts()
    end
end

"""
    solve_and_measure(F, starts, p_start, p_target; solver_seed, solver=nothing,
                      record=Dict(), require_real=true)

Measure a parameter-homotopy query and endpoint validation using one thread.
Every supplied start branch must be tracked to a distinct finite certified
endpoint. This checks the supplied branches; it does not establish completeness
of the start set or compare against a known ED degree.
If `solver` is supplied, update its parameter values and reuse its allocated
tracking machinery. The constructor is outside this timing. The requested
`solver_seed` reseeds the query RNG; `record["solver_seed"]` retains the
prepared solver's actual constructor/result seed.
"""
function solve_and_measure(F, starts, p_start, p_target;
    solver_seed, solver=nothing, record=Dict{String,Any}(), require_real::Bool=true,
)
    metric_defaults!(record)
    started = time_ns()
    phase = "setup"
    phase_started = started
    try
        expected = length(starts)
        record["expected_start_roots"] = expected
        record["query_rng_seed"] = Int(UInt32(solver_seed))
        record["prepared_solver_reused"] = !isnothing(solver)
        record["solver_seed"] = isnothing(solver) ? Int(UInt32(solver_seed)) :
            (isnothing(solver.seed) ? nothing : Int(solver.seed))
        if expected == 0
            check_failure!(record, "no_start_solutions", "setup", "The start set is empty.")
            record["query_wall_s"] = elapsed_seconds(started)
            return record, empty_starts()
        end
        phase = "solve"
        phase_started = time_ns()
        timed_solve = @timed if isnothing(solver)
            HC.solve(
                F, starts;
                start_parameters=p_start, target_parameters=p_target,
                seed=UInt32(solver_seed), threading=false,
                show_progress=false, catch_interrupt=false,
            )
        else
            expected_parameters = length(HC.parameters(F))
            length(p_start) == length(p_target) == expected_parameters ||
                throw(ArgumentError("Parameter vectors must match the prepared system."))
            Random.seed!(UInt32(solver_seed))
            HC.parameters!(solver, p_start, p_target)
            HC.solve(solver, starts; threading=false,
                show_progress=false, catch_interrupt=false)
        end
        record["solve_wall_s"] = timed_solve.time
        record["compile_s"] = timed_solve.compile_time
        result = timed_solve.value
        phase = "result_metrics"
        phase_started = time_ns()
        record_result!(record, result)
        if record["failed_paths"] > 0
            check_failure!(
                record, "tracking_failed", "tracking",
                "$(record["failed_paths"]) unresolved homotopy paths; distance is unknown.",
            )
            record["query_wall_s"] = elapsed_seconds(started)
            return record, empty_starts()
        end
        if record["paths_tracked"] != expected ||
           record["finite_endpoint_paths"] != expected ||
           record["finite_distinct_endpoints"] != expected
            check_failure!(
                record, "start_branch_count_mismatch", "tracking",
                "Every supplied start branch must reach a distinct finite endpoint.",
            )
            record["query_wall_s"] = elapsed_seconds(started)
            return record, empty_starts()
        end

        record, roots = certify_and_measure(
            F, result, p_target; record=record, require_real=require_real,
        )
        if record["status"] == PASSED && length(roots) != expected
            check_failure!(
                record, "start_branch_count_mismatch", "endpoint_checks",
                "The certified distinct-root count differs from the supplied start count.",
            )
            roots = empty_starts()
        end
        record["query_wall_s"] = elapsed_seconds(started)
        return record, roots
    catch err
        err isa InterruptException && rethrow()
        if phase == "solve"
            record["solve_wall_s"] = elapsed_seconds(phase_started)
        end
        exception_failure!(record, err, phase)
        record["query_wall_s"] = elapsed_seconds(started)
        return record, empty_starts()
    end
end

end # module RuntimeMetrics
