# Repeated-query numerical distance computation for the manuscript runtime table.
# Run from the repository root:
# julia --project=. --startup-file=no --threads=1 benchmark/runtime_comparison.jl

const PROCESS_STARTED_NS = time_ns()
using HomotopyContinuation
using LinearAlgebra
using Random
using JSON3
using SHA
import DynamicPolynomials as DP

include("runtime_systems.jl")
include("runtime_metrics.jl")
using .RuntimeSystems
using .RuntimeMetrics

const ARCHITECTURES = [
    (key="3_2", widths=[3, 2], reference_ed=333, reference_basis="manuscript Table 1 numerical count"),
    (key="2_3", widths=[2, 3], reference_ed=81, reference_basis="manuscript Table 1 numerical count"),
    (key="3_1", widths=[3, 1], reference_ed=63, reference_basis="manuscript bottleneck formula"),
    (key="2_2", widths=[2, 2], reference_ed=81, reference_basis="wide degree-nine formula in effective dimension two"),
    (key="3_3", widths=[3, 3], reference_ed=657, reference_basis="wide formula, Proposition 3.8"),
    (key="4_3", widths=[4, 3], reference_ed=657, reference_basis="wide formula, Proposition 3.8"),
]
const PASSED = "endpoint_checks_passed"

elapsed(start) = (time_ns() - start) / 1e9
complex_rows(v) = [[real(z), imag(z)] for z in v]
function save_json(path, object)
    open(path, "w") do io
        JSON3.write(io, object)
        println(io)
    end
end
function append_record(io, record)
    JSON3.write(io, record)
    println(io)
    flush(io)
end

function settings(args)
    options = Dict("models"=>"5", "queries"=>"20", "seed"=>"20261101",
        "output"=>joinpath(@__DIR__, "results", "runtime_comparison"),
        "diagnostic"=>"false", "architectures"=>"all")
    for arg in args
        startswith(arg, "--") && occursin('=', arg) ||
            error("Use --models=N --queries=N --seed=N --output=PATH --diagnostic=true|false --architectures=all|3_2,2_3,...")
        key, value = split(arg[3:end], '='; limit=2)
        haskey(options, key) || error("Unknown option: $key")
        options[key] = value
    end
    models, queries, seed = parse.(Int, [options["models"], options["queries"], options["seed"]])
    models > 0 && queries > 0 || error("models and queries must be positive")
    keys = options["architectures"] == "all" ? [a.key for a in ARCHITECTURES] :
        split(options["architectures"], ',')
    length(unique(keys)) == length(keys) || error("Duplicate architecture selection")
    arch_indices = Int[]
    for key in keys
        index = findfirst(a -> a.key == key, ARCHITECTURES)
        isnothing(index) && error("Unknown architecture: $key")
        push!(arch_indices, index)
    end
    isempty(arch_indices) && error("Select at least one architecture")
    return (models=models, queries=queries, seed=seed, output=abspath(options["output"]),
        diagnostic=parse(Bool, options["diagnostic"]), arch_indices=arch_indices)
end

function expanded_boundary(family, theta)
    h1, h2 = family.widths
    offset = 0
    take(n) = begin
        data = theta[offset+1:offset+n]
        offset += n
        data
    end
    W1 = reshape(take(3h1), h1, 3)
    b1 = take(h1)
    W2 = reshape(take(h1*h2), h2, h1)
    b2 = take(h2)
    a = take(h2)
    beta = only(take(1))
    DP.@polyvar x[1:3] lambda
    g = sum(a .* ((W2 * ((W1 * x + b1).^3) + b2).^3)) + beta
    g, x, lambda
end

"""Diagnostic only: expanded Float64 coefficients and a fresh polyhedral start."""
function generic_diagnostic(family, theta, xi, solver_seed, record)
    started = time_ns()
    try
        g, x, lambda = expanded_boundary(family, theta)
        F = System(DP.differentiate(sum((x .- xi).^2) + lambda*g, [x;lambda]);
            variables=[x;lambda])
        timed = @timed solve(F; seed=UInt32(solver_seed), threading=false,
            show_progress=false, catch_interrupt=false)
        R = timed.value
        record["solve_wall_s"] = timed.time
        record["compile_s"] = timed.compile_time
        record_result!(record, R)
        candidates = solutions(R; only_nonsingular=false)
        cert = @timed certify(F, candidates; show_progress=false, threading=false)
        record["certify_wall_s"] = cert.time
        record["compile_s"] += cert.compile_time
        RuntimeMetrics.record_certification!(record, cert.value)
        record["status"] = nfailed(R)>0 ? "tracking_failed" : endpoint_status(cert.value)
        record["reference_count_match"] = record["finite_distinct_endpoints"] == record["reference_ed"]
    catch err
        err isa InterruptException && rethrow()
        record["status"] = "diagnostic_error"
        record["error_message"] = sprint(showerror, err)
    end
    record["query_wall_s"] = elapsed(started)
    record
end

function run_study(args=ARGS)
    config = settings(args)
    BLAS.set_num_threads(1)
    Threads.nthreads() == 1 || error("Run with --threads=1 for this comparison")
    mkpath(config.output)
    any(isfile(joinpath(config.output, file)) for file in ("metadata.json", "records.jsonl")) &&
        error("Output already contains results; choose another --output directory")
    query_rng = MersenneTwister(config.seed + 1)
    inputs = [2 .* rand(query_rng, 3) .- 1 for _ in 1:config.queries]
    base_input = ComplexF64[0.137+0.4im, -0.271+0.6im, 0.419-0.3im]
    warmup_input = [0.371, -0.113, 0.257]
    metadata = Dict{String,Any}(
        "schema_version"=>2, "timing_protocol"=>"reused_solver",
        "n_models"=>config.models, "n_queries"=>config.queries,
        "model_ids"=>collect(1:config.models), "model_seed_base"=>config.seed,
        "query_seed"=>config.seed+1, "query_inputs"=>inputs,
        "complex_base_input"=>complex_rows(base_input), "warmup_input"=>warmup_input,
        "architectures"=>[Dict("key"=>ARCHITECTURES[i].key,"widths"=>ARCHITECTURES[i].widths,
            "reference_ed"=>ARCHITECTURES[i].reference_ed,
            "reference_basis"=>ARCHITECTURES[i].reference_basis) for i in config.arch_indices],
        "architecture_seed_indices"=>Dict(ARCHITECTURES[i].key=>i for i in config.arch_indices),
        "architecture_order"=>"rotate selected architectures by model replicate; reverse even replicates",
        "julia_version"=>string(VERSION), "homotopycontinuation_version"=>string(pkgversion(HomotopyContinuation)),
        "julia_threads"=>Threads.nthreads(), "blas_threads"=>BLAS.get_num_threads(),
        "cpu_model"=>Sys.cpu_info()[1].model, "machine"=>Sys.MACHINE,
        "manifest_sha256"=>bytes2hex(sha256(read(joinpath(@__DIR__, "..", "Manifest.toml")))),
        "code_sha256"=>Dict(name=>bytes2hex(sha256(read(joinpath(@__DIR__,name)))) for name in
            ("runtime_comparison.jl","runtime_systems.jl","runtime_metrics.jl","summarize_runtime.py")),
        "startup_loading_wall_s"=>elapsed(PROCESS_STARTED_NS),
        "solver"=>"joint-parameter monodromy, model transfer, then one prepared input-parameter solver reused per network",
        "query_timing_includes"=>"RNG reseeding, parameter updates, reused tracking, endpoint checks, certification, numerical distance",
        "query_timing_excludes"=>"architecture/model setup, model transfer, one-time solver construction, warmup, output writing",
        "query_seed_semantics"=>"query_rng_seed preserves the old per-query RNG seed; solver_seed is the prepared solver constructor/result seed",
        "precision"=>"Float64 parameters; package automatic extended-precision tracking and interval endpoint certification",
        "monodromy"=>Dict("max_loops_no_progress"=>8,"timeout_s"=>300,"trace_test"=>false,"target_count_stop"=>false),
        "initialization"=>"W_ij ~ N(0,1/fan_in), biases ~ N(0,0.25^2), fixed cubic activations; no training",
        "scope"=>"Numerical validation of transported base branches; base-fiber completeness and rigorous distance bounds are not certified.",
        "default_diagnostic"=>config.diagnostic,
    )
    save_json(joinpath(config.output, "metadata.json"), metadata)
    families = Dict{String,Any}()
    base_roots = Dict{String,Any}()
    base_parameters = Dict{String,Any}()
    family_stats = Dict{String,Any}()
    model_metadata = Dict{String,Any}()
    open(joinpath(config.output, "records.jsonl"), "w") do log
        for arch_index in config.arch_indices
            arch = ARCHITECTURES[arch_index]
            started = time_ns()
            built = @timed build_family(arch.widths)
            family = built.value
            seeded = @timed seed_pair(family, config.seed + 100arch_index)
            pair = seeded.value
            println("FAMILY_START ", arch.key); flush(stdout)
            try
                mono = @timed monodromy_solve(family.system, [pair.z], pair.p;
                    seed=UInt32(config.seed+200arch_index), threading=false, show_progress=false,
                    trace_test=false, max_loops_no_progress=8, timeout=300.0)
                M = mono.value
                certified = @timed certify(family.system, solutions(M), parameters(M);
                    threading=false, show_progress=false)
                C = certified.value
                status = endpoint_status(C; require_real=false)
                roots = [ComplexF64.(solution_approximation(c)) for c in distinct_certificates(C) if is_certified(c)]
                stats = Dict{String,Any}(
                    "wall_s"=>elapsed(started),
                    "compile_s"=>sum(t.compile_time for t in (built,seeded,mono,certified)),
                    "build_wall_s"=>built.time, "monodromy_wall_s"=>mono.time,
                    "certification_wall_s"=>certified.time,
                    "solutions"=>nsolutions(M), "certified_solutions"=>length(roots),
                    "returncode"=>string(M.returncode), "status"=>status,
                    "reference_count_match"=>length(roots)==arch.reference_ed,
                    "tracked_loops"=>M.statistics.tracked_loops[],
                    "tracking_failures"=>M.statistics.tracking_failures[],
                    "seed"=>pair.metadata,
                )
                family_stats[arch.key] = stats
                if status == PASSED
                    families[arch.key] = family
                    base_roots[arch.key] = roots
                    base_parameters[arch.key] = parameters(M)
                end
                save_json(joinpath(config.output, "family_$(arch.key)_roots.json"),
                    Dict("parameters"=>complex_rows(parameters(M)), "roots"=>complex_rows.(roots)))
                println("FAMILY_DONE ", arch.key, " count=", length(roots), " status=", status,
                    " time=", round(stats["wall_s"],digits=3)); flush(stdout)
            catch err
                err isa InterruptException && rethrow()
                family_stats[arch.key] = Dict("wall_s"=>elapsed(started),"status"=>"family_init_error",
                    "error_message"=>sprint(showerror,err))
                println("FAMILY_FAILED ", arch.key, " ", sprint(showerror,err)); flush(stdout)
            end
            save_json(joinpath(config.output, "family_initialization.json"), family_stats)
        end

        for model_id in 1:config.models
            # Vary order while preserving each architecture's original seed index.
            order = circshift(config.arch_indices, 1-model_id)
            iseven(model_id) && reverse!(order)
            for arch_index in order
                arch = ARCHITECTURES[arch_index]
                haskey(families, arch.key) || continue
                family = families[arch.key]
                model_seed = config.seed + 1000arch_index + model_id
                model_timing = @timed sample_model(family, model_seed)
                model = model_timing.value
                model_metadata["$(arch.key)_$(model_id)"] = merge(model.metadata,
                    Dict("build_wall_s"=>model_timing.time,"build_compile_s"=>model_timing.compile_time))
                save_json(joinpath(config.output, "models.json"), model_metadata)
                p_base = [model.theta; base_input]
                record = Dict{String,Any}("kind"=>"model_init", "architecture"=>arch.key,
                    "model_id"=>model_id,"reference_ed"=>arch.reference_ed,"model_seed"=>model_seed)
                record, starts = solve_and_measure(family.system, base_roots[arch.key],
                    base_parameters[arch.key], p_base;
                    solver_seed=config.seed+3000arch_index+model_id, record=record, require_real=false)
                record["reference_count_match"] = get(record,"finite_distinct_endpoints",0)==arch.reference_ed
                append_record(log,record)
                println("MODEL_BASE ",arch.key," model=",model_id," status=",record["status"]); flush(stdout)
                record["status"] == PASSED || continue

                reuse_id = "$(arch.key)_$(model_id)"
                prepared_seed = config.seed + 4000 + model_id
                preparation = Dict{String,Any}("kind"=>"model_solver_prepare",
                    "architecture"=>arch.key,"model_id"=>model_id,
                    "solver_reuse_id"=>reuse_id,"solver_seed"=>prepared_seed)
                preparation_started = time_ns()
                prepared = try
                    timing = @timed solver_startsolutions(family.system, starts;
                        start_parameters=p_base,target_parameters=[model.theta;warmup_input],
                        seed=UInt32(prepared_seed),show_progress=false)
                    preparation["prepare_wall_s"] = timing.time
                    preparation["compile_s"] = timing.compile_time
                    preparation["status"] = "solver_prepared"
                    timing.value
                catch err
                    err isa InterruptException && rethrow()
                    preparation["prepare_wall_s"] = elapsed(preparation_started)
                    preparation["status"] = "solver_prepare_error"
                    preparation["error_message"] = sprint(showerror,err)
                    nothing
                end
                append_record(log,preparation)
                isnothing(prepared) && continue
                query_solver, prepared_starts = prepared
                warm = Dict{String,Any}("kind"=>"warmup","architecture"=>arch.key,
                    "model_id"=>model_id,"reference_ed"=>arch.reference_ed,
                    "solver_reuse_id"=>reuse_id)
                warm,_ = solve_and_measure(family.system, prepared_starts, p_base,
                    [model.theta;warmup_input]; solver_seed=prepared_seed,
                    solver=query_solver, record=warm)
                append_record(log,warm)

                if config.diagnostic && model_id==1
                    for (kind,xi,offset) in (("default_warmup",warmup_input,5000),("default_diagnostic",inputs[1],6000))
                        diag=Dict{String,Any}("kind"=>kind,"architecture"=>arch.key,
                            "model_id"=>model_id,"reference_ed"=>arch.reference_ed)
                        generic_diagnostic(family,model.theta,xi,config.seed+offset,diag)
                        append_record(log,diag)
                        println("DEFAULT ",arch.key," kind=",kind," status=",diag["status"],
                            " finite=",get(diag,"finite_distinct_endpoints",0),
                            " failed=",get(diag,"failed_paths",0));flush(stdout)
                    end
                end

                for (query_id,xi) in enumerate(inputs)
                    row=Dict{String,Any}("kind"=>"query","architecture"=>arch.key,
                        "model_id"=>model_id,"query_id"=>query_id,"xi"=>xi,
                        "reference_ed"=>arch.reference_ed,"model_seed"=>model_seed,
                        "solver_reuse_id"=>reuse_id)
                    row,_=solve_and_measure(family.system, prepared_starts,p_base,[model.theta;xi];
                        solver_seed=config.seed+10000+100model_id+query_id,
                        solver=query_solver,record=row)
                    row["reference_count_match"] = get(row,"finite_distinct_endpoints",0)==arch.reference_ed
                    append_record(log,row)
                    println("QUERY ",arch.key," model=",model_id," q=",query_id,
                        " status=",row["status"]," paths=",get(row,"paths_tracked",0),
                        " s=",round(row["query_wall_s"],digits=4));flush(stdout)
                    GC.gc(false)
                end
            end
        end
    end
    metadata["study_wall_s_including_loading"] = elapsed(PROCESS_STARTED_NS)
    save_json(joinpath(config.output,"metadata.json"),metadata)
    println("STUDY_SAVED ",config.output)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    run_study()
end
