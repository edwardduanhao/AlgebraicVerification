using HomotopyContinuation, Random, LinearAlgebra, NPZ, JSON3
include(joinpath(@__DIR__, "../src/hc/EuclideanHC.jl"))
using .EuclideanHC

function measure(boundary, x, query, lambda)
    try
        point, distance, nreal, nsol, _, _ = euclidean_hc(boundary, x, query, lambda)
        return (; point, distance, nreal, nsol)
    catch err
        message = sprint(showerror, err)
        (err isa ErrorException && occursin("robustness is unknown", message)) || rethrow()
        return (; error=message)
    end
end

function main(models, out)
    BLAS.set_num_threads(1)
    mkpath(out)
    runs = ["arch8_$(h)_2_deg$(d)_eps$(eps)" for h in (6, 10) for d in (2, 3) for eps in (0.2, 0.5)]
    any(name -> isfile(joinpath(out, name * ".jsonl")), runs) &&
        error("Choose a new output directory to preserve existing query logs.")
    for name in runs
        folder = joinpath(models, name)
        (scores, x), _ = EuclideanHC.Utils.load_model(folder)
        @polyvar lambda
        groups = [npzread(joinpath(folder, "instances", "$group.npz"))["x0"]
                  for group in ("unverifiable", "clean")]
        all(group -> size(group) == (10, 8), groups) || error("Unexpected input dimensions: $name")
        queries = vcat(groups...)
        function run(i, seed)
            query = Float64.(queries[i, :])
            k = argmax([f(x => query) for f in scores])
            Random.seed!(seed)
            return measure(scores[k] - scores[3-k], x, query, lambda)
        end
        run(1, 3001)  # Untimed warmup
        open(joinpath(out, name * ".jsonl"), "w") do io
            for i in axes(queries, 1)
                seed = 3001 + i
                timed = @timed run(i, seed)
                record = (; name, i, seed, threads=Threads.nthreads(), seconds=timed.time,
                          compile_s=timed.compile_time, result=timed.value)
                println(io, JSON3.write(record))
                flush(io)
            end
        end
    end
end

length(ARGS) == 2 || error("Usage: julia --project=. --threads=8 benchmark/rerun_table2.jl MODELS OUTPUT")
main(ARGS...)
