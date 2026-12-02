using Test, HomotopyContinuation, LinearAlgebra
include(joinpath(@__DIR__, "..", "benchmark", "runtime_metrics.jl"))
using .RuntimeMetrics
BLAS.set_num_threads(1)

@var x λ u
u0 = 0.2 + 0.3im
F = System([2(x-u)+2λ*x, x^2-1]; variables=[x, λ], parameters=[u])
starts = [ComplexF64[1, u0-1], ComplexF64[-1, -u0-1]]
row, roots = solve_and_measure(F, starts, [u0], [0.0]; solver_seed=17)
@test row["status"] == "endpoint_checks_passed"
@test row["distance_estimate"] ≈ 1.0
@test row["paths_tracked"] == row["finite_endpoint_paths"] == 2
@test row["distinct_certified"] == row["distinct_real_certified"] == length(roots) == 2
@test row["query_wall_s"] >= row["solve_wall_s"] + row["certify_wall_s"]
@test row["compile_s"] >= 0
complex_row, complex_roots = solve_and_measure(F, starts, [u0], [u0+0.1im]; solver_seed=18, require_real=false)
@test complex_row["status"] == "endpoint_checks_passed"
@test isnothing(complex_row["distance_estimate"])
@test length(complex_roots) == 2

g = (x-1)*(x^2+1)
G = System([2(x-u)+λ*(3x^2-2x+1), g]; variables=[x, λ], parameters=[u])
mixed_starts = [ComplexF64[z, -2(z-u0)/(3z^2-2z+1)] for z in ComplexF64[1, im, -im]]
mixed_row, mixed_roots = solve_and_measure(G, mixed_starts, [u0], [0.0]; solver_seed=19)
@test mixed_row["status"] == "endpoint_checks_passed"
@test mixed_row["distinct_real_certified"] == 1
@test mixed_row["distinct_nonreal_certified"] == 2
@test mixed_row["distance_estimate"] ≈ 1.0

N = System([2(x-u)+2λ*x, x^2+1]; variables=[x, λ], parameters=[u])
nonreal_starts = [ComplexF64[z, (u0-z)/z] for z in ComplexF64[im, -im]]
nonreal_row, nonreal_roots = solve_and_measure(N, nonreal_starts, [u0], [0.0]; solver_seed=20)
@test nonreal_row["status"] == "no_certified_real_endpoints"
@test isnothing(nonreal_row["distance_estimate"])
@test isempty(nonreal_roots)

duplicate_row, duplicate_roots = solve_and_measure(F, [starts[1], starts[1]], [u0], [0.0]; solver_seed=21)
@test duplicate_row["status"] == "duplicate_certified_endpoints"
@test duplicate_row["certified_endpoints"] == 2
@test duplicate_row["distinct_certified"] == 1
@test isempty(duplicate_roots)

unknown = SolutionCertificate(solution_candidate=[1.0], certified=true, solution=ComplexF64[1])
@test endpoint_status([unknown]) == "endpoint_reality_unresolved"
@test endpoint_status([unknown]; require_real=false) == "endpoint_checks_passed"

result = solve(F; target_parameters=[0.0], seed=UInt32(22), threading=false, show_progress=false, catch_interrupt=false)
inf_path = deepcopy(first(path_results(result)))
inf_path.return_code = :at_infinity
with_infinity = HomotopyContinuation.Result([path_results(result); inf_path])
path_row = record_result!(Dict{String,Any}(), with_infinity)
@test path_row["paths_tracked"] == 3
@test path_row["finite_endpoint_paths"] == path_row["finite_distinct_endpoints"] == 2
@test path_row["infinity_paths"] == 1
failed_path = deepcopy(first(path_results(result)))
failed_path.return_code = :max_steps
with_failure = HomotopyContinuation.Result([path_results(result); failed_path])
failed_row, failed_roots = certify_and_measure(F, with_failure, [0.0])
@test failed_row["status"] == "tracking_failed"
@test failed_row["failed_paths"] == 1
@test isempty(failed_roots)
@test failed_row["certify_wall_s"] == 0

@var z
S = System([z^2]; variables=[z])
one_root = solve(System([z-1]; variables=[z]); seed=UInt32(23), threading=false, show_progress=false, catch_interrupt=false)
singular_path = deepcopy(first(path_results(one_root)))
singular_path.solution .= 0
singular_path.singular = true
singular_result = HomotopyContinuation.Result([singular_path])
singular_row, singular_roots = certify_and_measure(S, singular_result, nothing; require_real=false)
@test singular_row["status"] == "endpoint_certification_failed"
@test singular_row["singular_distinct_endpoints"] == 1
@test isempty(singular_roots)

error_row, error_roots = solve_and_measure(F, starts, [u0], [0.0, 1.0]; solver_seed=24)
@test error_row["status"] == "solve_error"
@test error_row["error_phase"] == "solve"
@test error_row["solve_wall_s"] > 0
@test isempty(error_roots)

@testset "Persistent solver parameter updates and accounting" begin
    fixed_parameters = [u0]
    original_parameters = copy(fixed_parameters)
    original_starts = deepcopy(starts)
    solver, prepared_starts = HomotopyContinuation.solver_startsolutions(
        F, starts; start_parameters=fixed_parameters, target_parameters=[0.1],
        seed=UInt32(71), show_progress=false,
    )
    target = [0.0]
    for (index, value) in enumerate((0.0, 0.5, -0.25, 0.0))
        # Mutating the same vector also exercises invalidation of cached parameters.
        target[1] = value
        call_seed = 80 + index
        reused_row, reused_roots = solve_and_measure(
            F, prepared_starts, fixed_parameters, target;
            solver_seed=call_seed, solver=solver,
        )
        fresh_row, fresh_roots = solve_and_measure(
            F, starts, fixed_parameters, target; solver_seed=call_seed,
        )
        @test reused_row["status"] == fresh_row["status"] == "endpoint_checks_passed"
        @test reused_row["prepared_solver_reused"] === true
        @test reused_row["solver_seed"] == 71
        @test reused_row["query_rng_seed"] == call_seed
        @test solver.seed == UInt32(71)
        for field in ("paths_tracked", "finite_endpoint_paths", "finite_distinct_endpoints",
                      "distinct_certified", "distinct_real_certified")
            @test reused_row[field] == fresh_row[field] == 2
        end
        for field in ("failed_paths", "infinity_paths", "uncertified_endpoints",
                      "unresolved_reality_endpoints")
            @test reused_row[field] == fresh_row[field] == 0
        end
        @test reused_row["return_codes"] == Dict("success" => 2)
        @test reused_row["distance_estimate"] ≈ 1 - abs(value)
        @test reused_row["distance_estimate"] ≈ fresh_row["distance_estimate"]
        ordered_reused = sort(reused_roots; by=root -> real(root[1]))
        ordered_fresh = sort(fresh_roots; by=root -> real(root[1]))
        @test length(ordered_reused) == length(ordered_fresh) == 2
        @test all(isapprox(a, b; atol=1e-11, rtol=1e-11)
                  for (a, b) in zip(ordered_reused, ordered_fresh))
        for root in reused_roots
            @test root[2] ≈ value / root[1] - 1
            @test norm(F(root, target), Inf) < 1e-11
        end
        @test fixed_parameters == original_parameters
        @test starts == prepared_starts == original_starts
    end

    for (bad_start, bad_target) in (([u0], [0.0, 1.0]), ([u0, 1.0], [0.0]))
        mismatch_row, mismatch_roots = solve_and_measure(
            F, prepared_starts, bad_start, bad_target;
            solver_seed=91, solver=solver,
        )
        @test mismatch_row["status"] != "endpoint_checks_passed"
        @test haskey(mismatch_row, "error_phase")
        @test isnothing(mismatch_row["distance_estimate"])
        @test isempty(mismatch_roots)
        recovered_row, recovered_roots = solve_and_measure(
            F, prepared_starts, fixed_parameters, [0.0];
            solver_seed=92, solver=solver,
        )
        @test recovered_row["status"] == "endpoint_checks_passed"
        @test recovered_row["failed_paths"] == 0
        @test recovered_row["paths_tracked"] == recovered_row["distinct_certified"] == 2
        @test recovered_row["distance_estimate"] ≈ 1.0
        @test length(recovered_roots) == 2
    end
    @test starts == prepared_starts == original_starts
    @test fixed_parameters == original_parameters

    # Deterministic tracker failure checks that reused solver counters are reset.
    blocked_solver, blocked_starts = HomotopyContinuation.solver_startsolutions(
        F, starts; start_parameters=fixed_parameters, target_parameters=[0.0],
        seed=UInt32(72), tracker_options=TrackerOptions(max_steps=0, max_step_size=0.1),
        show_progress=false,
    )
    for value in (0.0, 0.5)
        blocked_row, blocked_roots = solve_and_measure(
            F, blocked_starts, fixed_parameters, [value];
            solver_seed=93, solver=blocked_solver,
        )
        @test blocked_row["status"] == "tracking_failed"
        @test blocked_row["paths_tracked"] == blocked_row["failed_paths"] == 2
        @test blocked_row["finite_endpoint_paths"] == blocked_row["distinct_certified"] == 0
        @test blocked_row["certify_wall_s"] == 0
        @test sum(values(blocked_row["return_codes"])) == 2
        @test get(blocked_row["return_codes"], "success", 0) == 0
        @test isnothing(blocked_row["distance_estimate"])
        @test isempty(blocked_roots)
    end
end

println("Focused runtime-metrics checks passed (analytic systems and injected outcomes).")
