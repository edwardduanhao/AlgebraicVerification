using Test
using DynamicPolynomials
using HomotopyContinuation
using HDF5
using JSON3

include(joinpath(@__DIR__, "..", "src", "hc", "EuclideanHC.jl"))
using .EuclideanHC

@testset "Certified continuation endpoints" begin
    @polyvar x lmbda
    sol, distance, num_real, _, realsols, _ =
        euclidean_hc(x^2 - 1, [x], [0.0], lmbda)
    @test distance ≈ 1.0
    @test abs(only(sol)) ≈ 1.0
    @test num_real == 2
    @test all(s -> abs(s[1]^2 - 1) < 1e-12, realsols)

    @test_throws "No certified real solutions found" euclidean_hc(x^2 + 1, [x], [0.0], lmbda)

    # Inject tracker outcomes deterministically instead of relying on numerical failures.
    F = System([x - 1]; variables=[x])
    result = solve(F; show_progress=false, catch_interrupt=false)
    failed_result = deepcopy(result)
    failed_path = deepcopy(first(path_results(result)))
    failed_path.return_code = :max_steps
    push!(path_results(failed_result), failed_path)
    @test_throws "unresolved paths" EuclideanHC.certified_real_solutions(F, failed_result)

    empty_result = HomotopyContinuation.Result(HomotopyContinuation.PathResult[])
    @test_throws "No certified real solutions found" EuclideanHC.certified_real_solutions(F, empty_result)

    # A divergent path is not itself a failure if other paths supply real roots.
    infinity_path = deepcopy(first(path_results(result)))
    infinity_path.return_code = :at_infinity
    with_infinity = HomotopyContinuation.Result([path_results(result); infinity_path])
    @test only(only(EuclideanHC.certified_real_solutions(F, with_infinity))) ≈ 1.0

    bad_endpoint = deepcopy(result)
    path_results(bad_endpoint)[1].solution .= 0
    # A singular zero cannot be certified by the nonsingular Krawczyk test.
    path_results(bad_endpoint)[1].singular = true
    @var z
    singular_F = System([z^2]; variables=[z])
    @test_throws "Endpoint certification failed" EuclideanHC.certified_real_solutions(singular_F, bad_endpoint)
end

@testset "One unresolved class pair invalidates the radius" begin
    mktempdir() do dir
        model_dir = joinpath(dir, "model")
        mkpath(model_dir)
        # Logits [0, x²-1, -x²-1]: at x=0, the first pair has real
        # critical points, but the second pair has no real boundary.
        config = Dict(
            "model_class" => "PolynomialNeuralNetwork",
            "input_dim" => 1, "output_dim" => 3, "hidden_dims" => [1],
            "act_degree" => 2, "homogeneous" => true, "bias" => true,
        )
        write(joinpath(model_dir, "model_config.json"), JSON3.write(config))
        h5open(joinpath(model_dir, "model_weights.h5"), "w") do file
            file["layers.0.weight"] = ones(Float32, 1, 1)
            file["layers.0.bias"] = Float32[0]
            file["activations.0.coeffs"] = Float32[1]
            file["layers.1.weight"] = reshape(Float32[0, 1, -1], 1, 3)
            file["layers.1.bias"] = Float32[0, -1, -1]
        end
        output_path = joinpath(dir, "radius.npz")
        @test_throws "No certified real solutions found" robust_radius(dir, [[0.0]]; save_path=output_path)
        @test !isfile(output_path)
    end
end
