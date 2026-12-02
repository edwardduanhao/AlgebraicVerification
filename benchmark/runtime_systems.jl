module RuntimeSystems

using HomotopyContinuation
using LinearAlgebra: norm
using Random: MersenneTwister, randn
import DynamicPolynomials

export build_family, sample_model, seed_pair

"""
    build_family(widths)

Construct the distance-critical system for a three-input, two-hidden-layer
binary network with cubic activations. Network weights remain symbolic
parameters: no expanded Float64 coefficient vector is used for tracking.

The parameter order is `[vec(W1); b1; vec(W2); b2; a; beta; u]`, where
`a` and `beta` are the differences of the two output rows and biases.
The unknown order is `[x; lambda]` and the system is the gradient of
`sum((x - u).^2) + lambda*g(x; theta)`.
"""
function build_family(widths)
    length(widths) == 2 || throw(ArgumentError("exactly two hidden widths are required"))
    h1, h2 = Int.(widths)
    h1 > 0 && h2 > 0 || throw(ArgumentError("hidden widths must be positive"))

    @var x[1:3] lambda u[1:3]
    @var W1[1:h1, 1:3] b1[1:h1]
    @var W2[1:h2, 1:h1] b2[1:h2]
    @var a[1:h2] beta

    hidden1 = (W1 * x + b1).^3
    hidden2 = (W2 * hidden1 + b2).^3
    g = sum(a .* hidden2) + beta
    theta = [vec(W1); b1; vec(W2); b2; a; beta]
    unknowns = [x; lambda]
    critical_equations = differentiate(sum((x .- u).^2) + lambda * g, unknowns)

    return (
        system=System(critical_equations; variables=unknowns, parameters=[theta; u]),
        gfun=System([g]; variables=x, parameters=theta),
        gradfun=System(differentiate(g, x); variables=x, parameters=theta),
        theta=theta,
        x=x,
        lambda=lambda,
        widths=(h1, h2),
    )
end

"""Rows, rather than Julia's column-major flattening, for JSON metadata."""
matrix_rows(A) = [collect(row) for row in eachrow(A)]

"""
Compute scale and support diagnostics only. This expanded polynomial is never
returned or substituted into the architecture-preserving tracking system.
"""
function polynomial_diagnostics(W1, b1, W2, b2, a, beta)
    DynamicPolynomials.@polyvar y[1:3]
    hidden1 = (W1 * y + b1).^3
    hidden2 = (W2 * hidden1 + b2).^3
    g = sum(a .* hidden2) + beta
    coeffs = DynamicPolynomials.coefficients(g)
    scale = norm(coeffs)
    isfinite(scale) && scale > 0 || error("boundary coefficient norm must be finite and positive")
    return (
        scale=Float64(scale),
        degree=Int(DynamicPolynomials.maxdegree(g)),
        support_size=length(coeffs),
    )
end

"""
    sample_model(family, seed)

Draw a full binary network using `W_ij ~ N(0, 1/fan_in)` and
`b_i ~ N(0, 0.25^2)`. Reduce the full output layer to its row difference,
then divide that readout difference by the positive L2 norm of the expanded
boundary coefficients. This output scaling preserves the decision boundary
and the network architecture.
"""
function sample_model(family, seed::Integer)
    rng = MersenneTwister(seed)
    h1, h2 = family.widths
    W1 = randn(rng, h1, 3) / sqrt(3)
    b1 = 0.25 .* randn(rng, h1)
    W2 = randn(rng, h2, h1) / sqrt(h1)
    b2 = 0.25 .* randn(rng, h2)
    W3 = randn(rng, 2, h2) / sqrt(h2)
    b3 = 0.25 .* randn(rng, 2)
    a = W3[1, :] - W3[2, :]
    beta = b3[1] - b3[2]

    diagnostics = polynomial_diagnostics(W1, b1, W2, b2, a, beta)
    scale = diagnostics.scale
    normalized_a = a ./ scale
    normalized_beta = beta / scale
    theta = Float64[vec(W1); b1; vec(W2); b2; normalized_a; normalized_beta]
    length(theta) == length(family.theta) || error("model parameter order mismatch")

    metadata = Dict{String,Any}(
        "seed" => Int(seed),
        "rng" => "MersenneTwister",
        "architecture" => [3, h1, h2, 2],
        "activation_degree" => 3,
        "total_polynomial_degree" => diagnostics.degree,
        "support_size" => diagnostics.support_size,
        "weight_variance" => "1/fan_in",
        "bias_standard_deviation" => 0.25,
        "output_scale" => scale,
        "normalization" => "divide output-row difference and bias difference by raw boundary coefficient L2 norm",
        "parameter_order" => "vec(W1); b1; vec(W2); b2; a; beta (column-major matrix vectors)",
        "raw_weights" => Dict("W1" => matrix_rows(W1), "W2" => matrix_rows(W2), "W3" => matrix_rows(W3)),
        "raw_biases" => Dict("b1" => b1, "b2" => b2, "b3" => b3),
        "normalized_readout_difference" => Dict("a" => normalized_a, "beta" => normalized_beta),
    )
    return (theta=theta, metadata=metadata)
end

"""
    seed_pair(family, seed)

Return `(z, p, metadata)` for an explicit complex start pair. The output bias
is chosen to make `g(x0)=0`; setting `u0=x0+lambda0*grad(g)(x0)/2` satisfies
the same Lagrangian critical equations used by the verifier.
"""
function seed_pair(family, seed::Integer)
    rng = MersenneTwister(seed)
    theta0 = 0.3 .* randn(rng, ComplexF64, length(family.theta))
    x0 = 0.3 .* randn(rng, ComplexF64, 3)
    lambda0 = 0.3 * randn(rng, ComplexF64)
    theta0[end] = 0
    theta0[end] = -only(family.gfun(x0, theta0))
    u0 = x0 + (lambda0 / 2) .* family.gradfun(x0, theta0)
    z0 = [x0; lambda0]
    p0 = [theta0; u0]
    residual = norm(family.system(z0, p0), Inf)
    isfinite(residual) || error("non-finite explicit seed residual")
    metadata = Dict{String,Any}(
        "seed" => Int(seed),
        "rng" => "MersenneTwister",
        "construction" => "complex parameters; beta enforces g(x0)=0; u0=x0+lambda0*grad(g)(x0)/2",
        "critical_system_residual_inf" => Float64(residual),
    )
    return (z=z0, p=p0, metadata=metadata)
end

end # module RuntimeSystems
