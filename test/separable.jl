module SeparableTests

using AdaptiveOpticsCalibration
using AdaptiveOpticsCalibration.Reconstructors
using LinearAlgebra
using Test

function evaluate(product, x)
    (; grid, vertical, horizontal, indices, weights, left, right) = product
    field = zeros(grid.output_size)
    for c in 1:grid.channels
        plane = zeros(grid.input_size)
        n = length(grid.sites)
        plane[grid.sites] .= x[((c - 1) * n + 1):(c * n)]
        for j in axes(vertical, 3)
            field += vertical[:, :, j, c] * plane * horizontal[:, :, j, c]'
        end
    end
    sparse = vec(sum(weights .* x[indices]; dims=2))
    return field[grid.outputs] + sparse + left * (right * x)
end

@testset "two channels, independent ordering and exact separability" begin
    sites = vec(collect(CartesianIndices((2, 3))))
    outputs = vec(collect(CartesianIndices((3, 2))))
    grid = SeparableGrid((2, 3), (3, 2), reverse(sites), outputs, 2)
    method = SeparableReconstructor(rank=1, sparse=0, residual_rank=0)
    plan = prepare(method, grid)
    reverse!(grid.sites)
    u = [1 2; 3 4; 5 6]
    v = [2 -1 4; 0 1 3]
    inverse = hcat(reverse(kron(v, u); dims=2), reverse(kron(-v, u); dims=2))
    x = collect(1.0:12)
    for T in (Float32, Float64)
        data = (T.(inverse), zeros(6, 0), ones(12))
        result = process(plan, data)
        @test eltype(result.weights) == T
        @test result.separable_error < 50eps(T)
        @test evaluate(result, x) ≈ inverse * x rtol=50eps(T)
        @test result.horizontal == process(plan, data).horizontal
    end
end

@testset "masked protection, sparse correction and residual singular modes" begin
    coords = vec(collect(CartesianIndices((3, 3))))
    grid = SeparableGrid((3, 3), (3, 3), coords[[6, 3, 4, 9]], coords[2:8], 2)
    method = SeparableReconstructor(rank=1, sparse=2, residual_rank=2)
    plan = prepare(method, grid)
    inverse = [sin(i * j) for i in 1:7, j in 1:8]
    basis = [ones(7) collect(1:7)]
    flat = collect(1.0:8)
    inputs = (view(inverse, :, :), basis, flat)
    before = deepcopy(inputs)
    result = process(plan, inputs)
    @test inputs == before
    compact = reduce(hcat, (evaluate(result, x) for x in eachcol(Matrix(I, 8, 8))))
    rem = compact - inverse
    @test norm(basis' * rem) < 1e-12
    @test norm(rem * flat) < 1e-12
    @test norm(rem) / norm(inverse) ≈ result.relative_error atol=1e-14
    @test result.relative_error < result.separable_error
    @test result.flat_error < 1e-14
    @test all(allunique, eachrow(result.indices))
    @test size(result.left) == (7, 5)
    full = SeparableReconstructor(rank=1, sparse=8, residual_rank=0)
    @test process(prepare(full, grid), inputs).relative_error < 1e-14
    @test_throws ArgumentError process(plan, (inverse, ones(7, 2), flat))
    @test_throws ArgumentError process(plan, (inverse, basis, zeros(8)))
    @test_throws ArgumentError process(plan, (fill(NaN, 7, 8), basis, flat))
    @test_throws DimensionMismatch process(plan, (inverse', basis, flat))
    @test_throws ArgumentError prepare(method, SeparableGrid(
        (3, 3), (3, 3), coords[[1, 1]], coords, 2,
    ))
    @test_throws ArgumentError prepare(method, SeparableGrid(
        (2, 2), (3, 3), coords, coords, 2,
    ))
    @test_throws ArgumentError prepare(
        SeparableReconstructor(rank=1, sparse=9, residual_rank=0), grid,
    )
end

include("separable_metric.jl")
include("stencil_metric.jl")

end
