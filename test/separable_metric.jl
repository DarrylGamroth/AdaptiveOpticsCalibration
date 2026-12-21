@testset "noise and influence metric" begin
    sites = vec(collect(CartesianIndices((2, 2))))
    grid = SeparableGrid((2, 2), (2, 2), reverse(sites), sites, 2)
    d = collect(1.0:8)
    g = [1 2 0 0; 0 3 0 0; 0 0 4 -1; 0 0 0 2] ./ 4
    gram = g' * g
    r = [cos(i * j) for i in 1:4, j in 1:8]
    modes = ones(4, 1)
    flat = Float32.(1 .+ sin.(1:8))
    x = (r, modes, flat)
    method = SeparableReconstructor(rank=1, sparse=1, residual_rank=2, refinements=2)
    for T in (Float64, Float32)
        spec = SeparableMetric(grid, copy(d), copy(gram), 1, T)
        plan = prepare(method, spec)
        spec.noise_std .= 1
        spec.gram .= 0
        p = process(plan, x)
        result = AdaptiveOpticsCalibration.allocate_result(plan)
        scratch = AdaptiveOpticsCalibration.allocate_workspace(plan)
        @test scratch === nothing
        @test process!(result, scratch, plan, x) === result
        @test eltype(result.vertical) == T
        for key in (:relative_error, :flat_error, :weighted_error, :weights, :indices,
            :left, :right, :vertical, :horizontal)
            @test getproperty(p, key) == getproperty(result, key)
        end
        compact = reduce(hcat, (evaluate(p, z) for z in eachcol(Matrix(I, 8, 8))))
        e = r - compact
        @test norm(e * flat) / norm(r) < 100eps(T)
        @test norm(modes' * e) / norm(r) < 100eps(T)
        @test p.weighted_error ≈ norm(g * e * Diagonal(d)) / norm(g * r * Diagonal(d)) atol=100eps(T)
        # Eckart–Young error after mandatory protected and flat terms.
        first = e + Float64.(p.left[:, 3:4]) * Float64.(p.right[3:4, :])
        tail = svdvals(g * first * Diagonal(d))[3:end]
        @test norm(g * e * Diagonal(d)) ≈ norm(tail) atol=100eps(T) * norm(r) * norm(d)
        @test process!(result, plan, (-r, modes, flat)) === result
        @test result.weights == process(plan, (-r, modes, flat)).weights
        @test_throws ArgumentError process!(result, plan, (result.right, modes, flat))
        @test_throws ArgumentError process!(result, plan, (x..., result.vertical, p.horizontal))
        if T == Float64
            left = result.left
            result.left = plan.gram
            before = copy(plan.gram)
            @test_throws ArgumentError process!(result, plan, x)
            @test plan.gram == before
            result.left = left
        end
        @test process!(result, nothing, plan, x) === result
        @test result.weighted_error == p.weighted_error
        @test_throws DimensionMismatch process(plan, (x..., ones(2, 2), p.horizontal))
        @test_throws ArgumentError process(plan, (r, modes, zeros(8)))
        @test_throws ArgumentError process(plan, (r, modes, fill(NaN, 8)))
    end
    @test_throws ArgumentError prepare(method, SeparableMetric(grid, zeros(8), gram, 1))
    @test_throws ArgumentError prepare(method, SeparableMetric(grid, d, -gram, 1))
    @test_throws ArgumentError prepare(method, SeparableMetric(grid, d, g, 1))
    @test_throws DimensionMismatch prepare(method, SeparableMetric(grid, d, ones(2, 2), 1))

    # Zero initial factors isolate the sparse support rule. The larger noisy
    # coordinate wins even though its coefficient is smaller.
    simple = SeparableReconstructor(rank=1, sparse=1, residual_rank=0, refinements=0)
    plan = prepare(simple, SeparableMetric(grid, d, gram, 0))
    seed = zeros(2, 2, 1, 2)
    row = [2.0 0 0 0 0 0 0 1]
    p = process(plan, (repeat(row, 4, 1), zeros(4, 0), flat, seed, seed))
    @test all(==(8), p.indices)
    @test all(==(1), p.weights)
end

@testset "Flat response with widely separated noise scales" begin
    grid = SeparableGrid((1, 2), (1, 1), [CartesianIndex(1, 1), CartesianIndex(1, 2)],
        [CartesianIndex(1, 1)], 1)
    method = SeparableReconstructor(rank=1, sparse=0, residual_rank=0, refinements=0)
    plan = prepare(method, SeparableMetric(grid, [1.0, 1e-160], ones(1, 1), 0))
    inverse = [1.0 1.0]
    flat = [0.0, 1.0]
    fit = process(plan, (inverse, zeros(1, 0), flat, zeros(1, 1, 1, 1), zeros(1, 2, 1, 1)))
    @test evaluate(fit, flat) ≈ inverse * flat
    @test fit.flat_error ≤ eps()
end
