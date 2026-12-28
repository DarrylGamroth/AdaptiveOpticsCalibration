@testset "Shared filters inside the metric fit" begin
    sites = reverse(vec(collect(CartesianIndices((2, 3))))[[1, 2, 3, 5, 6]])
    points = vec(collect(CartesianIndices((2, 2))))
    grid = SeparableGrid((2, 3), (2, 2), sites, points, 2)
    a, b = CartesianIndex(1, 1), CartesianIndex(1, 2)
    starts = [a, b, b, a]
    groups = [1, 1, 2, 0]
    method = SeparableReconstructor(rank=1, sparse=1, residual_rank=1, refinements=0)
    d = collect(1.0:10)
    gram = Matrix(Diagonal([2.0, 4.0, 3.0, 1.0]))
    r = [sin(i + j^2 / 7) + 0.15i for i in 1:4, j in 1:10]
    x = (r, ones(4, 1), ones(10), zeros(2, 2, 1, 2), ones(2, 3, 1, 2))
    for T in (Float32, Float64)
        metric = SeparableMetric(grid, d, gram, 1, T)
        spec = SharedStencilMetric(metric, 2, copy(starts), copy(groups))
        plan = prepare(method, spec)
        spec.origins .= b
        spec.groups .= 0
        @test AdaptiveOpticsCalibration.supports_inplace(plan)
        p = process(plan, x)
        @test size(p.filters) == (2, 2, 2, 3)
        @test eltype(p.filters) == T
        @test p.groups == [1, 1, 2, 3] && p.origins == starts
        @test iszero(p.filters[:, :, :, 3])
        # With a zero separable start, compute the shared means directly in
        # Cartesian coordinates. Packed order is reversed and one site is absent.
        local_map = zeros(4, 10)
        for c in 1:2, g in 1:2, offset in CartesianIndices((0:1, 0:1))
            ids = [(i, j + 5(c - 1)) for i in 1:4 for (j, site) in enumerate(sites)
                if groups[i] == g && site == starts[i] + offset]
            value = isempty(ids) ? 0.0 : sum(r[i, j] for (i, j) in ids) / length(ids)
            @test p.filters[offset + a, c, g] == T(value)
            for (i, j) in ids
                local_map[i, j] = T(value)
            end
        end
        e = r - local_map
        for i in 1:4
            j = argmax(abs.(e[i, :] .* d))
            @test p.compact.indices[i, 1] == j
            @test p.compact.weights[i, 1] == T(e[i, j])
        end
        dense = reduce(hcat, (evaluate(p.compact, z) for z in eachcol(Matrix(I, 10, 10))))
        residual = e - dense
        @test p.compact.relative_error ≈ norm(residual) / norm(r) atol=20eps(T)
        @test norm(residual * x[3]) < 100eps(T) * norm(r)
        @test norm(x[2]' * residual) < 100eps(T) * norm(r)
        @test process!(p, plan, x) === p
        filters = copy(p.filters)
        p.filters .= NaN
        @test process!(p, nothing, plan, x).filters == filters
        @test_throws ArgumentError process!(merge(p, (; groups=plan.stencil.groups)), plan, x)
        @test_throws DimensionMismatch process!(merge(p, (; filters=zeros(T, 2, 1, 2, 3))), plan, x)
        @test_throws ArgumentError process!(merge(p, (; origins=reverse(starts[[1, 3, 4, 2]]))), plan, x)
        @test_throws ArgumentError process!(p, plan, (x[1:3]..., p.filters, x[5]))
        @test process!(p, plan, x).filters == filters
        @test size(process(plan, x[1:3]).filters) == size(filters)
        bypass = prepare(method, SharedStencilMetric(metric, 2, starts, zeros(Int, 4)))
        @test process(bypass, x).compact.weights == process(prepare(method, metric), x).weights
    end
    metric = SeparableMetric(grid, d, gram, 1)
    bad(w, origins, g) = prepare(method, SharedStencilMetric(metric, w, origins, g))
    @test_throws ArgumentError bad(0, starts, groups)
    @test_throws ArgumentError bad(2, fill(CartesianIndex(2, 1), 4), groups)
    @test_throws DimensionMismatch bad(1, starts[2:4], groups)
    @test_throws ArgumentError bad(1, starts, [1, 3, 0, 1])
    @test_throws ArgumentError bad(1, starts, [-1, 0, 0, 1])
end
