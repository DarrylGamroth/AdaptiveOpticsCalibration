module SharedStencilTests

using Test
import AdaptiveOpticsCalibration as AOC
using AdaptiveOpticsCalibration.Reconstructors: SharedStencilFit

@testset "registered masked stencils" begin
    for T in (Float32, Float64)
        # Packed input columns, outputs in the second dimension.
        r = T[4 3 1; -7 6 5; 1 5 2; 2 -4 -8]
        sites = [1 2 1; 2 0 4; 0 0 2]
        groups = [1, 1, 2]
        spec = (4, sites, groups)
        plan = AOC.prepare(SharedStencilFit(1), spec)
        fill!(sites, 0)
        fill!(groups, 0)
        original = copy(r)
        p = AOC.process(plan, r')
        @test p.bank == T[5 1; -7 -8; 0 5]
        @test p.indices == [4 3 3]
        @test p.weights == T[2 5 2]
        @test r == original
        @test p.groups == [1, 1, 2]
        p.groups[1] = 2
        @test AOC.process(plan, r').groups == [1, 1, 2]
        for k in (0, 2, 4)
            shape = (4, plan.sites, plan.groups)
            x = AOC.process(AOC.prepare(SharedStencilFit(k), shape), copy(r'))
            m = zeros(T, size(r))
            for i in axes(plan.sites, 2), j in axes(plan.sites, 1)
                col = plan.sites[j, i]
                iszero(col) || (m[col, i] += x.bank[j, x.groups[i]])
            end
            for i in axes(x.indices, 2), j in axes(x.indices, 1)
                m[x.indices[j, i], i] += x.weights[j, i]
            end
            @test all(allunique, eachcol(x.indices))
            @test all(col -> count(!iszero, col) <= 4 - k, eachcol(r - m))
            if k == 4
                @test m == r
                @test m' * T[1, 2, 3, 4] == r' * T[1, 2, 3, 4]
                @test m * T[1, 2, 3] == r * T[1, 2, 3]
            end
        end
        @test_throws DimensionMismatch AOC.process(plan, zeros(T, 3, 3))
        @test_throws ArgumentError AOC.process(plan, fill(T(NaN), reverse(size(r))))
    end
    for bad in ((2, [1 2; 1 0], [1, 1]), (2, [1 3], [1, 1]),
        (2, [1 2], [0, 1]), (2, [1 2], [1, 3]))
        @test_throws ArgumentError AOC.prepare(SharedStencilFit(1), bad)
    end
    @test_throws DimensionMismatch AOC.prepare(SharedStencilFit(1), (2, [1 2], [1]))
    @test_throws ArgumentError AOC.prepare(SharedStencilFit(3), (2, [1 2], [1, 1]))
end

@testset "signed exceptions and finite storage" begin
    method = SharedStencilFit(2)
    plan = AOC.prepare(method, (3, [1 1], [1, 1]))
    @test !AOC.supports_inplace(plan)
    p = AOC.process(plan, [1.0 -1 0; -1 0 1])
    @test p.indices == [1 1; 2 3]
    @test p.weights == [1.0 -1; -1 1]
    @test_throws ArgumentError SharedStencilFit(-1)
    extreme = AOC.prepare(SharedStencilFit(0), (1, [1 1], [1, 1]))
    limit = floatmax(Float64)
    @test only(AOC.process(extreme, fill(limit, 2, 1)).bank) == limit
    cancel = AOC.prepare(SharedStencilFit(0), (1, ones(Int, 1, 5), ones(Int, 5)))
    values = reshape([limit, limit, 5.0, -limit, -limit], 5, 1)
    @test only(AOC.process(cancel, values).bank) == 1.0
    big = floatmax(Float32)
    triple = AOC.prepare(method, (2, [1 1 1], ones(Int, 3)))
    @test_throws ArgumentError AOC.process(triple, Float32[big 0; big 0; -big 0])
end

end
