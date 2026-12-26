module PistonFitTests

using Test
import AdaptiveOpticsCalibration as AOC
using AdaptiveOpticsCalibration.Reconstructors: NeighbourFit
using AdaptiveOpticsCalibration.Tomography: DifferentialModeFit

@testset "Trusted geometry and leave-one-out deviation" begin
    sites = [CartesianIndex(i, 1) for i in 1:3]
    trusted = [1, 3]
    plan = AOC.prepare(NeighbourFit(1, 2, 2), (sites, trusted, [1, 0, 2]))
    @test !AOC.supports_inplace(plan)
    empty!(sites)
    for T in (Float32, Float64)
        commands = T[1 -1; 2 -2; 4 -4]
        fit = AOC.process(plan, commands)
        @test fit.indices == [3, 1, 3, 1]
        @test fit.widths == [1, 2, 1]
        @test fit.weights == T[1, 0.2, 0.8, 1]
        @test fit.limits ≈ T[6, 2.8, 6]
        fit.indices[1] = 0
        @test AOC.process(plan, ones(T, 3, 1)).indices[1] == 3
        @test iszero(AOC.process(plan, zeros(T, 3, 2)).limits)
        @test_throws ArgumentError AOC.process(plan, fill(T(Inf), 3, 1))
        @test_throws ArgumentError AOC.process(plan, reshape(T[floatmax(T), 0, -floatmax(T)], 3, 1))
        @test_throws DimensionMismatch AOC.process(plan, zeros(T, 3, 0))
    end
    @test_throws ArgumentError NeighbourFit(1, 2, 0)
    pos = [CartesianIndex(i, 1) for i in 1:3]
    @test_throws ArgumentError AOC.prepare(NeighbourFit(1, 1, 2), (pos, trusted, ones(3)))
    @test_throws ArgumentError AOC.prepare(NeighbourFit(1, 2, 2), (pos, trusted, zeros(3)))
end

@testset "Signed response and loading in feature coordinates" begin
    # Non-identity features separate the normalization of the covariance
    # from the normalization of the final sensor map.
    for T in (Float32, Float64)
        F = T[0 2; -3 0]
        plan = AOC.prepare(DifferentialModeFit(0.25), F)
        fill!(F, 0)
        @test !AOC.supports_inplace(plan)
        x = T[1 -1 0 0; 0 0 1 -1]
        z = T[2 -2 -3 3]
        fit = AOC.process(plan, (x, z))
        @test fit.matrix ≈ [1.6 -2.4]
        @test fit.feature_map ≈ [-1.2 -8/15]
        @test_throws ArgumentError AOC.process(plan, (zero(x), z))
        @test_throws ArgumentError AOC.process(plan, (x, fill(NaN, 1, 4)))
        @test_throws DimensionMismatch AOC.process(plan, (x, z[:, 1:3]))
        @test AOC.process(plan, (x, -z)).matrix ≈ -fit.matrix
    end
    @test_throws ArgumentError DifferentialModeFit(-1)
    @test_throws ArgumentError AOC.prepare(DifferentialModeFit(0), zeros(0, 1))
end
end
