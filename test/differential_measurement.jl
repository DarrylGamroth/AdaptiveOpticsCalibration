module DifferentialMeasurementTests

using AdaptiveOpticsCalibration, Test
using AdaptiveOpticsCalibration.InteractionMatrices: CentralDifference, DifferentialMeasurement
using AdaptiveOpticsCalibration: allocate_workspace

@testset "Signed calibration responses" begin
    @test_throws ArgumentError DifferentialMeasurement(())
    @test_throws ArgumentError DifferentialMeasurement((0.0,))
    @test_throws ArgumentError DifferentialMeasurement((Inf,))
    for T in (Float32, Float64)
        method = DifferentialMeasurement((one(T), -one(T)))
        @test_throws ArgumentError prepare(method, (0, 3))
        plan = prepare(method, (2, 3))
        f = T[1 2 3; 4 5 6]
        u = T[0 1 5; 6 4 0]
        result = fill(T(NaN), 6)
        work = allocate_workspace(plan)
        @test process!(result, work, plan, (f, u)) === result
        @test result == T[1, 1, -2, -2, 1, 6]
        @test process(prepare(DifferentialMeasurement((one(T),)), size(f)), (f,)) ==
            T[1, 2, 3, 4, 5, 6]
        slope = prepare(CentralDifference(T(0.25)), 6)
        @test process(slope, (result, process(plan, (u, f)))) == 4result
        @test_throws DimensionMismatch process(plan, (f,))
        @test_throws DimensionMismatch process(plan, (transpose(f), u))
        @test_throws ArgumentError process!(result, result, plan, (f, u))
        @test_throws ArgumentError process!(vec(f), work, plan, (f, u))
        @test_throws ArgumentError process!(result, vec(f), plan, (f, u))
        f[end] = T(NaN)
        @test_throws ArgumentError process!(result, work, plan, (f, u))
        @test result == T[1, 1, -2, -2, 1, 6]
        f[end] = floatmax(T)
        u[end] = -floatmax(T)
        @test_throws ArgumentError process(plan, (f, u))
    end
end
end
