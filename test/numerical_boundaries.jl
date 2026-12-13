module NumericalBoundaryTests

using AdaptiveOpticsCalibration: prepare, process, process!
using AdaptiveOpticsCalibration.Diagnostics: HeldOutReconstruction
using AdaptiveOpticsCalibration.InteractionMatrices: CentralDifference
using AdaptiveOpticsCalibration.Reconstructors:
    ModalReconstructor, ModalReconstructorInputs, ReconstructorSpecification,
    SVDReconstructorInputs, TikhonovInverse, spectral_gains
using Test

# SPECULA 4376e0ebc6867d0c7f0432d44d37b8ba714300aa, CPU Float64 ImCalibrator.
# One mode, two measurements at ±0.5 gave [-2, 2] for the first pair.
# Integer conversion, invalid inputs and extreme regularization use analytic checks.
@testset "Signed differences widen detector counts before subtraction" begin
    half = prepare(CentralDifference(Float16(1)), 1)
    @test process(half, (UInt16[65535], UInt16[0])) == Float16[32768]
    for F in (Float32, Float64)
        plan = prepare(CentralDifference(F(0.5)), 2)
        for (positive, negative, expected) in (
            (UInt16[1, 3], UInt16[3, 1], F[-2, 2]),
            (Int16[30000, -30000], Int16[-30000, 30000], F[60000, -60000]),
            (UInt16[0, 65535], UInt16[65535, 0], F[-65535, 65535]),
            (UInt64[typemax(UInt64), 0], UInt64[typemax(UInt64) - 1, 1], F[1, -1]),
        )
            pair = (view(positive, :), negative)
            @test process(plan, pair) == expected
            out = fill(F(NaN), 2)
            @test process!(out, nothing, plan, pair) === out
            @test out == expected
        end
        @test_throws ArgumentError process!(zeros(UInt16, 2), plan, (ones(2), zeros(2)))
    end
end

@testset "Held-out branch products use a common floating representation" begin
    p = prepare(HeldOutReconstruction(), 1)
    matrices = (fill(UInt16(300), 1, 1), fill(0.25f0, 1, 1))
    residuals = (UInt16[300], Float32[2])
    integer = process(p, ((matrices[1],), (residuals[1],), [90000.0]))
    @test integer.estimate == [90000.0]
    @test iszero(integer.reconstruction_error)
    command = [90000.5]
    for order in (identity, reverse)
        r = process(p, (order(matrices), order(residuals), command))
        @test r.estimate == command
        @test iszero(r.reconstruction_error)
    end
    @test_throws ArgumentError process(p, (matrices, (UInt16[300], [NaN]), command))
    @test_throws ArgumentError process(p, ((fill(Inf, 1, 1),), ([1.0],), command))
end

@testset "Invalid observations outside the fit cannot poison modal diagnostics" begin
    p = prepare(ModalReconstructor(1:1, 1:1; rtol=1e-6), ReconstructorSpecification(2, 2))
    good = [1.0 0; 0 1]
    for x in (NaN, Inf), pair in (([1.0 0; 0 x], good), (good, [1.0 0; 0 x]))
        full_poke, half_poke = pair
        @test_throws ArgumentError process(p, pair)
        @test_throws ArgumentError process(p, ModalReconstructorInputs(; full_poke, half_poke))
    end
end

@testset "Tikhonov gain remains representable near the floating limits" begin
    for T in (Float32, Float64)
        large = T(0.75) * floatmax(T)
        small = floatmin(T)
        for (σ, λ) in ((large, large), (large * T(0.9), large),
                (small, small), (small, 2small), (T(2), zero(T)))
            p = prepare(TikhonovInverse(λ), ReconstructorSpecification(1, 1, T))
            fit = process(p, SVDReconstructorInputs(fill(σ, 1, 1)))
            expected = T(big(σ) / (big(σ)^2 + big(λ)^2))
            @test only(spectral_gains(fit)) ≈ expected rtol=8eps(T)
        end
    end
end

end
