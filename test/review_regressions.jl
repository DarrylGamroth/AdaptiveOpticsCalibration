module CalibrationReviewTests

using LinearAlgebra, Test
import AdaptiveOpticsCalibration as C
using AdaptiveOpticsCalibration.PhaseRetrieval
const P = C.PhaseRetrieval
const F = C.FocalPlaneWavefrontControl
const R = C.Reconstructors

function exercise(device)
    @testset "Probe differences $T" for T in (Float32, Float64)
        p = C.prepare(F.PairwiseProbing(), F.ProbeSpecification(1, 2; precision=T))
        field = Complex{T}[1 im]
        for (a, b) in ((typemax(UInt64), typemax(UInt64)-1),
                (typemin(Int64), typemin(Int64)+1), (UInt64(0), Int64(-1)),
                (typemax(UInt64), typemin(Int64)))
            plus, minus = fill(a, 1, 2), fill(b, 1, 2)
            expected = T(big(a) - big(b)) * Complex{T}(0.25, 0.25)
            stream = F.ProbeStream(device(zeros(T, 1))) do consume
                for j in 1:2
                    consume(F.PairwiseProbeInputs(device(plus[:, j:j]), device(minus[:, j:j]),
                        device(field[:, j:j]), device(-field[:, j:j])))
                end
            end
            @test only(C.process(p, stream).field) ≈ expected
            if device === Array
                inputs = F.PairwiseProbeInputs(plus, minus, field, -field)
                result = C.allocate_result(p)
                @test C.process!(result, p, inputs) === result
                @test only(result.field) ≈ expected
            end
        end
    end

    @testset "Scaled normal residual $T" for T in (Float32, Float64)
        a = T === Float32 ? 1f-24 : 1e-180
        A, b = device(fill(a, 1, 1)), device(T[a])
        for damping in (zero(T), a)
            fit = (; rtol=T(1e-4), max_iterations=5, damping)
            for p in (C.prepare(R.IterativeFit(; fit...), A),
                    C.prepare(R.WeightedFit(; fit...), (A, device(T[1]), device(T[1]), b)))
                w, r = C.allocate_workspace(p), C.allocate_result(p)
                @test C.process!(r, w, p, b) === r
                expected = BigFloat(a)^2 / (BigFloat(a)^2 + BigFloat(damping)^2)
                @test only(Array(r.commands)) ≈ T(expected) rtol=1e-4
                @test r.iterations == 1 && r.relative_residual <= fit.rtol
                @test C.process!(r, w, p, device(T[0])).iterations == 0
            end
        end
        orthogonal = C.prepare(R.IterativeFit(; rtol=T(1e-4), max_iterations=5),
            device(reshape(T[a, 0], 2, 1)))
        @test C.process(orthogonal, device(T[0, a])).iterations == 0
    end
end

struct UnitRate <: AbstractLiFTForwardModel{Float64} end
P.coefficient_count(::UnitRate) = 1
P.observation_axes(::UnitRate) = (Base.OneTo(1),)
P.allocate_model_workspace(::UnitRate) = nothing
P.allocate_photon_rate(::UnitRate) = zeros(1)
P.predict_photon_rate!(out, ::UnitRate, ::Nothing, a) = (out .= 1 .+ a)
P.analytic_photon_rate_jacobian!(J, ::UnitRate, ::Nothing, a, idx) = fill!(J, 1.)

function reference()
    @testset "Requested LiFT damping" begin
        spec = LiFTSpecification(UnitRate(), LiFTPhotonRate(); read_noise_std=1.)
        for mode in (LiFTSolveAuto(), LiFTSolveQR(), LiFTSolveNormalEquations()),
                (damping, iterations, load, value) in (
                    (LiFTDampingNone(), 1, 0., 1.),
                    (LiFTLevenbergMarquardt(lambda0=9.), 1, 9., 0.1),
                    (LiFTAdaptiveLevenbergMarquardt(lambda0=9.), 2, 4.5, 0.1 + 0.9 / (1 + 4.5 * 1.1^2)))
            p = C.prepare(LiFT(; iterations, solve_mode=mode, damping,
                weighting=LiFTReadNoiseWeighting(),
                model_scaling=LiFTPhysicalRatePreservation()), spec)
            r = C.process(p, LiFTInputs([2.]))
            @test only(r.coefficients) ≈ value
            @test r.diagnostics.regularization == load
            @test r.diagnostics.used_qr == !(mode isa LiFTSolveNormalEquations)
        end
    end
    @testset "Borrowed diagonal storage" begin
        w, h, b = [1., 2.], [2., 1.], [3., 4.]
        p = C.prepare(R.WeightedFit(rtol=1e-9, max_iterations=5),
            (Matrix{Float64}(I, 2, 2), Diagonal(w), Diagonal(h), zeros(2)))
        for v in (w, h)
            r, scratch = C.allocate_result(p), C.allocate_workspace(p)
            r.commands = v
            @test_throws ArgumentError C.process!(r, scratch, p, b)
            r = C.allocate_result(p)
            @test_throws ArgumentError C.process!(r, merge(scratch, (; rhs=v)), p, b)
            @test w == [1., 2.] && h == [2., 1.]
            @test C.process!(r, scratch, p, b).commands ≈ 0.8 .* b
        end
    end
    @testset "Finite central differences" begin
        for (a, x) in ((1., floatmax(Float32)), (1e300, floatmax(Float64)))
            p = C.prepare(C.InteractionMatrices.CentralDifference(a), 3)
            pos, neg = [x, -x, x], [-x, x, prevfloat(x)]
            expected = Float64.((BigFloat.(pos) - BigFloat.(neg)) ./ (2big(a)))
            out = C.allocate_result(p)
            @test C.process!(out, nothing, p, (pos, neg)) === out
            @test out ≈ expected
            @test out[3] ≈ expected[3]
        end
        p = C.prepare(C.InteractionMatrices.CentralDifference(0.5), 1)
        @test isinf(only(C.process(p, ([floatmax()], [-floatmax()]))))
    end
end

end
