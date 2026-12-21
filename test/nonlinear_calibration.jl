module NonlinearCalibrationTests

using Test, LinearAlgebra
import AdaptiveOpticsCalibration as C
const PR = C.PhaseRetrieval
const FC = C.FocalPlaneWavefrontControl

function exercise(device)
    @testset "Nonlinear directional reconstruction and bounded products $T" for T in (Float32, Float64)
        D = T[1 0; 0 1; 1 1; 1 -1]
        A = device(D)
        # Rates are the square of a field with positive, nonzero bias.
        function builder()
            J = similar(A)
            function refresh!(rate, x)
                mul!(rate, A, x)
                rate .+= T(2)
                J .= T(2) .* rate .* A
                rate .= abs2.(rate)
            end
            return J, refresh!
        end
        rtol = T === Float32 ? T(2e-5) : T(1e-10)
        method(k) = PR.DirectionalLiFT(; rtol, max_iterations=12,
            step_atol=rtol, outer_iterations=k, damping=T(0.01))
        spec = (builder, device(zeros(T, 2)), [1, 2], device(T[1, 2, 3, 4]))
        plan = C.prepare(method(12), spec)
        truth = T[0.6, -0.35]
        data = device((T(2) .+ D * truth).^2)
        out = C.process(plan, data)
        @test Array(out.coefficients) ≈ truth atol=2rtol
        @test out.relative_normal_residual <= rtol
        @test out.weighted_residual < 10rtol
        @test out.iterations > 1
        saved = copy(out.coefficients)
        @test_throws ArgumentError C.process!(out, C.prepare(method(1), spec), data)
        @test out.coefficients == saved
        @test_throws ArgumentError C.process!(out, plan, -data)
        @test out.coefficients == saved
        # An undamped full step from field 0.1 overshoots the target.
        backtracking = C.prepare(method(16), (builder, device(T[-1.9, 0]), [1, 2], spec[4]))
        @test norm(C.process(backtracking, device(fill(T(4), 4))).coefficients) < 3rtol
        w = C.allocate_workspace(plan)
        @test_throws ArgumentError C.process!(out, merge(w, (; x=out.coefficients)), plan, data)
        @test C.process!(out, w, plan, device(fill(T(4), 4))) === out
        @test iszero(norm(out.coefficients))
        @test C.process!(out, plan, data) === out
        @test out.coefficients == saved
        @test_throws ArgumentError C.prepare(method(3), (builder, spec[2], [1, 1], spec[4]))
        @test_throws DimensionMismatch C.process(plan, spec[2])

        MB = C.ModalBases
        seed = device(Matrix{T}(I, 3, 3))
        variances = device(Matrix(Diagonal(T[6, 3, 1])))
        mask = device(fill(true, 3))
        for width in (1, 2, 3)
            kl = C.prepare(MB.PartialKL(2; rtol, max_iterations=3, block_size=width,
                remove_piston=false), (seed, mask))
            result = C.process(kl, (variances, seed))
            if width == 1
                apply! = function (y, x)
                    @test typeof(x) === typeof(y) === typeof(kl.pupil)
                    mul!(y, variances, x)
                end
                @test C.process(kl, (apply!, seed)).atmospheric_variances ≈ T[2, 1]
            end
            @test result.atmospheric_variances ≈ T[2, 1] rtol=rtol
            R = C.Reconstructors
            trial = R.ProjectedTrial(variances, device(ones(T, 3)),
                device(zeros(T, 3, 0)), seed; valid=mask, block_size=width)
            proj = C.prepare(R.ProjectedAction(; rtol), trial)
            @test Array(C.process(proj, device(T[6, 6, 3]))) ≈ T[1, 2, 3] rtol=rtol
        end
        @test_throws ArgumentError MB.PartialKL(2; rtol, max_iterations=1, block_size=0)
    end

    @testset "Streamed QR $T" for T in (Float32, Float64)
        p = C.prepare(FC.PairwiseProbing(), FC.ProbeSpecification(2, 3; precision=T))
        field = Complex{T}[1+2im, 1-2im]
        plus = Complex{T}[1 im 1+im; 1 2 3]
        minus = -T(0.5) .* plus
        positive, negative = abs2.(field .+ plus), abs2.(field .+ minus)
        variance = T[1 3 4; 2 1 4]
        valid = Bool[1 1 1; 1 0 1]
        positive[2, 2] = T(NaN)
        reference = C.process(p, FC.PairwiseProbeInputs(positive, negative, plus, minus;
            variance, valid, unprobed_intensity=abs2.(field)))
        function stream(count)
            FC.ProbeStream(device(zeros(T, 2)); weighted=true,
                    unprobed_intensity=abs2.(field)) do consume!
                for j in 1:count
                    col(x) = device(x[:, j:j])
                    consume!(FC.PairwiseProbeInputs(col(positive), col(negative),
                        col(plus), col(minus); variance=col(variance), valid=col(valid)))
                end
            end
        end
        out = C.process(p, stream(3))
        @test out.rank == [2, 1]
        @test isnan(out.field[2])
        @test out.used_pair_count == [3, 2]
        @test out.field[1] ≈ field[1]
        @test out.covariance[:, 1] ≈ reference.covariance[:, 1]
        @test out.singular_values ≈ reference.singular_values atol=50eps(T)
        @test abs(out.incoherent_intensity[1]) < 50eps(T)
        @test out.residual[1] < 50eps(T)
        @test_throws ArgumentError C.process!(out, p, stream(2))
        @test out.field[1] ≈ field[1]
        @test C.process!(out, nothing, p, stream(3)) === out
    end
end

end
