module BoundedCalibrationTests
using AdaptiveOpticsCalibration, LinearAlgebra, SparseArrays, Test
import AdaptiveOpticsCalibration as C
const R = C.Reconstructors
const PR = C.PhaseRetrieval
const IM = C.InteractionMatrices

struct LinearRate{T,M<:AbstractMatrix{T}} <: PR.AbstractLiFTForwardModel{T}
    response::M
end
PR.coefficient_count(m::LinearRate) = size(m.response, 2)
PR.observation_axes(m::LinearRate) = (axes(m.response, 1),)
PR.allocate_photon_rate(m::LinearRate) = similar(m.response, size(m.response, 1))
PR.allocate_model_workspace(::LinearRate) = nothing
function PR.predict_photon_rate!(out, m::LinearRate, w, x)
    mul!(out, m.response, x)
    out .+= 10
end
function PR.analytic_photon_rate_jacobian!(out, m::LinearRate, w, x, indices)
    @assert length(indices) == 1
    j = only(indices)
    copyto!(out, view(m.response, :, j:j))
end

function exercise(device, sparse_device=identity)
    @testset "Bounded calibration $T" for T in (Float32, Float64)
        rtol = T === Float32 ? 2f-5 : 1e-10
        A = T[1 2 0; 3 1 1; 0 0 1; 0 1 -2; 2 1 1]
        b = T[2, -1, 3, 1, 4]
        M, rhs = device(A), device(b)
        method = R.IterativeFit(; rtol, max_iterations=32, damping=0.25)
        p = prepare(method, M)
        @test C.supports_inplace(p)
        out, w = C.allocate_result(p), C.allocate_workspace(p)
        foreach(v -> fill!(v, T(NaN)), w)
        process!(out, w, p, rhs)
        expected = (A' * A + T(0.25)^2 * I) \ (A' * b)
        @test Array(out.commands) ≈ expected rtol=5rtol
        @test out.relative_residual <= rtol
        # Independent SPECULA pseudo-inverse of the augmented system.
        @test Array(out.commands) ≈ T[-1.0492207992593745, 2.1726790222747785,
            1.3091828667323] rtol=5rtol
        large = T[1 2; 3 1; 0 -1] .* T(1e10)
        large_fit = prepare(R.IterativeFit(; rtol, max_iterations=20), device(large))
        @test Array(process(large_fit, device(large*T[1, -2])).commands) ≈ T[1, -2] rtol=5rtol
        @test process(p, device(zeros(T, 5))).iterations == 0
        previous = Array(out.commands)
        short = prepare(R.IterativeFit(; rtol, max_iterations=1), M)
        @test_throws ArgumentError process!(out, w, short, rhs)
        @test Array(out.commands) == previous
        @test_throws DimensionMismatch process(p, device(T[1]))
        @test_throws ArgumentError process!(out, w, p, w.image)
        @test_throws ArgumentError process(p, device(fill(T(NaN), 5)))
        singular = hcat(A[:, 1], A[:, 1])
        zero_damping = prepare(R.IterativeFit(; rtol, max_iterations=4), device(singular))
        @test Array(process(zero_damping, rhs).commands) ≈ pinv(singular)*b rtol=5rtol

        for cycle in (IM.ZonalPushPull(T[0.25, 0.1, 0.5]),
                      IM.HadamardPushPull(T[0.25, 0.1, 0.5]))
            spec = IM.ResponseSpecification(5)
            dense = prepare(cycle, spec)
            responses = reshape(T.(sin.(1:(5*dense.response_row_count))), :, 5)
            observed = device(permutedims(responses))
            visits = Int[]
            reader = (dest, k) -> (push!(visits, k); copyto!(dest, view(observed, :, k)))
            stream = prepare(IM.PairwiseDecode(cycle), (spec, rhs))
            @test !C.supports_inplace(stream)
            decoded = process(stream, reader)
            @test decoded.status === IM.StructuredValid
            if cycle isa IM.HadamardPushPull
                @test Array(decoded.matrix)[:, 1] ≈ T[-0.6564430369726002, -0.044537295504508356,
                    0.6694033929759007, -0.15025913711467997, -0.6256779739154227] rtol=5rtol
            end
            @test visits == collect(1:size(responses, 1))
            @test Array(decoded.matrix) ≈ process(dense, responses).matrix rtol=rtol
            @test_throws ArgumentError process(stream, (dest, k) -> nothing)
            @test_throws ErrorException process(stream, (dest, k) -> k == 2 ? error("lost") : fill!(dest, zero(T)))
        end

        # Two leading eigenvectors of a larger system, including an actual
        # restart. Seed both invariant directions and their lower neighbours.
        n = 12
        id = Matrix{T}(I, n, n)
        C0 = Diagonal(T.(n:-1:1))
        seed = id[:, 1:2] + T(0.2) .* id[:, 3:4]
        kl = prepare(ModalBases.PartialKL(2; rtol, max_iterations=10, remove_piston=false),
            (device(id), device(fill(true, n))))
        @test !C.supports_inplace(kl)
        r = process(kl, (device(Matrix(C0)), device(seed)))
        @test r.iterations == 2
        @test r.atmospheric_variances ≈ T[1, 11/12] rtol=5rtol
        V = Array(r.modal_to_command)
        @test V' * V / n ≈ I atol=5rtol
        @test V * V' / n ≈ id[:, 1:2] * id[:, 1:2]' atol=5rtol
        @test_throws ArgumentError process(kl, (device(id), device(zeros(T, n, 2))))
        @test_throws DimensionMismatch process(kl, (device(id), device(id[:, 1:1])))

        # Seven equal entries leave a nonzero roundoff residual when
        # projecting a constant seed in Float64 on a scalar CPU.
        eye7 = device(Matrix{T}(I, 7, 7))
        filtered = prepare(ModalBases.PartialKL(1; rtol, max_iterations=3),
            (eye7, device(fill(true, 7))))
        @test_throws ArgumentError process(filtered, (eye7, device(ones(T, 7, 1))))
        mixed = hcat(ones(T, 7), T[1, -1, 0, 0, 0, 0, 0])
        supported = Array(process(filtered, (eye7, device(mixed))).modal_to_command)
        @test abs(sum(supported)) <= 5rtol
        @test norm(supported) ≈ sqrt(T(7)) rtol=5rtol

        model = LinearRate(M)
        x = device(zeros(T, 3))
        indices = [3, 1]
        variance = T[1, 2, 4, 3, 1]
        step = PR.LiFTStep(; rtol, max_iterations=10)
        linear = prepare(step, (model, x, indices, device(variance)))
        data = device(b .+ T(10))
        @test C.supports_inplace(linear)
        answer = process(linear, data)
        weighted = A[:, indices] ./ sqrt.(variance)
        @test Array(answer.commands) ≈ weighted \ (b ./ sqrt.(variance)) rtol=5rtol
        @test answer.relative_residual <= rtol
        @test Array(answer.commands) ≈ T[0.25183374083129584, 0.8019559902200488] rtol=5rtol
        @test_throws ArgumentError prepare(step, (model, x, [1, 1], device(variance)))
        @test_throws ArgumentError prepare(step, (model, x, indices, device(zeros(T, 5))))
        @test_throws DimensionMismatch process(linear, x)

        S = sparse([1, 5], [2, 3], T[0.1, -0.2], 5, 3)
        target = A + S
        target[:, 1] .+= T(0.25) .* b
        X = Matrix(Diagonal(T[3, 2, 1]))
        Y = target * X
        corrected = process(prepare(R.EmpiricalCorrection(; rtol, max_rank=1),
            (M, sparse_device(S))), (device(X), device(Y)))
        hybrid = prepare(R.ResidualAction(), corrected)
        @test C.supports_inplace(hybrid)
        xnew = T[0.4, 0.3, -0.5]
        @test length(C.allocate_workspace(hybrid).rank) == 1
        held_out = Array(process(hybrid, device(xnew)))
        @test held_out ≈ target * xnew rtol=5rtol
        @test held_out ≈ T[1.23, 0.9, -0.2, 1.4, 1.1] rtol=5rtol
        noise = T[0.001, -0.003, 0.002]
        @test Array(process(hybrid, device(noise))) ≈ target * noise rtol=5rtol
        @test Array(process(hybrid', rhs)) ≈ target' * b rtol=5rtol
        @test_throws ArgumentError process!(rhs, hybrid, device(xnew .+ T(NaN)))
        @test Array(rhs) == b
        @test_throws DimensionMismatch process(hybrid, rhs)
    end
    @test_throws ArgumentError R.IterativeFit(rtol=0.1, max_iterations=0)
    @test_throws ArgumentError R.IterativeFit(rtol=0.1, max_iterations=3, damping=-1)
    @test_throws ArgumentError R.EmpiricalCorrection(rtol=0.01, max_rank=0)
    @test_throws ArgumentError ModalBases.PartialKL(0; rtol=0.01, max_iterations=2)
    @test_throws ArgumentError Tomography.VonKarmanTomography(rtol=1e-3, max_iterations=4, radial_samples=1)
end
end
