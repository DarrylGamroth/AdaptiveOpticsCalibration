module OperatorCalibrationTests

using Test, LinearAlgebra, SparseArrays
import AdaptiveOpticsCalibration as C
import KernelAbstractions as KA
const P = C.ProbeBases
const M = C.ModalBases
const R = C.Reconstructors
const IM = C.InteractionMatrices

function exercise(device, backend, sparse_storage=identity)
    @testset "Indexed and bounded probe generation" begin
        spec = P.SpatialSinusoidalSpecification(Float32[0 0; 0.125 0; 0.375 0.25],
            Float32[1 0; 0 1])
        for (method, geometry) in (
            (P.ZonalPushPull(Float32[1, 2, 3]), nothing),
            (P.HadamardPushPull(Float32[1, 2, 3]), nothing),
            (P.SpatialSinusoidalPushPull(Float32[1, 2, 3, 4];
                normalization=:peak, minimum_sampled_peak=1e-5), spec),
            (P.SpatialSinusoidalPushPull(Float32[1, 2, 3, 4];
                normalization=:none, minimum_sampled_peak=1e-5), spec),
        )
            dense = C.process(C.prepare(method, geometry), nothing).commands
            target = isnothing(backend) ? geometry : C.KernelExecution(geometry, backend)
            plan = C.prepare(P.ProbeBlocks(method), target)
            last = size(dense, 1)
            A = device(zeros(Float32, 2, 3))
            F = Float32[1 2 3; -1 0 2]
            fit = C.prepare(R.StreamedCorrection(; rtol=1f-5, max_rank=2), (A, nothing, plan))
            read_pair!(out, j, sign) = copyto!(out, sign .* (F * dense[2j-1, :]))
            operator = C.process(fit, read_pair!)
            explicit = C.prepare(R.StreamedCorrection(; rtol=1f-5, max_rank=2),
                (A, nothing, device(copy(dense[1:2:end, :]'))))
            reference = C.process(explicit, read_pair!)
            for (action, ref) in ((operator, reference), (operator', reference'))
                x = device(ones(Float32, size(action, 2)))
                y = similar(x, size(action, 1))
                mul!(y, action, x)
                @test Array(y) ≈ Array(mul!(similar(y), ref, x)) atol=3f-5
            end
            if isnothing(geometry)
                @test fit.commands === plan
                @test Array(fit.directions.indices) == [3, 2]
                @test length(fit.weights) == 2
                truth = Float32[0 2 3; 0 0 2]
                action = C.prepare(R.ResidualAction(), operator)
                @test Array(C.process(action, device(ones(Float32, 3)))) ≈ truth * ones(Float32, 3)
                @test Array(C.process(action', device(ones(Float32, 2)))) ≈ truth' * ones(Float32, 2)
            end
            @test plan.exposure_count == last
            @test Array(C.process(plan, last)) ≈ dense[end, :] atol=2f-6
            out = device(fill(Float32(NaN), 3))
            for j in 1:last
                @test C.process!(out, nothing, plan, j) === out
                @test Array(out) ≈ dense[j, :] atol=2f-6
            end
            @test Array(C.process(plan, 2:5)) ≈ dense[2:5, :] atol=2f-6
            @test_throws ArgumentError C.process(plan, 0)
            @test_throws ArgumentError C.process(plan, 2:1)
            @test_throws ArgumentError C.process(plan, last + 1)
            @test_throws DimensionMismatch C.process!(reshape(out, 1, :), plan, 1:2)
            @test_throws ArgumentError C.process!(view(first(plan.data), 1:3), plan, 1)
        end
    end
    @testset "Operator composition and empirical fits" begin
        target = isnothing(backend) ? nothing : C.KernelExecution(nothing, backend)
        probes = C.prepare(P.ProbeBlocks(P.HadamardPushPull(ones(Float32, 4))), target)
        fit = C.prepare(R.StreamedCorrection(; rtol=1f-5, max_rank=2),
            (device(zeros(Float32, 2, 4)), nothing, probes))
        @test Array(fit.directions.indices) == [1, 2]
        @test_throws ArgumentError C.process(fit, (out, j, sign) -> nothing)
        for T in (Float32, Float64)
            tol = 100eps(T)
            A = T[1 2; 3 4; -2 1]
            B = T[0 1; -1 2]
            x = T[1, -2]
            mask = Bool[true, false, true]
            synthesis = C.prepare(M.ModalSynthesis(), (device(A), device(B)))
            @test size(synthesis) == (3, 2)
            @test Array(C.process(synthesis', device(T[1, 2, 3]))) ≈ (A*B)' * T[1, 2, 3]
            gram_action = C.prepare(M.InfluenceGram(device(mask)), device(A))
            @test Array(C.process(gram_action', device(x))) ≈ A' * (mask .* (A * x))
            gram = C.prepare(M.InfluenceGram(device(mask)), device(A))
            out = C.allocate_result(gram)
            work = C.allocate_workspace(gram)
            @test C.process!(out, work, gram, device(x)) === out
            expected = A' * (mask .* (A * x))
            @test Array(out) ≈ expected rtol=tol
            @test expected == T[5, -10]  # SPECULA CPU graph_matmul reference
            @test_throws ArgumentError C.process!(out,
                (intermediate=work.intermediate, staged=out), gram, device(x))
            @test_throws ArgumentError C.process!(out, gram, out)
            @test_throws ArgumentError C.process!(out, gram, device(T[Inf, 1]))
            @test Array(out) ≈ expected rtol=tol
            @test_throws DimensionMismatch C.process(gram, device(T[1]))
            @test_throws ArgumentError C.prepare(M.InfluenceGram(device(fill(false, 3))), device(A))
            @test Array(C.process(C.prepare(M.InfluenceGram(), device(A)), device(x))) ≈ A' * A * x
            synthesis = C.prepare(M.ModalSynthesis(), (device(A), device(B)))
            @test Array(C.process(synthesis, device(x))) ≈ A * B * x rtol=tol

            # Non-square grid, signed sparse term and rank-one model mismatch.
            model = R.SeparableMap(device(A), device(B))
            S = zeros(T, 6, 4)
            S[2, 4] = -1
            truth = kron(B, A) + S
            truth[:, 1] .+= T[1, -2, 3, 1, 0, -1]
            X = T[1 -2; 0 0; 0 0; 0 0]
            plan = C.prepare(R.EmpiricalCorrection(rtol=1e-4), (model, sparse_storage(sparse(S))))
            examples = device(X), device(truth * X)
            fitted = C.process(plan, examples)
            @test size(fitted.directions, 2) == 1
            fill!(examples[1], T(NaN))
            fill!(examples[2], T(NaN))
            u, v = T[2, 1, 0, -3], T[1, 2, 0, -1, 4, 1]
            y, w = device(fill(T(NaN), 6)), device(fill(T(NaN), 4))
            @test mul!(y, fitted, device(u)) === y
            @test mul!(w, fitted', device(v)) === w
            @test Array(y) ≈ truth * u rtol=tol
            @test Array(y) ≈ T[-4, -13, 3, -14, -34, -5] rtol=tol
            @test Array(w) ≈ T[-14, -15, 25, 38] rtol=tol
            @test_throws ArgumentError mul!(view(fitted.left, :, 1), fitted, device(u))
            @test Array(w) ≈ truth' * v rtol=tol
            @test dot(Array(y), v) ≈ dot(u, Array(w)) atol=tol
            if isnothing(backend)
                @test Matrix(model) == kron(B, A)
                @test Matrix(fitted) ≈ truth rtol=tol
            end
            @test_throws ArgumentError C.process(plan, (device(zero(X)), device(truth * X)))
            @test_throws ArgumentError R.EmpiricalCorrection(rtol=zero(T))
            @test_throws DimensionMismatch C.prepare(R.EmpiricalCorrection(rtol=T(1e-3)),
                (model, device(A)))
            # A second, weak but nonzero direction falls below the relative cutoff.
            weak = T[1 0; 0 1e-6; 0 0; 0 0]
            truncated = C.process(C.prepare(R.EmpiricalCorrection(rtol=T(1e-3)), model),
                (device(weak), device(truth * weak)))
            @test size(truncated.directions, 2) == 1
            @test_throws ArgumentError C.process(plan, examples)
            @test_throws DimensionMismatch C.process(plan, (device(X), device(X)))
            @test_throws DimensionMismatch mul!(w, model, device(x))
            weights = T[1, 0, 2, 1, -1, 0]
            grid = R.SeparableMap(device(A), device(B); weights=device(weights))
            empty_rank = R.CorrectedMap(grid, nothing, device(zeros(T, 6, 0)), device(zeros(T, 4, 0)))
            dense = weights .* kron(B, A)
            @test_throws DimensionMismatch R.SeparableMap(A, B; weights=T[1])
            @test_throws ArgumentError R.SeparableMap(A, B; weights=fill(T(NaN), 6))
            if isnothing(backend)
                @test Matrix(grid) == dense
            end
            for (map, reference) in ((grid, dense), (empty_rank, dense),
                    (model, kron(B, A)), (fitted, truth))
                action = C.prepare(R.ResidualAction(), map)
                @test C.supports_inplace(action)
                for (p, matrix, input) in ((action, reference, u), (action', reference', v))
                    output = C.allocate_result(p)
                    workspace = C.allocate_workspace(p)
                    for (work, data) in ((workspace, input), (C.allocate_workspace(p), -input),
                            (workspace, 2input))
                        fill!(output, T(NaN))
                        C.process!(output, work, p, device(data))
                        @test Array(output) ≈ matrix * data rtol=tol
                    end
                    @test Array(C.process(p, device(input))) ≈ matrix * input rtol=tol
                end
                @test dot(Array(C.process(action, device(u))), v) ≈
                    dot(u, Array(C.process(action', device(v)))) atol=tol
                method = R.WeightedFit(rtol=T(100eps(T)), max_iterations=40, damping=1)
                fitplan = C.prepare(method, (map, device(ones(T, 6)), device(ones(T, 4)), y))
                estimate = C.allocate_result(fitplan)
                work = C.allocate_workspace(fitplan)
                ref = (reference' * reference + I) \ (reference' * v)
                for sign in (-1, 1)
                    C.process!(estimate, work, fitplan, device(sign * v))
                    @test Array(estimate.commands) ≈ sign * ref rtol=5000eps(T)
                end
            end
            p = C.prepare(R.ResidualAction(), grid)
            out = device(fill(T(7), 6))
            for bad in (out, vec(grid.vertical), grid.weights, view(out, :))
                @test_throws ArgumentError C.process!(out, (bad,), p, device(u))
                @test Array(out) == fill(T(7), 6)
            end
            @test_throws ArgumentError C.process!(similar(w), (w, out), p', out)
            @test_throws DimensionMismatch C.process!(out, (device(u),), p, device(u))
            C.process!(out, p, device(u))
            @test Array(out) ≈ dense * u rtol=tol
        end
    end
end

function fast_decoder()
    @testset "Linear storage for indexed exposures" begin
        n = 7720
        blocks = C.prepare(P.ProbeBlocks(P.HadamardPushPull(ones(Float32, n))))
        @test blocks.exposure_count == 16384
        @test Base.summarysize(blocks) < 2 * sizeof(Float32) * n
        @test length(C.process(blocks, blocks.exposure_count)) == n
    end
    @testset "Fast signed Sylvester decoding" begin
        for T in (Float32, Float64), n in (1, 4, 15, 128)
            a = T.(1:n) ./ T(n)
            plan = C.prepare(IM.HadamardPushPull(a), IM.ResponseSpecification(3))
            commands = C.process(C.prepare(P.HadamardPushPull(a)), nothing).commands
            D = reshape(T.(1:(3n)), 3, n)
            responses = commands * D' .+ T(0.25)
            out = C.allocate_result(plan)
            scratch = IM.FastHadamardWorkspace(plan)
            @test C.process!(out, scratch, plan, responses) === out
            @test out.status === IM.StructuredValid
            @test out.matrix ≈ D rtol=200eps(T)
            @test out.matrix ≈ C.process(plan, responses).matrix rtol=200eps(T)
            saved = copy(out.matrix)
            responses[1] = T(NaN)
            @test C.process!(out, scratch, plan, responses).status === IM.StructuredNonFiniteResponse
            @test out.matrix == saved
            responses[1], responses[2] = floatmax(T), -floatmax(T)
            @test C.process!(out, scratch, plan, responses).status === IM.StructuredNonFiniteCalculation
            @test out.matrix == saved
        end
    end
end
end
