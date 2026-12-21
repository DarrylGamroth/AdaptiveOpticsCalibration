module OperatorFitTests

using Test, LinearAlgebra
import AdaptiveOpticsCalibration as C
const R = C.Reconstructors
const M = C.Misregistration

function exercise(device)
    @testset "Streaming and transformed fits $T" for T in (Float32, Float64)
        tol = T === Float32 ? 2f-5 : 1e-10
        D = T[1 2 0; 3 1 1; 0 0 1; 0 1 -2; 2 1 1]
        b = T[2, -1, 3, 1, 4]
        S = zeros(T, 5, 3)
        S[1, 2] = T(0.1)
        X = T[3 1 0 0; 0 2 0 1; 0 0 1 0]
        Y = (D + S) * X + T(0.2) .* b * T[1 0 -1 0]
        Y .+= T(0.001) .* reshape(T.(sin.(1:20)), 5, 4)
        A, x, y, rhs = device(D), device(X), device(Y), device(b)
        base = (A, device(S))
        streamed = C.prepare(R.StreamedCorrection(rtol=tol, max_rank=2), (base..., x))
        batch = C.process(C.prepare(R.EmpiricalCorrection(rtol=tol, max_rank=2), base), (x, y))
        visits = Int[]
        function read_pair!(out, j, sign)
            push!(visits, sign * j)
            out .= T(3) .+ sign .* view(y, :, j)
        end
        fill!(x, T(NaN))
        fit = C.process(streamed, read_pair!)
        @test visits == [1,-1,2,-2,3,-3,4,-4]
        @test size(fit.left) == (5, 2)
        F = svd(X)
        expected = D + S + (Y - (D + S) * X) * F.V[:, 1:2] *
            Diagonal(inv.(F.S[1:2])) * F.U[:, 1:2]'
        q = device(T[0.4, 0.3, -0.5])
        @test Array(fit * q) ≈ expected * Array(q) rtol=tol
        # Float64 SPECULA references and mappings are recorded in MIGRATION.md.
        @test Array(fit * q) ≈ [1.0665495691510865, 0.9818590108039806,
            -0.44511567804518753, 1.3182509010129428, 0.6729309929381493] rtol=tol
        @test Array(fit * q) ≈ Array(batch * q) rtol=tol
        @test Array(fit' * rhs) ≈ Array(batch' * rhs) rtol=tol
        @test_throws ArgumentError C.process(streamed, (dest, j, sign) -> nothing)
        @test_throws ErrorException C.process(streamed, (dest, j, sign) -> error("lost pair"))
        @test_throws ArgumentError C.prepare(R.StreamedCorrection(rtol=tol, max_rank=1), (base..., x))
        @test_throws DimensionMismatch C.prepare(R.StreamedCorrection(rtol=tol, max_rank=1),
            (base..., device(ones(T, 4, 1))))

        for diagonal in (true, false)
            W = Matrix(Diagonal(T[1,2,1,1,3]))
            B = Matrix(Diagonal(T[0.5,1,2]))
            if !diagonal
                W[2, 1], B[1, 3] = T(0.4), T(-0.2)
            end
            L, H = diagonal ? (device(diag(W)), device(diag(B))) : (device(W), device(B))
            method = R.WeightedFit(rtol=tol, max_iterations=20, damping=0.25)
            p = C.prepare(method, (A, L, H, rhs))
            expected = B * ([W * D * B; T(0.25)*I(3)] \ [W*b; zeros(T, 3)])
            r = C.process(p, rhs)
            spec = R.ReconstructorSpecification(5, 3, T)
            Cn = inv(W' * W)
            prior = B * B'
            mapfit = C.prepare(R.MAPReconstructor(prior_weight=T(0.25)^2), spec)
            tikhonov = C.prepare(R.StrokeWeightedTikhonov(3; tikhonov_scale=T(0.25)), spec)
            mapp = C.process(mapfit, R.MAPReconstructorInputs(D, Cn, prior))
            stroke_fit = C.process(tikhonov, R.StrokeWeightedReconstructorInputs(D, Cn, inv(prior)))
            @test Array(r.commands) ≈ C.reconstructor(mapp) * b rtol=5tol
            @test Array(r.commands) ≈ C.reconstructor(stroke_fit) * b rtol=5tol
            @test Array(r.commands) ≈ expected rtol=5tol
            specula = diagonal ? [-1.9538868711540367, 3.841406450957259, 2.739906896046695] :
                [-1.9279393848137396, 3.436886434507093, 2.815163201614714]
            @test Array(r.commands) ≈ specula rtol=5tol
            @test r.relative_residual <= tol
            w = C.allocate_workspace(p)
            @test C.process!(r, w, p, device(zeros(T, 5))).iterations == 0
            @test all(iszero, Array(r.commands))
            @test C.process!(r, p, rhs) === r
            @test_throws ArgumentError C.process!(r, w, p, w.rhs)
            @test_throws DimensionMismatch C.process(p, q)
            @test_throws ArgumentError C.process(p, device(fill(T(NaN), 5)))
            @test Array(r.commands) ≈ expected rtol=5tol
        end
        @test_throws ArgumentError C.prepare(R.WeightedFit(rtol=tol, max_iterations=4),
            (A, device(zeros(T, 5)), q, rhs))

        PR, FP = C.PhaseRetrieval, C.FocalPlaneWavefrontControl
        prediction, variance = device(fill(T(5), 5)), device(T[1,2,4,3,1])
        method = PR.DirectionalLiFTStep(; rtol=tol, max_iterations=16)
        V = device(reshape(T[1, 2], 2, 1))
        H = device(Matrix{T}(I, 2, 2))
        grid() = R.SeparableMap(V, H)
        data = device(T[1, 2, 3, 4])
        optical = C.prepare(method, (grid, zero(data), device(ones(T, 4)), 2))
        work = C.allocate_workspace(optical)
        out = C.allocate_result(optical)
        bad = merge(work, (; solve=merge(work.solve, (; forward=(data,)))))
        @test_throws ArgumentError C.process!(out, bad, optical, data)
        @test Array(data) == T[1, 2, 3, 4]
        C.process!(out, work, optical, data)
        @test Array(out.commands) ≈ T[1, 2.2] rtol=tol
        optical = C.prepare(method, (() -> A, prediction, variance, 3))
        w = C.allocate_workspace(optical)
        result = C.allocate_result(optical)
        data = prediction + rhs
        sigma = sqrt.(Array(variance))
        @test Array(C.process!(result, w, optical, data).commands) ≈
            (D ./ sigma) \ (b ./ sigma) rtol=5tol
        @test Array(result.commands) ≈ [-0.6245059288537547, 1.7312252964426884,
            1.4031620553359692] rtol=5tol
        @test C.process!(result, w, optical, prediction).iterations == 0
        other = C.prepare(method, (() -> A, data, variance, 3))
        @test_throws ArgumentError C.process!(result, w, other, prediction)
        @test_throws DimensionMismatch C.process(optical, q)
        @test_throws ArgumentError C.prepare(method, (() -> A, prediction, -variance, 3))
        @test_throws ArgumentError C.process!(result, merge(w, (; rhs=data)), optical, data)
        G = complex.(D, reverse(D; dims=1))
        field = complex.(b, T[1,0,-1,0,2])
        target = device(fill(Complex{T}(0.1,0.2), 5))
        weights = T[1,0,2,1,1]
        stroke = T[1,2,3]
        E = vcat(real.(G), imag.(G))
        efc = FP.DirectionalEFC(; regularization=0.25, rtol=tol, max_iterations=20)
        plan_efc = C.prepare(efc, (() -> device(E), target, device(weights), device(stroke)))
        residual = Array(target) - field
        W = Diagonal(sqrt.(vcat(weights,weights)))
        ref = [W*E; Diagonal(sqrt.(stroke))/2] \ [W*vcat(real.(residual),imag.(residual)); zeros(T,3)]
        control = C.process(plan_efc, device(field))
        @test Array(control.commands) ≈ ref rtol=5tol
        @test Array(control.commands) ≈ [0.22418914822673464, -1.1770839648378284,
            -0.5525310700212179] rtol=5tol
        @test_throws ArgumentError FP.DirectionalEFC(; regularization=-1, rtol=tol, max_iterations=1)
        @test_throws ArgumentError C.prepare(efc, (() -> device(E), target,
            device(-weights), device(stroke)))
        for J in (D, hcat(D[:, 1:2], D[:, 2]))
            fields, units = (:x, :y, :angle), ("m", "m", "degrees")
            plan = C.prepare(M.StreamingRegistration(), (A, 1, 5, fields, units))
            input = device(hcat(J,b))
            estimate = C.process(plan, (block, j) -> copyto!(block, view(input, j:j, :)))
            ref = C.prepare(M.MetaSensitivityEstimate(), M.MetaSensitivityEstimateSpecification(
                zeros(T, 5, 1), J, fields, units))
            dense = C.process(ref, M.MetaSensitivityEstimateInputs(reshape(b, :, 1)))
            @test M.parameter_offsets(estimate) ≈ M.parameter_offsets(dense) rtol=5tol
            @test M.effective_rank(estimate) == M.effective_rank(dense)
            if J === D
                @test M.parameter_offsets(estimate) ≈ [-1.125, 2.267857142857142, 1.375] rtol=5tol
            end
            @test_throws ArgumentError C.process(plan, (block, j) -> nothing)
        end
    end
    @testset "Representation budgets" begin
        key = typeof(device([1.0]))
        cost(s, t, b; backend=key) = (; setup=s, apply=t, bytes=b, error=0.0, backend)
        data = (lazy=cost(0,4,8), dense=cost(9,1,32), wrong=cost(0,0,1; backend=:other))
        select(n; bytes=32, name=:auto) = C.prepare(R.RepresentationChoice(uses=n,
            max_bytes=bytes, max_error=0, requested=name), (data,key))
        @test select(3).name === :lazy
        @test select(4).name === :dense
        @test select(100; bytes=31).name === :lazy
        @test select(1; name=:dense).name === :dense
        @test_throws ArgumentError select(1; name=:dense, bytes=8)
        @test_throws ArgumentError select(0)
        choice = R.RepresentationChoice(uses=2, max_bytes=100, max_error=0.01)
        bad = merge(cost(1, 1, 2), (; error=0.2))
        @test_throws ArgumentError C.prepare(choice, ((; bad), key))
        @test_throws ArgumentError C.prepare(choice, ((; bad=cost(NaN, 1, 2)), key))
        @test_throws ArgumentError C.prepare(choice, ((; bad=cost(1, 1, -1)), key))
        @test_throws ArgumentError C.process(select(1), (;))
        @test C.process(select(1), (lazy=() -> 3, dense=() -> error())).product == 3
    end
end
end
