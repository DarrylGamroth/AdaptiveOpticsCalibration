module ProjectedActionTests

using AdaptiveOpticsCalibration
import AdaptiveOpticsCalibration as C
using AdaptiveOpticsCalibration.Reconstructors
using LinearAlgebra
using Test

function exercise(device)
    @testset "Factored projected reconstruction $T" for T in (Float32, Float64)
        D = T[1 0; 0 1; 1 1; 2 1; 1 3; 9 8]
        N = T[1 0; 1 0; 0 1; 0 1; 0 1; 1 1]
        noise = Matrix(Diagonal(T[1, 4, 2, 3, 7, 0]))
        noise[2, 3] = noise[3, 2] = T(0.5)
        B = reshape(T[1, -2], 2, 1)
        valid = Bool[1, 1, 1, 1, 1, 0]
        x = T[3, -2, 1, 4, 5, 120]
        v = T[0.5, -1]
        rtol = T(1e-4)
        tol = 200eps(T)
        spec = ReconstructorSpecification(size(D)..., T)
        variances = diag(noise)
        method_trial = ProjectedAction(; rtol)
        full = device(Matrix{T}(I, 2, 2))
        trial(V; kwargs...) = ProjectedTrial(device(D), device(variances), device(N), V;
            valid=device(valid), kwargs...)
        for folded in (true, false)
            method = ProjectedAction(; rtol, folded)
            ref = prepare(method, ProjectedReconstructorInputs(D, Diagonal(variances), N;
                valid, command_modes=B))
            fitted = prepare(method, trial(full; command_modes=device(B)))
            @test fitted.diagnostics.rank == 2
            if !folded
                @test Array(process(fitted, device(x))) ≈ T[187/41,62/41] atol=5tol
            end
            @test fitted.diagnostics.coupling <= tol
            @test Array(process(fitted, device(x))) ≈ process(ref, x) atol=5tol
            @test norm(Array(process(fitted, device(N[:,1])))) <= 5tol
        end
        lost = copy(D)
        lost[:, 2] .= N[:, 1]
        projected = prepare(method_trial, ProjectedTrial(device(lost), device(variances),
            device(N), full; valid=device(valid)))
        @test effective_rank(projected) == 1
        @test_throws ArgumentError prepare(method_trial, trial(device(B)))
        @test_throws ArgumentError prepare(method_trial, trial(device(hcat(B, B))))
        @test_throws ArgumentError prepare(method_trial, trial(device(B); scale=0))
        restricted = prepare(method_trial, trial(device(B); scale=opnorm(D[valid,:] ./ sqrt.(variances[valid]))))
        @test effective_rank(restricted) == 1
        @test restricted.diagnostics.coupling > tol
        held = D*B[:,1] + 2N[:,2]
        held[end] = T(NaN)
        @test Array(process(restricted, device(held))) ≈ B[:,1] atol=5tol
        dense = prepare(ProjectedReconstructor(; rtol), spec)
        # Independently solve for nuisance and command coefficients together.
        L = cholesky(Symmetric(noise[valid, valid])).L
        joint = (L \ [D N][valid, :]) \ (L \ x[valid])
        for folded in (false, true), slopes in (false, true)
            options = slopes ? (; calibration_slopes = D * B) : (; command_modes = B)
            inputs = ProjectedReconstructorInputs(D, noise, N; valid, options...)
            reference = process(dense, inputs)
            R = folded ? reference.folded : reference.matrix
            method = ProjectedAction(; rtol, folded)
            plan = prepare(method, (inputs, device(D)))
            map = reconstructor(plan)
            @test C.supports_inplace(plan)
            @test effective_rank(plan) == effective_rank(reference) == 2
            @test size(map) == reverse(size(D))
            @test map.commands isa typeof(device(D))
            @test map.measurements isa typeof(device(D))
            @test map.valid isa typeof(device(valid))
            @test Base.mightalias(map, map.commands)
            device === Array && @test Matrix(map) ≈ R atol=tol
            expected = folded ? joint[1:2] - B * (B \ joint[1:2]) : joint[1:2]
            dx = device(x)
            y = process(plan, dx)
            @test Array(y) ≈ expected atol=tol
            @test Array(y) ≈ R * x atol=tol
            @test Array(process(plan, device(N[:, 1]))) ≈ zeros(T, 2) atol=tol
            fill!(y, T(NaN))
            @test process!(y, plan, dx) === y
            @test Array(y) ≈ expected atol=tol
            scratch = C.allocate_workspace(plan)
            fill!(scratch.masked, T(NaN))
            fill!(scratch.coefficients, T(NaN))
            fill!(y, T(NaN))
            @test process!(y, scratch, plan, device([x[1:5]; T(NaN)])) === y
            @test Array(y) ≈ expected atol=tol
            @test mul!(y, map, dx) === y
            adj = similar(dx)
            @test mul!(adj, map', device(v)) === adj
            @test Array(adj) ≈ R' * v atol=tol
            @test dot(v, Array(y)) ≈ dot(Array(adj), x) atol=tol
            @test iszero(last(Array(adj)))
            @test_throws DimensionMismatch process!(y, scratch, plan, device(v))
            @test_throws ArgumentError process!(y, (; scratch..., masked = dx), plan, dx)
            @test_throws ArgumentError process!(y, (; scratch..., coefficients = y), plan, dx)
            @test_throws ArgumentError process!(y, scratch, plan, device(Int.(x)))
            if device !== Array
                @test_throws ArgumentError process!(y, scratch, plan, x)
            end
            @test process!(y, scratch, plan, dx) === y
            @test Array(y) ≈ expected atol=tol
        end
    end
end

function boundaries()
    @testset "Original whitening scale and rank loss" begin
        D = Matrix(Diagonal([100.0, 2.0, 1.0, 0.5]))
        N = D[:, 1:1]
        C0 = Diagonal(ones(4))
        valid = trues(4)
        method = ProjectedAction(rtol = 0.01)
        fit(; noise = C0, basis = N, nuisance = N, mask = valid, response = D) =
            prepare(method, ProjectedReconstructorInputs(response, noise, nuisance;
                valid = mask, command_modes = basis))
        # The rejected direction sets the absolute cutoff 1. Equality is excluded.
        plan = fit()
        @test effective_rank(plan) == 1
        @test process(plan, ones(4)) ≈ [0, 0.5, 0, 0]
        @test effective_rank(fit(nuisance = zeros(4, 0))) == 2
        @test_throws ArgumentError fit(nuisance = [N N])
        @test_throws ArgumentError fit(basis = [N N])
        @test_throws ArgumentError fit(nuisance = D)
        @test_throws ArgumentError fit(response = zeros(4, 4))
        @test_throws ArgumentError fit(noise = -C0)
        @test_throws ArgumentError fit(noise = Diagonal(fill(NaN, 4)))
        @test_throws ArgumentError fit(mask = falses(4))
        @test_throws ArgumentError fit(response = fill(NaN, 4, 4))
        @test_throws DimensionMismatch fit(mask = trues(3))
        @test_throws DimensionMismatch fit(noise = Diagonal(ones(3)))
        map = reconstructor(plan)
        @test size(map.commands) == size(map.measurements) == (4, 1)
        @test_throws ArgumentError process!(vec(map.commands), plan, ones(4))
        @test_throws ArgumentError mul!(vec(map.measurements), map', ones(4))
        fill!(D, NaN)
        fill!(valid, false)
        @test process(plan, ones(4)) ≈ [0, 0.5, 0, 0]
    end
end

end
