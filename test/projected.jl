module ProjectedTests

using AdaptiveOpticsCalibration
using AdaptiveOpticsCalibration.Reconstructors
using AdaptiveOpticsCalibration.ShackHartmann
using LinearAlgebra
using Test

@testset "Interleaved centroid noise" begin
    plan = prepare(SlopeNoise(), 4)
    noise(flux, gain = fill(2.0, 4), pixels = fill(4, 4)) = process(plan,
        SlopeNoiseInputs(flux, gain, pixels, fill(3, 4), Bool[1, 1, 0, 1]))
    flux = [64, 100, 1, 0]
    result = noise(flux)
    @test result.snr[1] == 6.4
    @test result.valid == Bool[1, 1, 1, 1, 0, 0, 0, 0]
    @test result.variance ≈ repeat([400 / 64^2, 544 / 100^2, 0, 0]; inner = 2)
    @test result.variance .* result.weight ≈ result.valid
    flux[1] = 0
    @test result.flux[1] == 64
    @test_throws DimensionMismatch noise([1])
    @test_throws ArgumentError noise([1, 2, NaN, 4])
    @test_throws ArgumentError noise(flux, ones(4), [1, 1, 1, 0])
    @test_throws ArgumentError noise(flux, zeros(4))
end

@testset "Projected least squares $T" for T in (Float32, Float64)
    D = T[1 0; 0 1; 1 1; 2 1; 1 3; 9 8]
    U = T[1 0; 1 0; 0 1; 0 1; 0 1; 1 1]
    C = Matrix(Diagonal(T[1, 4, 2, 3, 7, 0]))
    C[2, 3] = C[3, 2] = T(0.5)
    B = reshape(T[1, -2], 2, 1)
    valid = Bool[1, 1, 1, 1, 1, 0]
    spec = ReconstructorSpecification(6, 2, T)
    plan = prepare(ProjectedReconstructor(; rtol = T(1e-4)), spec)
    fit(N = U, V = C; basis = B) = process(plan,
        ProjectedReconstructorInputs(D, V, N; valid, command_modes = basis))
    product = fit()
    R = reconstructor(product)
    # Independent regression with two nuisance coefficients included explicitly.
    X = [D U][valid, :]
    W = inv(C[valid, valid])
    expected = ((X' * W * X) \ (X' * W))[1:2, :]
    tol = 100eps(T)
    @test eltype(R) == T
    @test R[:, valid] ≈ expected atol=tol
    @test iszero(R[:, end])
    @test norm(R * U) < tol
    @test product.analysis * B ≈ I
    @test product.recovery ≈ I
    @test product.modal_response ≈ I
    @test norm(product.analysis * product.folded) < tol
    @test product.projected_covariance ≈ product.projector * C * product.projector'
    @test rank(product.projected_covariance; rtol = T(1e-4)) == 3
    @test effective_rank(product) == 2
    @test length(singular_values(product)) == 2
    @test fit(zeros(T, 6, 0)).matrix ≈ product.unsuppressed
    @test_throws ArgumentError fit(U[:, [1, 1]])
    @test_throws ArgumentError fit(U, -C)
    @test_throws ArgumentError fit(; basis = [B B])
    @test_throws ArgumentError fit(U, C + triu(ones(T, 6, 6), 1))
    @test_throws ArgumentError prepare(ProjectedReconstructor(; rtol = 0.0), spec)
    @test_throws DimensionMismatch fit(U[1:5, :])
end

@testset "Recover mode calibration before suppression" begin
    D = Matrix{Float64}(I, 4, 4)
    B = D[:, 1:2]
    plan = prepare(ProjectedReconstructor(; rtol = 1e-7), ReconstructorSpecification(4, 4))
    inputs = ProjectedReconstructorInputs(D, D, B; valid = trues(4), calibration_slopes = B)
    result = process(plan, inputs)
    @test result.synthesis ≈ B
    @test result.analysis * result.synthesis ≈ I
    @test norm(result.matrix * B) < 1e-14
    @test effective_rank(result) == 2
    @test_throws ArgumentError process(plan,
        ProjectedReconstructorInputs(ones(4, 4), D, ones(4, 1); valid = trues(4),
            command_modes = B))
end
end
