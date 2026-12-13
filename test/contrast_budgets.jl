module ContrastBudgetsTests

using AdaptiveOpticsCalibration: prepare, process, process!, allocate_result, allocate_workspace
using AdaptiveOpticsCalibration.ContrastBudgets
using LinearAlgebra: Diagonal, Symmetric, diag, eigvals, dot, issymmetric, tr
using Test
using TOML: parsefile

@testset "Biased field moments and basis transformations" begin
    for T in (Float32, Float64)
        reference = Complex{T}[.5 + .12im, -.3 + .6im, -.2 - .41im]
        response = Complex{T}[.7 .13im; .2+.14im -.5im; -.27 .11+.4im]
        mean = T[-.1, .21]
        covariance = T[.25 -.125; -.125 .0625] # rank-one PSD
        weights = T[.2, .35, .45]
        hessian = zeros(Complex{T}, 3, 2, 2)
        hessian[1, :, :] .= Complex{T}[-.3 .2im; .2im .74]
        hessian[2, :, :] .= Complex{T}[.2 .21im; .21im .9]
        hessian[3, :, :] .= Complex{T}[.6 .3; .3 -.14im]

        plan = prepare(ModalFieldStatistics(; full_covariance=true),
            ContrastSpecification(3, 2; precision=T))
        input = FieldStatisticsInputs(reference, response, covariance; mean, hessian, weights)
        result = allocate_result(plan)
        scratch = allocate_workspace(plan)
        fill!(result.expected_intensity, T(NaN))
        fill!(result.field_covariance, T(NaN))
        @test process!(result, scratch, plan, input) === result
        @test eltype(result.expected_intensity) === T
        field_cov = response * covariance * response'
        @test result.field_covariance ≈ field_cov atol=20eps(T)
        @test result.mean_field ≈ reference + response * mean atol=20eps(T)
        @test result.field_variance ≈ real(diag(field_cov)) atol=20eps(T)
        optical_curvature = [
            real(conj(reference[i]) * sum(hessian[i, :, :] .* (covariance + mean * mean')))
            for i in 1:3
        ]
        expected = abs2.(reference + response * mean) + real(diag(field_cov)) + optical_curvature
        @test result.curvature_correction ≈ optical_curvature atol=20eps(T)
        @test result.expected_intensity ≈ expected atol=20eps(T)
        @test result.expected_contrast ≈ dot(weights, expected) atol=20eps(T)

        sensitivity_plan = prepare(ContrastSensitivity(; include_optical_curvature=true),
            ContrastSpecification(3, 2; precision=T))
        sensitivity = process(sensitivity_plan,
            ContrastSensitivityInputs(reference, response, weights; hessian))
        pastis = real(response' * Diagonal(weights) * response)
        @test sensitivity.pastis_matrix ≈ pastis atol=20eps(T)
        @test issymmetric(sensitivity.pastis_matrix)
        @test minimum(eigvals(Symmetric(sensitivity.pastis_matrix))) >= -20eps(T)
        @test sensitivity.reference_contrast ≈ dot(weights, abs2.(reference)) atol=20eps(T)
        @test sensitivity.linear_term ≈ 2 * real(response' * (weights .* reference)) atol=20eps(T)
        matrix = sensitivity.quadratic_matrix
        modeled = sensitivity.reference_contrast + dot(mean, sensitivity.linear_term) +
            dot(mean, matrix * mean) + tr(matrix * covariance)
        @test modeled ≈ result.expected_contrast atol=20eps(T)

        transform = T[2 .1; 0 .5]
        transformed_mean = transform \ mean
        transformed_covariance = transform \ (covariance / transform')
        # Enforce the exact symmetry of the mixed partials after floating-point arithmetic.
        transformed_hessian = copy(hessian)
        for sample in 1:3
            transformed_hessian[sample, :, :] .=
                Matrix(Symmetric(transform' * hessian[sample, :, :] * transform))
        end
        transformed = process(plan, FieldStatisticsInputs(
            reference, response * transform, transformed_covariance;
            mean=transformed_mean, weights, hessian=transformed_hessian,
        ))
        @test transformed.expected_intensity ≈ result.expected_intensity atol=40eps(T)
        @test transformed.field_covariance ≈ result.field_covariance atol=40eps(T)
        other_sensitivity = process(sensitivity_plan,
            ContrastSensitivityInputs(reference, response * transform, weights;
                hessian=transformed_hessian))
        @test other_sensitivity.pastis_matrix ≈ transform' * pastis * transform atol=40eps(T)

        bad = T[.05 .03; .01 .04]
        @test_throws ArgumentError process(plan, FieldStatisticsInputs(reference, response, bad))
        indefinite = T[.05 .1; .1 .04]
        @test_throws ArgumentError process(plan,
            FieldStatisticsInputs(reference, response, indefinite))
    end
end


@testset "Modal covariance is independent of coefficient units" begin
    for T in (Float32, Float64)
        plan = prepare(ModalFieldStatistics(; full_covariance=true),
            ContrastSpecification(3, 3; precision=T))
        reference = zeros(Complex{T}, 3)
        # C = D R D and G = D⁻¹, so the field covariance must be R.
        correlation = T[1 .5 .5; .5 1 .5; .5 .5 1]
        scales = Diagonal(T[1, 1e-9, 1])
        response = complex.(inv(scales))
        covariance = scales * correlation * scales
        result = process(plan, FieldStatisticsInputs(reference, response, covariance))
        @test result.field_variance ≈ ones(T, 3) rtol=32eps(T)
        @test result.field_covariance ≈ correlation rtol=32eps(T)

        # A mode with zero variance cannot covary with another mode.
        covariance[2, :] .= 0
        covariance[:, 2] .= 0
        result = process(plan, FieldStatisticsInputs(reference, response, covariance))
        @test result.field_variance ≈ T[1, 0, 1] rtol=32eps(T)
        for (variance, cross) in ((0, 1e-10), (-1e-18, 0), (1e-18, 2e-9))
            covariance[2, 2] = variance
            covariance[1, 2] = covariance[2, 1] = cross
            @test_throws ArgumentError process(plan,
                FieldStatisticsInputs(reference, response, covariance))
        end
    end
end

@testset "Nonzero reference optical curvature" begin
    # Two-beam interferometer with a Gaussian phase on one beam only.
    sqrt2 = sqrt(2)
    amplitude = .8
    base = ComplexF64[(1 + amplitude) / sqrt2, (1 - amplitude) / sqrt2]
    response = reshape(ComplexF64[im * amplitude / sqrt2, -im * amplitude / sqrt2], 2, 1)
    hessian = reshape(im .* response, 2, 1, 1)
    mean, variance = .02, .0004
    plan = prepare(ModalFieldStatistics(), ContrastSpecification(2, 1))
    weights = [1., 0.]
    input = FieldStatisticsInputs(base, response, [variance]; mean=[mean], hessian, weights)
    corrected = process(plan, input)
    linearized = process(plan, FieldStatisticsInputs(base, response, [variance]; mean=[mean]))
    fringe = 2 * amplitude * cos(mean) * exp(-variance / 2)
    exact = [1 + amplitude^2 + fringe, 1 + amplitude^2 - fringe] / 2
    @test maximum(abs, corrected.expected_intensity - exact) < 1e-7
    @test maximum(abs, linearized.expected_intensity - exact) > 5e-4
    @test corrected.expected_contrast == corrected.expected_intensity[1]
    @test isnothing(corrected.field_covariance)
    @test isnothing(linearized.expected_contrast)

    sensitivity_plan = prepare(ContrastSensitivity(; include_optical_curvature=true),
        ContrastSpecification(2, 1))
    sensitivity = process(sensitivity_plan,
        ContrastSensitivityInputs(base, response, weights; hessian))
    @test sensitivity.pastis_matrix[1] > 0
    @test sensitivity.quadratic_matrix[1] ≈ -amplitude / 2
    @test_throws ArgumentError process(plan, FieldStatisticsInputs(base, response, [-1.0]))
    @test_throws ArgumentError process(plan,
        FieldStatisticsInputs(base, response, [variance]; weights=zeros(2)))
end

@testset "Finite contrast terms with small spatial weights" begin
    reference = ComplexF32[1e20, 1]
    response = reshape(copy(reference), 2, 1)
    hessian = reshape(ComplexF32[.4e20, .6], 2, 1, 1)
    plan = prepare(ContrastSensitivity(; include_optical_curvature=true),
        ContrastSpecification(2, 1; precision=Float32))
    for weights in (Float32[0, 1], Float32[1e-30, 1])
        contrast = process(plan, ContrastSensitivityInputs(reference, response, weights; hessian))
        expected = sum(Float64.(weights) .* abs2.(ComplexF64.(reference)))
        optical = sum(Float64.(weights) .* real.(
            conj.(ComplexF64.(reference)) .* vec(ComplexF64.(hessian))))
        @test contrast.reference_contrast ≈ expected rtol=2e-6
        @test only(contrast.linear_term) ≈ 2expected rtol=2e-6
        @test only(contrast.pastis_matrix) ≈ expected rtol=2e-6
        @test only(contrast.quadratic_matrix) ≈ expected + optical rtol=2e-6
    end
end

@testset "Independent contrast allocation" begin
    plan = prepare(ModeToleranceAllocation(), ModeToleranceSpecification(3))
    result = process(plan, ModeToleranceInputs([4e12, 1e12, 0.], [.2, .75, .05], 1e-6))
    @test result.standard_deviation[1:2] ≈ sqrt.([.2e-6/4e12, .75e-6/1e12])
    @test result.allocated_contrast ≈ [.2e-6, .75e-6, 0.]
    @test isinf(result.standard_deviation[3])
    @test_throws ArgumentError process(plan,
        ModeToleranceInputs([0., 1., 2.], [1., 1., 0.], 1e-7))
end

@testset "Pinned HCIPy segmented pupil and nonlinear Monte Carlo" begin
    table = parsefile(joinpath(@__DIR__, "reference_high_contrast", "hcipy.toml"))["contrast_budget"]
    response = complex.(stack(table["response_real"]; dims=1),
        stack(table["response_imag"]; dims=1))
    reference = complex.(table["reference_real"], table["reference_imag"])
    covariance = stack(table["covariance"]; dims=1)
    weights = table["weights"]
    modes = size(response, 2)
    specification = ContrastSpecification(size(response)...)
    plan = prepare(ModalFieldStatistics(), specification)
    result = process(plan, FieldStatisticsInputs(reference, response, covariance; weights))
    independent = process(plan, FieldStatisticsInputs(reference, response, diag(covariance); weights))
    @test result.expected_intensity ≈ table["expected_intensity"] rtol=2e-13
    @test independent.expected_intensity ≈ table["expected_diagonal_intensity"] rtol=2e-13

    sensitivity = process(prepare(ContrastSensitivity(), specification),
        ContrastSensitivityInputs(reference, response, weights))
    @test sensitivity.pastis_matrix ≈ stack(table["pastis_matrix"]; dims=1) rtol=2e-13
    @test tr(sensitivity.pastis_matrix * covariance) ≈ result.expected_contrast rtol=2e-13

    # The AO covariance sweep scales a common modal covariance in OPD units.
    amplitudes = table["rms_phase_radians"]
    mc = table["monte_carlo_mean"]
    sem = table["monte_carlo_standard_error"]
    predictions = map(amplitudes) do amplitude
        scaled = covariance .* (amplitude / .03)^2
        process(plan, FieldStatisticsInputs(reference, response, scaled; weights)).expected_contrast
    end
    within_gate = abs.(predictions .- mc) .<= 5 .* sem .+ .01 .* mc
    @test all(within_gate[amplitudes .<= .03])
    @test !within_gate[end]

    allocation = prepare(ModeToleranceAllocation(), ModeToleranceSpecification(modes))
    budget = 1e-6
    tolerances = process(allocation,
        ModeToleranceInputs(diag(sensitivity.pastis_matrix), fill(1 / modes, modes), budget))
    @test all(isfinite, tolerances.standard_deviation)
    @test maximum(tolerances.standard_deviation) < 3e-9
    @test tr(sensitivity.pastis_matrix * Diagonal(abs2.(tolerances.standard_deviation))) ≈ budget
end

end
