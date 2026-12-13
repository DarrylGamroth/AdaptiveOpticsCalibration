module FocalPlaneWavefrontControlTests

using AdaptiveOpticsCalibration: prepare, process, process!, allocate_result, allocate_workspace
using AdaptiveOpticsCalibration.FocalPlaneWavefrontControl
using LinearAlgebra: Diagonal, norm
using Test
using TOML: parsefile

@testset "Asymmetric pairwise probes" begin
    for T in (Float32, Float64)
        field = Complex{T}[.2 + .13im, -.41 + .07im, .09 - .31im, .12 + .5im]
        background = T[.3, .05, .08, .07]
        varied = Complex{T}[.30 + .07im, -.12 + .28im, .27 - .17im]
        plus = repeat(reshape(varied, 1, 3), 4, 1)
        minus = -.65 .* plus
        minus = Complex{T}.(minus)
        plus[2, :] .= T[.2, .3, .4]
        minus[2, :] .= T[-.2, -.33, -.42]
        plus[3, :] .*= T(1e-7)
        minus[3, :] .*= T(1e-7)
        reference = abs2.(field) .+ background
        measured_plus = abs2.(field .+ plus) .+ background
        measured_minus = abs2.(field .+ minus) .+ background
        variance = fill(T(.125), 4, 3)
        valid = trues(4, 3)
        valid[4, 3] = false
        measured_plus[4, 3] = T(NaN)
        variance[4, 3] = T(NaN)
        plan = prepare(PairwiseProbing(; rank_atol=1e-5), ProbeSpecification(4, 3; precision=T))
        inputs = PairwiseProbeInputs(measured_plus, measured_minus, plus, minus;
            valid, variance, unprobed_intensity=reference)
        output = process(plan, inputs)
        @test eltype(output.field) === Complex{T}
        @test output.rank == [2, 1, 0, 2]
        @test output.used_pair_count == [3, 3, 3, 2]
        @test output.field[[1, 4]] ≈ field[[1, 4]] atol=30eps(T)
        @test output.incoherent_intensity[[1, 4]] ≈ background[[1, 4]] atol=30eps(T)
        @test all(isnan, output.field[[2, 3]])
        @test all(isinf, output.condition_number[[2, 3]])

        p = plus[1, :] .- minus[1, :]
        design = 2 .* hcat(real(p), imag(p))
        covariance = inv(design' * Diagonal(inv.(variance[1, :])) * design)
        @test output.covariance[:, 1] ≈ [covariance[1, 1], covariance[1, 2], covariance[2, 2]]
        @test output.residual[1] ≤ 50eps(T)

        swapped = PairwiseProbeInputs(measured_minus, measured_plus, minus, plus; valid, variance)
        output.field .= T(NaN)
        @test process!(output, nothing, plan, swapped) === output
        @test output.field[[1, 4]] ≈ field[[1, 4]] atol=30eps(T)
        @test all(isnan, output.incoherent_intensity)

        # Downweight a known suspect exposure and compare with an
        # independent real weighted least-squares solve.
        measured_plus[1, 3] += T(.03)
        variance[1, 3] *= 100
        difference = measured_plus[1, :] - measured_minus[1, :] -
            abs2.(plus[1, :]) + abs2.(minus[1, :])
        whitening = Diagonal(inv.(sqrt.(variance[1, :])))
        expected = (whitening * design) \ (whitening * difference)
        weighted = process(plan, inputs)
        @test weighted.field[1] ≈ complex(expected...) atol=50eps(T)
        @test abs(weighted.field[1] - field[1]) < T(.001)
        @test abs(complex((design \ difference)...) - field[1]) > T(.005)

        variance[1, 1] = 0
        @test_throws ArgumentError process(plan, inputs)
    end

    two = prepare(PairwiseProbing(), ProbeSpecification(1, 2))
    zero_probes = zeros(ComplexF64, 1, 2)
    invalid = falses(1, 2)
    bad = fill(NaN, 1, 2)
    result = process(two, PairwiseProbeInputs(bad, bad, zero_probes, zero_probes; valid=invalid))
    @test result.rank == [0]
    @test result.used_pair_count == [0]
    @test all(isnan, result.field)
end

@testset "Weighted broadband electric-field conjugation" begin
    for T in (Float32, Float64)
        G = Complex{T}[2-1im 0; 1+1im 2im; -.3im -.5]
        field = Complex{T}[.2 - .7im, -.1 + .1im, -.6 + .5im]
        target = Complex{T}[.05 - .2im, -.2 + .1im, .1 - .1im]
        weights = T[.7, .3, 1.]
        stroke = T[1., 2.]
        beta = T(.2)
        reference = G .* sqrt.(weights)
        matrix = vcat(real(reference), imag(reference))
        offset = (field .- target) .* sqrt.(weights)
        right = vcat(real(offset), imag(offset))
        independent_augmented = vcat(matrix, Diagonal(sqrt.(beta .* stroke)))
        expected = -(independent_augmented \ vcat(right, zeros(T, 2)))
        plan = prepare(ElectricFieldConjugation(; regularization=beta),
            EFCSpecification(G, weights; command_weights=stroke))
        result = allocate_result(plan)
        work = allocate_workspace(plan)
        fill!(result.increment, T(NaN))
        # The prepared response and diagnostic weights are owned by the plan.
        G .= T(NaN)
        weights .= T(NaN)
        input = EFCInputs(field; target)
        @test process!(result, work, plan, input) === result
        @test result.increment ≈ expected atol=30eps(T)
        @test result.predicted_intensity ≈ sum(abs2, right + matrix * expected)
        @test result.initial_intensity ≈ sum(abs2, right)
        @test result.converged
        @test all(!, result.saturated)
    end

    zero_plan = prepare(ElectricFieldConjugation(),
        EFCSpecification(zeros(ComplexF64, 2, 3), [1., 0.]))
    zero_result = process(zero_plan, EFCInputs(ComplexF64[1im, NaN]))
    @test zero_result.increment == zeros(3)
    @test zero_result.predicted_intensity == 1

    rounding_plan = prepare(ElectricFieldConjugation(),
        EFCSpecification(fill(1. + 0im, 1, 1), [1.]))
    rounding = process(rounding_plan,
        EFCInputs(ComplexF64[-.1]; applied_command=[1e16]))
    @test rounding.increment == [0.]
    @test !rounding.converged
end

@testset "EFC convergence after rounding absolute commands" begin
    # Losing the smaller command leaves half of the correctable light.
    G = ComplexF32[1 1e6im]
    field = ComplexF32[-.01-.01im]
    spec = EFCSpecification(G, Float32[1])
    plan = prepare(ElectricFieldConjugation(), spec)
    exact = process(plan, EFCInputs(field))
    @test exact.converged
    @test exact.predicted_intensity < 1f-16
    rounded = process(plan, EFCInputs(field; applied_command=Float32[0, 1]))
    @test rounded.increment[2] == 0
    @test rounded.predicted_intensity ≈ rounded.initial_intensity / 2
    @test !rounded.converged

    # A deliberate rank cutoff leaves a gradient outside the retained subspace.
    truncated = prepare(ElectricFieldConjugation(; rank_rtol=1e-4), spec)
    retained = process(truncated, EFCInputs(field; applied_command=Float32[1, 0]))
    @test retained.converged
    @test retained.predicted_intensity ≈ retained.initial_intensity / 2

    # A higher-precision applied command can move even for a zero proposal.
    sensitive = prepare(ElectricFieldConjugation(),
        EFCSpecification(fill(ComplexF32(1e6), 1, 1), [1.]))
    base = 1 + 2e-8
    moved = process(sensitive, EFCInputs(ComplexF32[0]; applied_command=[base]))
    @test only(moved.increment) == Float32(only(moved.command) - base)
    @test moved.predicted_intensity ≈ (1e6 * (1 - base))^2 rtol=4eps(Float32)
    @test !moved.converged
end

@testset "Mixed precision absolute actuator limits" begin
    response = fill(ComplexF32(1), 1, 1)
    bounded(lo, hi) = prepare(ElectricFieldConjugation(),
        EFCSpecification(response, [1.]; lower=[lo], upper=[hi]))
    plan = bounded(-0.1, 0.1)
    for sign in (-1, 1)
        result = process(plan, EFCInputs(ComplexF32[-sign]; applied_command=[0.]))
        @test result.converged && only(result.saturated)
        @test -0.1 <= only(result.command) <= 0.1
        @test only(result.command) == sign * prevfloat(0.1f0)
    end
    @test_throws ArgumentError bounded(0.1000000001, 0.1)
    @test_throws ArgumentError bounded(0.1, 0.1) # No Float32 in the interval.
    @test_throws ArgumentError process(bounded(-1., 1.),
        EFCInputs(ComplexF32[0]; applied_command=[nextfloat(1.)]))

    # Rounding the denominator before division can cost a second ulp.
    limit = 2^24 // (2^24 + 3)
    for sign in (-1, 1)
        plan = sign > 0 ? bounded(limit, 2) : bounded(-2, -limit)
        result = process(plan, EFCInputs(ComplexF32[sign]; applied_command=[sign]))
        @test sign * only(result.command) == Float32(BigFloat(limit), RoundUp)
    end
end

@testset "Absolute actuator limits and optimality" begin
    G = ComplexF64[1 1; 0 1]
    setup = EFCSpecification(G, [1., 1.]; lower=[0., -3.], upper=[1.5, 3.])
    settings = ElectricFieldConjugation(; kkt_rtol=1e-11)
    plan = prepare(settings, setup)
    fields = ComplexF64[-2, 0]
    inputs = EFCInputs(fields; applied_command=[1., -.2])
    result = process(plan, inputs)
    @test result.command ≈ [1.5, .55] atol=1e-10
    @test result.increment ≈ [.5, .75] atol=1e-10
    @test result.saturated == [true, false]
    @test result.converged
    @test result.kkt_residual ≤ 2e-11
    @test result.predicted_intensity < sum(abs2, fields + G * [.5, 0.])
    @test_throws ArgumentError process(plan, EFCInputs(fields))
    @test_throws ArgumentError process(plan, EFCInputs(fields; applied_command=[2., 0.]))
    bad_bounds = EFCSpecification(G, ones(2); lower=[1., 0.])
    @test_throws ArgumentError prepare(settings, bad_bounds)

    capped = prepare(ElectricFieldConjugation(; max_sweeps=1, kkt_rtol=0, kkt_atol=0),
        EFCSpecification(G, [1., 1.]; lower=[0., -3.], upper=[2.5, 3.]))
    nonconverged = process(capped, EFCInputs(ComplexF64[-2, -1]; applied_command=[1., -.2]))
    @test !nonconverged.converged
    @test nonconverged.sweeps == 1

    fixed = prepare(settings, EFCSpecification(G, ones(2);
        lower=[1., -Inf], upper=[1., Inf]))
    fixed_result = process(fixed, inputs)
    @test fixed_result.converged
    @test fixed_result.command ≈ [1., .8]
    @test fixed_result.saturated == [true, false]

    # A fixed or newly saturated high-sensitivity actuator must not conceal
    # the KKT residual on the moderately coupled free actuators.
    coupled = ComplexF64[1e12 0 0; 0 1 .9; 0 0 .1]
    for lower in (0., -5e-13)
        scaling_plan = prepare(ElectricFieldConjugation(), EFCSpecification(coupled, ones(3);
            lower=[lower, -Inf, -Inf], upper=[0., Inf, Inf]))
        result = process(scaling_plan,
            EFCInputs(ones(ComplexF64, 3); applied_command=zeros(3)))
        @test result.converged
        @test result.increment[1] == lower
        @test result.increment[2:3] ≈ [8., -10.] atol=3e-6
        @test result.kkt_residual < 2e-8
    end

    alias_result = allocate_result(plan)
    @test_throws ArgumentError process!(alias_result, plan,
        EFCInputs(fields; applied_command=alias_result.command))
end

@testset "EFC destinations cannot overwrite the prepared model" begin
    response = fill(ComplexF64(2), 1, 1)
    for bounds in ((;), (; lower=[-1.], upper=[1.]))
        plan = prepare(ElectricFieldConjugation(), EFCSpecification(response, [1.]; bounds...))
        inputs = EFCInputs(ComplexF64[-1]; applied_command=[0.])
        out = allocate_result(plan)
        out.increment = plan.square_root_weights
        @test_throws ArgumentError process!(out, plan, inputs)
        out.increment = isempty(bounds) ? plan.solver.singular_values : plan.solver.lower
        @test_throws ArgumentError process!(out, plan, inputs)
        work = allocate_workspace(plan)
        aliased = typeof(work)(work.field, vec(plan.design), work.spectral, work.command_error)
        @test_throws ArgumentError process!(allocate_result(plan), aliased, plan, inputs)
        @test only(process(plan, inputs).command) ≈ 0.5
    end
end

function _matrix(rows)
    return stack(rows; dims=1)
end

_complex_matrix(fixture, name) =
    complex.(_matrix(fixture[name * "_real"]), _matrix(fixture[name * "_imag"]))

@testset "Pinned HCIPy two-DM reference" begin
    file = joinpath(@__DIR__, "reference_high_contrast", "hcipy.toml")
    fixture = parsefile(file)["wavefront_control"]
    response = _complex_matrix(fixture, "field_response")
    fields = _complex_matrix(fixture, "nonlinear_fields")
    commands = _matrix(fixture["commands_nm"])
    plan = prepare(ElectricFieldConjugation(; regularization=fixture["beta"]),
        EFCSpecification(response, fixture["weights"]))
    work, product = allocate_workspace(plan), allocate_result(plan)
    gain = fixture["gain"]
    for iteration in 1:(size(commands, 1) - 1)
        field = view(fields, iteration, :)
        absolute = view(commands, iteration, :)
        process!(product, work, plan, EFCInputs(field; applied_command=absolute))
        @test absolute + gain * product.increment ≈ commands[iteration+1, :] atol=5e-13
        @test product.converged
    end
    @test fixture["mean_contrast"][end] < 1e-6 * fixture["mean_contrast"][1]
    @test fixture["companion_peak_throughput"][end] > .999
    @test maximum(abs, commands[end, :]) < 1.

    # With one mirror, the symmetric amplitude ripple sets a 2e-5 floor.
    @test fixture["one_dm_contrast"][end] ≈ (.008^2 + .004^2) / 4 rtol=2e-4
    mismatch = _complex_matrix(fixture, "mismatch_response")
    mismatch_fields = _complex_matrix(fixture, "mismatch_fields")
    demands = _matrix(fixture["mismatch_commands_nm"])
    mismatch_plan = prepare(ElectricFieldConjugation(; regularization=fixture["mismatch_beta"]),
        EFCSpecification(mismatch, fixture["weights"]))
    for iteration in 1:(size(demands, 1) - 1)
        base = view(demands, iteration, :)
        candidate = process(mismatch_plan,
            EFCInputs(view(mismatch_fields, iteration, :); applied_command=base))
        @test base + gain * candidate.increment ≈ demands[iteration+1, :] atol=5e-13
    end
    @test fixture["mismatch_contrast"][end] > 2 * fixture["mean_contrast"][end]
    @test fixture["mismatch_contrast"][end] < .001 * fixture["mean_contrast"][1]

    probe = prepare(PairwiseProbing(), ProbeSpecification(2, 3))
    result = process(probe, PairwiseProbeInputs(
        _matrix(fixture["measured_plus"]), _matrix(fixture["measured_minus"]),
        _complex_matrix(fixture, "probe_field_plus"), _complex_matrix(fixture, "probe_field_minus");
        unprobed_intensity=abs2.(fields[1, :]) .+ fixture["incoherent_intensity"],
    ))
    estimated = complex.(fixture["pairwise_fit_real"], fixture["pairwise_fit_imag"])
    @test result.field ≈ estimated atol=2e-14
    @test norm(result.field - fields[1, :]) / norm(fields[1, :]) < .005
    @test result.incoherent_intensity ≈ fill(fixture["incoherent_intensity"], 2) rtol=.005
end

end
