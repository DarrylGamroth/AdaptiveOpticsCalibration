module ModalVibrationTests

using Test
using AdaptiveOpticsCalibration
import AdaptiveOpticsCalibration: allocate_result, allocate_workspace
using AdaptiveOpticsCalibration.ModalVibration
using LinearAlgebra: Diagonal, I, eigvals

function lqg_plan(modes, delay_samples; max_iterations=20_000)
    return prepare(LQGSynthesis(; max_iterations), LQGSynthesisSpecification(; modes, delay_samples))
end

@testset "Sampled oscillator and steady-state LQG" begin
    Δt = 0.001
    for (frequency, radius, delay, g, penalty) in (
        (5.0, 0.995, 0, 0.65, 0.0),
        (47.0, 0.98, 1, -2.0, 0.06),
        (250.0, 0.99, 3, 2.0, 0.06),
        (495.0, 0.975, 8, -0.35, 0.12),
    )
        q, r = 0.03, 0.2
        oscillator = AR2Oscillator(Δt, frequency, radius, q)
        product = process(lqg_plan(1, delay),
            LQGSynthesisInputs([oscillator], [r], [g], [penalty]))
        c = only(product.coefficients)
        diagnostics = only(product.diagnostics)
        @test diagnostics.status == :synthesized
        @test c.corrector_response == g
        A = [c.A11 c.A12; c.A21 c.A22]
        H = [c.H1 c.H2]
        reference_A = [2radius * cos(2π * frequency * Δt) -radius^2; 1.0 0.0]
        @test A ≈ reference_A atol=5e-16
        @test H == [1.0 0.0]
        poles = eigvals(A)
        @test abs.(poles) ≈ fill(radius, 2)
        @test abs(angle(first(poles))) / (2π * Δt) ≈ frequency

        # Independent full-matrix Kalman covariance iteration.
        Q = Diagonal([q, 0.0])
        posterior = zeros(2, 2)
        for _ in 1:2000
            prior = reference_A * posterior * reference_A' + Q
            k = prior * H' / (only(H * prior * H') + r)
            posterior = (I - k * H) * prior * (I - k * H)' + r * k * k'
        end
        prior = reference_A * posterior * reference_A' + Q
        s = only(H * prior * H') + r
        @test [c.K1, c.K2] ≈ vec(prior * H' / s) rtol=2e-13
        @test diagnostics.innovation_variance ≈ s rtol=2e-13
        K = [c.K1, c.K2]
        @test diagnostics.estimator_pole_radius ≈ maximum(abs, eigvals((I - K * H) * A))
        @test 0 <= diagnostics.estimator_pole_radius < 1
        @test diagnostics.oscillator_pole_radius == radius

        # Optimal coefficient annihilates the derivative of the declared cost.
        projected = H * reference_A^delay
        @test (g^2 + penalty) .* [c.L1 c.L2] ≈ -g .* projected atol=2e-14
        state = [0.85, -0.21]
        command = only([c.L1 c.L2] * state)
        prediction = only(projected * state)
        cost(u) = (prediction + g * u)^2 + penalty * u^2
        @test cost(command) < min(cost(command - 0.1), cost(command + 0.1))
    end
end

@testset "LQG variance and representational limits" begin
    Δt = 0.002
    model = AR2Oscillator(Δt, 65.0, 0.93, 3.0)
    unforced = AR2Oscillator(Δt, 65.0, 0.93, 0.0)
    plan = lqg_plan(4, 0)
    result = allocate_result(plan)
    @test process!(result, plan, LQGSynthesisInputs([model, unforced, unforced, nothing],
        [0.0, 2.0, 0.0, 0.1], [-1.0, 1.0, -1.0, 1.0], zeros(4))) === result
    @test [d.status for d in result.diagnostics] ==
        [:synthesized, :synthesized, :synthesized, :missing_oscillator]
    @test [(c.K1, c.K2) for c in result.coefficients[1:3]] == [(1, 0), (0, 0), (0, 0)]
    @test [d.innovation_variance for d in result.diagnostics[1:3]] == [3, 2, 0]
    @test [(c.L1, c.L2) for c in result.coefficients[1:3]] == [(1, 0), (-1, 0), (1, 0)]
    @test last(result.coefficients) === nothing

    for (method, r, g, penalty, status) in (
        (LQGSynthesis(; max_iterations=1), 1.0, 1.0, 0.0, :covariance_failure),
        (LQGSynthesis(), 0.0, nextfloat(0.0), 0.0, :numerical_failure),
        (LQGSynthesis(), 0.0, 1e200, 0.0, :synthesized),
    )
        single = prepare(method, LQGSynthesisSpecification(; modes=1, delay_samples=0))
        product = process(single, LQGSynthesisInputs([model], [r], [g], [penalty]))
        @test only(product.diagnostics).status == status
        @test isnothing(only(product.coefficients)) == (status != :synthesized)
        status == :synthesized && @test only(product.coefficients).L1 == -1 / g
    end
    long_horizon = process(lqg_plan(1, typemax(Int)),
        LQGSynthesisInputs([model], [1.0], [1.0], [0.0]))
    @test (only(long_horizon.coefficients).L1, only(long_horizon.coefficients).L2) == (0, 0)

    # Both the projection and final coefficient are representable, although
    # multiplying the projection by the normalized response underflows.
    tiny_g, tiny_penalty, horizon = nextfloat(0.0), 1e-308, 1300
    quarter_rate = AR2Oscillator(0.001, 250.0, 0.7, 1.0)
    compensated = only(process(lqg_plan(1, horizon),
        LQGSynthesisInputs([quarter_rate], [0.0], [tiny_g], [tiny_penalty])).coefficients)
    expected = Float64(-BigFloat(tiny_g) * BigFloat(-compensated.A12)^(horizon ÷ 2) /
        (BigFloat(tiny_g)^2 + BigFloat(tiny_penalty)))
    @test compensated.L1 ≈ expected rtol=1e-13

    for (Δt, frequency, radius, q) in (
        (0.0, 30.0, 0.95, 1.0), (Inf, 30.0, 0.95, 1.0),
        (0.002, 0.0, 0.95, 1.0), (0.002, 250.0, 0.95, 1.0),
        (0.002, 300.0, 0.95, 1.0), (0.002, 30.0, 1.0, 1.0),
        (0.002, 30.0, 0.0, 1.0), (0.002, 30.0, 0.95, -1.0),
        (0.002, 30.0, 0.95, Inf), (0.002, nextfloat(0.0), 0.95, 1.0),
    )
        @test_throws ArgumentError AR2Oscillator(Δt, frequency, radius, q)
    end
    @test_throws ArgumentError lqg_plan(1, 1; max_iterations=0)
    @test_throws ArgumentError lqg_plan(0, 1)
    @test_throws ArgumentError lqg_plan(1, -1)
    @test_throws DimensionMismatch process(lqg_plan(2, 1),
        LQGSynthesisInputs([model], [0.0], [1.0], [0.0]))
    for (r, g, penalty) in ((-1.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, Inf))
        @test_throws ArgumentError process(lqg_plan(1, 1),
            LQGSynthesisInputs([model], [r], [g], [penalty]))
    end
    @test_throws ArgumentError process(lqg_plan(2, 1), LQGSynthesisInputs(
        [model, AR2Oscillator(0.003, 65.0, 0.93, 3.0)], [0.0, 0.0], [1.0, 1.0], [0.0, 0.0]))
end

function vibration_white_noise(seed, count)
    # Fixed generator and unit variance, independent of the Julia RNG version.
    state = UInt64(seed)
    return map(1:count) do _
        state = 6364136223846793005 * state + UInt64(1442695040888963407)
        (Float64(state >> 11) * 2.0^-53 - 0.5) * sqrt(12)
    end
end

function vibration_telemetry(oscillator, samples, measurement_variance, g, μ, seed)
    (; sample_interval, frequency, pole_radius, process_variance) = oscillator
    a1 = 2pole_radius * cos(2π * frequency * sample_interval)
    a2 = -pole_radius^2
    drive = sqrt(process_variance) .* vibration_white_noise(seed, samples + 1002)
    for n in 3:length(drive)
        drive[n] += a1 * drive[n - 1] + a2 * drive[n - 2]
    end
    open_loop = μ .+ drive[end - samples + 1:end] .+
        sqrt(measurement_variance) .* vibration_white_noise(seed + 172, samples)
    commands = zeros(samples)
    residuals = copy(open_loop)
    for n in 2:samples
        # Commands formed from prior residuals, then associated with the exposure affected.
        commands[n] = -0.31 * (residuals[n - 1] - μ) / g
        residuals[n] += g * commands[n]
    end
    return residuals, commands, open_loop
end

function vibration_identification_plan(samples, modes;
    training_samples=3 * samples ÷ 4, sample_interval=0.001, frequency_range=(0.0, 500.0),
    minimum_prediction_improvement=0.05, max_iterations=20_000)
    return prepare(AR2Identification(; minimum_prediction_improvement, max_iterations),
        AR2IdentificationSpecification(; samples, modes, training_samples, sample_interval, frequency_range))
end

@testset "Exposure-associated AR(2) identification and held-out prediction" begin
    Δt = 0.001
    samples = 24_000
    models = [AR2Oscillator(Δt, 51.0, 0.98, 0.12), AR2Oscillator(Δt, 421.0, 0.96, 0.21)]
    g, r, offsets = [-1.7, 0.35], [0.13, 0.21], [37.0, -22.0]
    records = [vibration_telemetry(models[i], samples, r[i], g[i], offsets[i], 71i) for i in 1:2]
    residuals, commands, open_loop = (hcat(first(records)[j], last(records)[j]) for j in 1:3)
    plan = vibration_identification_plan(samples, 2)
    product = process(plan, AR2IdentificationInputs(residuals, commands, g, r))
    workspace = allocate_workspace(plan)
    padded = zeros(2samples, 2)
    padded[1:2:end, :] .= open_loop
    @test process!(product, workspace, plan,
        AR2IdentificationInputs(residuals, commands, g, r)) === product
    direct = process(plan, AR2IdentificationInputs(view(padded, 1:2:2samples, :),
        zeros(samples, 2), [0.0, 0.0], r))
    for mode in 1:2
        actual = product.oscillators[mode]
        expected = models[mode]
        diagnostics = product.diagnostics[mode]
        @test diagnostics.status == :identified
        @test actual.sample_interval == Δt
        @test actual.frequency ≈ expected.frequency atol=1.0
        @test actual.pole_radius ≈ expected.pole_radius atol=0.015
        @test actual.process_variance ≈ expected.process_variance rtol=0.2
        @test actual.frequency ≈ direct.oscillators[mode].frequency rtol=2e-13
        @test diagnostics.mean ≈ offsets[mode] atol=0.15
        @test diagnostics.prediction_mse < 0.2 * diagnostics.mean_mse
    end
    synthesized = process(lqg_plan(2, 2), LQGSynthesisInputs(product.oscillators, r, g, zeros(2)))
    @test all(d -> d.status == :synthesized, synthesized.diagnostics)
    response_reversed = process(plan, AR2IdentificationInputs(residuals, commands, -g, r))
    estimated = response_reversed.oscillators[2]
    @test isnothing(estimated) || abs(estimated.frequency - models[2].frequency) > 2

    # Frequency bounds reject the high-frequency mode without affecting the other one.
    subset = process(vibration_identification_plan(samples, 2; frequency_range=(10.0, 250.0)),
        AR2IdentificationInputs(residuals, commands, g, r))
    @test [d.status for d in subset.diagnostics] == [:identified, :outside_frequency_range]
    @test isnothing(subset.oscillators[2])

    rejected = process(vibration_identification_plan(samples, 2; minimum_prediction_improvement=0.999),
        AR2IdentificationInputs(residuals, commands, g, r))
    @test all(d -> d.status == :insufficient_prediction, rejected.diagnostics)
    @test all(isnothing, rejected.oscillators)
    covariance_failure = process(vibration_identification_plan(samples, 2; max_iterations=1),
        AR2IdentificationInputs(residuals, commands, g, r))
    @test all(d -> d.status == :covariance_failure, covariance_failure.diagnostics)
end

@testset "Unidentifiable and invalid vibration telemetry" begin
    n = 100
    plan = vibration_identification_plan(n, 1)
    z = zeros(n, 1)
    inputs = (residual, commands=z, g=1.0, r=0.0) ->
        AR2IdentificationInputs(residual, commands, [g], [r])
    product = process(plan, inputs(fill(1.0, n, 1)))
    @test only(product.oscillators) === nothing
    @test only(product.diagnostics).status == :insufficient_signal
    @test only(product.diagnostics).mean == 1
    white_noise = reshape(vibration_white_noise(14, n), :, 1)
    @test only(process(plan, inputs(white_noise, z, 1.0, 1.0)).oscillators) === nothing
    real_poles = reshape((-1.0) .^ (1:n), :, 1)
    @test only(process(plan, inputs(real_poles)).diagnostics).status == :nonoscillatory
    @test only(process(plan, inputs(z, fill(2.0, n, 1), floatmax())).diagnostics).status ==
        :numerical_failure
    @test only(process(plan, inputs(fill(1e170, n, 1) .* real_poles)).diagnostics).status ==
        :numerical_failure
    @test_throws ArgumentError process!(product, plan, inputs(fill(NaN, n, 1)))
    @test only(product.diagnostics).status == :insufficient_signal
    @test_throws ArgumentError process(plan, inputs(z, z, 1.0, -1.0))
    @test_throws DimensionMismatch process(plan, inputs(zeros(2, 1)))
    @test_throws DimensionMismatch process!(product, zeros(n - 1), plan, inputs(z))
    @test_throws ArgumentError process!(product, vec(z), plan, inputs(z))
    @test_throws ArgumentError vibration_identification_plan(10, 1)
    @test_throws ArgumentError vibration_identification_plan(n, 1; frequency_range=(0.0, 501.0))
    @test_throws ArgumentError vibration_identification_plan(n, 1; minimum_prediction_improvement=1)
end

@testset "Float32 LQG coefficient bank" begin
    models = [AR2Oscillator(0.001, 51.0, 0.98, 0.12), AR2Oscillator(0.001, 421.0, 0.96, 0.21)]
    product = process(lqg_plan(2, 2), LQGSynthesisInputs(models, [0.13, 0.21], [-1.7, 0.35],
        [0.02, 0.03]))
    bank = coefficient_bank(product)
    @test bank isa Matrix{Float32}
    @test size(bank) == (2, 11)
    for (mode, c) in pairs(product.coefficients)
        @test bank[mode, :] == Float32[c.A11, c.A12, c.A21, c.A22, c.H1, c.H2,
            c.K1, c.K2, c.L1, c.L2, c.corrector_response]
    end
    @test coefficient_bank(product) !== bank
    plan = lqg_plan(1, 0)
    @test_throws ArgumentError coefficient_bank(process(plan,
        LQGSynthesisInputs([nothing], [0.0], [1.0], [0.0])))
    @test_throws ArgumentError coefficient_bank(process(plan,
        LQGSynthesisInputs([models[1]], [0.0], [1e-100], [0.0])))
    @test_throws ArgumentError coefficient_bank(process(plan,
        LQGSynthesisInputs([models[1]], [0.0], [1e-100], [1.0])))
    nearly_undamped = AR2Oscillator(0.001, 250.0, prevfloat(1.0), 0.12)
    marginal_A = process(plan, LQGSynthesisInputs([nearly_undamped], [0.0], [1.0], [0.0]))
    @test only(marginal_A.diagnostics).status == :synthesized
    @test_throws ArgumentError coefficient_bank(marginal_A)

    # Stable A. The observer pole immediately below 1 rounds to 1.
    marginal_observer = LQGCoefficients(0, -0.5, 1, 0, 1, 0, 1, prevfloat(2.0), -1, 0, 1)
    diagnostics = [LQGSynthesisDiagnostics(:synthesized, sqrt(0.5), prevfloat(1.0), 1)]
    @test_throws ArgumentError coefficient_bank(LQGSynthesisProduct([marginal_observer], diagnostics))
    @test_throws DimensionMismatch coefficient_bank(LQGSynthesisProduct([marginal_observer],
        LQGSynthesisDiagnostics[]))
    @test_throws ArgumentError coefficient_bank(LQGSynthesisProduct(LQGCoefficients[],
        LQGSynthesisDiagnostics[]))
end

end
