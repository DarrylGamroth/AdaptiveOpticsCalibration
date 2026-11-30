"""
    AR2Identification(; minimum_prediction_improvement=0.05, max_iterations=20_000)

Fit one stable complex-pole oscillator per mode using measurement-noise
corrected Yule–Walker equations. The fitted steady-state one-step predictor
must reduce held-out mean squared prediction error relative to the training
mean by at least `minimum_prediction_improvement`, a fraction in [0, 1).
`max_iterations` bounds the steady-state covariance solve per mode.
"""
struct AR2Identification <: AbstractCalibrationMethod
    minimum_prediction_improvement::Float64
    max_iterations::Int

    function AR2Identification(; minimum_prediction_improvement::Real=0.05,
        max_iterations::Integer=20_000)
        improvement = Float64(minimum_prediction_improvement)
        0 <= improvement < 1 || throw(ArgumentError(
            "minimum_prediction_improvement must be in [0, 1)",
        ))
        max_iterations > 0 || throw(ArgumentError("max_iterations must be positive"))
        return new(improvement, Int(max_iterations))
    end
end

"""
    AR2IdentificationSpecification(; samples, modes, training_samples, sample_interval,
        frequency_range=(0, 0.5 / sample_interval))

Describe a regularly sampled record with at least eight initial training and
three remaining holdout samples, one or more ordered modes, and a positive
sample interval in seconds. The finite increasing frequency bounds in Hz lie
within [DC, Nyquist]. Both bounds are inclusive for the fitted pole frequency.
"""
struct AR2IdentificationSpecification
    samples::Int
    modes::Int
    training_samples::Int
    sample_interval::Float64
    frequency_range::Tuple{Float64,Float64}

    function AR2IdentificationSpecification(; samples::Integer, modes::Integer,
        training_samples::Integer, sample_interval::Real,
        frequency_range::Tuple{Real,Real}=(0, 0.5 / sample_interval))
        return new(Int(samples), Int(modes), Int(training_samples), Float64(sample_interval),
            Float64.(frequency_range))
    end
end

"""
    AR2IdentificationInputs(residual, applied_exposure_command, corrector_response,
        measurement_variance)

Supply finite real, one-based CPU sample × mode matrices of measured residual
and associated applied command, and one vector per ordered mode of signed
corrector response `g` and known nonnegative measurement variance `R`.
`residual[n,i] = disturbance[n,i] + g[i]*applied_exposure_command[n,i] + noise[n,i]`.
The command entry represents the command associated with that exposure under
its sampling or averaging convention. For open-loop data supply zero applied
commands. A stable acquisition reference is assumed and its offset is estimated
from training only. The noise is white and independent of the disturbance;
`R` is in squared residual units and `g` is in residual units per command unit.
"""
struct AR2IdentificationInputs{Y<:AbstractMatrix{<:Real},U<:AbstractMatrix{<:Real},
    G<:AbstractVector{<:Real},R<:AbstractVector{<:Real}}
    residual::Y
    applied_exposure_command::U
    corrector_response::G
    measurement_variance::R
end

"""
Per-mode `status`, training `mean` in residual units and holdout
`prediction_mse` and `mean_mse` in squared residual units. Scores are `NaN`
when the fit could not be scored. Status is `:identified`,
`:insufficient_signal`, `:nonoscillatory`, `:outside_frequency_range`,
`:covariance_failure`, `:insufficient_prediction`, or `:numerical_failure`.
"""
struct AR2IdentificationDiagnostics
    status::Symbol
    mean::Float64
    prediction_mse::Float64
    mean_mse::Float64
end

"""
`oscillators` and `diagnostics` in input mode order. A rejected mode has no
oscillator (`nothing`). An identified oscillator describes only the centered
variation, with the training mean carried in diagnostics.
"""
struct AR2IdentificationProduct
    oscillators::Vector{Union{Nothing,AR2Oscillator}}
    diagnostics::Vector{AR2IdentificationDiagnostics}
end

struct AR2IdentificationPlan <: AbstractCalibrationPlan
    method::AR2Identification
    specification::AR2IdentificationSpecification
end

function prepare(method::AR2Identification, specification::AR2IdentificationSpecification)
    (; samples, modes, training_samples, sample_interval, frequency_range) = specification
    samples >= 11 && 8 <= training_samples <= samples - 3 || throw(ArgumentError(
        "identification requires at least eight training samples and three holdout samples",
    ))
    modes > 0 || throw(ArgumentError("modes must be positive"))
    0 <= first(frequency_range) < last(frequency_range) <= _nyquist(sample_interval) || throw(
        ArgumentError("frequency_range must be increasing within [0, Nyquist]"),
    )
    return AR2IdentificationPlan(method, specification)
end

function allocate_result(plan::AR2IdentificationPlan)
    modes = plan.specification.modes
    return AR2IdentificationProduct(Vector{Union{Nothing,AR2Oscillator}}(nothing, modes),
        fill(AR2IdentificationDiagnostics(:unprocessed, NaN, NaN, NaN), modes))
end

allocate_workspace(plan::AR2IdentificationPlan) = Vector{Float64}(undef, plan.specification.samples)

function _pseudo_open_loop!(record, residual, applied, g)
    @inbounds @simd for sample in eachindex(record, residual, applied)
        record[sample] = muladd(-g, Float64(applied[sample]), Float64(residual[sample]))
    end
    return record
end

function _training_mean(record, n)
    first_sample = first(record)
    offset_sum = 0.0
    @inbounds @simd for sample in 1:n
        offset_sum += record[sample] - first_sample
    end
    return first_sample + offset_sum / n
end

function _autocovariances(record, n, μ)
    sum0 = abs2(record[1] - μ) + abs2(record[2] - μ)
    sum1 = (record[1] - μ) * (record[2] - μ)
    sum2 = 0.0
    @inbounds @simd for sample in 3:n
        centered = record[sample] - μ
        sum0 += centered * centered
        sum1 += centered * (record[sample - 1] - μ)
        sum2 += centered * (record[sample - 2] - μ)
    end
    return sum0 / n, sum1 / n, sum2 / n
end

function _holdout_mse(record, training_samples, μ, a1, a2, k1, k2)
    x1, x2 = 0.0, 0.0
    squared_error, squared_baseline = 0.0, 0.0
    for (sample, observation) in pairs(record)
        prior1 = muladd(a1, x1, a2 * x2)
        centered = observation - μ
        innovation = centered - prior1
        if sample > training_samples
            squared_error += innovation^2
            squared_baseline += centered^2
        end
        x1, x2 = muladd(k1, innovation, prior1), muladd(k2, innovation, x1)
    end
    count = length(record) - training_samples
    return squared_error / count, squared_baseline / count
end

_rejection(status, μ=NaN) = (nothing, AR2IdentificationDiagnostics(status, μ, NaN, NaN))

function _identify(record, measurement_variance, plan)
    (; training_samples, sample_interval, frequency_range) = plan.specification
    all(isfinite, record) || return _rejection(:numerical_failure)
    μ = _training_mean(record, training_samples)
    γ0, γ1, γ2 = _autocovariances(record, training_samples, μ)
    all(isfinite, (μ, γ0, γ1, γ2)) || return _rejection(:numerical_failure, μ)
    γ0 -= measurement_variance
    γ0 > abs(γ1) || return _rejection(:insufficient_signal, μ)
    c1, c2 = γ1 / γ0, γ2 / γ0
    a2 = (c2 - c1^2) / ((1 - c1) * (1 + c1))
    -1 < a2 < 0 || return _rejection(:nonoscillatory, μ)
    a1 = c1 * (1 - a2)
    radius = sqrt(-a2)
    cosθ = a1 / (2radius)
    abs(cosθ) < 1 || return _rejection(:nonoscillatory, μ)
    frequency = (acos(cosθ) / (2π)) / sample_interval
    first(frequency_range) <= frequency <= last(frequency_range) || return _rejection(
        :outside_frequency_range, μ,
    )
    _representable_oscillator(sample_interval, frequency, radius) || return _rejection(
        :nonoscillatory, μ,
    )
    # Solve and score the exact coefficients that will be reconstructed in synthesis.
    a1, a2 = _ar2(sample_interval, frequency, radius)
    q = γ0 * muladd(-a1, c1, muladd(-a2, c2, 1.0))
    isfinite(q) || return _rejection(:numerical_failure, μ)
    q > 0 || return _rejection(:insufficient_signal, μ)
    gain = _steady_state_gain(a1, a2, q, measurement_variance, plan.method.max_iterations)
    isnothing(gain) && return _rejection(:covariance_failure, μ)
    k1, k2, _ = gain
    mse, baseline = _holdout_mse(record, training_samples, μ, a1, a2, k1, k2)
    all(isfinite, (mse, baseline)) || return _rejection(:numerical_failure, μ)
    if baseline <= 0 || 1 - mse / baseline < plan.method.minimum_prediction_improvement
        return nothing, AR2IdentificationDiagnostics(:insufficient_prediction, μ, mse, baseline)
    end
    oscillator = AR2Oscillator(sample_interval, frequency, radius, q)
    return oscillator, AR2IdentificationDiagnostics(:identified, μ, mse, baseline)
end

function process!(result::AR2IdentificationProduct, record::Vector{Float64},
    plan::AR2IdentificationPlan, inputs::AR2IdentificationInputs)
    (; residual, applied_exposure_command, corrector_response, measurement_variance) = inputs
    arrays = (residual, applied_exposure_command, corrector_response, measurement_variance)
    _require_cpu_arrays(arrays...)
    (; samples, modes) = plan.specification
    size(residual) == size(applied_exposure_command) == (samples, modes) || throw(
        DimensionMismatch("expected sample × mode residual and applied exposure command"),
    )
    length(result.oscillators) == length(result.diagnostics) == length(corrector_response) ==
        length(measurement_variance) == modes && length(record) == samples || throw(
        DimensionMismatch("expected prepared record and modal dimensions"),
    )
    if _any_cross_alias((result.oscillators, result.diagnostics, record), arrays)
        throw(ArgumentError("identification requires separate input, result and workspace storage"))
    end
    all(value -> isfinite(Float64(value)), residual) &&
        all(value -> isfinite(Float64(value)), applied_exposure_command) &&
        all(value -> isfinite(Float64(value)), corrector_response) &&
        all(_valid_variance, measurement_variance) || throw(ArgumentError(
        "telemetry and corrector response must be finite and measurement variance finite and nonnegative",
    ))
    for mode in 1:modes
        _pseudo_open_loop!(record, view(residual, :, mode), view(applied_exposure_command, :, mode),
            Float64(corrector_response[mode]))
        result.oscillators[mode], result.diagnostics[mode] = _identify(record,
            Float64(measurement_variance[mode]), plan)
    end
    return result
end
