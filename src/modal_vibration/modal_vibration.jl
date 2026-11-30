"""
    ModalVibration

Identify independent sampled vibration modes and synthesize steady-state LQG
coefficients for a signed static corrector response at an integer horizon.
"""
module ModalVibration

import ..AdaptiveOpticsCalibration:
    AbstractCalibrationMethod,
    AbstractCalibrationPlan,
    _any_cross_alias,
    _require_cpu_arrays,
    allocate_result,
    allocate_workspace,
    prepare,
    process!

export AR2Oscillator, AR2Identification, AR2IdentificationSpecification, AR2IdentificationInputs
export AR2IdentificationProduct, AR2IdentificationDiagnostics
export LQGSynthesis, LQGSynthesisSpecification, LQGSynthesisInputs
export LQGSynthesisProduct, LQGSynthesisDiagnostics, LQGCoefficients, coefficient_bank

"""
    AR2Oscillator(sample_interval, frequency, pole_radius, process_variance)

Sampled oscillator with interval `sample_interval` in seconds, damped pole
frequency `frequency` in Hz strictly between DC and Nyquist, discrete pole
radius strictly between zero and one, and finite nonnegative driving variance
in squared modal measurement units. With θ = 2π·frequency·sample_interval,
`a₁ = 2·pole_radius·cos(θ)` and `a₂ = −pole_radius²`. The zero-mean
oscillator obeys `s[n] = a₁*s[n−1] + a₂*s[n−2] + w[n]`, where `w` is
independent white driving noise. The coefficients must retain stable complex
poles in their Float64 representation.
"""
struct AR2Oscillator
    sample_interval::Float64
    frequency::Float64
    pole_radius::Float64
    process_variance::Float64

    function AR2Oscillator(sample_interval::Real, frequency::Real, pole_radius::Real,
        process_variance::Real)
        Δt, f, r, q = Float64.((sample_interval, frequency, pole_radius, process_variance))
        _nyquist(Δt)
        isfinite(q) && q >= 0 || throw(ArgumentError(
            "process_variance must be finite and nonnegative",
        ))
        _representable_oscillator(Δt, f, r) || throw(ArgumentError(
            "oscillator must have finite, stable complex poles strictly between DC and Nyquist",
        ))
        return new(Δt, f, r, q)
    end
end

function _nyquist(sample_interval)
    nyquist = 0.5 / sample_interval
    isfinite(sample_interval) && isfinite(nyquist) && nyquist > 0 || throw(ArgumentError(
        "sample_interval must be finite and positive with a finite Nyquist frequency",
    ))
    return nyquist
end

_valid_variance(value) = isfinite(Float64(value)) && Float64(value) >= 0

_ar2(Δt, f, r) = (2r * cospi(2 * (f * Δt)), -r^2)
_ar2(model::AR2Oscillator) = _ar2(model.sample_interval, model.frequency, model.pole_radius)

function _representable_oscillator(Δt, f, r)
    0 < f * Δt < 0.5 && 0 < r < 1 || return false
    a1, a2 = _ar2(Δt, f, r)
    return -1 < a2 < 0 && abs(a1) < 2sqrt(-a2)
end

# Spectral radius of (I − KH)A with H = [1 0] and the AR(2) companion A.
function _estimator_radius(a1, a2, k1, k2)
    trace = (1 - k1) * a1 - k2 * a2
    determinant = -(1 - k1) * a2
    discriminant = trace^2 - 4determinant
    return discriminant < 0 ? sqrt(determinant) : (abs(trace) + sqrt(discriminant)) / 2
end

# Iterate the prior covariance from Q, in units of max(q,r). Return
# the posterior innovation gain and dimensional prior innovation variance.
function _steady_state_gain(a1, a2, q, r, max_iterations)
    iszero(q) && return (0.0, 0.0, r)
    iszero(r) && return (1.0, 0.0, q)
    scale = max(q, r)
    qn, rn = q / scale, r / scale
    qn > 0 && rn > 0 || return nothing
    p11, p12, p22 = qn, 0.0, 0.0
    for _ in 1:max_iterations
        innovation = p11 + rn
        k1, k2 = p11 / innovation, p12 / innovation
        # For H = [1 0], the first two posterior covariance elements simplify
        # to rn*K. The lower diagonal is the scalar Schur complement.
        c11, c12 = rn * k1, rn * k2
        c22 = muladd(-k2, p12, p22)
        next11 = muladd(a1^2, c11, muladd(2a1 * a2, c12, a2^2 * c22)) + qn
        next12 = muladd(a1, c11, a2 * c12)
        next22 = c11
        change = max(abs(next11 - p11), abs(next12 - p12), abs(next22 - p22))
        if change <= 32eps(Float64) * max(p11, p22)
            variance = innovation * scale
            if isfinite(variance) && _estimator_radius(a1, a2, k1, k2) < 1
                return (k1, k2, variance)
            end
            return nothing
        end
        p11, p12, p22 = next11, next12, next22
    end
    return nothing
end

include("identification.jl")
include("synthesis.jl")

end
