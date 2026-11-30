"""
    LQGSynthesis(; max_iterations=20_000)

Compute the steady-state posterior innovation gain and signed minimum-cost
command row for each sampled oscillator. `max_iterations` bounds the prior
covariance iteration per mode.
"""
struct LQGSynthesis <: AbstractCalibrationMethod
    max_iterations::Int

    function LQGSynthesis(; max_iterations::Integer=20_000)
        max_iterations > 0 || throw(ArgumentError("max_iterations must be positive"))
        return new(Int(max_iterations))
    end
end

"""
    LQGSynthesisSpecification(; modes, delay_samples)

Declare an ordered positive number of modes and a common integer prediction
horizon `delay_samples ≥ 0`. A command chosen after sample `n` is scored on
its static effect on exposure `n + delay_samples`. A zero horizon specifies
the algebraic current-state cost, independent of whether a given acquisition
can realize current-exposure correction.
"""
struct LQGSynthesisSpecification
    modes::Int
    delay_samples::Int

    function LQGSynthesisSpecification(; modes::Integer, delay_samples::Integer)
        return new(Int(modes), Int(delay_samples))
    end
end

"""
    LQGSynthesisInputs(oscillators, measurement_variance, corrector_response, command_penalty)

Supply one-based CPU vectors in the same modal order. `oscillators` holds
[`AR2Oscillator`](@ref) models with a common sample interval and may contain
`nothing` for unresolved modes. `measurement_variance` is additive white
measurement noise variance in squared residual units. `corrector_response`
is the finite nonzero signed static response `g` in residual units per command
unit. `command_penalty` is the finite nonnegative quadratic weight `ρ` in
squared residual units per squared command unit.
"""
struct LQGSynthesisInputs{M<:AbstractVector{<:Union{Nothing,AR2Oscillator}},
    R<:AbstractVector{<:Real},G<:AbstractVector{<:Real},P<:AbstractVector{<:Real}}
    oscillators::M
    measurement_variance::R
    corrector_response::G
    command_penalty::P
end

"""
Independent-mode coefficients in Float64. Given the previous posterior `x`,
compute `prior = A*x`, `innovation = residual - corrector_response*applied - H*prior`,
`x = prior + K*innovation`, and `command = L*x`, with `applied` the command
associated with the current exposure. The residual coordinates must share the
zero reference of the centered oscillator. When the measurement is missing,
use `x = prior`. The graph runtimes start the first accepted observation after a gap
from a zero prior in centered coordinates. `L` already includes the correction sign and minimizes
`(H*A^d*x + g*u)^2 + ρ*u^2` for the specified static additive corrector and horizon.
"""
struct LQGCoefficients
    A11::Float64
    A12::Float64
    A21::Float64
    A22::Float64
    H1::Float64
    H2::Float64
    K1::Float64
    K2::Float64
    L1::Float64
    L2::Float64
    corrector_response::Float64
end

"""
Per-mode `status`, sampled disturbance `oscillator_pole_radius`, posterior
error `estimator_pole_radius` for `(I - K*H)*A`, and `innovation_variance`
in squared residual units. The estimator radius describes the declared plant
and exposure association. Status is `:synthesized`, `:missing_oscillator`,
`:covariance_failure`, or `:numerical_failure`. Unavailable diagnostics are `NaN`.
"""
struct LQGSynthesisDiagnostics
    status::Symbol
    oscillator_pole_radius::Float64
    estimator_pole_radius::Float64
    innovation_variance::Float64
end

"""
`coefficients` and `diagnostics` in input mode order. An unresolved mode has no
coefficients (`nothing`). The composition owning the modal basis and exposure
association chooses whether to admit the resulting coefficients.
"""
struct LQGSynthesisProduct
    coefficients::Vector{Union{Nothing,LQGCoefficients}}
    diagnostics::Vector{LQGSynthesisDiagnostics}
end

struct LQGSynthesisPlan <: AbstractCalibrationPlan
    method::LQGSynthesis
    specification::LQGSynthesisSpecification
end

function prepare(method::LQGSynthesis, specification::LQGSynthesisSpecification)
    specification.modes > 0 || throw(ArgumentError("modes must be positive"))
    specification.delay_samples >= 0 || throw(ArgumentError("delay_samples must be nonnegative"))
    return LQGSynthesisPlan(method, specification)
end

function allocate_result(plan::LQGSynthesisPlan)
    modes = plan.specification.modes
    return LQGSynthesisProduct(Vector{Union{Nothing,LQGCoefficients}}(nothing, modes),
        fill(LQGSynthesisDiagnostics(:unprocessed, NaN, NaN, NaN), modes))
end

allocate_workspace(::LQGSynthesisPlan) = nothing

function _synthesize(model::Nothing, measurement_variance, g, penalty, plan)
    return nothing, LQGSynthesisDiagnostics(:missing_oscillator, NaN, NaN, NaN)
end

function _synthesize(model::AR2Oscillator, measurement_variance, g, penalty, plan)
    a1, a2 = _ar2(model)
    gain = _steady_state_gain(a1, a2, model.process_variance, measurement_variance,
        plan.method.max_iterations)
    isnothing(gain) && return nothing, LQGSynthesisDiagnostics(
        :covariance_failure, model.pole_radius, NaN, NaN,
    )
    k1, k2, innovation_variance = gain
    estimator_radius = _estimator_radius(a1, a2, k1, k2)
    sqrt_penalty = sqrt(penalty)
    scale = max(abs(g), sqrt_penalty)
    normalized_g = g / scale
    denominator = normalized_g^2 + (sqrt_penalty / scale)^2
    # Only the first row is needed. Matrix power uses exponentiation by squaring.
    transition = [a1 a2; 1.0 0.0]^plan.specification.delay_samples
    # Keep the gain exponent separate until multiplication by the prediction
    # row so a representable command coefficient survives intermediate scaling.
    g_fraction, g_exponent = frexp(g)
    scale_fraction, scale_exponent = frexp(scale)
    gain_fraction = -g_fraction / (denominator * scale_fraction^2)
    gain_exponent = g_exponent - 2scale_exponent
    l1, l2 = ntuple(2) do column
        projection_fraction, projection_exponent = frexp(transition[1, column])
        ldexp(gain_fraction * projection_fraction, gain_exponent + projection_exponent)
    end
    all(isfinite, (l1, l2)) || return nothing, LQGSynthesisDiagnostics(
        :numerical_failure, model.pole_radius, estimator_radius, innovation_variance,
    )
    coefficients = LQGCoefficients(a1, a2, 1.0, 0.0, 1.0, 0.0, k1, k2, l1, l2, g)
    return coefficients, LQGSynthesisDiagnostics(
        :synthesized, model.pole_radius, estimator_radius, innovation_variance,
    )
end

function process!(result::LQGSynthesisProduct, ::Nothing, plan::LQGSynthesisPlan,
    inputs::LQGSynthesisInputs)
    (; oscillators, measurement_variance, corrector_response, command_penalty) = inputs
    arrays = (oscillators, measurement_variance, corrector_response, command_penalty)
    _require_cpu_arrays(arrays...)
    modes = plan.specification.modes
    length(result.coefficients) == length(result.diagnostics) == modes &&
        all(array -> length(array) == modes, arrays) || throw(DimensionMismatch(
        "expected oscillator, noise, response, penalty, and output vectors in the prepared modal order",
    ))
    _any_cross_alias((result.coefficients, result.diagnostics), arrays) && throw(ArgumentError(
        "synthesis requires separate input and result storage",
    ))
    all(_valid_variance, measurement_variance) && all(_valid_variance, command_penalty) &&
        all(value -> isfinite(Float64(value)) && !iszero(Float64(value)), corrector_response) ||
        throw(ArgumentError("noise and penalty must be finite and nonnegative and response finite and nonzero"))
    first_model = findfirst(!isnothing, oscillators)
    if !isnothing(first_model)
        interval = oscillators[first_model].sample_interval
        all(model -> isnothing(model) || model.sample_interval == interval, oscillators) ||
            throw(ArgumentError("all oscillators must share a common sample interval"))
    end
    for mode in 1:modes
        result.coefficients[mode], result.diagnostics[mode] = _synthesize(oscillators[mode],
            Float64(measurement_variance[mode]), Float64(corrector_response[mode]),
            Float64(command_penalty[mode]), plan)
    end
    return result
end

"""
    coefficient_bank(product::LQGSynthesisProduct) -> Matrix{Float32}

Convert a complete synthesized product to an owned modes × 11 coefficient
matrix in the field order of [`LQGCoefficients`](@ref): `A11`, `A12`, `A21`,
`A22`, `H1`, `H2`, `K1`, `K2`, `L1`, `L2`, `corrector_response`. Every mode
must be synthesized. Values must round to finite Float32, preserving nonzero
coefficients and a nonzero corrector response. Both `A` and `(I - K*H)*A`
must be strictly stable using the rounded coefficients.
"""
function coefficient_bank(product::LQGSynthesisProduct)
    (; coefficients, diagnostics) = product
    modes = length(coefficients)
    modes == length(diagnostics) || throw(DimensionMismatch(
        "expected one synthesis diagnostic per mode",
    ))
    modes > 0 || throw(ArgumentError("coefficient bank requires at least one mode"))
    # The coefficient type declares the column order at the numerical boundary.
    columns = fieldnames(LQGCoefficients)
    bank = Matrix{Float32}(undef, modes, length(columns))
    for mode in 1:modes
        c = coefficients[mode]
        if isnothing(c) || diagnostics[mode].status != :synthesized
            throw(ArgumentError("mode $mode does not have synthesized coefficients"))
        end
        values = map(columns) do column
            original = getfield(c, column)
            rounded = Float32(original)
            if !isfinite(rounded) || (iszero(rounded) && !iszero(original))
                throw(ArgumentError("mode $mode coefficient $column is outside Float32 range"))
            end
            return rounded
        end
        _validate_stability(LQGCoefficients(values...), mode)
        for (column, value) in pairs(values)
            bank[mode, column] = value
        end
    end
    return bank
end

function _validate_stability(c::LQGCoefficients, mode)
    (; A11, A12, A21, A22, H1, H2, K1, K2, corrector_response) = c
    !iszero(corrector_response) || throw(ArgumentError("mode $mode corrector response must be nonzero"))
    _strictly_schur(A11, A12, A21, A22) || throw(ArgumentError(
        "mode $mode has marginal or unstable Float32 disturbance dynamics",
    ))
    ha1, ha2 = H1 * A11 + H2 * A21, H1 * A12 + H2 * A22
    _strictly_schur(muladd(-K1, ha1, A11), muladd(-K1, ha2, A12),
        muladd(-K2, ha1, A21), muladd(-K2, ha2, A22)) || throw(ArgumentError(
        "mode $mode has marginal or unstable Float32 observer dynamics",
    ))
    return nothing
end

# For λ² − trace*λ + determinant, the real second-order Schur conditions
# are determinant < 1 and 1 ± trace + determinant > 0.
function _strictly_schur(a11, a12, a21, a22)
    trace = a11 + a22
    determinant = muladd(a11, a22, -a12 * a21)
    return determinant < 1 && (1 + determinant) > abs(trace)
end
