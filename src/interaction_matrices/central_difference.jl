# A two-sided finite difference estimates the interaction response. See docs/REFERENCES.md.
"""
    CentralDifference(amplitude)

Select a central difference for one signed probe pair at `±amplitude`.
The derivative has measurement units per command unit. Integer counts are
subtracted exactly before floating-point division. Use a floating-point
destination for `process!`.
"""
struct CentralDifference{T<:AbstractFloat} <: AbstractCalibrationMethod
    amplitude::T

    function CentralDifference(amplitude::T) where {T<:AbstractFloat}
        isfinite(2amplitude) && amplitude > 0 ||
            throw(ArgumentError("probe amplitude must be positive and finite when doubled"))
        return new{T}(amplitude)
    end
end

struct CentralDifferencePlan{T} <: AbstractCalibrationPlan
    measurements::Int
    span::T
end

function prepare(method::CentralDifference, measurements::Integer)
    count = _checked_extent("measurement count", measurements)
    count > 0 || throw(ArgumentError("measurement count must be positive"))
    return CentralDifferencePlan(count, 2 * method.amplitude)
end

allocate_result(plan::CentralDifferencePlan{T}) where {T} = Vector{T}(undef, plan.measurements)
allocate_workspace(::CentralDifferencePlan) = nothing

# Preserve small differences even at a large common integer bias.
function _scaled_difference(x, y, span)
    a, b, d = promote(x, y, span)
    delta = a - b
    if isinf(delta) && isfinite(a) && isfinite(b)
        return (a / 2 - b / 2) / (d / 2)
    end
    return delta / d
end
_scaled_difference(x::Integer, y::Integer, span) = (big(x) - big(y)) / span
const DetectorInteger = Union{Bool, Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64}
function _scaled_difference(x::DetectorInteger, y::DetectorInteger, span)
    # Division in Float16 would overflow before a representable quotient.
    return (Int128(x) - Int128(y)) / convert(promote_type(typeof(span), Float64), span)
end

function process!(
    derivative::AbstractVector,
    ::Nothing,
    plan::CentralDifferencePlan,
    (positive, negative)::Tuple{AbstractVector,AbstractVector},
)
    axes(derivative) == axes(positive) == axes(negative) == (Base.OneTo(plan.measurements),) ||
        throw(DimensionMismatch("probe responses must match the prepared measurement axis"))
    eltype(derivative) <: AbstractFloat ||
        throw(ArgumentError("a signed derivative requires a floating-point destination"))
    derivative .= _scaled_difference.(positive, negative, plan.span)
    return derivative
end
