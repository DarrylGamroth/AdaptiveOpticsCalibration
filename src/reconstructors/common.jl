"""
    ReconstructorSpecification(measurements, coordinates, T=Float64)

Fix the measurement and command extents and calculation precision. SVD
methods require a factorization backend for `Matrix{T}`. Use `Float32` or
`Float64` with the standard host backend. An `AbstractFloat` subtype alone
does not guarantee SVD support.
"""
struct ReconstructorSpecification{T<:AbstractFloat}
    measurement_count::Int
    corrector_coordinate_count::Int

    function ReconstructorSpecification{T}(
            measurement_count::Integer,
            corrector_coordinate_count::Integer
    ) where {T<:AbstractFloat}
        measurements = Int(measurement_count)
        correctors = Int(corrector_coordinate_count)
        measurements > 0 || throw(ArgumentError(
            "measurement_count must be positive",
        ))
        correctors > 0 || throw(ArgumentError(
            "corrector_coordinate_count must be positive",
        ))
        _checked_extent("reconstructor", measurements, correctors)
        return new{T}(measurements, correctors)
    end
end

ReconstructorSpecification(
    measurement_count::Integer,
    corrector_coordinate_count::Integer,
    ::Type{T} = Float64
) where {T<:AbstractFloat} = ReconstructorSpecification{T}(
    measurement_count,
    corrector_coordinate_count
)

function _validated_matrix(::Type{T}, matrix, shape, name) where {T}
    size(matrix) == shape || throw(DimensionMismatch("$name must have shape $shape"))
    result = Matrix{T}(matrix)
    all(isfinite, result) || throw(ArgumentError("$name must contain only finite values"))
    return result
end

@inline function _tikhonov_gain(σ::T, λ::T) where {T}
    iszero(λ) && return iszero(σ) ? zero(T) : inv(σ)
    if σ >= λ
        ratio = λ / σ
        return inv(one(T) + ratio * ratio) / σ
    end
    ratio = σ / λ
    return (ratio / (one(T) + ratio * ratio)) / λ
end
