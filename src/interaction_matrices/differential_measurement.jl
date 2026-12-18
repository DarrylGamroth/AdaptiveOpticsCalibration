"""
    DifferentialMeasurement(weights::Tuple)

Combine registered, reference-subtracted changes in integrated intensity into
one row-major response vector. Prepare with the common `(rows, columns)`.
Use `(1f0,)` for one image or `(1f0, -1f0)` for fringed minus unfringed.
The real floating-point weights set the precision and are not normalized.

Pass a tuple of signed CPU images in weight order to `process`. Each image
must already be relative to its own fixed reference, in the same units and
pixel coordinates. Combine intensities only after coherent propagation.
Apply `CentralDifference` separately to the resulting positive and negative
command responses. Invalid dimensions, aliasing and nonfinite measurements
throw before publication.
"""
struct DifferentialMeasurement{T<:AbstractFloat,N} <: AbstractCalibrationMethod
    weights::NTuple{N,T}

    function DifferentialMeasurement(weights::Tuple{T,Vararg{T}}) where {T<:AbstractFloat}
        all(isfinite, weights) && any(!iszero, weights) ||
            throw(ArgumentError("expected finite weights with at least one nonzero value"))
        return new{T,length(weights)}(weights)
    end
end

DifferentialMeasurement(::Tuple{}) = throw(ArgumentError("expected at least one weight"))

struct DifferentialMeasurementPlan{T,N} <: AbstractCalibrationPlan
    weights::NTuple{N,T}
    shape::Tuple{Int,Int}
end

function prepare(method::DifferentialMeasurement, shape::Tuple{Integer,Integer})
    all(>(0), shape) || throw(ArgumentError("image dimensions must be positive"))
    _checked_extent("differential measurement", shape...)
    return DifferentialMeasurementPlan(method.weights, Int.(shape))
end

allocate_result(plan::DifferentialMeasurementPlan{T}) where {T} =
    Vector{T}(undef, prod(plan.shape))
allocate_workspace(plan::DifferentialMeasurementPlan) = allocate_result(plan)

function process!(
    result::AbstractVector{T},
    scratch::AbstractVector{T},
    plan::DifferentialMeasurementPlan{T,N},
    images::Tuple{Vararg{AbstractMatrix{T}}},
) where {T,N}
    _require_cpu_arrays(result, scratch, images...)
    length(images) == N || throw(DimensionMismatch("one image is required per weight"))
    length(result) == length(scratch) == prod(plan.shape) ||
        throw(DimensionMismatch("response vectors must match the prepared pixel count"))
    Base.mightalias(result, scratch) && throw(ArgumentError("result aliases workspace"))
    for image in images
        size(image) == plan.shape || throw(DimensionMismatch("image shape changed"))
        (Base.mightalias(result, image) || Base.mightalias(scratch, image)) &&
            throw(ArgumentError("response storage aliases an input image"))
    end
    rows, columns = plan.shape
    for row in 1:rows, column in 1:columns
        value = zero(T)
        for i in 1:N
            value = muladd(plan.weights[i], images[i][row, column], value)
        end
        isfinite(value) || throw(ArgumentError("nonfinite differential measurement"))
        scratch[(row - 1) * columns + column] = value
    end
    return copyto!(result, scratch)
end
