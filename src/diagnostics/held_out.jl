# Package-defined held-out residual and pupil RMS metrics. See docs/REFERENCES.md.
"""
    HeldOutReconstruction()

Evaluate recovery of a finite, nonzero held-out command in modal order.
Prepare with the number of modes and process a tuple of branch reconstructor
matrices, corresponding measurement residuals, and the commanded coefficients.
Each branch uses the common promoted floating-point type of all matrices and
residuals, including for multiplication. Branches accumulate in supplied order.
Inputs and estimates must be finite. The error is relative to the commanded norm.
Use `process(plan, (reconstructors, residuals, command))` to obtain a new
product. This calculation has no in-place form.
"""
struct HeldOutReconstruction <: AbstractCalibrationMethod end

struct HeldOutReconstructionPlan <: AbstractCalibrationPlan
    modes::Int
end

function prepare(::HeldOutReconstruction, modes::Integer)
    count = _checked_extent("mode count", modes)
    count > 0 || throw(ArgumentError("mode count must be positive"))
    return HeldOutReconstructionPlan(count)
end

function process(
    plan::HeldOutReconstructionPlan,
    (reconstructors, residuals, command)::Tuple{Tuple,Tuple,AbstractVector},
)
    !isempty(reconstructors) && length(reconstructors) == length(residuals) ||
        throw(ArgumentError("each branch needs a reconstructor and measurement residual"))
    length(command) == plan.modes ||
        throw(DimensionMismatch("held-out command must match the prepared mode count"))
    magnitude = norm(command)
    isfinite(magnitude) && magnitude > 0 ||
        throw(ArgumentError("held-out mixture must have finite nonzero norm"))
    T = promote_type(
        map(float ∘ eltype, reconstructors)..., map(float ∘ eltype, residuals)...,
    )
    estimate = zeros(T, plan.modes)
    for (matrix, residual) in zip(reconstructors, residuals)
        size(matrix) == (plan.modes, length(residual)) ||
            throw(DimensionMismatch("branch reconstructor does not match its residual"))
        all(isfinite, matrix) && all(isfinite, residual) ||
            throw(ArgumentError("held-out branch observations must be finite"))
        estimate .+= convert(AbstractMatrix{T}, matrix) * convert(AbstractVector{T}, residual)
    end
    reconstruction_error = norm(estimate - command) / magnitude
    isfinite(reconstruction_error) ||
        throw(ArgumentError("held-out reconstruction produced a nonfinite error"))
    return (; estimate, reconstruction_error)
end

"""
    PupilResidualRatio()

Measure the corrected-to-uncorrected piston-removed RMS ratio over the same
pupil support. Prepare with the number of supported pixels and process
`(before, after)` vectors of OPD relative to the same flat reference.
The before norm is floored at `eps(Float64)`. This scalar calculation
supports only `process(plan, (before, after))`.
"""
struct PupilResidualRatio <: AbstractCalibrationMethod end

struct PupilResidualRatioPlan <: AbstractCalibrationPlan
    pixels::Int
end

function prepare(::PupilResidualRatio, pixels::Integer)
    count = _checked_extent("supported pixel count", pixels)
    count > 0 || throw(ArgumentError("supported pixel count must be positive"))
    return PupilResidualRatioPlan(count)
end

function process(
    plan::PupilResidualRatioPlan,
    (before, after)::Tuple{AbstractVector,AbstractVector},
)
    length(before) == length(after) == plan.pixels ||
        throw(DimensionMismatch("residual vectors must match the prepared pupil support"))
    return piston_removed_norm(after) / max(piston_removed_norm(before), eps(Float64))
end

piston_removed_norm(residual) = norm(residual .- sum(residual) / length(residual))
