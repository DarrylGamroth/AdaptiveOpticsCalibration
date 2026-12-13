"""
Allocate a variance budget over independent coordinates using the diagonal
of a nonnegative quadratic contrast sensitivity. Coordinates may be modes or
physical actuators. The caller owns the desired contrast budget and shares.
"""
struct ModeToleranceAllocation <: AbstractCalibrationMethod end

"""
    ModeToleranceSpecification(mode_count; precision=Float64)

Declare the positive number of independent coordinates in tolerance
allocation and the Float32 or Float64 working precision.
"""
struct ModeToleranceSpecification{T<:Union{Float32,Float64}}
    mode_count::Int
    function ModeToleranceSpecification(
        mode_count::Integer; precision::Type{T}=Float64,
    ) where {T<:Union{Float32,Float64}}
        mode_count > 0 || throw(ArgumentError("mode count must be positive"))
        return new{T}(mode_count)
    end
end

"""
    ModeToleranceInputs(sensitivity, fractions, contrast_budget)

Supply the diagonal of a PASTIS matrix in the chosen coordinate basis,
nonnegative shares summing to at most one, and a nonnegative contrast budget
for these independent errors. The budget describes variance-induced leakage.
It excludes the reference contrast and any bias contribution.
"""
struct ModeToleranceInputs{S<:AbstractVector{<:Real}, F<:AbstractVector{<:Real}, B<:Real}
    sensitivity::S
    fractions::F
    contrast_budget::B
end

struct ModeTolerancePlan{T} <: AbstractCalibrationPlan
    specification::ModeToleranceSpecification{T}
end

prepare(::ModeToleranceAllocation, specification::ModeToleranceSpecification) =
    ModeTolerancePlan(specification)

"""
Independent standard deviations and their allocated contrast contributions in
the declared coordinate order. A mode with zero sensitivity has unbounded
tolerance and contributes zero contrast in this approximation.
"""
struct ModeToleranceProduct{T}
    standard_deviation::Vector{T}
    allocated_contrast::Vector{T}
end

function allocate_result(plan::ModeTolerancePlan{T}) where {T}
    m = plan.specification.mode_count
    return ModeToleranceProduct(zeros(T, m), zeros(T, m))
end

allocate_workspace(::ModeTolerancePlan) = nothing

function process!(
    output::ModeToleranceProduct{T}, ::Nothing, plan::ModeTolerancePlan{T},
    input::ModeToleranceInputs,
) where {T}
    m = plan.specification.mode_count
    sources = (input.sensitivity, input.fractions)
    destinations = (output.standard_deviation, output.allocated_contrast)
    all(vector -> length(vector) == m, (sources..., destinations...)) ||
        throw(DimensionMismatch("modal tolerance dimensions"))
    _require_cpu_arrays(sources...)
    _contrast_noalias(destinations, sources)
    budget = T(input.contrast_budget)
    isfinite(budget) && budget >= 0 ||
        throw(ArgumentError("contrast budget must be finite and nonnegative"))
    all(value -> isfinite(T(value)) && T(value) >= 0, input.sensitivity) ||
        throw(ArgumentError("modal sensitivities must be finite and nonnegative"))
    all(value -> isfinite(T(value)) && 0 <= T(value) <= 1, input.fractions) ||
        throw(ArgumentError("contrast fractions must be finite and in [0, 1]"))
    sum(T, input.fractions) <= one(T) + (8 * eps(T)) ||
        throw(ArgumentError("contrast fractions must sum to at most one"))
    for mode in 1:m
        sensitivity = T(input.sensitivity[mode])
        fraction = T(input.fractions[mode])
        if iszero(sensitivity)
            output.allocated_contrast[mode] = zero(T)
            output.standard_deviation[mode] = T(Inf)
        else
            output.allocated_contrast[mode] = budget * fraction
            tolerance = sqrt(budget) * sqrt(fraction) / sqrt(sensitivity)
            isfinite(tolerance) || throw(ArgumentError("tolerance exceeded working precision"))
            output.standard_deviation[mode] = tolerance
        end
    end
    return output
end
