"""
    DifferentialModeFit(loading)

Estimate differential-mode amplitudes from ordered sensor signals with a
fixed feature projection F. Prepare with the features × measurements CPU
matrix. Process `(signals, targets)` with aligned sample columns, where
targets are signed differential amplitudes, excluding global piston. Inputs
must already be referenced to the calibration zero. No centring is applied.

For V = F signals, C = V Vᵀ / N and D = targets Vᵀ / N, use
`CovarianceReconstructor` to solve A = D / (C + loading Diagonal(C)).
Return the folded `matrix` A F in mode units per signal unit and the
`feature_map` A. Projection uses the promoted feature and signal precision. This allocating CPU
fit uses Float64 for the solve and both returned matrices. The caller chooses
feature geometry, training windows, loading, and the physical modal lift.
"""
struct DifferentialModeFit <: AbstractCalibrationMethod
    loading::Float64

    function DifferentialModeFit(loading::Real)
        isfinite(Float64(loading)) && loading >= 0 ||
            throw(ArgumentError("expected finite nonnegative loading"))
        return new(loading)
    end
end

struct DifferentialModePlan{T} <: AbstractCalibrationPlan
    features::Matrix{T}
    loading::Float64
end

function prepare(method::DifferentialModeFit, features::AbstractMatrix{T}) where {T<:Union{Float32,Float64}}
    _require_cpu_arrays(features)
    !isempty(features) && all(isfinite, features) || throw(ArgumentError("invalid feature map"))
    return DifferentialModePlan(Matrix{T}(features), method.loading)
end

function process(plan::DifferentialModePlan{T}, (signals, targets)::Tuple{
    AbstractMatrix{<:AbstractFloat},AbstractMatrix{<:AbstractFloat},
}) where {T}
    _require_cpu_arrays(signals, targets)
    n, k = size(plan.features)
    m, samples = size(targets)
    size(signals) == (k, samples) && m > 0 && samples > 0 ||
        throw(DimensionMismatch("expected aligned signals and targets"))
    all(isfinite, signals) && all(isfinite, targets) || throw(ArgumentError("nonfinite training sample"))
    P = promote_type(T, eltype(signals))
    V = Float64.(Matrix{P}(plan.features) * Matrix{P}(signals))
    C = V*V' / samples
    variance = diag(C)
    all(v -> isfinite(v) && v > 0, variance) || throw(ArgumentError("degenerate feature"))
    D = Float64.(targets)*V' / samples
    spec = CovarianceReconstructorSpecification(n, n, m, Float64)
    inputs = CovarianceReconstructorInputs(Matrix{Float64}(I, n, n), C, D,
        Matrix(Diagonal(plan.loading .* variance)))
    A = process(prepare(CovarianceReconstructor(), spec), inputs).matrix
    matrix = A * plan.features
    all(isfinite, matrix) || throw(ArgumentError("unrepresentable estimator"))
    return (; matrix, feature_map=A)
end
