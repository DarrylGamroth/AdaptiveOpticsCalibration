"""
    StreamedCorrection(; rtol, max_rank)

Prepare with (nominal, local_correction_or_nothing, commands). The columns
of commands are the actual positive perturbations X. Negative perturbations
must be their opposites. Call process with a reader (out, j, sign) that
overwrites one response for sign +1 or −1. The nominal and local maps are
borrowed read-only. Probe commands are frozen during preparation. Apply the
returned map or prepare ResidualAction for repeated use.
"""
struct StreamedCorrection{M} <: AbstractCalibrationMethod
    method::M
end
StreamedCorrection(; rtol, max_rank) = StreamedCorrection(EmpiricalCorrection(; rtol, max_rank))

struct StreamedPlan{B,X,U,V} <: AbstractCalibrationPlan
    base::B
    commands::X
    directions::U
    weights::V
end

function _probe_factors(plan, X)
    fit = svd(X; full=false)
    cutoff = plan.rtol * maximum(fit.S)
    isfinite(cutoff) || throw(ArgumentError("nonfinite calibration spectrum"))
    r = min(plan.max_rank, count(>(cutoff), fit.S))
    r > 0 || throw(ArgumentError("no retained calibration directions"))
    return fit.U[:, 1:r], fit.Vt[1:r, :], fit.S[1:r]
end

function prepare(method::StreamedCorrection, (A, S, X)::Tuple{
        AbstractMatrix{T},Union{Nothing,AbstractMatrix{T}},AbstractMatrix{T}}) where {T}
    base = prepare(method.method, (A, S))
    Base.require_one_based_indexing(X)
    size(X, 1) == size(A, 2) && size(X, 2) > 0 || throw(DimensionMismatch("probe columns"))
    all(isfinite, X) || throw(ArgumentError("nonfinite commands"))
    U, Vt, values = _probe_factors(base, X)
    weights = Vt ./ reshape(values, :, 1)
    all(isfinite, weights) || throw(ArgumentError("nonfinite projection weights"))
    return StreamedPlan(base, copy(X), U, weights)
end

function process(p::StreamedPlan, read!)
    X, A, S = p.commands, p.base.model, p.base.sparse
    T = eltype(X)
    left = similar(X, size(A, 1), size(p.directions, 2))
    fill!(left, zero(T))
    pos = similar(X, size(A, 1))
    neg, model = similar(pos), similar(pos)
    for j in axes(X, 2)
        fill!(pos, T(NaN))
        fill!(neg, T(NaN))
        read!(pos, j, 1)
        read!(neg, j, -1)
        _apply_model!(model, A, S, view(X, :, j))
        @. pos = (pos - neg) / T(2) - model
        row = transpose(view(p.weights, :, j))
        @. left += pos * row
    end
    all(isfinite, left) || throw(ArgumentError("incomplete or nonfinite empirical fit"))
    return CorrectedMap(A, S, left, copy(p.directions))
end
