"""
    ProjectedAction(; rtol, folded=false)

Prepare a factored noise-weighted inverse with nuisance rejection. Pass
CPU `ProjectedReconstructorInputs` to `prepare` for a host action, or a tuple
of those inputs and a dense storage prototype to place the factors on CUDA.
The interaction matrix sets the precision (Float32 or Float64). A Diagonal
covariance avoids a dense noise factor. Calibration uses CPU factorizations.

Apply to one measurement vector with `process` or `process!`. Invalid rows
are ignored even if nonfinite. Folding also removes the command basis span.
`reconstructor(plan)` supports forward and adjoint `mul!`. Use the four-argument
`process!` to reuse scratch. Rank is measured before command folding.
"""
struct ProjectedAction{T<:AbstractFloat} <: AbstractCalibrationMethod
    rtol::T
    folded::Bool
end

ProjectedAction(; rtol::AbstractFloat, folded::Bool = false) = ProjectedAction(rtol, folded)

struct ProjectedMap{T,M<:AbstractMatrix{T},V<:AbstractVector{Bool}} <: AbstractMatrix{T}
    commands::M
    measurements::M
    valid::V
end

Base.size(R::ProjectedMap) = (size(R.commands, 1), size(R.measurements, 1))
Base.similar(R::ProjectedMap, ::Type{T}, dims::Dims) where {T} = similar(R.commands, T, dims)
Base.dataids(R::ProjectedMap) = (Base.dataids(R.commands)...,
    Base.dataids(R.measurements)..., Base.dataids(R.valid)...)

function Base.getindex(R::ProjectedMap, i::Int, j::Int)
    @boundscheck checkbounds(R, i, j)
    return dot(view(R.commands, i, :), view(R.measurements, j, :))
end

struct ProjectedActionPlan{M<:ProjectedMap} <: AbstractCalibrationPlan
    map::M
end

reconstructor(plan::ProjectedActionPlan) = plan.map
effective_rank(plan::ProjectedActionPlan) = size(plan.map.commands, 2)

# The nuisance rank test uses the original units, before whitening.
function _reject_nuisance!(D, L, N, rtol)
    m, k = size(N)
    k < m || throw(ArgumentError("no retained measurements"))
    iszero(k) && return nothing
    values = svdvals(N)
    last(values) > rtol * first(values) ||
        throw(ArgumentError("dependent nuisance directions on valid rows"))
    Q = qr(L \ N).Q
    lmul!(Q', D)
    return Q
end

function _active_noise(::Type{T}, covariance, rows, m) where {T}
    _require_cpu_arrays(covariance)
    C = _validated_matrix(T, covariance, (m, m), "covariance")
    factor, _ = _covariance_factor(C[rows, rows], zero(T), "active covariance")
    return factor.L
end

function _active_noise(::Type{T}, covariance::Diagonal, rows, m) where {T}
    _require_cpu_arrays(covariance.diag)
    length(covariance.diag) == m || throw(DimensionMismatch("covariance dimensions"))
    variances = Vector{T}(covariance.diag)
    all(isfinite, variances) || throw(ArgumentError("nonfinite variance"))
    active = variances[rows]
    all(>(zero(T)), active) || throw(ArgumentError("active variance must be positive"))
    return Diagonal(sqrt.(active))
end

function _command_span(B, rtol)
    basis = svd(B)
    last(basis.S) > rtol * first(basis.S) || throw(ArgumentError("dependent command modes"))
    return basis.U
end

# Apply the unsuppressed TSVD to the calibration slopes without assembling R₀.
function _action_basis(D, L, rows, inputs, rtol)
    T = eltype(D)
    m, n = size(inputs.interaction)
    supplied = isnothing(inputs.command_modes) ? inputs.calibration_slopes : inputs.command_modes
    supplied isa AbstractMatrix{<:Real} || throw(ArgumentError("expected a mode matrix"))
    _require_cpu_arrays(supplied)
    k = size(supplied, 2)
    0 < k <= n || throw(ArgumentError("invalid command mode count"))
    if !isnothing(inputs.command_modes)
        B = _validated_matrix(T, supplied, (n, k), "command modes")
        return _command_span(B, rtol), rtol * first(svdvals(D))
    end
    slopes = _validated_matrix(T, supplied, (m, k), "calibration slopes")
    raw = svd(D)
    cutoff = rtol * first(raw.S)
    keep = 1:count(>(cutoff), raw.S)
    length(keep) >= k || throw(ArgumentError("dependent command modes"))
    B = raw.V[:, keep] * ((raw.U[:, keep]' * (L \ slopes[rows, :])) ./ raw.S[keep])
    return _command_span(B, rtol), cutoff
end

function _projected_factors(method, inputs::ProjectedReconstructorInputs)
    (; interaction, covariance, nuisance, valid) = inputs
    _require_cpu_arrays(interaction, nuisance, valid)
    T = eltype(interaction)
    T in (Float32, Float64) || throw(ArgumentError("expected Float32 or Float64 response"))
    m, n = size(interaction)
    spec = ReconstructorSpecification(m, n, T)
    rtol = prepare(ProjectedReconstructor(; rtol = method.rtol), spec).rtol
    length(valid) == m || throw(DimensionMismatch("measurement validity length"))
    rows = findall(valid)
    k = size(nuisance, 2)
    k < length(rows) || throw(ArgumentError("no retained measurements"))
    L = _active_noise(T, covariance, rows, m)
    D = L \ _validated_matrix(T, interaction, (m, n), "interaction")[rows, :]
    N = _validated_matrix(T, nuisance, (m, k), "nuisance")[rows, :]
    span, cutoff = _action_basis(D, L, rows, inputs, rtol)
    Q = _reject_nuisance!(D, L, N, rtol)
    fit = svd(@view D[(k + 1):end, :])
    r = count(>(cutoff), fit.S)
    r > 0 || throw(ArgumentError("no observable command directions"))

    # Lift retained left vectors through the implicit complement and L⁻ᵀ.
    lifted = zeros(T, length(rows), r)
    lifted[(k + 1):end, :] = view(fit.U, :, 1:r)
    isnothing(Q) || lmul!(Q, lifted)
    sensors = zeros(T, m, r)
    sensors[rows, :] = L' \ lifted
    commands = fit.V[:, 1:r]
    if method.folded
        mul!(commands, span, span' * commands, -one(T), one(T))
    end
    commands ./= transpose(fit.S[1:r])
    all(isfinite, commands) && all(isfinite, sensors) ||
        throw(ArgumentError("nonfinite projected factors"))
    return ProjectedMap(commands, sensors, Vector{Bool}(valid))
end

prepare(method::ProjectedAction, inputs::ProjectedReconstructorInputs) =
    ProjectedActionPlan(_projected_factors(method, inputs))

_projected_device(::Array) = :cpu
_projected_device(::AbstractArray) = throw(ArgumentError("expected dense CPU or CUDA storage"))

function prepare(method::ProjectedAction, spec::Tuple{ProjectedReconstructorInputs,AbstractMatrix})
    inputs, prototype = spec
    eltype(prototype) === eltype(inputs.interaction) ||
        throw(ArgumentError("projected action precision mismatch"))
    device = _projected_device(prototype)
    host = _projected_factors(method, inputs)
    device === :cpu && return ProjectedActionPlan(host)
    place(a) = copyto!(similar(prototype, eltype(a), size(a)), a)
    map = ProjectedMap(place(host.commands), place(host.measurements), place(host.valid))
    _projected_device(map.commands) == device || throw(ArgumentError("wrong device"))
    return ProjectedActionPlan(map)
end

allocate_result(plan::ProjectedActionPlan) = similar(plan.map.commands, size(plan.map, 1))
function allocate_workspace(plan::ProjectedActionPlan)
    R = plan.map
    return (masked = similar(R.measurements, size(R, 2)),
        coefficients = similar(R.commands, effective_rank(plan)))
end

function _check_projected_vectors(R, vectors, sizes)
    device = _projected_device(R.commands)
    for (v, n) in zip(vectors, sizes)
        v isa AbstractVector{eltype(R)} || throw(ArgumentError("wrong vector precision"))
        length(v) == n || throw(DimensionMismatch("projected action vector length"))
        _projected_device(v) == device || throw(ArgumentError("projected action device mismatch"))
    end
    (_any_pair_alias(vectors) ||
        _any_cross_alias(vectors, (R.commands, R.measurements, R.valid))) &&
        throw(ArgumentError("projected action requires independent storage"))
    return nothing
end

function process!(y::AbstractVector, workspace, plan::ProjectedActionPlan, x::AbstractVector)
    R = plan.map
    (; masked, coefficients) = workspace
    n, m = size(R)
    _check_projected_vectors(R, (y, masked, coefficients, x), (n, m, effective_rank(plan), m))
    masked .= ifelse.(R.valid, x, zero(eltype(R)))
    mul!(coefficients, R.measurements', masked)
    return mul!(y, R.commands, coefficients)
end

function mul!(y::AbstractVector, R::ProjectedMap, x::AbstractVector)
    return process!(y, ProjectedActionPlan(R), x)
end

function mul!(y::AbstractVector, Rt::Adjoint{<:Any,<:ProjectedMap}, x::AbstractVector)
    R = parent(Rt)
    _check_projected_vectors(R, (y, x), size(Rt))
    coefficients = similar(R.commands, size(R.commands, 2))
    mul!(coefficients, R.commands', x)
    return mul!(y, R.measurements, coefficients)
end
