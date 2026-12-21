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

struct ProjectedActionPlan{M<:ProjectedMap,D} <: AbstractCalibrationPlan
    map::M
    diagnostics::D
end
ProjectedActionPlan(map::ProjectedMap) = ProjectedActionPlan(map, nothing)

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

"""
    ProjectedTrial(response, variances, nuisance, trial; valid, scale=nothing, command_modes=nothing, block_size=1)

Fit ProjectedAction in the supplied command trial space. Use same-device dense
arrays, diagonal noise variances and a Boolean measurement mask. The response
needs real vector products in both directions at width one. Larger
block_size values require matrix products in both directions. For a proper subspace,
supply the largest singular value of the valid whitened response before
nuisance rejection as scale. Supply independent command_modes for folding.

The prepared plan's diagnostics give trial dimension, retained rank, scale
and the relative Frobenius norm of discarded command components of the
whitened adjoint on the retained left vectors. This coupling is not a global
error bound. Validate against independent observations.
"""
struct ProjectedTrial{A,V,N,B,M,S,F}
    response::A
    variances::V
    nuisance::N
    trial::B
    valid::M
    scale::S
    command_modes::F
    block_size::Int
end
ProjectedTrial(A, v, N, B; valid, scale=nothing, command_modes=nothing, block_size::Int=1) =
    ProjectedTrial(A, v, N, B, valid, scale, command_modes, block_size)

function _trial_products(A, X, width)
    Y = similar(X, size(A, 1), size(X, 2))
    width > 0 || throw(ArgumentError("positive block size required"))
    width = min(width, size(X, 2))
    isempty(X) && return Y
    for j in 1:width:size(X, 2)
        cols = width == 1 ? j : j:min(j + width - 1, size(X, 2))
        mul!(view(Y, :, cols), A, view(X, :, cols))
    end
    all(isfinite, Y) || throw(ArgumentError("nonfinite response product"))
    return Y
end

function _independent_columns(B, rtol)
    0 < size(B, 2) <= size(B, 1) || throw(DimensionMismatch("trial direction count"))
    fit = svd(B; full=false)
    minimum(fit.S) > rtol * maximum(fit.S) || throw(ArgumentError("dependent directions"))
    return fit.U
end

function prepare(method::ProjectedAction, input::ProjectedTrial)
    (; response, variances, nuisance, trial, valid, scale, command_modes) = input
    T = eltype(response)
    T in (Float32, Float64) || throw(ArgumentError("unsupported response precision"))
    m, n = size(response)
    rtol = prepare(ProjectedReconstructor(; rtol=method.rtol),
        ReconstructorSpecification(m, n, T)).rtol
    valid isa AbstractVector{Bool} && length(valid) == m &&
        variances isa AbstractVector{T} && length(variances) == m &&
        trial isa AbstractMatrix{T} && size(trial, 1) == n &&
        nuisance isa AbstractMatrix{T} && size(nuisance, 1) == m ||
        throw(DimensionMismatch("projected trial storage"))
    valid isa BitVector && (valid = Vector(valid))
    device = _projected_device(valid)
    Base.require_one_based_indexing(response, valid)
    _projected_device(similar(response, T, (0,))) == device ||
        throw(ArgumentError("response device mismatch"))
    for a in (variances, nuisance, trial, command_modes)
        isnothing(a) && continue
        Base.require_one_based_indexing(a)
        _projected_device(a) == device && eltype(a) === T && all(isfinite, a) ||
            throw(ArgumentError("invalid trial arrays"))
    end
    all((.!valid) .| (variances .> zero(T))) || throw(ArgumentError("invalid active noise"))
    k = size(nuisance, 2)
    k < count(valid) || throw(ArgumentError("no retained measurements"))
    V = _independent_columns(trial, rtol)
    d = size(V, 2)
    d < n && isnothing(scale) && throw(ArgumentError("restricted trial requires unsuppressed scale"))
    whitening = ifelse.(valid, inv.(sqrt.(ifelse.(valid, variances, one(T)))), zero(T))
    Y = _trial_products(response, V, input.block_size)
    Y .*= whitening
    observed = maximum(svdvals(Y))
    σ = isnothing(scale) ? observed : T(scale)
    isfinite(σ) && σ > 0 && σ*(1 + 32eps(T)*max(m,n)) >= observed ||
        throw(ArgumentError("invalid unsuppressed scale"))
    if k > 0
        N = ifelse.(valid, nuisance, zero(T))
        _independent_columns(N, rtol)
        Q = _independent_columns(N .* whitening, eps(T))
        Y .-= Q * (Q' * Y)
    end
    fit = svd(Y; full=false)
    r = count(>(rtol*σ), fit.S)
    r > 0 || throw(ArgumentError("no observable trial directions"))
    sensors = fit.U[:, 1:r] .* whitening
    commands = V * copy(adjoint(fit.Vt[1:r, :]))
    back = _trial_products(adjoint(response), sensors, input.block_size)
    coupling = norm(back - V * (V' * back)) / norm(back)
    isfinite(coupling) || throw(ArgumentError("invalid adjoint coupling"))
    if method.folded
        command_modes isa AbstractMatrix{T} && size(command_modes, 1) == n ||
            throw(DimensionMismatch("missing command modes for folding"))
        span = _independent_columns(command_modes, rtol)
        commands .-= span * (span' * commands)
    end
    commands ./= transpose(fit.S[1:r])
    all(isfinite, commands) && all(isfinite, sensors) ||
        throw(ArgumentError("nonfinite projected factors"))
    diagnostics = (; trial_dimension=d, rank=r, scale=σ, coupling)
    return ProjectedActionPlan(ProjectedMap(commands, sensors, copy(valid)), diagnostics)
end
