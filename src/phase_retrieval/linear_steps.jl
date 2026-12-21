# Meimon, Fusco and Mugnier (2010), LIFT. See docs/REFERENCES.md.
@inline function _normal_condition_ratio(normal::AbstractMatrix{T}) where {T<:AbstractFloat}
    maximum_diagonal, minimum_diagonal = zero(T), typemax(T)
    @inbounds for index in axes(normal, 1)
        value = abs(normal[index, index])
        maximum_diagonal = max(maximum_diagonal, value)
        minimum_diagonal = min(minimum_diagonal, value)
    end
    return iszero(maximum_diagonal) ? T(Inf) :
           maximum_diagonal / max(minimum_diagonal, eps(T))
end

@inline _regularization_load(normal::AbstractMatrix{T}) where {T<:AbstractFloat} = begin
    diagonal_sum = zero(T)
    @inbounds for index in axes(normal, 1)
        diagonal_sum += abs(normal[index, index])
    end
    max(sqrt(eps(T)) * max(diagonal_sum / T(size(normal, 1)), one(T)), eps(T))
end

@inline _damping_state(::LiFTDampingNone, ::Type{T}) where {T<:AbstractFloat} = zero(T)
@inline _damping_state(damping::LiFTLevenbergMarquardt,
    ::Type{T}) where {T<:AbstractFloat} = T(damping.lambda0)
@inline _damping_state(damping::LiFTAdaptiveLevenbergMarquardt,
    ::Type{T}) where {T<:AbstractFloat} = T(damping.lambda0)

@inline _effective_lambda(
    ::LiFTDampingNone, ::T, ::AbstractMatrix{T}) where {T<:AbstractFloat} = zero(T)
@inline _effective_lambda(damping::AbstractLiFTDamping, state::T,
    normal::AbstractMatrix{T}) where {T<:AbstractFloat} = max(
    state * max(_regularization_load(normal), one(T)), _regularization_load(normal))

function _next_damping_state(damping::LiFTAdaptiveLevenbergMarquardt, state::T,
        previous::T, current::T) where {T<:AbstractFloat}
    minimum = T(damping.min_lambda)
    !isfinite(previous) && return max(T(damping.lambda0), minimum)
    current > previous * (one(T) + sqrt(eps(T))) &&
        return max(state * T(damping.growth), minimum)
    return max(state / T(damping.shrink), minimum)
end
_next_damping_state(
    ::AbstractLiFTDamping, state::T, ::T, ::T) where {T<:AbstractFloat} = state

function _fallback_svd!(workspace::LiFTWorkspace{T}, jacobian::AbstractMatrix{T},
        λ::T) where {T<:AbstractFloat}
    factor = svd(jacobian; full = false)
    mul!(workspace.rhs, transpose(factor.U), workspace.residual)
    @inbounds @simd for index in eachindex(workspace.rhs, factor.S)
        denominator = factor.S[index]^2 + λ
        workspace.rhs[index] = iszero(denominator) ? zero(T) :
                               factor.S[index] * workspace.rhs[index] / denominator
    end
    mul!(workspace.fallback_work, factor.V, workspace.rhs)
    copyto!(workspace.rhs, workspace.fallback_work)
    return λ
end

function _prepare_normal_factor!(workspace::LiFTWorkspace{T}, λ::T) where {T<:AbstractFloat}
    copyto!(workspace.factor, workspace.normal)
    @inbounds for index in axes(workspace.factor, 1)
        workspace.factor[index, index] += λ
    end
    return nothing
end

function _try_normal!(workspace::LiFTWorkspace{T}, λ::T) where {T<:Union{Float32,Float64}}
    _prepare_normal_factor!(workspace, λ)
    _, info = LAPACK.potrf!(Char(85), workspace.factor)
    info == 0 || return false
    LAPACK.potrs!(Char(85), workspace.factor, workspace.rhs)
    return true
end

function _try_normal!(workspace::LiFTWorkspace{T}, λ::T) where {T<:AbstractFloat}
    _prepare_normal_factor!(workspace, λ)
    chol = cholesky!(Hermitian(workspace.factor), check = false)
    issuccess(chol) || return false
    ldiv!(chol, workspace.rhs)
    return true
end

function _solve_normal!(workspace::LiFTWorkspace{T}, ::LiFTDampingNone, ::T,
        fallback_jacobian::AbstractMatrix{T}) where {T<:AbstractFloat}
    _try_normal!(workspace, zero(T)) && return zero(T), false
    λ = _regularization_load(workspace.normal)
    _try_normal!(workspace, λ) && return λ, false
    λ *= T(10)
    _try_normal!(workspace, λ) && return λ, false
    return _fallback_svd!(workspace, fallback_jacobian, λ), true
end

function _solve_normal!(workspace::LiFTWorkspace{T}, damping::D, state::T,
        fallback_jacobian::AbstractMatrix{T}) where {
        T<:AbstractFloat,D<:Union{LiFTLevenbergMarquardt,LiFTAdaptiveLevenbergMarquardt}}
    λ = _effective_lambda(damping, state, workspace.normal)
    while !_try_normal!(workspace, λ)
        λ = max(λ * T(damping.growth), _regularization_load(workspace.normal))
        λ > T(1e12) && return _fallback_svd!(workspace, fallback_jacobian, λ), true
    end
    return λ, false
end

@inline _qr_condition_limit(
    ::LiFTDampingNone, ::Type{T}) where {T<:AbstractFloat} = inv(sqrt(eps(T)))
@inline _qr_condition_limit(
    damping::Union{LiFTLevenbergMarquardt,LiFTAdaptiveLevenbergMarquardt},
    ::Type{T}) where {T<:AbstractFloat} = inv(max(T(damping.condition_rtol), eps(T)))

# Apply the extra rows of [R; √λ I] one at a time after reducing J = QR.
# The lower triangle of the QR storage still contains Householder vectors.
function _damped_qr_step!(workspace, factor, λ::T) where {T}
    LinearAlgebra.lmul!(adjoint(factor.Q), workspace.residual)
    rhs, row = workspace.rhs, workspace.fallback_work
    R = factor.factors
    copyto!(rhs, 1, workspace.residual, 1, length(rhs))
    @inbounds for j in eachindex(rhs)
        fill!(row, zero(T))
        row[j] = sqrt(λ)
        value = zero(T)
        for i in j:length(rhs)
            iszero(row[i]) && continue
            radius = hypot(R[i, i], row[i])
            c, s = R[i, i] / radius, row[i] / radius
            R[i, i] = radius
            for k in (i + 1):length(rhs)
                a, b = R[i, k], row[k]
                R[i, k], row[k] = c * a + s * b, c * b - s * a
            end
            rhs[i], value = c * rhs[i] + s * value, c * value - s * rhs[i]
        end
    end
    n = length(rhs)
    ldiv!(LinearAlgebra.UpperTriangular(view(R, 1:n, 1:n)), rhs)
    return nothing
end

function _solve_qr!(workspace::LiFTWorkspace{T}, damping::AbstractLiFTDamping,
        state::T) where {T<:AbstractFloat}
    copyto!(workspace.jacobian_backup, workspace.jacobian)
    factor = qr!(workspace.jacobian)
    maximum_diagonal, minimum_diagonal = zero(T), typemax(T)
    @inbounds for index in axes(workspace.normal, 1)
        value = abs(factor.factors[index, index])
        maximum_diagonal = max(maximum_diagonal, value)
        minimum_diagonal = min(minimum_diagonal, value)
    end
    condition = iszero(maximum_diagonal) ? T(Inf) :
                maximum_diagonal / max(minimum_diagonal, eps(T))
    if condition > _qr_condition_limit(damping, T)
        λ, fallback = _solve_normal!(workspace, damping, state, workspace.jacobian_backup)
        return condition, λ, false, true
    end
    λ = _effective_lambda(damping, state, workspace.normal)
    if !iszero(λ)
        _damped_qr_step!(workspace, factor, λ)
        return condition, λ, true, false
    end
    ldiv!(factor, workspace.residual)
    @inbounds @simd for index in eachindex(workspace.rhs)
        workspace.rhs[index] = workspace.residual[index]
    end
    return condition, zero(T), true, false
end

_solve!(::LiFTSolveAuto, workspace, damping, state) = _solve_qr!(workspace, damping, state)
_solve!(::LiFTSolveQR, workspace, damping, state) = _solve_qr!(workspace, damping, state)
function _solve!(::LiFTSolveNormalEquations, workspace::LiFTWorkspace{T},
        damping, state) where {T<:AbstractFloat}
    regularization, fallback = _solve_normal!(workspace, damping, state, workspace.jacobian)
    return _normal_condition_ratio(workspace.normal), regularization, false, fallback
end
