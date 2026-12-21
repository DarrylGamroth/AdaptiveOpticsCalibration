"""
    PartialKL(count; rtol, max_iterations, remove_piston=true, block_size=1)

Block Rayleigh–Ritz approximation of leading finite-mirror KL modes.
Prepare with (influence map, Boolean pupil vector). Process with
(covariance action, initial command block). The action is a sample-space
matrix or a callable (destination, source) in OPD². Seed columns must
span the desired directions after projection, with oversampling for
clusters. A small relative residual certifies stationarity, not ordering
outside the explored space. Reduced symmetric eigenproblems run on CPU.
For block_size > 1 the covariance action accepts matrices with up to
block_size columns. Dense influences use matrix products. Other influences
retain their vector contract. The returned synthesis plan generates pupil fields on demand.
"""
struct PartialKL{T<:AbstractFloat} <: AbstractCalibrationMethod
    count::Int
    rtol::T
    max_iterations::Int
    remove_piston::Bool
    block_size::Int
    function PartialKL(count::Integer; rtol::T, max_iterations::Integer,
            remove_piston::Bool=true, block_size::Integer=1) where {T<:AbstractFloat}
        count > 0 && block_size > 0 && max_iterations > 0 && 0 < rtol < 1 ||
            throw(ArgumentError("invalid partial KL configuration"))
        return new{T}(count, rtol, max_iterations, remove_piston, block_size)
    end
end

struct PartialKLPlan{M,A,V} <: AbstractCalibrationPlan
    method::M
    influence::A
    pupil::V
    supported::Int
end

function prepare(method::PartialKL, (A, mask)::Tuple{AbstractMatrix{T},AbstractVector{Bool}}) where {T<:Union{Float32,Float64}}
    Base.require_one_based_indexing(A, mask)
    size(A, 1) == length(mask) || throw(DimensionMismatch("pupil size"))
    n = count(mask)
    method.count <= min(size(A, 2), n) || throw(DimensionMismatch("not enough supported modes"))
    pupil = T.(mask)
    return PartialKLPlan(method, A, pupil, n)
end

_kl_apply!(out, C::AbstractMatrix, x) = mul!(out, C, x)
_kl_apply!(out, action, x) = action(out, x)

function _kl_place(ref, host)
    dest = similar(ref, eltype(ref), size(host))
    return copyto!(dest, host)
end

function _kl_project!(V, piston)
    isnothing(piston) && return V
    V .-= piston .* (adjoint(piston) * V)
    return V
end

function _kl_influence!(Y, M, X)
    for j in axes(X, 2)
        mul!(view(Y, :, j), M, view(X, :, j))
    end
    return Y
end

# Strided matrices support BLAS. Device-specific dense types can specialize
# the same operation without assuming matrix actions on implicit operators.
_kl_influence!(Y, M::StridedMatrix, X) = mul!(Y, M, X)
_kl_influence!(Y, M::LinearAlgebra.Adjoint{<:Any,<:StridedMatrix}, X) = mul!(Y, M, X)

function _kl_products(plan, C, V, piston, buffers)
    M = plan.influence
    T = eltype(M)
    G, K = similar(V), similar(V)
    if plan.method.block_size == 1
        # Preserve concrete vector storage for existing callable covariances.
        S, F = buffers
        for j in axes(V, 2)
            mul!(S, M, view(V, :, j))
            @. S *= plan.pupil / T(plan.supported)
            mul!(view(G, :, j), adjoint(M), S)
            _kl_apply!(F, C, S)
            @. F *= plan.pupil / T(plan.supported)
            mul!(view(K, :, j), adjoint(M), F)
        end
        return _kl_project!(G, piston), _kl_project!(K, piston)
    end
    width = size(first(buffers), 2)
    for start in 1:width:size(V, 2)
        cols = start:min(start + width - 1, size(V, 2))
        S, F = map(a -> view(a, :, 1:length(cols)), buffers)
        _kl_influence!(S, M, view(V, :, cols))
        @. S *= plan.pupil / T(plan.supported)
        _kl_influence!(view(G, :, cols), adjoint(M), S)
        _kl_apply!(F, C, S)
        @. F *= plan.pupil / T(plan.supported)
        _kl_influence!(view(K, :, cols), adjoint(M), F)
    end
    return _kl_project!(G, piston), _kl_project!(K, piston)
end

# Normalize the search directions independently before reducing the metric.
function _kl_ritz(V, G, K, k, width)
    T = eltype(V)
    metric = Array(adjoint(V) * G)
    covariance = Array(adjoint(V) * K)
    fac = eigen(Symmetric((metric + metric') / T(2)))
    keep = findall(>(maximum(fac.values) * eps(T) * size(metric, 1)), fac.values)
    length(keep) >= k || throw(ArgumentError("insufficient KL trial rank"))
    W = fac.vectors[:, keep] * Diagonal(inv.(sqrt.(fac.values[keep])))
    reduced = W' * covariance * W
    eig = eigen(Symmetric((reduced + reduced') / T(2)))
    idx = length(keep):-1:max(1, length(keep) - width + 1)
    return eig.values[idx], _kl_place(V, W * eig.vectors[:, idx])
end

function process(p::PartialKLPlan, (C, seed)::Tuple{Any,AbstractMatrix})
    (; method, influence, pupil) = p
    T = eltype(influence)
    Base.require_one_based_indexing(seed)
    n, width = size(seed)
    k = method.count
    n == size(influence, 2) && k <= width <= n ||
        throw(DimensionMismatch("invalid KL starting block"))
    eltype(seed) === T && all(isfinite, seed) || throw(ArgumentError("invalid KL seed"))
    tile = method.block_size == 1 ? similar(pupil) :
        similar(pupil, length(pupil), min(method.block_size, width))
    buffers = (tile, similar(tile))
    V = copy(seed)
    piston = nothing
    if method.remove_piston
        q = similar(pupil, n)
        mul!(q, adjoint(influence), pupil)
        magnitude = norm(q)
        isfinite(magnitude) || throw(ArgumentError("nonfinite piston overlap"))
        iszero(magnitude) || (piston = q ./ magnitude)
    end
    for iteration in 1:method.max_iterations
        norms = sqrt.(sum(abs2, V; dims=1))
        V ./= ifelse.(norms .> zero(T), norms, one(T))
        if !isnothing(piston)
            # Normalize before projection. Renormalizing roundoff from a
            # pure piston seed can create a spurious nonzero trial metric.
            _kl_project!(V, piston)
            keep = sum(abs2, V; dims=1) .> eps(T)
            V .= ifelse.(keep, V, zero(T))
        end
        G, K = _kl_products(p, C, V, piston, buffers)
        values, Q = _kl_ritz(V, G, K, k, width)
        X = V * Q
        KX, GX = K * Q, G * Q
        R = KX .- GX .* reshape(_kl_place(V, values), 1, :)
        relative = norm(view(R, :, 1:k)) / max(norm(view(KX, :, 1:k)), floatmin(T))
        if relative <= method.rtol
            modes = X[:, 1:k]
            synthesis = prepare(ModalSynthesis(), (influence, modes))
            return (; modal_to_command=modes, atmospheric_variances=values[1:k],
                synthesis, iterations=iteration, relative_residual=relative)
        end
        isfinite(relative) || throw(ArgumentError("nonfinite KL residual"))
        V = hcat(X, R)
    end
    throw(ArgumentError("partial KL iteration limit reached"))
end
