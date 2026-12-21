"""
    SeparableMap(vertical, horizontal; weights=nothing)

A real linear map `vec(X) ↦ vec(vertical * X * horizontalᵀ)` with Julia
column-major grid ordering. Optional real output weights multiply each
flattened row and act before contraction in the adjoint. For repeated
products prepare ResidualAction() and allocate one workspace per direction.
Borrow both factors and weights read-only. Multiplication
and its adjoint use grid-sized intermediates without forming a Kronecker matrix.
"""
struct SeparableMap{T<:AbstractFloat,A<:AbstractMatrix{T},B<:AbstractMatrix{T},W} <:
       AbstractMatrix{T}
    vertical::A
    horizontal::B
    weights::W
    function SeparableMap(a::AbstractMatrix{T}, b::AbstractMatrix{T};
            weights::Union{Nothing,AbstractVector{T}}=nothing) where {T<:AbstractFloat}
        Base.require_one_based_indexing(a, b)
        (isempty(a) || isempty(b)) && throw(ArgumentError("empty separable factor"))
        _checked_extent("separable map", size(a)..., size(b)...)
        all(isfinite, a) && all(isfinite, b) || throw(ArgumentError("nonfinite factor"))
        if !isnothing(weights)
            Base.require_one_based_indexing(weights)
            length(weights) == size(a, 1) * size(b, 1) ||
                throw(DimensionMismatch("grid row weights"))
            all(isfinite, weights) || throw(ArgumentError("nonfinite grid weights"))
        end
        return new{T,typeof(a),typeof(b),typeof(weights)}(a, b, weights)
    end
end

Base.size(A::SeparableMap) = size(A.vertical) .* size(A.horizontal)
Base.dataids(A::SeparableMap) = (Base.dataids(A.vertical)..., Base.dataids(A.horizontal)...,
    _sparse_ids(A.weights)...)
Base.similar(A::SeparableMap, ::Type{T}, dims::Dims) where {T} =
    similar(A.vertical, T, dims)

function Base.getindex(A::SeparableMap, i::Int, j::Int)
    @boundscheck checkbounds(A, i, j)
    m, n = size(A.vertical)
    value = A.vertical[mod1(i, m), mod1(j, n)] * A.horizontal[cld(i, m), cld(j, n)]
    return isnothing(A.weights) ? value : value * A.weights[i]
end

function _check_action(y, A, x)
    Base.require_one_based_indexing(y, x)
    size(A) == (length(y), length(x)) || throw(DimensionMismatch("map vector dimensions"))
    (Base.mightalias(y, x) || Base.mightalias(y, A)) &&
        throw(ArgumentError("map output must own independent storage"))
end

const GridAdjoint = Adjoint{<:Any,<:SeparableMap}
const GridMap = Union{SeparableMap,GridAdjoint}

_grid_factors(A::SeparableMap) = (A.vertical, A.horizontal)
_grid_factors(A::GridAdjoint) = (parent(A).vertical', parent(A).horizontal')
_product_dims(A) = ()
function _product_dims(A::SeparableMap)
    V, H = _grid_factors(A)
    return (size(V, 1) * size(H, 2),)
end
function _product_dims(A::GridAdjoint)
    V, H = _grid_factors(A)
    grid = size(V, 1) * size(H, 2)
    return isnothing(parent(A).weights) ? (grid,) : (grid, size(A, 2))
end

_product_workspace(A, prototype) = map(n -> similar(prototype, n), _product_dims(A))
function _check_product(w, A)
    map(length, w) == _product_dims(A) || throw(DimensionMismatch("product scratch"))
    Base.require_one_based_indexing(w...)
    all(v -> v isa AbstractVector{eltype(A)}, w) ||
        throw(ArgumentError("product scratch precision"))
end

_product!(y, w, A, x) = mul!(y, A, x)
function _contract!(y, tmp, A, x)
    V, H = _grid_factors(A)
    X = reshape(x, size(V, 2), size(H, 2))
    Y = reshape(y, size(V, 1), size(H, 1))
    intermediate = reshape(tmp, size(V, 1), size(H, 2))
    mul!(intermediate, V, X)
    mul!(Y, intermediate, adjoint(H))
    return y
end

function _product!(y, w, A::SeparableMap, x)
    _contract!(y, first(w), A, x)
    isnothing(A.weights) || (y .*= A.weights)
    return y
end

function _product!(y, w, A::GridAdjoint, x)
    weights = parent(A).weights
    input = isnothing(weights) ? x : (w[2] .= weights .* x)
    return _contract!(y, first(w), A, input)
end

function mul!(y::AbstractVector{T}, A::Union{SeparableMap{T},Adjoint{T,<:SeparableMap{T}}},
        x::AbstractVector{T}) where {T}
    _check_action(y, A, x)
    return _product!(y, _product_workspace(A, y), A, x)
end

"""
    EmpiricalCorrection(; rtol)

Fit a correction to a real model A with optional fixed sparse residual S.
Use `prepare(method, A)` or `prepare(method, (A, S))`. The plan and product
borrow these maps read-only. Supply `process(plan, (X, Y))` with input and
measured output columns in matching order, units and reference convention.
Use measurements as X and desired commands as Y for an inverse calibration.

Set max_rank to bound the number of leading input directions.
For X = UΣVᵀ retain singular values strictly above `rtol * maximum(Σ)`.
The result applies A + S + L Uᵀ, with L = (Y − (A + S)X)VΣ⁻¹ in retained
coordinates. Use `mul!` with the product or its adjoint. The cold fit needs
a thin SVD of X. Neither application forms the full corrected matrix.
"""
struct EmpiricalCorrection{T<:AbstractFloat} <: AbstractCalibrationMethod
    rtol::T
    max_rank::Int
    function EmpiricalCorrection(; rtol::T, max_rank::Integer=typemax(Int)) where {T<:AbstractFloat}
        zero(T) < rtol < one(T) || throw(ArgumentError("rtol must be in (0, 1)"))
        max_rank > 0 || throw(ArgumentError("positive rank required"))
        return new{T}(rtol, Int(max_rank))
    end
end

struct EmpiricalPlan{T,M,S} <: AbstractCalibrationPlan
    model::M
    sparse::S
    rtol::T
    max_rank::Int
end

function prepare(method::EmpiricalCorrection,
                 maps::Tuple{AbstractMatrix{T},Union{Nothing,AbstractMatrix{T}}}) where
                 {T<:Union{Float32,Float64}}
    A, S = maps
    Base.require_one_based_indexing(A)
    isempty(A) && throw(ArgumentError("empty model"))
    if !isnothing(S)
        Base.require_one_based_indexing(S)
        size(A) == size(S) || throw(DimensionMismatch("sparse correction dimensions"))
    end
    rtol = T(method.rtol)
    zero(T) < rtol < one(T) || throw(ArgumentError("unrepresentable relative cutoff"))
    return EmpiricalPlan(A, S, rtol, method.max_rank)
end
prepare(method::EmpiricalCorrection, A::AbstractMatrix) = prepare(method, (A, nothing))

struct CorrectedMap{T,M,S,L<:AbstractMatrix{T},U<:AbstractMatrix{T}} <: AbstractMatrix{T}
    model::M
    sparse::S
    left::L
    directions::U
end

Base.size(R::CorrectedMap) = size(R.model)
Base.similar(R::CorrectedMap, ::Type{T}, dims::Dims) where {T} = similar(R.left, T, dims)
_sparse_ids(::Nothing) = ()
_sparse_ids(S) = Base.dataids(S)
Base.dataids(R::CorrectedMap) = (Base.dataids(R.model)..., _sparse_ids(R.sparse)...,
    Base.dataids(R.left)..., Base.dataids(R.directions)...)

function Base.getindex(R::CorrectedMap, i::Int, j::Int)
    @boundscheck checkbounds(R, i, j)
    value = R.model[i, j]
    isnothing(R.sparse) || (value += R.sparse[i, j])
    for k in axes(R.left, 2)
        value += R.left[i, k] * R.directions[j, k]
    end
    return value
end

function _apply_model!(y, A, S, x)
    mul!(y, A, x)
    isnothing(S) || mul!(y, S, x, one(eltype(y)), one(eltype(y)))
    return y
end

function mul!(y::AbstractVector{T}, R::CorrectedMap{T}, x::AbstractVector{T}) where {T}
    _check_action(y, R, x)
    _apply_model!(y, R.model, R.sparse, x)
    return mul!(y, R.left, adjoint(R.directions) * x, one(T), one(T))
end

function mul!(y::AbstractVector{T}, Rt::Adjoint{T,<:CorrectedMap{T}},
              x::AbstractVector{T}) where {T}
    _check_action(y, Rt, x)
    R = parent(Rt)
    S = isnothing(R.sparse) ? nothing : adjoint(R.sparse)
    _apply_model!(y, adjoint(R.model), S, x)
    return mul!(y, R.directions, adjoint(R.left) * x, one(T), one(T))
end

function process(plan::EmpiricalPlan{T},
                 (X, Y)::Tuple{AbstractMatrix{T},AbstractMatrix{T}}) where {T}
    Base.require_one_based_indexing(X, Y)
    m, n = size(plan.model)
    size(X, 1) == n && size(Y) == (m, size(X, 2)) && size(X, 2) > 0 ||
        throw(DimensionMismatch("expected paired model input and output columns"))
    all(isfinite, X) && all(isfinite, Y) || throw(ArgumentError("nonfinite calibration data"))
    directions, Vt, values = _probe_factors(plan, X)
    residual = similar(Y)
    for j in axes(X, 2)
        _apply_model!(view(residual, :, j), plan.model, plan.sparse, view(X, :, j))
    end
    residual .= Y .- residual
    left = residual * adjoint(Vt)
    left ./= reshape(values, 1, :)
    all(isfinite, left) && all(isfinite, directions) ||
        throw(ArgumentError("nonfinite empirical correction"))
    return CorrectedMap(plan.model, plan.sparse, left, directions)
end

"""
    ResidualAction()

Prepare with a SeparableMap or a fitted EmpiricalCorrection product. Borrow its coefficients
read-only and apply the hybrid forward or adjoint map with reusable grid and
rank scratch as needed. Take the adjoint of the prepared plan to reverse the action.
"""
struct ResidualAction <: AbstractCalibrationMethod end

struct GridPlan{A} <: AbstractCalibrationPlan
    map::A
end

prepare(::ResidualAction, A::GridMap) = GridPlan(A)
Base.adjoint(p::GridPlan) = GridPlan(p.map')
allocate_result(p::GridPlan) = similar(first(_grid_factors(p.map)), size(p.map, 1))
allocate_workspace(p::GridPlan) = _product_workspace(p.map, first(_grid_factors(p.map)))

function process!(out::AbstractVector, w::Tuple, p::GridPlan, x::AbstractVector)
    A = p.map
    _check_action(out, A, x)
    eltype(out) === eltype(x) === eltype(A) || throw(ArgumentError("grid precision"))
    _check_product(w, A)
    buffers = (out, x, w...)
    (_any_pair_alias(buffers) || _any_cross_alias(buffers, (A,))) &&
        throw(ArgumentError("grid storage overlaps"))
    return _product!(out, w, A, x)
end

struct ResidualPlan{A,L,U} <: AbstractCalibrationPlan
    base::A
    left::L
    right::U
end

prepare(::ResidualAction, R::CorrectedMap) =
    ResidualPlan((R.model, R.sparse), R.left, R.directions)
Base.adjoint(p::ResidualPlan) = ResidualPlan((adjoint(p.base[1]),
    isnothing(p.base[2]) ? nothing : adjoint(p.base[2])), p.right, p.left)
allocate_result(p::ResidualPlan) = similar(p.left, size(p.left, 1))
allocate_workspace(p::ResidualPlan) = (rank=similar(p.left, size(p.left, 2)), staged=allocate_result(p),
    product=_product_workspace(first(p.base), p.left))

function process!(out::AbstractVector, w::NamedTuple, p::ResidualPlan, x::AbstractVector)
    A, S = p.base
    buffers = (out, w.staged, w.rank, x)
    Base.require_one_based_indexing(buffers...)
    for (a, k) in zip(buffers, (size(A, 1), size(A, 1), size(p.left, 2), size(A, 2)))
        length(a) == k && eltype(a) === eltype(p.left) ||
            throw(DimensionMismatch("hybrid vector storage"))
    end
    _check_product(w.product, A)
    buffers = (buffers..., w.product...)
    retained = isnothing(S) ? (A, p.left, p.right) : (A, S, p.left, p.right)
    (_any_pair_alias(buffers) || _any_cross_alias(buffers, retained)) &&
        throw(ArgumentError("hybrid storage overlaps"))
    _product!(w.staged, w.product, A, x)
    isnothing(S) || mul!(w.staged, S, x, one(eltype(out)), one(eltype(out)))
    if !isempty(w.rank)
        mul!(w.rank, adjoint(p.right), x)
        T = eltype(out)
        mul!(w.staged, p.left, w.rank, one(T), one(T))
    end
    all(isfinite, w.staged) || throw(ArgumentError("nonfinite hybrid output"))
    return copyto!(out, w.staged)
end

_corrected_parts(A::CorrectedMap) = (A.model, A.sparse, A.left, A.directions)
const CorrectedAdjoint = Adjoint{<:Any,<:CorrectedMap}
function _corrected_parts(A::CorrectedAdjoint)
    R = parent(A)
    return (R.model', isnothing(R.sparse) ? nothing : R.sparse', R.directions, R.left)
end

function _product_dims(A::Union{CorrectedMap,CorrectedAdjoint})
    model, _, left, _ = _corrected_parts(A)
    return (size(left, 2), _product_dims(model)...)
end

function _product!(y, w, A::Union{CorrectedMap,CorrectedAdjoint}, x)
    model, S, left, right = _corrected_parts(A)
    _product!(y, Base.tail(w), model, x)
    unit = one(eltype(y))
    isnothing(S) || mul!(y, S, x, unit, unit)
    isempty(first(w)) && return y
    mul!(first(w), right', x)
    return mul!(y, left, first(w), unit, unit)
end
