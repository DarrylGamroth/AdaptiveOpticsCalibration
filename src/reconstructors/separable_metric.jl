"""
    SeparableMetric(grid, noise_std, gram, protected_count, T=Float64)

Weight a separable fit by independent measurement standard deviations in
column order and a symmetric positive definite output metric in row order.
For a pupil response G, supply gram = G'G (including quadrature, completion
and any piston removal). The objective is expected squared response error,
so noisier measurements have *larger* weights. This does not change the
regularization of the supplied dense inverse. Specify the number of independent
protected columns and the published coefficient type T. Cold work uses Float64.
"""
struct SeparableMetric{T,S<:AbstractVector,M<:AbstractMatrix}
    grid::SeparableGrid
    noise_std::S
    gram::M
    protected_count::Int
end

function SeparableMetric(
    grid::SeparableGrid, noise_std::AbstractVector{<:Real}, gram::AbstractMatrix{<:Real},
    protected_count::Integer, ::Type{T}=Float64,
) where {T<:Union{Float32,Float64}}
    return SeparableMetric{T,typeof(noise_std),typeof(gram)}(
        grid, noise_std, gram, Int(protected_count),
    )
end

struct MetricPlan{T} <: AbstractCalibrationPlan
    base::SeparablePlan
    sigma::Vector{Float64}
    gram::Matrix{Float64}
    root::UpperTriangular{Float64,Matrix{Float64}}
    step::Float64
    count::Int
end

function prepare(method::SeparableReconstructor, spec::SeparableMetric{T}) where {T}
    base = prepare(method, spec.grid)
    m = length(base.grid.outputs)
    n = length(base.grid.sites) * base.grid.channels
    _require_cpu_arrays(spec.noise_std, spec.gram)
    length(spec.noise_std) == n && size(spec.gram) == (m, m) ||
        throw(DimensionMismatch("noise or influence dimensions do not match grid"))
    0 <= spec.protected_count <= m - method.residual_rank ||
        throw(ArgumentError("invalid protected count"))
    d = Vector{Float64}(spec.noise_std)
    w = Matrix{Float64}(spec.gram)
    all(isfinite, d) && all(>(0), d) && all(isfinite, w) && issymmetric(w) ||
        throw(ArgumentError("expected positive noise and finite symmetric metric"))
    # Common scalings cancel from the fit and relative diagnostics.
    d ./= maximum(d)
    w ./= maximum(abs, w)
    all(>(0), abs2.(d)) && all(isfinite, w) ||
        throw(ArgumentError("degenerate metric"))
    factor = cholesky(Symmetric(w); check=false)
    issuccess(factor) || throw(ArgumentError("expected positive definite Gram matrix"))
    return MetricPlan{T}(base, d, w, factor.U, inv(opnorm(w, Inf)), spec.protected_count)
end

"""Owned separable factors, one-based sparse support, residual factors and errors."""
mutable struct MetricProduct{T}
    grid::SeparableGrid
    vertical::Array{T,4}
    horizontal::Array{T,4}
    indices::Matrix{Int}
    weights::Matrix{T}
    left::Matrix{T}
    right::Matrix{T}
    relative_error::Float64
    weighted_error::Float64
    flat_error::Float64
end

function allocate_result(plan::MetricPlan{T}) where {T}
    (; grid, method) = plan.base
    m, n = size(plan.gram, 1), length(plan.sigma)
    t = plan.count + 1 + method.residual_rank
    h, w = grid.input_size
    a, b = grid.output_size
    return MetricProduct(
        deepcopy(grid), zeros(T, a, h, method.rank, grid.channels),
        zeros(T, b, w, method.rank, grid.channels), zeros(Int, m, method.sparse),
        zeros(T, m, method.sparse), zeros(T, m, t), zeros(T, t, n), NaN, NaN, NaN,
    )
end

allocate_workspace(::MetricPlan) = nothing

function metric_arrays(p::MetricProduct)
    return (p.vertical, p.horizontal, p.indices, p.weights, p.left, p.right)
end

function metric_norm(plan, error)
    return norm(plan.root * (error .* plan.sigma'))
end

# Rearrange one channel. Fit the gradient target on observed pairs and keep
# the previous prediction on unobserved pairs. QR starts at the previous V.
function metric_channel!(e, target, u, v, grid, refine)
    a, b = grid.output_size
    h, w = grid.input_size
    left = reshape(u, a * h, :)
    right = reshape(v, b * w, :)
    matrix = Float64.(left) * Float64.(right)'
    if refine
        for (j, s) in enumerate(grid.sites), (i, p) in enumerate(grid.outputs)
            matrix[p[1] + a * (s[1] - 1), p[2] + b * (s[2] - 1)] += target[i, j]
        end
        q = Matrix(qr!(matrix * Float64.(right)).Q)
        left .= q
        right .= matrix' * q
        mul!(matrix, Float64.(left), Float64.(right)')
    end
    for (j, s) in enumerate(grid.sites), (i, p) in enumerate(grid.outputs)
        e[i, j] -= matrix[p[1] + a * (s[1] - 1), p[2] + b * (s[2] - 1)]
    end
end

function metric_base!(result, plan, inverse, initial)
    (; method, grid) = plan.base
    n = length(grid.sites)
    e = copy(inverse)
    for iter in 0:method.refinements
        u, v = copy(result.vertical), copy(result.horizontal)
        candidate = copy(inverse)
        target = iter == 0 ? e : (plan.gram * e) .* (plan.step .* abs2.(plan.sigma))'
        if iter == 0 && !isempty(initial)
            u .= initial[1]
            v .= initial[2]
        end
        for c in 1:grid.channels
            block = ((c - 1) * n + 1):(c * n)
            du, dv = view(u, :, :, :, c), view(v, :, :, :, c)
            dest = view(candidate, :, block)
            if iter == 0 && isempty(initial)
                fit_channel!(dest, du, dv, grid, method)
            else
                metric_channel!(dest, view(target, :, block), du, dv, grid, iter > 0)
            end
        end
        iter > 0 && metric_norm(plan, candidate) >= metric_norm(plan, e) && break
        copyto!(result.vertical, u)
        copyto!(result.horizontal, v)
        e = candidate
    end
    return e
end

# Fit mandatory projections first. Optimize the remaining rank in the
# transformed space, then map its factors back to the input/output units.
function metric_corrections!(result, plan, e, q, f)
    d, root = plan.sigma, plan.root
    k, p = plan.base.method.sparse, plan.base.method.residual_rank
    for i in axes(e, 1)
        row = view(e, i, :)
        ids = partialsortperm(row .* d, 1:k; by=abs, rev=true)
        result.indices[i, :] = ids
        result.weights[i, :] = row[ids]
        row[ids] .-= result.weights[i, :]
    end
    j = plan.count + 1
    result.left[:, 1:(j - 1)] = q
    result.right[1:(j - 1), :] = q' * e
    e .-= q * (q' * e)
    h = f ./ d
    # A valid, very small noise scale can overflow the squared norm.
    scale = maximum(abs, h)
    h ./= scale
    denominator = scale * dot(h, h)
    h ./= denominator .* d
    result.left[:, j] = e * f
    result.right[j, :] = h
    if p > 0
        e .-= (e * f) * h'
        a = root * (e .* d')
        m = size(a, 1)
        z = reverse(eigen!(Symmetric(a * a'), (m - p + 1):m).vectors; dims=2)
        l = root \ z
        result.left[:, (j + 1):end] = l - q * (q' * l)
        result.right[(j + 1):end, :] = (z' * a) ./ d'
    end
end

"""
    process(plan::MetricPlan, (inverse, protected, flat))
    process(plan::MetricPlan, (inverse, protected, flat, vertical, horizontal))

Fit with a SeparableMetric. Inputs follow SeparablePlan ordering. The optional
initial factors replace the ordinary masked initialization. Each refinement
proposes a projected gradient step on weighted error and accepts only a decrease.
Sparse support uses absolute residual times standard deviation within each row.
The thin correction contains protected columns, a flat correction and descending
weighted residual modes. Truncating the final modes preserves the first two
terms. Errors are relative Frobenius, metric-weighted relative Frobenius and
unit-flat leakage divided by the inverse norm, after coefficient rounding.
Cold processing allocates. Reuse allocate_result storage with process! and
nothing as workspace. Result arrays must not overlap inputs or plan storage.
"""
function process!(
    result::MetricProduct{T}, ::Nothing, plan::MetricPlan{T},
    inputs::Union{Tuple{AbstractMatrix,AbstractMatrix,AbstractVector},
        Tuple{AbstractMatrix,AbstractMatrix,AbstractVector,AbstractArray,AbstractArray}},
) where {T}
    return _metric_fit!(result, plan, inputs, nothing)
end

function _metric_fit!(result::MetricProduct{T}, plan::MetricPlan{T}, inputs, stencil) where {T}
    _require_cpu_arrays(inputs...)
    all(a -> eltype(a) <: Real && all(isfinite, a), inputs) ||
        throw(ArgumentError("expected finite real arrays"))
    (; grid, method) = plan.base
    m, n = length(grid.outputs), length(plan.sigma)
    t = plan.count + 1 + method.residual_rank
    a, b = grid.output_size
    h, w = grid.input_size
    shapes = ((a, h, method.rank, grid.channels), (b, w, method.rank, grid.channels),
        (m, method.sparse), (m, method.sparse), (m, t), (t, n))
    out = metric_arrays(result)
    map(size, out) == shapes && size(inputs[1]) == (m, n) &&
        size(inputs[2]) == (m, plan.count) && length(inputs[3]) == n &&
        (length(inputs) == 3 || map(size, inputs[4:5]) == shapes[1:2]) ||
        throw(DimensionMismatch("invalid fit dimensions"))
    all(key -> getfield(grid, key) == getfield(result.grid, key), fieldnames(SeparableGrid)) ||
        throw(ArgumentError("result uses a different grid"))
    fixed = (grid.sites, grid.outputs, result.grid.sites, result.grid.outputs,
        plan.gram, parent(plan.root), plan.sigma, inputs...)
    (_any_pair_alias(out) || _any_cross_alias(out, fixed)) &&
        throw(ArgumentError("overlapping fit arrays"))
    r, basis = Matrix{Float64}(inputs[1]), Matrix{Float64}(inputs[2])
    f = Vector{Float64}(inputs[3])
    scale = norm(r)
    isfinite(scale) && scale > 0 && isfinite(norm(f)) && norm(f) > 0 &&
        (plan.count == 0 || rank(basis) == plan.count) ||
        throw(ArgumentError("invalid inverse, protected basis or flat"))
    normalize!(f)
    e = metric_base!(result, plan, r, inputs[4:end])
    isnothing(stencil) || _subtract_stencil!(e, stencil...)
    metric_corrections!(result, plan, copy(e), Matrix(qr!(basis).Q), f)
    for j in axes(result.indices, 2), i in axes(result.indices, 1)
        e[i, result.indices[i, j]] -= result.weights[i, j]
    end
    mul!(e, Float64.(result.left), Float64.(result.right), -1.0, 1.0)
    result.relative_error = norm(e) / scale
    result.weighted_error = metric_norm(plan, e) / metric_norm(plan, r)
    result.flat_error = norm(e * f) / scale
    all(isfinite, (result.relative_error, result.weighted_error, result.flat_error)) ||
        throw(ArgumentError("nonfinite fit"))
    return result
end
