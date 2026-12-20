"""
    SeparableReconstructor(; rank, sparse, residual_rank, refinements=6)

Fit an existing inverse with a sum of two-sided separable products per sensor
channel, a row-sparse correction and a protected low-rank residual. `rank` is
per channel, `sparse` counts entries per output across all channels, and
`residual_rank` counts additional left singular directions. Each refinement
restores the observed coefficients and updates the masked low-rank fit.
"""
struct SeparableReconstructor <: AbstractCalibrationMethod
    rank::Int
    sparse::Int
    residual_rank::Int
    refinements::Int

    function SeparableReconstructor(;
        rank::Integer, sparse::Integer, residual_rank::Integer, refinements::Integer=6,
    )
        rank > 0 && min(sparse, residual_rank, refinements) >= 0 ||
            throw(ArgumentError("expected positive rank and nonnegative counts"))
        return new(rank, sparse, residual_rank, refinements)
    end
end

"""
    SeparableGrid(input_size, output_size, sites, outputs, channels)

Two-dimensional rectangular grid sizes and ordered, unique one-based
`CartesianIndex{2}` vectors. All channels use the same sensor sites. Inverse
columns enumerate sites within channel, rows enumerate outputs in the registered
output grid. Supply the coordinate transforms explicitly in these lists.
"""
struct SeparableGrid
    input_size::NTuple{2,Int}
    output_size::NTuple{2,Int}
    sites::Vector{CartesianIndex{2}}
    outputs::Vector{CartesianIndex{2}}
    channels::Int
end

struct SeparablePlan <: AbstractCalibrationPlan
    method::SeparableReconstructor
    grid::SeparableGrid
end

function prepare(method::SeparableReconstructor, grid::SeparableGrid)
    grid.channels > 0 || throw(ArgumentError("expected at least one channel"))
    for (shape, points) in ((grid.input_size, grid.sites), (grid.output_size, grid.outputs))
        all(>(0), shape) && !isempty(points) && allunique(points) &&
            all(i -> checkbounds(Bool, CartesianIndices(shape), i), points) ||
            throw(ArgumentError("invalid or repeated grid coordinate"))
    end
    h, w = grid.input_size
    a, b = grid.output_size
    rows = _checked_extent("vertical factor", h, a)
    cols = _checked_extent("horizontal factor", w, b)
    _checked_extent("rearranged inverse", rows, cols)
    columns = _checked_extent("sensor", length(grid.sites), grid.channels)
    _checked_extent("inverse", length(grid.outputs), columns)
    method.rank <= min(rows, cols) && method.sparse <= columns &&
        method.residual_rank <= min(length(grid.outputs), columns - 1) ||
        throw(ArgumentError("rank or sparse support exceeds grid dimensions"))
    return SeparablePlan(method, deepcopy(grid))
end

# One masked channel. Rearrange (a,b) <- (i,j) into (a,i) by (b,j).
function fit_channel!(error, vertical, horizontal, grid, method)
    h, w = grid.input_size
    a, b = grid.output_size
    matrix = zeros(a * h, b * w)
    rows = [p[1] + a * (s[1] - 1) for p in grid.outputs, s in grid.sites]
    cols = [p[2] + b * (s[2] - 1) for p in grid.outputs, s in grid.sites]
    for i in eachindex(error)
        matrix[rows[i], cols[i]] = error[i]
    end
    # The cold CPU reference uses a deterministic initial SVD. Missing pairs
    # start at zero. Only their estimates carry over between iterations.
    u = svd(matrix).U[:, 1:method.rank]
    v = matrix' * u
    for _ in 1:method.refinements
        mul!(matrix, u, v')
        for i in eachindex(error)
            matrix[rows[i], cols[i]] = error[i]
        end
        for _ in 1:3
            u = Matrix(qr!(matrix * (matrix' * u)).Q)
        end
        mul!(v, matrix', u)
    end
    vertical .= reshape(u, size(vertical))
    horizontal .= reshape(v, size(horizontal))
    # Measure the residual of the factors at their published precision.
    mul!(matrix, Float64.(reshape(vertical, size(u))), Float64.(reshape(horizontal, size(v)))')
    for i in eachindex(error)
        error[i] -= matrix[rows[i], cols[i]]
    end
    return nothing
end

"""
    process(plan::SeparablePlan, (inverse, protected, flat))

Cold CPU fit for Float32 or Float64 inverse matrices. Supply independent
protected output columns (possibly zero columns) and a nonzero flat input
vector in the same normalization as the sensor. Use homogeneous output units.
The protected subspace and flat response are fitted to roundoff.

Scatter each input channel at `grid.sites`, zero elsewhere. Gather the sum of
`vertical[:, :, j, c] * X[c] * horizontal[:, :, j, c]'` over terms and channels
at `grid.outputs`. Add the sparse row products with one-based indices into the
full input x, and `left * (right * x)`. This approximates `inverse * x`, with
its original sign and units. No reference offset or controller gain is applied.
Diagnostics are Frobenius norms relative to the input inverse norm. The fit
allocates dense Float64 intermediates. Returned arrays belong to the caller.
"""
function process(
    plan::SeparablePlan,
    (inverse, protected, flat)::Tuple{AbstractMatrix{T},AbstractMatrix{<:Real},
        AbstractVector{<:Real}},
) where {T<:Union{Float32,Float64}}
    _require_cpu_arrays(inverse, protected, flat)
    grid, method = plan.grid, plan.method
    m, n = size(inverse)
    k = size(protected, 2)
    sites = length(grid.sites)
    m == length(grid.outputs) && n == sites * grid.channels &&
        size(protected, 1) == m && length(flat) == n ||
        throw(DimensionMismatch("inverse, protected basis or flat does not match grid"))
    k <= m - method.residual_rank || throw(ArgumentError("too many protected modes"))
    error = Matrix{Float64}(inverse)
    basis, f = Matrix{Float64}(protected), Vector{Float64}(flat)
    scale = norm(error)
    isfinite(scale) && scale > 0 && isfinite(norm(f)) && norm(f) > 0 &&
        all(isfinite, basis) || throw(ArgumentError("invalid inverse, basis or flat"))
    k == 0 || rank(basis) == k || throw(ArgumentError("dependent protected columns"))
    normalize!(f)
    h, w = grid.input_size
    a, b = grid.output_size
    vertical = Array{T}(undef, a, h, method.rank, grid.channels)
    horizontal = Array{T}(undef, b, w, method.rank, grid.channels)
    for c in 1:grid.channels
        columns = ((c - 1) * sites + 1):(c * sites)
        @views fit_channel!(error[:, columns], vertical[:, :, :, c],
            horizontal[:, :, :, c], grid, method)
    end
    separable_error = norm(error) / scale
    indices = Matrix{Int}(undef, m, method.sparse)
    weights = similar(indices, T)
    for i in 1:m
        row = view(error, i, :)
        ids = partialsortperm(row, 1:method.sparse; by=abs, rev=true)
        indices[i, :] = ids
        weights[i, :] = row[ids]
        row[ids] .-= weights[i, :]
    end

    q = Matrix(qr!(basis).Q)
    if method.residual_rank > 0
        residual = error - q * (q' * error)
        residual .-= (residual * f) * f'
        top = m - method.residual_rank + 1
        modes = eigen!(Symmetric(residual * residual'), top:m).vectors
        q = Matrix(qr!(hcat(q, modes)).Q)
    end
    right = q' * error
    # Complete the unprotected flat direction after fitting all left modes.
    left = T.(hcat(q, error * f - q * (right * f)))
    right = T.(vcat(right, f'))
    mul!(error, Float64.(left), Float64.(right), -1.0, 1.0)
    all(isfinite, error) || throw(ArgumentError("nonfinite compact inverse"))
    relative_error = norm(error) / scale
    flat_error = norm(error * f) / scale
    return (; grid=deepcopy(grid), vertical, horizontal, indices, weights, left, right,
        separable_error, relative_error, flat_error)
end

include("separable_metric.jl")
