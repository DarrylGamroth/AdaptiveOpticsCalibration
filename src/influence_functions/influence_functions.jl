"""
    InfluenceFunctions

Estimate registered actuator response patterns and sparse local mixing on CPU.
The caller supplies calibrated poke maps, registration, valid samples and units.
"""
module InfluenceFunctions

using LinearAlgebra: svd!
using SparseArrays: SparseMatrixCSC, nonzeros, nzrange, rowvals, sparse
import ..AdaptiveOpticsCalibration: AbstractCalibrationMethod, AbstractCalibrationPlan,
    prepare, allocate_result, allocate_workspace, process!, _any_cross_alias,
    _any_pair_alias, _require_cpu_arrays, _checked_extent

export EmpiricalTemplate, LocalCoupling

"""
    EmpiricalTemplate(radius)

Stack signed poke maps on a square of side `2radius + 1` at the source pixel
spacing. Prepare with `(centers, support)`, a 2 × commands matrix of one-based
fractional pixel indices in array-axis order and a shared Boolean image mask.
Process `(maps, gains, offsets)`. Columns of `maps` are vectorized OPD per unit
command. Subtract the supplied piston offset and divide by the signed nonzero
gain of each poke, both in the same units as the maps. Select training columns
before preparation. No symmetry or positivity constraint is imposed.

Bilinear weights align each valid sample with the template. The result contains
a dimensionless unit-center `kernel` and accumulated `weight` in Float64.
Unsupported cells have zero weight and zero value.
"""
struct EmpiricalTemplate <: AbstractCalibrationMethod
    radius::Int
    function EmpiricalTemplate(radius::Integer)
        !(radius isa Bool) && 0 < radius <= (typemax(Int) - 1) ÷ 2 ||
            throw(ArgumentError("expected a positive template radius in pixels"))
        side = 2 * Int(radius) + 1
        _checked_extent("template", side, side)
        return new(radius)
    end
end

struct TemplatePlan <: AbstractCalibrationPlan
    radius::Int
    centers::Matrix{Float64}
    support::BitMatrix
end

function prepare(method::EmpiricalTemplate, (centers, support)::Tuple{
    AbstractMatrix{<:Real},AbstractMatrix{Bool},
})
    _require_cpu_arrays(centers, support)
    size(centers, 1) == 2 && size(centers, 2) > 0 && any(support) ||
        throw(DimensionMismatch("expected 2 × commands centers and nonempty support"))
    for j in axes(centers, 2), i in 1:2
        1 <= centers[i, j] <= size(support, i) ||
            throw(ArgumentError("training center outside sample grid"))
    end
    return TemplatePlan(method.radius, Matrix{Float64}(centers), BitMatrix(support))
end

function allocate_result(plan::TemplatePlan)
    n = 2 * plan.radius + 1
    return (; kernel=zeros(n, n), weight=zeros(n, n))
end
allocate_workspace(::TemplatePlan) = nothing

function process!(result, ::Nothing, plan::TemplatePlan, inputs::Tuple{
    AbstractMatrix{<:Real},AbstractVector{<:Real},AbstractVector{<:Real},
})
    maps, gains, offsets = inputs
    kernel, weight = result.kernel, result.weight
    r = plan.radius
    count = size(plan.centers, 2)
    _require_cpu_arrays(maps, gains, offsets, kernel, weight)
    size(maps) == (length(plan.support), count) && length(gains) == length(offsets) == count ||
        throw(DimensionMismatch("training maps, gains or offsets"))
    all(a -> a isa Matrix{Float64} && size(a) == (2r+1, 2r+1), (kernel, weight)) ||
        throw(DimensionMismatch("template result storage"))
    (_any_pair_alias((kernel, weight)) ||
        _any_cross_alias((kernel, weight), (inputs..., plan.centers, plan.support))) &&
        throw(ArgumentError("template storage must be disjoint"))
    all(g -> isfinite(Float64(g)) && !iszero(Float64(g)), gains) &&
        all(x -> isfinite(Float64(x)), offsets) || throw(ArgumentError("invalid gain or offset"))
    fill!(kernel, 0)
    fill!(weight, 0)
    n, m = size(plan.support)
    for k in 1:count
        x, y = plan.centers[1, k], plan.centers[2, k]
        for j in max(1, floor(Int, y)-r):min(m, ceil(Int, y)+r),
            i in max(1, floor(Int, x)-r):min(n, ceil(Int, x)+r)
            plan.support[i, j] || continue
            value = (Float64(maps[i+(j-1)*n, k]) - Float64(offsets[k])) / Float64(gains[k])
            isfinite(value) || throw(ArgumentError("invalid normalized response"))
            u, v = i - x + r + 1, j - y + r + 1
            a, b = floor(Int, u), floor(Int, v)
            for q in b:(b+1), p in a:(a+1)
                checkbounds(Bool, kernel, p, q) || continue
                w = (1 - abs(u-p)) * (1 - abs(v-q))
                kernel[p, q] += w * value
                weight[p, q] += w
            end
        end
    end
    for i in eachindex(kernel)
        iszero(weight[i]) || (kernel[i] /= weight[i])
    end
    peak = kernel[r+1, r+1]
    isfinite(peak) && !iszero(peak) || throw(ArgumentError("unobservable template center"))
    kernel ./= peak
    all(isfinite, kernel) || throw(ArgumentError("nonfinite template"))
    return result
end

"""
    LocalCoupling(; rtol, fit_piston=false)

Fit signed coefficients C in H ≈ B C by independent restricted least squares.
Prepare with `(basis, pattern, support)`. The real CPU matrix B has one row
per sample and one column per translated unit template. A sparse Boolean
pattern selects allowed basis rows of C for each physical command. Empty
columns disable a command. The Boolean vector selects training samples.

Process a samples × commands matrix H of registered responses with the
chosen piston convention. Set `fit_piston=true` to fit a constant over
the training samples jointly with each active column. This is a map
reference offset. A local SVD keeps singular values
strictly above `rtol * σmax`. Unobservable active fits are rejected. Returns
Float64 sparse `coupling` and per-command `piston` in H units, retained
spatial `rank`, and `residual_norm`
over all training samples per command, including disabled commands.
The CPU fit allocates a local SVD per active column even with reused storage.
"""
struct LocalCoupling <: AbstractCalibrationMethod
    rtol::Float64
    fit_piston::Bool
    function LocalCoupling(; rtol::Real, fit_piston::Bool=false)
        0 <= Float64(rtol) < 1 || throw(ArgumentError("expected 0 ≤ rtol < 1"))
        return new(rtol, fit_piston)
    end
end

struct CouplingPlan <: AbstractCalibrationPlan
    basis::SparseMatrixCSC{Float64,Int}
    pattern::SparseMatrixCSC{Bool,Int}
    support::BitVector
    rtol::Float64
    fit_piston::Bool
end

function prepare(method::LocalCoupling, (basis, pattern, support)::Tuple{
    AbstractMatrix{<:Real},SparseMatrixCSC{Bool},AbstractVector{Bool},
})
    _require_cpu_arrays(support)
    basis isa SparseMatrixCSC || _require_cpu_arrays(basis)
    size(basis, 1) == length(support) && size(basis, 2) == size(pattern, 1) ||
        throw(DimensionMismatch("basis, pattern or support"))
    any(support) && !isempty(nonzeros(pattern)) && all(nonzeros(pattern)) ||
        throw(ArgumentError("empty support or invalid sparse pattern"))
    B = copy(convert(SparseMatrixCSC{Float64,Int}, sparse(basis)))
    all(isfinite, nonzeros(B)) || throw(ArgumentError("nonfinite influence basis"))
    return CouplingPlan(B, copy(convert(SparseMatrixCSC{Bool,Int}, pattern)),
        BitVector(support), method.rtol, method.fit_piston)
end

function allocate_result(plan::CouplingPlan)
    n = size(plan.pattern, 2)
    coupling = convert(SparseMatrixCSC{Float64,Int}, plan.pattern)
    fill!(nonzeros(coupling), 0)
    return (; coupling, piston=zeros(n), rank=zeros(Int, n), residual_norm=zeros(n))
end

allocate_workspace(plan::CouplingPlan) = zeros(length(plan.support))

_buffers(A) = (A.colptr, rowvals(A), nonzeros(A))

function process!(result, residual, plan::CouplingPlan, maps::AbstractMatrix{<:Real})
    C, ranks, errors = result.coupling, result.rank, result.residual_norm
    piston = result.piston
    B, pattern, support = plan.basis, plan.pattern, plan.support
    m, n = length(support), size(pattern, 2)
    _require_cpu_arrays(maps)
    size(maps) == (m, n) || throw(DimensionMismatch("measured maps"))
    C isa SparseMatrixCSC{Float64,Int} && size(C) == size(pattern) &&
        C.colptr == pattern.colptr && rowvals(C) == rowvals(pattern) &&
        length(nonzeros(C)) == length(nonzeros(pattern)) &&
        ranks isa Vector{Int} && errors isa Vector{Float64} && residual isa Vector{Float64} &&
        piston isa Vector{Float64} && length(ranks) == length(errors) == length(piston) == n &&
        length(residual) == m ||
        throw(DimensionMismatch("coupling storage"))
    outputs = (_buffers(C)..., ranks, errors, piston, residual)
    (_any_pair_alias(outputs) ||
        _any_cross_alias(outputs, (maps, _buffers(B)..., _buffers(pattern)..., support))) &&
        throw(ArgumentError("coupling storage must be disjoint"))
    active = count(support)
    for j in 1:n
        for i in 1:m
            v = support[i] ? Float64(maps[i, j]) : 0.0
            isfinite(v) || throw(ArgumentError("nonfinite training response"))
            residual[i] = v
        end
        entries = nzrange(pattern, j)
        ranks[j] = 0
        piston[j] = 0
        if !isempty(entries)
            cols = view(rowvals(pattern), entries)
            # Only the union of these compact footprints affects the fit.
            rows = Int[]
            for col in cols, k in nzrange(B, col)
                i = rowvals(B)[k]
                support[i] && push!(rows, i)
            end
            sort!(unique!(rows))
            isempty(rows) && throw(ArgumentError("unobserved command $j"))
            design = Matrix(B[rows, cols])
            target = residual[rows]
            if plan.fit_piston
                # Project out the constant. All omitted design rows are zero,
                # so their centered values agree. One weighted row suffices.
                outside = active - length(rows)
                means = sum(design; dims=1) ./ active
                level = sum(residual) / active
                if outside > 0
                    other = (sum(residual) - sum(target)) / outside
                    design = vcat(design .- means, -sqrt(outside) .* means)
                    target = vcat(target .- level, sqrt(outside) * (other - level))
                else
                    design .-= means
                    target .-= level
                end
            end
            all(isfinite, design) && all(isfinite, target) ||
                throw(ArgumentError("invalid projected data"))
            f = svd!(design)
            r = count(>(plan.rtol * first(f.S)), f.S)
            r > 0 || throw(ArgumentError("zero design for command $j"))
            ranks[j] = r
            coefficients = view(f.V, :, 1:r) *
                ((view(f.U, :, 1:r)' * target) ./ view(f.S, 1:r))
            all(isfinite, coefficients) || throw(ArgumentError("nonfinite coupling"))
            nonzeros(C)[entries] .= coefficients
            for (col, c) in zip(cols, coefficients), k in nzrange(B, col)
                i = rowvals(B)[k]
                support[i] && (residual[i] -= nonzeros(B)[k] * c)
            end
            if plan.fit_piston
                piston[j] = sum(residual) / active
                for i in eachindex(residual)
                    support[i] && (residual[i] -= piston[j])
                end
            end
        end
        errors[j] = foldl(hypot, residual; init=0.0)
        isfinite(errors[j]) || throw(ArgumentError("nonfinite residual"))
    end
    return result
end

end
