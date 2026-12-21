"""
    SharedStencilFit(exceptions)

Fit a shared pattern to each group of registered output footprints, then
retain `exceptions` individual coefficients per output. This allocating CPU
fit works on a residual inverse in common command units per whitened input.

Prepare with `(ninputs, sites, groups)`. Column `i` of the integer matrix
`sites` describes the ordered taps for output `i`. A tap is a one-based
packed input index or zero for an unobserved location. Active indices must
be distinct within an output. Supply one integer group per output, numbered
consecutively from one. Preparation copies both arrays.

Process an outputs × inputs Float32 or Float64 matrix. The returned
`bank[t, g]` is the mean residual coefficient at tap `t` among observed
outputs of group `g`, or zero if none. Skip each output's unobserved
taps even if other outputs contributed a nonzero group mean. The product owns `groups`,
`indices` and `weights`. Column `i` of the last two arrays holds the
one-based input indices and signed weights of the largest absolute
coefficients left in row `i` after subtracting the rounded pattern. Ties
follow input order. Add both terms, including exceptions inside the footprint.
Refit any protected directions or modal correction on the remaining residual.

Use a separate plan for a different mask, coordinate mapping or grouping.
The fit does not infer registration, controller signs, gains or delays.
"""
struct SharedStencilFit <: AbstractCalibrationMethod
    exceptions::Int
    function SharedStencilFit(exceptions::Integer)
        0 <= exceptions <= typemax(Int) || throw(ArgumentError("invalid exception count"))
        return new(Int(exceptions))
    end
end

struct SharedStencilPlan <: AbstractCalibrationPlan
    ninputs::Int
    sites::Matrix{Int}
    groups::Vector{Int}
    exceptions::Int
end

function prepare(method::SharedStencilFit, (ninputs, sites, groups)::Tuple{
    Integer,AbstractMatrix{<:Integer},AbstractVector{<:Integer},
})
    _require_cpu_arrays(sites, groups)
    0 < ninputs <= typemax(Int) && method.exceptions <= ninputs ||
        throw(ArgumentError("invalid input or exception count"))
    !isempty(sites) && size(sites, 2) == length(groups) ||
        throw(DimensionMismatch("expected one nonempty footprint per output"))
    _checked_extent("residual inverse", ninputs, length(groups))
    all(i -> 0 <= i <= ninputs, sites) || throw(ArgumentError("invalid sensor column"))
    all(col -> allunique(filter(!iszero, col)), eachcol(sites)) ||
        throw(ArgumentError("duplicate active tap within an output"))
    all(g -> 1 <= g <= length(groups), groups) && length(unique(groups)) == maximum(groups) ||
        throw(ArgumentError("expected consecutive group labels starting at one"))
    return SharedStencilPlan(ninputs, Matrix{Int}(sites), Vector{Int}(groups), method.exceptions)
end

function process(plan::SharedStencilPlan, residual::AbstractMatrix{T}) where {T<:Union{Float32,Float64}}
    _require_cpu_arrays(residual)
    (; ninputs, sites, groups, exceptions) = plan
    m = length(groups)
    size(residual) == (m, ninputs) || throw(DimensionMismatch("residual shape"))
    all(isfinite, residual) || throw(ArgumentError("nonfinite residual"))

    # Independent least-squares problems per tap. Missing measurements
    # contribute neither a zero coefficient nor a count.
    sums = zeros(Float64, size(sites, 1), maximum(groups))
    counts = zeros(Int, size(sums))
    for row in 1:m, tap in axes(sites, 1)
        col = sites[tap, row]
        iszero(col) && continue
        group = groups[row]
        sums[tap, group] += residual[row, col]
        counts[tap, group] += 1
    end
    bank = Matrix{T}(undef, size(sums))
    for group in axes(bank, 2), tap in axes(bank, 1)
        n = counts[tap, group]
        total = sums[tap, group]
        if isfinite(total)
            bank[tap, group] = total / max(1, n)
        else
            # A finite mean can have an overflowing Float64 sum. Recompute
            # only the affected tap exactly, including any cancellation.
            exact = zero(Rational{BigInt})
            for row in 1:m
                col = sites[tap, row]
                if groups[row] == group && !iszero(col)
                    exact += Rational{BigInt}(residual[row, col])
                end
            end
            bank[tap, group] = T(exact / n)
        end
    end

    indices = Matrix{Int}(undef, exceptions, m)
    weights = similar(indices, T)
    if exceptions > 0
        work = Vector{T}(undef, ninputs)
        order = Vector{Int}(undef, ninputs)
        for row in 1:m
            copyto!(work, view(residual, row, :))
            for tap in axes(sites, 1)
                col = sites[tap, row]
                iszero(col) || (work[col] -= bank[tap, groups[row]])
            end
            ids = partialsortperm!(order, work, 1:exceptions; by=abs, rev=true)
            indices[:, row] = ids
            weights[:, row] = view(work, ids)
        end
        all(isfinite, weights) || throw(ArgumentError("nonfinite exception"))
    end
    return (; bank, groups=copy(groups), indices, weights)
end
