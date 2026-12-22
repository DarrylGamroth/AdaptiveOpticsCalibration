"""
    StreamedCorrection(; rtol, max_rank)

Prepare with (nominal, local_correction_or_nothing, commands). The columns
of commands are the actual positive perturbations X. Negative perturbations
must be their opposites. Call process with a reader (out, j, sign) that
overwrites one response for sign +1 or −1. The nominal and local maps are
borrowed read-only. Matrix commands are frozen during preparation. A borrowed ProbeBlocks
plan for zonal or balanced Hadamard commands uses row energies with ties
in actuator order. Spatial sinusoidal blocks default to a batch thin SVD.
For tall designs, pass a positive `block_rows` smaller than the actuator
count to `prepare` to opt into panel QR. Zero forces batch SVD. Square or
wide designs and ambiguous rank boundaries still use the batch SVD. Apply the
returned map or prepare ResidualAction for repeated use. Kernel probes
sample panels on their backend and use the CPU for QR and recovery.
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

# Selected columns of I. Both directions operate on the backend index vector.
struct ActuatorSelection{T,V<:AbstractVector{Int}} <: AbstractMatrix{T}
    indices::V
    count::Int
end

Base.size(a::ActuatorSelection) = (a.count, length(a.indices))
Base.dataids(a::ActuatorSelection) = Base.dataids(a.indices)
Base.similar(a::ActuatorSelection, ::Type{T}, dims::Dims) where {T} =
    similar(a.indices, T, dims)
function Base.getindex(a::ActuatorSelection{T}, i::Int, j::Int) where {T}
    @boundscheck checkbounds(a, i, j)
    return T(i == a.indices[j])
end
Base.copy(a::ActuatorSelection{T}) where {T} =
    ActuatorSelection{T,typeof(a.indices)}(copy(a.indices), a.count)

function mul!(y::AbstractVector{T}, at::Adjoint{T,<:ActuatorSelection{T}},
              x::AbstractVector{T}) where {T}
    a = parent(at)
    _check_action(y, at, x)
    y .= view(x, a.indices)
    return y
end

function mul!(y::AbstractVector{T}, a::ActuatorSelection{T}, x::AbstractVector{T},
              α::Number, β::Number) where {T}
    _check_action(y, a, x)
    iszero(β) ? fill!(y, zero(T)) : (y .*= β)
    view(y, a.indices) .+= α .* x
    return y
end
mul!(y::AbstractVector{T}, a::ActuatorSelection{T}, x::AbstractVector{T}) where {T} =
    mul!(y, a, x, one(T), zero(T))

function prepare(method::StreamedCorrection, (A, S, probes)::Tuple{
        AbstractMatrix{T},Union{Nothing,AbstractMatrix{T}},ProbeBases.ProbeBlockPlan{T}};
        block_rows::Union{Nothing,Int}=nothing) where {T}
    n = probes.corrector_count
    n == size(A, 2) || throw(DimensionMismatch("probe count"))
    m = probes.exposure_count ÷ 2
    if !isnothing(block_rows)
        probes.kind isa Val{:spatial} && 0 <= block_rows < n ||
            throw(ArgumentError("expected spatial probes and 0 ≤ block_rows < actuator count"))
    end
    if probes.kind isa Val{:spatial}
        if !isnothing(block_rows) && block_rows > 0 && n > m
            base = prepare(method.method, (A, S))
            plan = _spatial_panels(base, probes, n, m, block_rows)
            isnothing(plan) || return plan
        end
        X = similar(first(probes.data), n, m)
        for j in 1:m
            process!(view(X, :, j), probes, 2j - 1)
        end
        return prepare(method, (A, S, X))
    end
    base = prepare(method.method, (A, S))
    amplitudes = first(probes.data)
    norms = abs.(Array(amplitudes)) .* sqrt(T(probes.kind isa Val{:zonal} ? 1 : m))
    cutoff = base.rtol * maximum(norms)
    r = min(base.max_rank, count(>(cutoff), norms))
    r > 0 || throw(ArgumentError("no retained calibration directions"))
    order = sortperm(norms; rev=true)[1:r]
    indices = copyto!(similar(amplitudes, Int, r), order)
    inverse = copyto!(similar(amplitudes, r), inv.(norms[order]).^2)
    all(isfinite, inverse) && all(>(zero(T)), inverse) ||
        throw(ArgumentError("unrepresentable inverse row energies"))
    return StreamedPlan(base, probes, ActuatorSelection{T,typeof(indices)}(indices, n), inverse)
end

_panel_buffers(::Nothing, probes, rows, m) = nothing
_panel_factor(::Nothing, matrix) = matrix

function _spatial_rows!(panel, probes, start, ::Nothing)
    for j in axes(panel, 2), i in axes(panel, 1)
        panel[i, j] = ProbeBases._positive(probes.kind, j, start + i - 1, probes.data...)
    end
    all(isfinite, panel) || throw(ArgumentError("nonfinite spatial commands"))
    return panel
end

function _spatial_panels(base, probes::ProbeBases.ProbeBlockPlan{T}, n, m, rows) where {T}
    # Each reduction preserves the singular values without forming X'X.
    buffers = _panel_buffers(probes.backend, probes, rows, m)
    stack = zeros(Float64, m + rows, m)
    triangle = view(stack, 1:m, :)
    for start in 1:rows:n
        height = min(rows, n - start + 1)
        _spatial_rows!(view(stack, m+1:m+height, :), probes, start, buffers)
        qr!(view(stack, 1:m+height, :))
        for j in 1:m, i in j+1:m
            triangle[i, j] = 0
        end
    end
    fit = svd(triangle; full=false)
    values = fit.S
    # Preserve batch rejection when finite commands produce a spectrum
    # outside the range of the command precision.
    isfinite(T(first(values))) || return nothing
    cutoff = base.rtol * first(values)
    r = min(base.max_rank, count(>(cutoff), values))
    # Do not resolve close cutoff or split singular clusters by changing
    # the reduction order. Recovery also divides by the retained values.
    margin = 16eps(T) * first(values)
    if r == 0 || values[r] <= max(cutoff + margin, sqrt(eps(Float64)) * first(values)) ||
            (r < m && (abs(values[r+1] - cutoff) <= margin ||
                values[r] - values[r+1] <= margin))
        return nothing
    end
    projection = fit.Vt[1:r, :] ./ values[1:r]
    directions = Matrix{T}(undef, n, r)
    work = Matrix{Float64}(undef, rows, r)
    for start in 1:rows:n
        last = min(n, start + rows - 1)
        block = 1:(last - start + 1)
        panel = _spatial_rows!(view(stack, block, :), probes, start, buffers)
        mul!(view(work, block, :), panel, projection')
        copyto!(view(directions, start:last, :), view(work, block, :))
    end
    weights = Matrix{T}(projection)
    all(isfinite, weights) && all(isfinite, directions) ||
        throw(ArgumentError("nonfinite spatial projection"))
    return StreamedPlan(base, probes, _panel_factor(probes.backend, directions),
        _panel_factor(probes.backend, weights))
end

function _stream_columns(p, probes::ProbeBases.ProbeBlockPlan{T,Val{:spatial}}) where {T}
    command = allocate_result(probes)
    function column(j)
        process!(command, probes, 2j - 1)
        return command, view(p.weights, :, j)
    end
    return 1:probes.exposure_count÷2, column
end

function _stream_columns(p, X::AbstractMatrix)
    return axes(X, 2), j -> (view(X, :, j), view(p.weights, :, j))
end

function _stream_columns(p, probes::ProbeBases.ProbeBlockPlan)
    command = allocate_result(probes)
    weights = similar(p.weights)
    function column(j)
        process!(command, probes, 2j - 1)
        weights .= view(command, p.directions.indices) .* p.weights
        return command, weights
    end
    return 1:probes.exposure_count÷2, column
end

function process(p::StreamedPlan, read!)
    X, A, S = p.commands, p.base.model, p.base.sparse
    columns, column = _stream_columns(p, X)
    T = eltype(A)
    left = similar(p.weights, size(A, 1), size(p.directions, 2))
    fill!(left, zero(T))
    pos = similar(left, size(A, 1))
    neg, model = similar(pos), similar(pos)
    for j in columns
        command, weights = column(j)
        fill!(pos, T(NaN))
        fill!(neg, T(NaN))
        read!(pos, j, 1)
        read!(neg, j, -1)
        _apply_model!(model, A, S, command)
        @. pos = (pos - neg) / T(2) - model
        row = transpose(weights)
        @. left += pos * row
    end
    all(isfinite, left) || throw(ArgumentError("incomplete or nonfinite empirical fit"))
    return CorrectedMap(A, S, left, copy(p.directions))
end
