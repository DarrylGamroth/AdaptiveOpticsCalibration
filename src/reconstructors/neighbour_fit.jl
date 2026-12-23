"""
    NeighbourFit(minimum, radius, multiplier)

Fit a leave-one-out mirror prior from **absolute** command histories.
Prepare with `(sites, strong, illumination)`. Supply distinct Cartesian
grid positions in actuator order, one-based indices of trusted actuators,
and a nonnegative amplitude norm per actuator. Expand a square up to
`radius` grid pitches and use all trusted sites in the first square
containing at least `minimum` other trusted sites. Each weight is proportional
to squared amplitude divided by squared Euclidean grid distance.

Process a finite actuators × samples CPU matrix. The returned `widths` split
the one-based `indices` and corresponding `weights` by actuator. `limits[i]`
is `multiplier` times the uncentred RMS of command i minus its predicted
neighbour mean, in command units. Zero scatter gives zero tolerance.
The allocating fit rounds normalized weights to the history precision before
computing deviations in gather order. The product owns all four vectors.
"""
struct NeighbourFit <: AbstractCalibrationMethod
    minimum::Int
    radius::Int
    multiplier::Float64

    function NeighbourFit(minimum::Integer, radius::Integer, multiplier::Real)
        minimum > 0 && radius > 0 && isfinite(Float64(multiplier)) && multiplier > 0 ||
            throw(ArgumentError("expected positive finite neighbourhood parameters"))
        return new(minimum, radius, multiplier)
    end
end

struct NeighbourFitPlan <: AbstractCalibrationPlan
    widths::Vector{Int}
    indices::Vector{Int}
    weights::Vector{Float64}
    multiplier::Float64
end

function prepare(method::NeighbourFit, (sites, strong, illumination)::Tuple{
    AbstractVector{CartesianIndex{2}},AbstractVector{<:Integer},AbstractVector{<:Real},
})
    _require_cpu_arrays(sites, strong, illumination)
    length(sites) == length(illumination) || throw(DimensionMismatch("illumination"))
    !isempty(sites) && allunique(sites) && allunique(strong) &&
        all(i -> 1 <= i <= length(sites), strong) || throw(ArgumentError("mirror registration"))
    all(v -> isfinite(v) && v >= 0, illumination) &&
        all(i -> illumination[i] > 0, strong) || throw(ArgumentError("invalid illumination"))
    length(strong) > method.minimum || throw(ArgumentError("too few trusted sites"))
    # Check integer corner arithmetic before enumerating the registered windows.
    r = method.radius
    _checked_extent("squared neighbour distance", 2, r, r)
    all(p -> all(i -> typemin(Int)+r < i < typemax(Int)-r, Tuple(p)), sites) ||
        throw(ArgumentError("out-of-range mirror position"))
    trusted = Dict(sites[i] => Int(i) for i in strong)
    widths, indices, weights = Int[], Int[], Float64[]
    row = Int[]
    for site in sites
        for distance in 1:r
            empty!(row)
            offset = CartesianIndex(distance, distance)
            for point in (site-offset):(site+offset)
                point == site && continue
                j = get(trusted, point, 0)
                j > 0 && push!(row, j)
            end
            length(row) >= method.minimum && break
        end
        length(row) >= method.minimum || throw(ArgumentError("isolated actuator"))
        w = [Float64(illumination[j])^2 / sum(abs2, Tuple(sites[j]-site)) for j in row]
        total = sum(w)
        isfinite(total) && total > 0 || throw(ArgumentError("unrepresentable weights"))
        append!(indices, row)
        append!(weights, w ./ total)
        push!(widths, length(row))
    end
    return NeighbourFitPlan(widths, indices, weights, method.multiplier)
end

function process(plan::NeighbourFitPlan, commands::AbstractMatrix{T}) where {T<:Union{Float32,Float64}}
    _require_cpu_arrays(commands)
    n, samples = size(commands)
    n == length(plan.widths) && samples > 0 || throw(DimensionMismatch("command window"))
    all(isfinite, commands) || throw(ArgumentError("nonfinite command"))
    weights = T.(plan.weights)
    deviations = Matrix{T}(undef, n, samples)
    for k in axes(commands, 2)
        first = 1
        for i in 1:n
            predicted = zero(T)
            stop = first + plan.widths[i] - 1
            for j in first:stop
                predicted = fma(weights[j], commands[plan.indices[j], k], predicted)
            end
            deviations[i,k] = commands[i,k] - predicted
            first = stop + 1
        end
    end
    limits = T(plan.multiplier) .* sqrt.(vec(sum(abs2, deviations; dims=2)) ./ samples)
    all(isfinite, limits) || throw(ArgumentError("unrepresentable deviation limits"))
    return (; widths=copy(plan.widths), indices=copy(plan.indices), weights, limits)
end
