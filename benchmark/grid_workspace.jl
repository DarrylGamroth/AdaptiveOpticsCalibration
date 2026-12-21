include("representation_costs.jl")
using .RepresentationCosts: environment, relative
using LinearAlgebra, Random, Statistics
import AdaptiveOpticsCalibration as C
const R = C.Reconstructors
device_bytes(f) = 0
if "cuda" in ARGS
    import CUDA
    @eval device_bytes(f::Function) = CUDA.@allocated f()
end

storage(w::Tuple) = sum(storage, w; init=0)
storage(w::NamedTuple) = storage(values(w))
storage(x::AbstractArray) = sizeof(x)

function report(io, name, prepare_action, reference, input, sync)
    plan, work, out = prepare_action()
    run() = C.process!(out, work, plan, input)
    fill!(out, NaN)
    err = relative(run(), reference)
    @assert err < 200eps(eltype(out))
    sync()
    setup = @elapsed begin
        Base.donotdelete(prepare_action())
        sync()
    end
    host = @allocated run()
    sync()
    device = device_bytes(run)
    sync()
    samples = map(1:101) do _
        start = time_ns()
        run()
        sync()
        (time_ns() - start) / 1000
    end
    println(io, join((name..., setup * 1e6, storage(work), host, device, err,
        minimum(samples), median(samples), sort(samples)[100], maximum(samples)), ','))
    flush(io)
end

function grid(io, backend, device, sync, T, side)
    rng = Xoshiro(3170 + side)
    n = side^2
    V, H = ntuple(_ -> randn(rng, T, side, side) ./ sqrt(T(side)), 2)
    x = randn(rng, T, n)
    L = randn(rng, T, n, 8) ./ sqrt(T(n))
    U = Matrix{T}(I, n, 8)
    map = R.SeparableMap(device(V), device(H))
    hybrid = R.CorrectedMap(map, nothing, device(L), device(U))
    for (name, model) in ((:grid, map), (:hybrid, hybrid)), reverse in (false, true)
        A, B = reverse ? (V', H') : (V, H)
        y = vec(Float64.(A) * reshape(Float64.(x), side, side) * Float64.(B)')
        if name == :hybrid
            a, b = reverse ? (U, L) : (L, U)
            y .+= Float64.(a) * (Float64.(b)' * x)
        end
        function build()
            action = C.prepare(R.ResidualAction(), model)
            p = reverse ? action' : action
            return p, C.allocate_workspace(p), C.allocate_result(p)
        end
        report(io, (backend, T, side, name, reverse), build, y, device(x), sync)
    end
end

backend, file = ARGS
device, sync = environment(backend)
open(file, "w") do io
    println(io, "backend,type,side,map,adjoint,setup_us,scratch_B,host_B,device_B,error,min_us,median_us,p99_us,max_us")
    for T in (Float32, Float64), side in (16, 32, 48, 64)
        grid(io, backend, device, sync, T, side)
    end
end
