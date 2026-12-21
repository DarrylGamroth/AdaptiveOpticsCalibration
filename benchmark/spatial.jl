# Run one configuration per fresh process so RSS includes no previous campaign.
using LinearAlgebra, Random, Statistics, Test
import AdaptiveOpticsCalibration as C
const P = C.ProbeBases
const R = C.Reconstructors
BLAS.set_num_threads(1)

function campaign(T, n, m, width)
    rng = Xoshiro(35)
    spec = P.SpatialSinusoidalSpecification(rand(rng, T, n, 2), 12rand(rng, T, m ÷ 2, 2))
    method = P.SpatialSinusoidalPushPull(ones(T, m); normalization=:peak,
        minimum_sampled_peak=1e-5)
    blocks = C.prepare(P.ProbeBlocks(method), spec)
    base = zeros(T, 32, n)
    F = randn(rng, T, size(base))
    probe = C.allocate_result(blocks)
    function read!(out, j, sign)
        C.process!(probe, blocks, 2j - (sign == 1))
        mul!(out, F, probe)
    end
    fit = R.StreamedCorrection(rtol=T(1e-4), max_rank=16)
    args = (base, nothing, blocks)
    GC.gc()
    rss = Sys.maxrss()
    setup = @timed C.prepare(fit, args; block_rows=width)
    plan = setup.value
    peak = Sys.maxrss()
    apply = @timed C.process(plan, read!)
    result = apply.value
    process_peak = Sys.maxrss()
    x = randn(rng, T, n)
    expected = F * (plan.directions * (plan.directions' * x))
    err = norm(result * x - expected) / norm(expected)
    @test err < 1000eps(T)
    timing = map(1:3) do _
        GC.gc()
        a = @elapsed other = C.prepare(fit, args; block_rows=width)
        b = @elapsed C.process(other, read!)
        (a, b)
    end
    series(v) = (minimum(v), median(v), maximum(v))
    return (T, n, m, width, size(plan.directions, 2), sizeof(T)*n*m,
        Base.summarysize(plan.commands), sizeof(plan.directions)+sizeof(plan.weights),
        sizeof(base), 3*32*sizeof(T), sizeof(result.left), Base.summarysize(plan),
        rss, peak, process_peak, setup.bytes, apply.bytes, err,
        series(first.(timing))..., series(last.(timing))...)
end

T = Dict("Float32"=>Float32, "Float64"=>Float64)[ARGS[1]]
n, m, width = parse.(Int, ARGS[2:4])
campaign(T, 128, 32, 0)
campaign(T, 128, 32, 32)
println(join(campaign(T, n, m, width), ','))
