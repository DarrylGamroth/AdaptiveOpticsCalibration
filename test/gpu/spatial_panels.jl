module DeviceSpatialPanels

import AdaptiveOpticsCalibration as C
using CUDA, LinearAlgebra, Test
const P = C.ProbeBases
const R = C.Reconstructors

@testset "CUDA spatial panels $T" for T in (Float32, Float64)
    positions = T[mod(i * sqrt(j + 1), 1) for i in 1:53, j in 1:2]
    frequencies = T[1 0; 2 1; 1 2]
    method = R.StreamedCorrection(rtol=T(1e-3), max_rank=6)
    base = CUDA.zeros(T, 7, 53)
    truth = T[cos(i * j) for i in 1:7, j in 1:53]
    x = T[sin(i) for i in 1:53]
    for (freq, amplitudes, rank) in ((frequencies, ones(T, 6), 6),
            (frequencies[[1, 2, 2], :], ones(T, 6), 4),
            (frequencies, T[1, 1, 1, 1, 0.002, 0.0005], 5))
        spec = P.SpatialSinusoidalSpecification(positions, freq)
        probe = P.SpatialSinusoidalPushPull(amplitudes; normalization=:none,
            minimum_sampled_peak=1e-6)
        blocks = C.prepare(P.ProbeBlocks(probe), C.KernelExecution(spec, CUDA.CUDABackend()))
        args = (base, nothing, blocks)
        batch = C.prepare(method, args; block_rows=0)
        X = Array(batch.commands)
        @test size(batch.directions, 2) == rank
        Y = CuArray(truth * X)
        read!(out, j, sign) = out .= sign .* view(Y, :, j)
        expected = (truth * X) * pinv(X; rtol=T(1e-3)) * x
        for width in (1, 8, 17)
            plan = C.prepare(method, args; block_rows=width)
            @test plan.commands === blocks
            @test plan.directions isa CuArray{T}
            @test plan.weights isa CuArray{T}
            @test size(plan.directions) == (53, rank)
            fit = C.process(plan, read!)
            @test Array(fit * CuArray(x)) ≈ expected rtol=(T === Float32 ? 1e-3 : 1e-10)
        end
    end

    # The cutoff hits the second pair and a rank cap of one splits the first.
    grid = hcat(T.(0:63) ./ 64, zeros(T, 64))
    spec = P.SpatialSinusoidalSpecification(grid, T[1 0; 2 0])
    probe = P.SpatialSinusoidalPushPull(T[1, 1, 0.5, 0.5]; normalization=:none,
        minimum_sampled_peak=1e-6)
    blocks = C.prepare(P.ProbeBlocks(probe), C.KernelExecution(spec, CUDA.CUDABackend()))
    args = (CUDA.zeros(T, 3, 64), nothing, blocks)
    for (rtol, max_rank) in ((T(0.5), 4), (T(0.1), 1))
        fit = R.StreamedCorrection(; rtol, max_rank)
        @test C.prepare(fit, args; block_rows=7).commands isa CuArray
    end
end

end
