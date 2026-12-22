module SpatialPanelTests

using LinearAlgebra, Test
import KernelAbstractions
import AdaptiveOpticsCalibration as C
const P = C.ProbeBases
const R = C.Reconstructors

@testset "Spatial command panels $T" for T in (Float32, Float64)
    positions = T[mod(i * sqrt(j + 1), 1) for i in 1:53, j in 1:2]
    frequencies = T[1 0; 2 1; 1 2]
    method = R.StreamedCorrection(rtol=T(1e-3), max_rank=6)
    base = T[sin(i * j) for i in 1:7, j in 1:53]
    S = T(0.1) .* base
    truth = T[cos(i * j) for i in 1:7, j in 1:53]
    held = T[sin(i + j) for i in 1:53, j in 1:3]
    for (freq, amplitudes, rank) in ((frequencies, ones(T, 6), 6),
            (frequencies[[1,2,2], :], ones(T, 6), 4),
            (frequencies, T[1, 1, 1, 1, 0.002, 0.0005], 5))
        spec = P.SpatialSinusoidalSpecification(positions, freq)
        probe = P.SpatialSinusoidalPushPull(amplitudes; normalization=:none,
            minimum_sampled_peak=1e-6)
        blocks = C.prepare(P.ProbeBlocks(probe), spec)
        X = copy(C.prepare(probe, spec).modal_plan.positive_commands')
        kernel = C.prepare(P.ProbeBlocks(probe), C.KernelExecution(spec, KernelAbstractions.CPU()))
        panel = C.prepare(method, (base, S, kernel); block_rows=8)
        @test panel.commands === kernel
        @test size(panel.directions) == (53, rank)
        @test X * panel.weights' ≈ panel.directions rtol=(T === Float32 ? 1e-3 : 1e-10)
        Y = truth * X
        batch = C.process(C.prepare(R.EmpiricalCorrection(rtol=T(1e-3)), (base, S)), (X,Y))
        @test size(batch.left, 2) == rank
        for width in (1, 8, 17)
            plan = C.prepare(method, (base, S, blocks); block_rows=width)
            @test plan.commands === blocks
            @test size(plan.directions) == (53, rank)
            @test size(plan.weights) == (rank, 6)
            visits = Int[]
            function read!(out, j, sign)
                push!(visits, sign*j)
                out .= sign .* view(Y, :, j)
            end
            @test_throws InterruptException C.process(plan,
                (out, j, sign) -> sign == -1 ? throw(InterruptException()) : fill!(out, 0))
            for scale in (1, -1)
                Y .*= T(scale)
                empty!(visits)
                fit = C.process(plan, read!)
                @test visits == [k for j in 1:6 for k in (j,-j)]
                ref = C.process(C.prepare(R.EmpiricalCorrection(rtol=T(1e-3)), (base,S)), (X,Y))
                for x in eachcol(held)
                    @test fit * x ≈ ref * x rtol=(T === Float32 ? 0.001 : 1e-10)
                end
            end
            Y .*= -one(T)
        end
        for width in (-1, 53)
            @test_throws ArgumentError C.prepare(method, (base,S,blocks); block_rows=width)
        end
        @test C.prepare(method, (base,S,blocks); block_rows=0).commands == X
    end
    # Uniform sampling makes the two pairs orthogonal. Do not split a tie
    # or change a rank decision at the strict cutoff.
    spec = P.SpatialSinusoidalSpecification(hcat(T.(0:63) ./ 64, zeros(T,64)), T[1 0; 2 0])
    probe = P.SpatialSinusoidalPushPull(T[1,1,0.5,0.5]; normalization=:none,
        minimum_sampled_peak=1e-6)
    blocks = C.prepare(P.ProbeBlocks(probe), spec)
    args = (zeros(T, 3, 64), nothing, blocks)
    for (rtol, max_rank) in ((T(0.5), 4), (T(0.1), 1))
        fit = R.StreamedCorrection(; rtol, max_rank)
        @test C.prepare(fit, args; block_rows=7).commands isa Matrix
    end
    fit = R.StreamedCorrection(rtol=T(0.1), max_rank=2)
    @test C.prepare(fit, args).commands isa Matrix
    @test C.prepare(fit, args; block_rows=7).commands === blocks
    if T === Float32
        large = P.SpatialSinusoidalPushPull(fill(1f38, 2); normalization=:none,
            minimum_sampled_peak=1e-6)
        one_pair = P.SpatialSinusoidalSpecification(spec.actuator_positions, T[1 0])
        extreme = C.prepare(P.ProbeBlocks(large), one_pair)
        for width in (0, 7)
            @test_throws ArgumentError C.prepare(fit, (args[1], nothing, extreme);
                block_rows=width)
        end
    end
end

end
