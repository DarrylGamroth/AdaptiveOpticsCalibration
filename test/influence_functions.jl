module InfluenceFunctionTests

using Test, LinearAlgebra, SparseArrays
import AdaptiveOpticsCalibration as AOC
using AdaptiveOpticsCalibration.InfluenceFunctions

@testset "align signed registered pokes and account for coverage" begin
    kernel = [0.1 0.4 -0.1; 0.5 1.0 0.3; 0.0 0.2 0.1]
    maps = hcat(vec(2kernel .+ 3), vec(-4kernel .- 1))
    support = trues(3, 3)
    support[1, 3] = false
    maps[7, :] .= NaN
    centers = fill(2.0, 2, 2)
    plan = AOC.prepare(EmpiricalTemplate(1), (centers, support))
    @test AOC.supports_inplace(plan)
    centers .= NaN
    inputs = (maps, [2.0, -4.0], [3.0, -1.0])
    result = AOC.process(plan, inputs)
    @test result.kernel ≈ kernel .* support
    @test result.weight == 2 .* support
    fill!(result.kernel, NaN)
    fill!(result.weight, NaN)
    @test AOC.process!(result, plan, inputs) === result
    @test result.kernel ≈ kernel .* support
    @test result.weight == 2 .* support
    @test_throws ArgumentError AOC.process!(merge(result, (; weight=result.kernel)), plan, inputs)
    @test result == AOC.process(plan, inputs)
    @test AOC.process!(result, nothing, plan, inputs) === result
    @test_throws ArgumentError AOC.process(plan, (maps, [1, 0], zeros(2)))
    @test_throws DimensionMismatch AOC.process(plan, (maps, [1], zeros(2)))
    @test_throws ArgumentError AOC.process(plan, (zeros(9, 2), ones(2), zeros(2)))
    @test_throws ArgumentError EmpiricalTemplate(typemax(Int))
    @test_throws ArgumentError AOC.prepare(EmpiricalTemplate(1), (centers, support))

    # A half-pixel row shift averages neighboring samples at the center,
    # with the first row covered by just half a sample.
    half = AOC.prepare(EmpiricalTemplate(1), (reshape([1.5, 1], 2, 1), trues(2, 1)))
    stack = AOC.process(half, (reshape([2, 6], 2, 1), [1], [0]))
    @test stack.kernel[:, 2] == [0.5, 1.0, 1.5]
    @test stack.weight[:, 2] == [0.5, 1.0, 0.5]
end

@testset "local mixing, optional piston and residuals outside the footprint" begin
    B = [1 0 0; 0 1 0; 2 -1 1; 0 0 1; 0 0 0; 0 0 0; 1 1 0]
    C = [2.0 0 0 0; -0.75 3 0 0; 0 0 -4 0]
    mask = [true, true, true, true, true, true, false]
    for piston in (false, true), basis in (B, sparse(B))
        pattern = sparse(C .!= 0)
        plan = AOC.prepare(LocalCoupling(; rtol=1e-10, fit_piston=piston),
            (basis, pattern, mask))
        @test AOC.supports_inplace(plan)
        fill!(nonzeros(pattern), false)
        H = B * C
        piston && (H .+= [3 -1 2 0])
        H[5, :] .+= 0.25
        H[6, :] .-= 0.25
        H[7, :] .= NaN
        result = AOC.process(plan, H)
        @test result.coupling ≈ C
        @test result.rank == [2, 1, 1, 0]
        @test result.piston ≈ (piston ? [3, -1, 2, 0] : zeros(4))
        @test result.residual_norm ≈ fill(sqrt(2)/4, 4)
        @test !Base.mightalias(rowvals(result.coupling), rowvals(plan.pattern))
        H[6, 1] += 0.7
        fill!(nonzeros(result.coupling), NaN)
        fill!(result.piston, NaN)
        workspace = fill(NaN, 7)
        @test AOC.process!(result, workspace, plan, H) === result
        design = Float64.(B[mask, 1:2])
        piston && (design = hcat(design, ones(count(mask))))
        direct = design \ H[mask, 1]
        @test result.coupling[1:2, 1] ≈ direct[1:2]
        @test result.piston[1] ≈ (piston ? direct[3] : 0)
        @test result.residual_norm[1] ≈ norm(H[mask, 1] - design * direct)
        @test AOC.process(plan, H) == result
        @test AOC.process!(result, plan, H) === result
        @test_throws ArgumentError AOC.process!(merge(result, (; piston=result.residual_norm)), plan, H)
        @test_throws DimensionMismatch AOC.process!(result, zeros(3), plan, H)
        @test_throws DimensionMismatch AOC.process(plan, H[:, 1:2])
        @test result == AOC.process(plan, H)
        H[2, 3] = Inf
        @test_throws ArgumentError AOC.process(plan, H)
    end
    pattern = sparse(trues(2, 1))
    method = LocalCoupling(; rtol=1e-8)
    degenerate = AOC.prepare(method, ([1 1; 0 0], pattern, trues(2)))
    fit = AOC.process(degenerate, [4; 0;;])
    @test fit.rank == [1]
    @test Matrix(fit.coupling) ≈ fill(2.0, 2, 1)
    unseen = AOC.prepare(method, ([1 1; 0 0], pattern, [false, true]))
    @test_throws ArgumentError AOC.process(unseen, ones(2, 1))
    @test_throws ArgumentError AOC.prepare(method, (ones(2, 2), pattern, falses(2)))
    @test_throws ArgumentError LocalCoupling(; rtol=NaN)
    @test_throws ArgumentError AOC.prepare(method, (fill(NaN, 2, 2), pattern, trues(2)))
    # With full row coverage and no aggregate row, the constant component
    # must be removed before rank selection.
    centered = AOC.prepare(LocalCoupling(; rtol=1e-7, fit_piston=true),
        (Float32[1 1; 2 1; 3 1], pattern, trues(3)))
    solution = AOC.process(centered, [7.0; 5.0; 3.0;;])
    @test solution.rank == [1]
    @test Matrix(solution.coupling) ≈ [-2.0; 0.0;;]
    @test solution.piston ≈ [9.0]
    # Alias through a distinct array wrapper around the scratch.
    scratch = [7.0, 5.0, 3.0]
    @test_throws ArgumentError AOC.process!(solution, scratch, centered, reshape(scratch, 3, 1))
    @test scratch == [7.0, 5.0, 3.0]
end

end
