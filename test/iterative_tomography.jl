module IterativeTomographyTests

using AdaptiveOpticsCalibration
using AdaptiveOpticsCalibration.Tomography
import AdaptiveOpticsCalibration as C
import KernelAbstractions as KA
using LinearAlgebra, SparseArrays, Test

function exercise(device=Array, backend=nothing)
    target(s) = isnothing(backend) ? s : KernelExecution(s, backend; workgroup_size=64)
    @testset "Matrix-free covariance and tomography $T" for T in (Float32, Float64)
        guide = reshape(Complex{T}[0, 1, 1im, 2, 0.3im, 1, 0.5im, 2+1im], 2, 2, 2)
        fit = reshape(Complex{T}[0, 1, 2, 1im, 3im, 2im, 1, 0.2, 0.4, 0.3im, 0.5, 3], 3, 2, 2)
        layers = T[0.25, 0.75]
        a = VonKarmanAutoCovarianceSpecification(guide, T(0.3), T(15), layers)
        c = VonKarmanCrossCovarianceSpecification(guide, fit, T(0.3), T(15), layers)
        Cxx = process(prepare(VonKarmanAutoCovariance(), a), nothing).Cxx
        Cox = process(prepare(VonKarmanCrossCovariance(), c), nothing).Cox
        tol = T === Float32 ? 2f-5 : 2e-7
        if !isnothing(backend)
            # Three lanes share four columns, so one lane must reduce two pairs.
            narrow = prepare(VonKarmanAction(), KernelExecution(c, backend; workgroup_size=3))
            probe = T[1, 2, -1, 3]
            @test Array(process(narrow, device(probe))) ≈ reshape(Cox, 6, 4) * probe rtol=tol
        end
        for (spec, matrix) in ((a, Cxx), (c, reshape(Cox, 6, 4)))
            plan = prepare(VonKarmanAction(), target(spec))
            x = T[1, -2, 3, 0.5]
            y = T.(1:size(matrix, 1))
            dx, dy = device(x), device(y)
            @test C.supports_inplace(plan)
            @test size(plan) == size(matrix)
            @test size(plan') == reverse(size(matrix))
            @test eltype(plan) == T
            out = C.allocate_result(plan)
            scratch = C.allocate_workspace(plan)
            fill!(out, T(NaN))
            fill!(scratch, T(NaN))
            @test process!(out, scratch, plan, dx) === out
            @test out isa typeof(dx)
            @test Array(out) ≈ matrix * x rtol=tol
            @test Array(mul!(out, plan, dx)) ≈ matrix * x rtol=tol
            adj = process(plan', dy)
            @test Array(adj) ≈ matrix' * y rtol=tol
            @test dot(Array(out), y) ≈ dot(x, Array(adj)) rtol=tol
            old = Array(out)
            @test_throws ArgumentError process!(out, out, plan, dx)
            @test_throws ArgumentError process!(out, plan, device(fill(T(NaN), 4)))
            @test_throws DimensionMismatch process!(out, plan, device(ones(T, 3)))
            @test Array(out) == old
        end

        # A gap and unequal dimensions expose wraparound and axis swaps.
        mask = Bool[1 1 0; 1 0 1]
        points = findall(mask)
        coords = Complex{T}[(i[1] + 2im*i[2]) * (1 - 0.1*l) + s*(0.3 + 0.6im)
            for i in points, s in 1:2, l in 1:2]
        spec = VonKarmanCrossCovarianceSpecification(coords, fit, T(0.3), T(15), layers)
        auto = VonKarmanAutoCovarianceSpecification(coords, T(0.3), T(15), layers)
        matrix = process(prepare(VonKarmanAutoCovariance(), auto), nothing).Cxx
        Pgrid = T[1 -1 0 0 0 0 0 0; 0 0 0 0 0 1 0 -1; 0 1 0 0 0 0 0 1]
        function gridspec(cov)
            VonKarmanTomographySpecification(cov, Pgrid, T[3,4,2];
                fit_weights=T[0.6,0.4])
        end
        opts = (; rtol=T === Float32 ? 5f-5 : 1e-10, max_iterations=24)
        grid_method = VonKarmanTomography(; opts..., grid_mask=mask, preconditioner_block=2)
        grid = prepare(grid_method, target(gridspec(spec)))
        ref = prepare(VonKarmanTomography(; opts...), gridspec(spec))
        system_grid = Pgrid * matrix * Pgrid' + Diagonal(T[3,4,2])
        probe_block = T[1,2,-1]
        expected_block = vcat(system_grid[1:2,1:2] \ probe_block[1:2], -1/system_grid[3,3])
        @test Array(grid.block_inverse * device(probe_block)) ≈ expected_block rtol=tol
        @test_throws ArgumentError VonKarmanTomography(; opts..., preconditioner_block=0)
        wgrid = C.allocate_workspace(grid)
        probe = T[1, 2, 3, 4, -1, 0, 3, -2]
        Tomography._fft_covariance!(wgrid.correlated, grid.spectrum, wgrid.fft, device(probe))
        @test Array(wgrid.correlated) ≈ matrix * probe rtol=tol
        @test Array(wgrid.correlated) ≈ [378.54241344922224, 381.43137875638985,
            490.12294407964015, 420.3895296319142, 422.1696854795735, 401.53354172100666,
            498.28120397985157, 327.66067587799796] rtol=tol
        slopes = T[0.2, 0.3, -0.1]
        shifted = coords .+ Complex{T}(0.2, -0.3)
        fc = VonKarmanCrossCovarianceSpecification(coords, shifted, T(0.3), T(15), layers)
        reference = prepare(VonKarmanTomography(; opts...), gridspec(fc))
        @test process(reference, slopes).estimate ≈
            T[0.18035105052818, 0.06986524339612, 0.08525956793068, -0.12376933429562] rtol=10tol
        for fit_action in (:fft, :fused)
            method = VonKarmanTomography(; opts..., grid_mask=mask, fit_action)
            bounded = prepare(method, target(gridspec(fc)))
            w = C.allocate_workspace(bounded)
            @test isempty(w.cross)
            result = C.allocate_result(bounded)
            for input in (slopes, reverse(slopes), zeros(T, 3))
                @test process!(result, w, bounded, device(input)) === result
                @test result.relative_residual <= opts.rtol
                @test Array(result.estimate) ≈ process(reference, input).estimate rtol=10tol
            end
            @test_throws ArgumentError process!(result, merge(w, (; candidate=result.estimate)),
                bounded, device(slopes))
            @test process!(result, bounded, device(slopes)) === result
        end
        shifted[2,1,1] += 1
        incompatible = VonKarmanCrossCovarianceSpecification(coords, shifted, T(0.3), T(15), layers)
        @test_throws ArgumentError prepare(VonKarmanTomography(; opts..., grid_mask=mask,
            fit_action=:fft), target(gridspec(incompatible)))
        @test_throws ArgumentError VonKarmanTomography(; opts..., fit_action=:fft)
        @test_throws ArgumentError VonKarmanTomography(; opts..., fit_action=:invalid)
        sol = C.allocate_result(grid)
        process!(sol, wgrid, grid, device(slopes))
        @test sol.relative_residual <= opts.rtol
        @test Array(sol.estimate) ≈ process(ref, slopes).estimate rtol=10tol
        @test process!(sol, wgrid, grid, device(slopes)) === sol
        @test_throws ArgumentError VonKarmanTomography(; opts..., radial_samples=10, grid_mask=mask)
        invalid = copy(coords)
        invalid[3,2,1] += 0.25
        badgrid = VonKarmanCrossCovarianceSpecification(invalid, fit, T(0.3), T(15), layers)
        @test_throws ArgumentError prepare(grid_method, target(gridspec(badgrid)))
        P = T[1 -1 0 0; 0 1 -1 0; 0 0 0.5 1]
        variances = T[3, 4, 2]
        weights = T[0.6, 0.4]
        scale = T(0.25)
        noise = Diagonal(variances)
        system = P * Cxx * P' + noise
        mean_cross = weights[1] * Cox[1, :, :] + weights[2] * Cox[2, :, :]
        rhs = T[1, -2, 0.3]
        expected = scale * mean_cross * P' * (system \ rhs)
        rtol = T === Float32 ? 2f-5 : 1e-10
        if T === Float64
            # SPECULA InfinitePhaseScreen covariance and Modalrec, see MIGRATION.md.
            @test expected ≈ [0.03891713721712279, 0.04231033327102076,
                0.0011102049366570122] atol=2e-14
        end
        method = VonKarmanTomography(; rtol, max_iterations=16)
        for projection in (P, sparse(P))
            spec = VonKarmanTomographySpecification(c, projection, variances;
                fit_weights=weights, output_scale=scale)
            plan = prepare(method, target(spec))
            @test C.supports_inplace(plan)
            @test Array(plan.inverse_diagonal) ≈ inv.(diag(system)) rtol=tol
            @test plan.variance isa typeof(device(variances))
            @test !Base.mightalias(plan.variance, variances)
            b = device(rhs)
            result = process(plan, b)
            for count in (2, 1025)
                accelerated = prepare(VonKarmanTomography(; rtol, max_iterations=40,
                    radial_samples=count), target(spec))
                @test length(accelerated.table) == count + 1
                approx = process(accelerated, b)
                @test approx.relative_residual <= rtol
                @test Array(approx.estimate) ≈ expected rtol=(T === Float32 ? 2f-4 : 2e-6)
            end
            @test result.estimate isa typeof(b)
            @test 0 < result.iterations <= method.max_iterations
            @test result.relative_residual <= rtol
            error_bound = T === Float32 ? 2f-4 : 2e-6
            @test Array(result.estimate) ≈ expected rtol=error_bound
            w = C.allocate_workspace(plan)
            foreach(v -> fill!(v, T(NaN)), w)
            fill!(result.estimate, T(NaN))
            @test process!(result, w, plan, b) === result
            @test Array(result.estimate) ≈ expected rtol=error_bound
            @test norm(system * Array(w.solution) - rhs) / norm(rhs) <= error_bound
            saved = (Array(result.estimate), result.iterations, result.relative_residual)
            short = prepare(VonKarmanTomography(; rtol, max_iterations=1), target(spec))
            @test_throws ArgumentError process!(result, w, short, b)
            # Inject negative curvature on the last allowed approximate step.
            unsafe = prepare(VonKarmanTomography(; rtol, max_iterations=1,
                radial_samples=2), target(spec))
            fill!(view(unsafe.table, 2:3), T(-1e6))
            @test_throws ArgumentError process!(result, w, unsafe, b)
            @test_throws ArgumentError process!(result, w, plan, device(fill(T(Inf), 3)))
            @test_throws ArgumentError process!(result, w, plan, plan.variance)
            @test_throws ArgumentError process!(result, (; w..., residual=b), plan, b)
            @test_throws DimensionMismatch process!(result, plan, device(ones(T, 2)))
            @test_throws ArgumentError process!(result, plan, device(ones(Int, 3)))
            if device !== Array
                @test_throws ArgumentError process!(result, plan, rhs)
            end
            @test (Array(result.estimate), result.iterations, result.relative_residual) == saved
            @test process!(result, w, plan, device(zeros(T, 3))) === result
            @test iszero(result.iterations) && iszero(result.relative_residual)
            @test all(iszero, Array(result.estimate))
            @test Array(process!(result, plan, b).estimate) ≈ expected rtol=error_bound
        end
    end
end

function boundaries()
    @testset "Tomography limits and storage ownership" begin
        g = zeros(ComplexF64, 2, 1, 1)
        c = VonKarmanCrossCovarianceSpecification(g, g, 0.2, 25.0, [1.0])
        method = VonKarmanTomography(rtol=1e-9, max_iterations=5)
        P = [1.0 -1; 1 -1]
        v = [1.0, 2.0]
        build(; projection=P, noise=v, weights=[1.0], scale=1.0) = prepare(method,
            VonKarmanTomographySpecification(c, projection, noise;
                fit_weights=weights, output_scale=scale))
        @test_throws ArgumentError VonKarmanTomography(rtol=1.0, max_iterations=1)
        @test_throws ArgumentError VonKarmanTomography(rtol=1e-3, max_iterations=0)
        @test_throws ArgumentError build(noise=[1.0, 0.0])
        @test_throws ArgumentError build(weights=[0.5])
        @test_throws ArgumentError build(projection=fill(NaN, 2, 2))
        @test_throws ArgumentError build(scale=Inf)
        @test_throws DimensionMismatch build(projection=ones(2, 3))
        @test_throws DimensionMismatch build(weights=[0.5, 0.5])
        @test_throws DimensionMismatch build(noise=ones(3))
        # Even identity projection must not produce a stored phase covariance.
        n = 1024
        coordinates = reshape(ComplexF64.(1:n), n, 1, 1)
        large = VonKarmanCrossCovarianceSpecification(coordinates, coordinates,
            0.2, 25.0, [1.0])
        compact = prepare(method, VonKarmanTomographySpecification(large,
            spdiagm(ones(n)), ones(n); fit_weights=[1.0]))
        @test issparse(compact.projection)
        @test Base.summarysize((compact, C.allocate_workspace(compact))) < 256 * n

        plan = build()
        g[1] = NaN
        fill!(P, NaN)
        fill!(v, NaN)
        # Both rows annihilate the common phase. Jacobi is exact.
        result = process(plan, [2.0, -3.0])
        @test result.iterations == 1
        @test iszero(result.relative_residual)
        @test iszero(result.estimate)
    end
end

end
