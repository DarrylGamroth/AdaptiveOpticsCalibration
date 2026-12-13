function covariance_workspace_with(
    workspace;
    phase_covariance=workspace.phase_covariance,
    invalid_first=workspace.invalid_first,
    metric_first=workspace.metric_first,
    pivot=workspace.pivot,
)
    return typeof(workspace)(
        phase_covariance,
        workspace.measurement_noise_covariance,
        workspace.multiplication,
        workspace.system,
        workspace.factor,
        workspace.right_hand_side,
        workspace.solution,
        workspace.candidate,
        invalid_first,
        workspace.invalid_second,
        pivot,
        metric_first,
        workspace.metric_second,
        workspace.host_invalid,
        workspace.host_metric,
    )
end

function test_accelerator_tomography_covariance(backend, to_device, device_array_type)
    TM = AdaptiveOpticsCalibration.Tomography
    VK_EXT = Base.get_extension(AdaptiveOpticsCalibration,
        :AdaptiveOpticsCalibrationKernelAbstractionsExt)
    @testset "von Kármán covariance on accelerator" begin
        for T in (Float32, Float64)
            guide = reshape(Complex{T}[
                0, T(0.1), T(0.3), T(0.4),
                T(0.02), T(0.12), T(0.28), T(0.43),
            ], 2, 2, 2)
            fit = reshape(Complex{T}[
                T(0.01), T(0.08), T(0.15),
                T(0.25), T(0.31), T(0.38),
                T(0.03), T(0.11), T(0.18),
                T(0.27), T(0.32), T(0.4),
            ], 3, 2, 2)
            weights = T[T(0.3), T(0.7)]
            for (method, specification) in (
                (TM.VonKarmanAutoCovariance(),
                    TM.VonKarmanAutoCovarianceSpecification(
                        guide, T(0.16), T(25), weights)),
                (TM.VonKarmanCrossCovariance(),
                    TM.VonKarmanCrossCovarianceSpecification(
                        guide, fit, T(0.16), T(25), weights)),
            )
                reference = process(prepare(method, specification), nothing)
                plan = prepare(method,
                    KernelExecution(specification, backend; workgroup_size=64))
                result = @inferred allocate_result(plan)
                workspace = @inferred allocate_workspace(plan)
                @test plan.guide_coordinates isa device_array_type
                @test plan.fractional_cn2 isa device_array_type
                @test workspace.candidate isa device_array_type
                @test workspace.invalid_first isa device_array_type
                @test workspace.invalid_second isa device_array_type
                if method isa TM.VonKarmanCrossCovariance
                    @test plan.fit_coordinates isa device_array_type
                end
                @test (@inferred process!(result, workspace, plan, nothing)) === result
                actual = method isa TM.VonKarmanAutoCovariance ? result.Cxx : result.Cox
                expected = method isa TM.VonKarmanAutoCovariance ? reference.Cxx : reference.Cox
                @test actual isa device_array_type
                @test Array(actual) ≈ expected rtol=(T === Float32 ? 2f-4 : 2e-6)
                fill!(actual, T(-42))
                host_output = fill(T(-42), size(actual))
                host_result = method isa TM.VonKarmanAutoCovariance ?
                    TM.VonKarmanAutoCovarianceProduct(host_output) :
                    TM.VonKarmanCrossCovarianceProduct(host_output)
                @test_throws ArgumentError process!(host_result, workspace,
                    plan, nothing)
                @test host_output == fill(T(-42), size(actual))
                host_candidate = VK_EXT.VonKarmanKernelWorkspace(
                    zeros(T, size(workspace.candidate)), workspace.invalid_first,
                    workspace.invalid_second, workspace.host_invalid)
                @test_throws ArgumentError process!(result, host_candidate,
                    plan, nothing)
                @test Array(actual) == fill(T(-42), size(actual))
                other_precision = T === Float32 ? Float64 : Float32
                wrong_candidate = KernelAbstractions.allocate(backend,
                    other_precision, size(workspace.candidate))
                mixed_workspace = VK_EXT.VonKarmanKernelWorkspace(wrong_candidate,
                    workspace.invalid_first, workspace.invalid_second,
                    workspace.host_invalid)
                @test_throws ArgumentError process!(result, mixed_workspace,
                    plan, nothing)
                @test all(==(T(-42)), Array(actual))
                bad = T === Float32 ? T(3e38) : T(1e308)
                far_guide = fill(complex(bad, bad), size(guide))
                far_guide[2] = complex(-bad, -bad)
                copyto!(plan.guide_coordinates, far_guide)
                @test_throws ArgumentError process!(result, workspace, plan, nothing)
                @test all(==(T(-42)), Array(actual))
                copyto!(plan.guide_coordinates, to_device(guide))
                @test process!(result, workspace, plan, nothing) === result
                @test Array(actual) ≈ expected rtol=(T === Float32 ? 2f-4 : 2e-6)
            end
            bad_guide = to_device(guide)
            bad_weights = to_device(weights)
            @test_throws ArgumentError prepare(TM.VonKarmanAutoCovariance(),
                KernelExecution(TM.VonKarmanAutoCovarianceSpecification(
                    bad_guide, T(0.16), T(25), weights), backend))
            @test_throws ArgumentError prepare(TM.VonKarmanAutoCovariance(),
                KernelExecution(TM.VonKarmanAutoCovarianceSpecification(
                    guide, T(0.16), T(25), bad_weights), backend))
            @test_throws ArgumentError prepare(TM.VonKarmanCrossCovariance(),
                KernelExecution(TM.VonKarmanCrossCovarianceSpecification(
                    guide, to_device(fit), T(0.16), T(25), weights), backend))

            one_spec = TM.VonKarmanAutoCovarianceSpecification(
                fill(complex(zero(T), zero(T)), 1, 1, 1), T(0.16), T(25), T[1])
            one_plan = prepare(TM.VonKarmanAutoCovariance(),
                KernelExecution(one_spec, backend))
            one_workspace = allocate_workspace(one_plan)
            previous_weight = Array(one_plan.fractional_cn2)
            weight_result = TM.VonKarmanAutoCovarianceProduct(
                reshape(one_plan.fractional_cn2, 1, 1))
            @test_throws ArgumentError process!(weight_result, one_workspace,
                one_plan, nothing)
            @test Array(one_plan.fractional_cn2) == previous_weight
            candidate_alias = VK_EXT.VonKarmanKernelWorkspace(
                reshape(one_plan.fractional_cn2, 1, 1),
                one_workspace.invalid_first, one_workspace.invalid_second,
                one_workspace.host_invalid)
            one_result = allocate_result(one_plan)
            fill!(one_result.Cxx, T(-42))
            @test_throws ArgumentError process!(one_result, candidate_alias,
                one_plan, nothing)
            @test Array(one_plan.fractional_cn2) == previous_weight
            @test Array(one_result.Cxx) == fill(T(-42), 1, 1)
        end

        for T in (Float32, Float64)
            guide_weighted = reshape(Complex{T}[
                0, T(0.1), T(0.02), T(0.12),
            ], 2, 1, 2)
            weights = T[0, one(T) + T(1e-7)]
            specification = TM.VonKarmanAutoCovarianceSpecification(
                guide_weighted, T(0.16), T(25), weights)
            normalized = TM.VonKarmanAutoCovarianceSpecification(
                guide_weighted, T(0.16), T(25), T[0, 1])
            reference = process(prepare(TM.VonKarmanAutoCovariance(),
                specification), nothing).Cxx
            normalized_reference = process(prepare(TM.VonKarmanAutoCovariance(),
                normalized), nothing).Cxx
            device = process(prepare(TM.VonKarmanAutoCovariance(),
                KernelExecution(specification, backend)), nothing)
            @test Array(device.Cxx) ≈ reference rtol=(T === Float32 ? 2f-4 : 2e-6)
            @test reference != normalized_reference
        end

        # n=8 pupil sampling with two guide sources, four fit sources,
        # and two independent layers exercises the source-major layout.
        T = Float32
        guide_n8 = [complex(
            T(mod(sample - 1, 8) + 2 * (source - 1)) / T(80),
            T((sample - 1) ÷ 8 + layer - 1) / T(80),
        ) for sample in 1:64, source in 1:2, layer in 1:2]
        fit_n8 = [complex(
            T(mod(sample - 1, 8) + source - 1) / T(80),
            T((sample - 1) ÷ 8 + 2 * (layer - 1)) / T(80),
        ) for sample in 1:64, source in 1:4, layer in 1:2]
        for (method, specification) in (
            (TM.VonKarmanAutoCovariance(),
                TM.VonKarmanAutoCovarianceSpecification(
                    guide_n8, T(0.16), T(25), T[T(0.3), T(0.7)])),
            (TM.VonKarmanCrossCovariance(),
                TM.VonKarmanCrossCovarianceSpecification(
                    guide_n8, fit_n8, T(0.16), T(25), T[T(0.3), T(0.7)])),
        )
            reference = process(prepare(method, specification), nothing)
            device = process(prepare(method,
                KernelExecution(specification, backend; workgroup_size=64)), nothing)
            expected = method isa TM.VonKarmanAutoCovariance ? reference.Cxx : reference.Cox
            actual = method isa TM.VonKarmanAutoCovariance ? device.Cxx : device.Cox
            @test actual isa device_array_type
            @test Array(actual) ≈ expected rtol=2f-4
        end

        # Both approximation branch transitions are exercised by actual-device
        # separations, including the u ≥ 20 asymptotic tail.
        for T in (Float32, Float64)
            outer_scale_m = T(25)
            arguments = T[0, T(0.1), T(20), T(25)]
            branch_guide = reshape(complex.(arguments .* outer_scale_m ./ T(2π),
                zero(T)), 4, 1, 1)
            branch_spec = TM.VonKarmanAutoCovarianceSpecification(
                branch_guide, T(0.16), outer_scale_m, T[1])
            reference = process(prepare(TM.VonKarmanAutoCovariance(), branch_spec),
                nothing).Cxx
            result = process(prepare(TM.VonKarmanAutoCovariance(),
                KernelExecution(branch_spec, backend)), nothing)
            @test all(isapprox.(Array(result.Cxx), reference;
                rtol=(T === Float32 ? 2f-4 : 2e-6), atol=T(1e-12)))
        end
    end
end


function test_accelerator_covariance_reconstructor(backend, to_device, device_array_type)
    TM = AdaptiveOpticsCalibration.Tomography
    VK_EXT = Base.get_extension(AdaptiveOpticsCalibration,
        :AdaptiveOpticsCalibrationKernelAbstractionsExt)
    function covariance_alias_workspace(workspace, phase_covariance, ::Type{T}) where {T}
        noise_parent = KernelAbstractions.allocate(backend, T, 2, 3)
        multiplication_parent = KernelAbstractions.allocate(backend, T, 2, 3)
        system_parent = KernelAbstractions.allocate(backend, T, 2, 3)
        factor_parent = KernelAbstractions.allocate(backend, T, 2, 3)
        rhs_parent = KernelAbstractions.allocate(backend, T, 2, 3)
        solution_parent = KernelAbstractions.allocate(backend, T, 2, 3)
        candidate_parent = KernelAbstractions.allocate(backend, T, 2, 3)
        return VK_EXT.CovarianceReconstructorKernelWorkspace(
            phase_covariance,
            @view(noise_parent[:, 1:2]),
            @view(multiplication_parent[:, 1:2]),
            @view(system_parent[:, 1:2]),
            @view(factor_parent[:, 1:2]),
            @view(rhs_parent[:, 1:2]),
            @view(solution_parent[:, 1:2]),
            @view(candidate_parent[:, 1:2]),
            workspace.invalid_first,
            workspace.invalid_second,
            workspace.pivot,
            workspace.metric_first,
            workspace.metric_second,
            workspace.host_invalid,
            workspace.host_metric,
        )
    end
    @testset "covariance reconstructor on accelerator" begin
        for T in (Float32, Float64)
            tolerance = T === Float32 ? 3f-5 : 3e-12
            projection = T[1 0 -1; T(0.5) 2 1]
            phase_covariance = T[2 T(0.25) 0;
                                 T(0.25) T(1.5) T(0.1);
                                 0 T(0.1) 1]
            fit_phase_covariance = T[1 T(0.5) T(-0.25);
                                     T(-0.5) T(0.75) 2]
            measurement_noise_covariance = T[T(0.4) T(0.1);
                                             T(0.1) T(0.6)]
            host_input = TM.CovarianceReconstructorInputs(
                projection, phase_covariance, fit_phase_covariance,
                measurement_noise_covariance)
            specification = TM.CovarianceReconstructorSpecification(3, 2, 2, T)
            host_result = process(prepare(TM.CovarianceReconstructor(), specification),
                host_input)
            input = TM.CovarianceReconstructorInputs(
                to_device(projection), to_device(phase_covariance),
                to_device(fit_phase_covariance), to_device(measurement_noise_covariance))
            plan = prepare(TM.CovarianceReconstructor(),
                KernelExecution(specification, backend; workgroup_size=64))
            result = allocate_result(plan)
            workspace = allocate_workspace(plan)
            @test result.matrix isa device_array_type
            @test workspace.phase_covariance isa device_array_type
            @test workspace.measurement_noise_covariance isa device_array_type
            @test workspace.system isa device_array_type
            @test workspace.candidate isa device_array_type
            @test input.projection isa device_array_type
            @test @inferred(process!(result, workspace, plan, input)) === result
            @test Array(result.matrix) ≈ host_result.matrix rtol=tolerance atol=tolerance
            @test result.diagnostics.used_lu_fallback == host_result.diagnostics.used_lu_fallback
            @test result.diagnostics.system_matrix_norm ≈
                host_result.diagnostics.system_matrix_norm rtol=tolerance
            @test result.diagnostics.reconstructor_norm ≈
                host_result.diagnostics.reconstructor_norm rtol=tolerance

            for (phase_covariance_value, fit_phase_covariance_value) in (
                (T === Float32 ? T(1e20) : T(1e200), one(T)),
                (one(T), T === Float32 ? T(1e-30) : T(1e-200)),
            )
                extreme_specification = TM.CovarianceReconstructorSpecification(1, 1, 1, T)
                extreme_host = TM.CovarianceReconstructorInputs(
                    reshape(T[1], 1, 1), reshape(T[phase_covariance_value], 1, 1),
                    reshape(T[fit_phase_covariance_value], 1, 1), zeros(T, 1, 1))
                extreme = TM.CovarianceReconstructorInputs(
                    to_device(extreme_host.projection),
                    to_device(extreme_host.phase_covariance),
                    to_device(extreme_host.fit_phase_covariance),
                    to_device(extreme_host.measurement_noise_covariance))
                extreme_host_result = process(prepare(TM.CovarianceReconstructor(),
                    extreme_specification), extreme_host)
                extreme_result = process(prepare(TM.CovarianceReconstructor(),
                    KernelExecution(extreme_specification, backend; workgroup_size=64)), extreme)
                @test Array(extreme_result.matrix) ≈ extreme_host_result.matrix rtol=tolerance
                @test extreme_result.diagnostics.system_matrix_norm ≈
                    extreme_host_result.diagnostics.system_matrix_norm rtol=tolerance
                @test extreme_result.diagnostics.reconstructor_norm ≈
                    extreme_host_result.diagnostics.reconstructor_norm rtol=tolerance
            end

            malformed_result = allocate_result(plan)
            fill!(malformed_result.matrix, T(-42))
            malformed_result.diagnostics = TM.CovarianceReconstructorDiagnostics(false, T(5), T(7))
            bad_phase_workspace = covariance_workspace_with(workspace;
                phase_covariance=KernelAbstractions.allocate(backend, T, 1, 1))
            @test_throws DimensionMismatch process!(malformed_result, bad_phase_workspace,
                plan, input)
            bad_flag_workspace = covariance_workspace_with(workspace;
                invalid_first=KernelAbstractions.allocate(backend, UInt32, 1))
            @test_throws DimensionMismatch process!(malformed_result, bad_flag_workspace,
                plan, input)
            bad_metric_workspace = covariance_workspace_with(workspace;
                metric_first=KernelAbstractions.allocate(backend, T, 1))
            @test_throws DimensionMismatch process!(malformed_result, bad_metric_workspace,
                plan, input)
            bad_pivot_workspace = covariance_workspace_with(workspace;
                pivot=KernelAbstractions.allocate(backend, Cint, 1))
            @test_throws DimensionMismatch process!(malformed_result, bad_pivot_workspace,
                plan, input)
            @test Array(malformed_result.matrix) == fill(T(-42), 2, 2)
            @test malformed_result.diagnostics ==
                TM.CovarianceReconstructorDiagnostics(false, T(5), T(7))

            alias_specification = TM.CovarianceReconstructorSpecification(2, 2, 2, T)
            alias_plan = prepare(TM.CovarianceReconstructor(),
                KernelExecution(alias_specification, backend; workgroup_size=64))
            alias_workspace_base = allocate_workspace(alias_plan)
            alias_input = TM.CovarianceReconstructorInputs(
                to_device(Matrix{T}(I, 2, 2)), to_device(Matrix{T}(I, 2, 2)),
                to_device(Matrix{T}(I, 2, 2)), to_device(Matrix{T}(I, 2, 2)))
            for transpose_result in (false, true)
                storage = KernelAbstractions.allocate(backend, T, 2, 3)
                fill!(storage, one(T))
                shared_phase_covariance = @view(storage[:, 1:2])
                result_view = @view(storage[:, 2:3])
                result_matrix = transpose_result ? transpose(result_view) : result_view
                shared_result = TM.CovarianceReconstructorProduct(
                    result_matrix, TM.CovarianceReconstructorDiagnostics(false, T(5), T(7)))
                shared_workspace = covariance_alias_workspace(
                    alias_workspace_base, shared_phase_covariance, T)
                shared_before = Array(storage)
                shared_failure = try
                    process!(shared_result, shared_workspace, alias_plan, alias_input)
                    nothing
                catch error
                    error
                end
                @test shared_failure isa ArgumentError
                @test occursin("must not alias", sprint(showerror, shared_failure))
                @test Array(storage) == shared_before
                @test shared_result.diagnostics ==
                    TM.CovarianceReconstructorDiagnostics(false, T(5), T(7))
            end

            fallback_host = TM.CovarianceReconstructorInputs(
                Matrix{T}(I, 2, 2), T[1 0; 0 -2], T[2 -1], zeros(T, 2, 2))
            fallback = TM.CovarianceReconstructorInputs(
                to_device(fallback_host.projection),
                to_device(fallback_host.phase_covariance),
                to_device(fallback_host.fit_phase_covariance),
                to_device(fallback_host.measurement_noise_covariance))
            fallback_specification = TM.CovarianceReconstructorSpecification(2, 2, 1, T)
            fallback_plan = prepare(TM.CovarianceReconstructor(),
                KernelExecution(fallback_specification, backend; workgroup_size=64))
            fallback_result = process(fallback_plan, fallback)
            host_fallback = process(prepare(TM.CovarianceReconstructor(),
                fallback_specification), fallback_host)
            @test fallback_result.matrix isa device_array_type
            @test fallback_result.diagnostics.used_lu_fallback
            @test Array(fallback_result.matrix) ≈ host_fallback.matrix rtol=tolerance atol=tolerance

            preserved = allocate_result(fallback_plan)
            fill!(preserved.matrix, T(-42))
            preserved.diagnostics = TM.CovarianceReconstructorDiagnostics(false, T(5), T(7))
            singular_host = TM.CovarianceReconstructorInputs(
                Matrix{T}(I, 2, 2), zeros(T, 2, 2), T[1 -1], zeros(T, 2, 2))
            singular = TM.CovarianceReconstructorInputs(
                to_device(singular_host.projection), to_device(singular_host.phase_covariance),
                to_device(singular_host.fit_phase_covariance),
                to_device(singular_host.measurement_noise_covariance))
            @test_throws SingularException process!(preserved, allocate_workspace(fallback_plan),
                fallback_plan, singular)
            @test Array(preserved.matrix) == fill(T(-42), 1, 2)
            @test preserved.diagnostics == TM.CovarianceReconstructorDiagnostics(false, T(5), T(7))

            asymmetric_host = TM.CovarianceReconstructorInputs(
                Matrix{T}(I, 2, 2), T[2 0; 1 2], T[0 1], zeros(T, 2, 2))
            asymmetric = TM.CovarianceReconstructorInputs(
                to_device(asymmetric_host.projection), to_device(asymmetric_host.phase_covariance),
                to_device(asymmetric_host.fit_phase_covariance),
                to_device(asymmetric_host.measurement_noise_covariance))
            @test_throws ArgumentError process!(preserved, allocate_workspace(fallback_plan),
                fallback_plan, asymmetric)
            @test Array(preserved.matrix) == fill(T(-42), 1, 2)
            @test preserved.diagnostics == TM.CovarianceReconstructorDiagnostics(false, T(5), T(7))

            near_difference = sqrt(eps(T)) / T(4)
            nearly_symmetric_host = TM.CovarianceReconstructorInputs(
                Matrix{T}(I, 2, 2), T[2 near_difference; -near_difference 1],
                T[1 2], zeros(T, 2, 2))
            nearly_symmetric = TM.CovarianceReconstructorInputs(
                to_device(nearly_symmetric_host.projection),
                to_device(nearly_symmetric_host.phase_covariance),
                to_device(nearly_symmetric_host.fit_phase_covariance),
                to_device(nearly_symmetric_host.measurement_noise_covariance))
            near_result = process(fallback_plan, nearly_symmetric)
            host_near = process(prepare(TM.CovarianceReconstructor(),
                fallback_specification), nearly_symmetric_host)
            @test Array(near_result.matrix) ≈ host_near.matrix rtol=tolerance atol=tolerance
            @test near_result.diagnostics.used_lu_fallback ==
                host_near.diagnostics.used_lu_fallback

            invalid_projection = copy(projection)
            invalid_projection[1] = T(NaN)
            invalid = TM.CovarianceReconstructorInputs(
                to_device(invalid_projection), to_device(phase_covariance),
                to_device(fit_phase_covariance), to_device(measurement_noise_covariance))
            output = allocate_result(plan)
            fill!(output.matrix, T(-42))
            output.diagnostics = TM.CovarianceReconstructorDiagnostics(false, T(5), T(7))
            @test_throws ArgumentError process!(output, allocate_workspace(plan), plan, invalid)
            @test Array(output.matrix) == fill(T(-42), 2, 2)
            @test output.diagnostics == TM.CovarianceReconstructorDiagnostics(false, T(5), T(7))
        end
    end
end
