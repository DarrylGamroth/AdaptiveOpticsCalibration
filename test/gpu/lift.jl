struct AcceleratorLinearLiFTModel{T<:AbstractFloat,V<:AbstractVector{T},M<:AbstractMatrix{T}} <:
       AdaptiveOpticsCalibration.PhaseRetrieval.AbstractLiFTForwardModel{T}
    reference_rate::V
    jacobian::M
end

PR.coefficient_count(model::AcceleratorLinearLiFTModel) = size(model.jacobian, 2)
PR.observation_axes(model::AcceleratorLinearLiFTModel) = axes(model.reference_rate)
PR.allocate_model_workspace(::AcceleratorLinearLiFTModel) = nothing
PR.allocate_photon_rate(model::AcceleratorLinearLiFTModel) = similar(model.reference_rate)
function PR.predict_photon_rate!(out, model::AcceleratorLinearLiFTModel, ::Nothing, coefficients)
    mul!(out, model.jacobian, coefficients)
    out .+= model.reference_rate
    return out
end
function PR.analytic_photon_rate_jacobian!(
    jacobian,
    model::AcceleratorLinearLiFTModel,
    ::Nothing,
    coefficients,
    mode_indices,
)
    for column in axes(jacobian, 2)
        copyto!(
            @view(jacobian[:, column]),
            @view(model.jacobian[:, mode_indices[column]]),
        )
    end
    return jacobian
end

include("lift_fallback.jl")

function test_accelerator_lift(backend, to_device, device_array_type)
    test_accelerator_lift_fallback(backend, to_device, device_array_type)
    PR = AdaptiveOpticsCalibration.PhaseRetrieval
    @testset "LiFT phase retrieval" begin
        reference_rate = Float32[10, 12, 8, 15]
        jacobian = Float32[1 0; 0 1; 1 1; 2 -1]
        truth = Float32[0.1, -0.2]
        observation_rate = reference_rate + jacobian * truth
        model = AcceleratorLinearLiFTModel(
            to_device(reference_rate),
            to_device(jacobian),
        )
        for (domain, observation) in (
            (PR.LiFTPhotonRate(), observation_rate),
            (PR.LiFTExpectedCounts(0.5f0; quantum_efficiency=0.8f0),
                observation_rate .* 0.5f0 .* 0.8f0),
            (PR.LiFTNormalizedIntensity(20f0), observation_rate ./ 20f0),
        ), jacobian_method in (
            PR.LiFTAnalyticJacobian(),
            PR.LiFTNumericalJacobian(1f-3),
        )
            method = PR.LiFT(
                iterations=2,
                jacobian_method=jacobian_method,
                solve_mode=PR.LiFTSolveAuto(),
                weighting=PR.LiFTReadNoiseWeighting(),
                model_scaling=PR.LiFTPhysicalRatePreservation(),
                check_convergence=false,
            )
            specification = PR.LiFTSpecification(
                model,
                domain;
                read_noise_std=0.1f0,
            )
            plan = prepare(method, KernelExecution(
                specification,
                backend;
                workgroup_size=64,
            ))
            result = allocate_result(plan)
            workspace = allocate_workspace(plan)
            inputs = PR.LiFTInputs(to_device(observation))
            @test (@inferred process!(result, workspace, plan, inputs)) ===
                result
            @test result.coefficients isa device_array_type
            @test Array(result.coefficients) ≈ truth atol=4f-4
            @test !result.diagnostics.used_qr
            @test !result.diagnostics.used_fallback
            @test (@inferred process!(result, workspace, plan, inputs)) ===
                result
            @test Array(result.coefficients) ≈ truth atol=4f-4
            @test Array(inputs.observation) == observation
        end


        host_model = AcceleratorLinearLiFTModel(reference_rate, jacobian)
        for (host_weighting, device_weighting) in (
            (PR.LiFTReadNoiseWeighting(), PR.LiFTReadNoiseWeighting()),
            (PR.LiFTInitialModelWeighting(), PR.LiFTInitialModelWeighting()),
            (PR.LiFTIterativeModelWeighting(), PR.LiFTIterativeModelWeighting()),
            (
                PR.LiFTVarianceMapWeighting(fill(0.25f0, 4)),
                PR.LiFTVarianceMapWeighting(to_device(fill(0.25f0, 4))),
            ),
        )
            common = (
                iterations=2,
                solve_mode=PR.LiFTSolveNormalEquations(),
                model_scaling=PR.LiFTPhysicalRatePreservation(),
                check_convergence=false,
            )
            host_plan = prepare(
                PR.LiFT(; common..., weighting=host_weighting),
                PR.LiFTSpecification(
                    host_model,
                    PR.LiFTPhotonRate();
                    read_noise_std=0.1f0,
                ),
            )
            device_plan = prepare(
                PR.LiFT(; common..., weighting=device_weighting),
                KernelExecution(
                    PR.LiFTSpecification(
                        model,
                        PR.LiFTPhotonRate();
                        read_noise_std=0.1f0,
                    ),
                    backend;
                    workgroup_size=64,
                ),
            )
            expected = process(host_plan, PR.LiFTInputs(observation_rate))
            actual = process(
                device_plan,
                PR.LiFTInputs(to_device(observation_rate)),
            )
            @test Array(actual.coefficients) ≈ expected.coefficients atol=2f-5
            @test actual.diagnostics.iterations == expected.diagnostics.iterations
        end


        for scaling in (
            PR.LiFTTotalRateMatching(),
            PR.LiFTPeakRateMatching(),
            PR.LiFTPhysicalRatePreservation(),
        ), damping in (
            PR.LiFTDampingNone(),
            PR.LiFTLevenbergMarquardt(
                lambda0=1f-6,
                growth=10f0,
                condition_rtol=1f-3,
            ),
            PR.LiFTAdaptiveLevenbergMarquardt(
                lambda0=1f-6,
                growth=10f0,
                shrink=2f0,
                min_lambda=1f-10,
                condition_rtol=1f-3,
            ),
        )
            method = PR.LiFT(
                iterations=2,
                solve_mode=PR.LiFTSolveNormalEquations(),
                damping=damping,
                weighting=PR.LiFTReadNoiseWeighting(),
                model_scaling=scaling,
                check_convergence=false,
            )
            host_plan = prepare(method, PR.LiFTSpecification(
                host_model,
                PR.LiFTPhotonRate();
                read_noise_std=0.1f0,
            ))
            device_plan = prepare(method, KernelExecution(
                PR.LiFTSpecification(
                    model,
                    PR.LiFTPhotonRate();
                    read_noise_std=0.1f0,
                ),
                backend;
                workgroup_size=64,
            ))
            expected = process(host_plan, PR.LiFTInputs(observation_rate))
            actual = process(
                device_plan,
                PR.LiFTInputs(to_device(observation_rate)),
            )
            @test Array(actual.coefficients) ≈ expected.coefficients atol=3f-4
            @test actual.diagnostics.used_fallback ==
                expected.diagnostics.used_fallback
        end


        ordered_jacobian = Float32[
            1 0 2
            0 1 1
            2 1 0
            1 2 1
        ]
        ordered_reference = fill(20f0, 4)
        ordered_truth = Float32[0.5, 0.25, -0.75]
        ordered_observation = ordered_reference +
            ordered_jacobian * ordered_truth
        ordered_model = AcceleratorLinearLiFTModel(
            to_device(ordered_reference),
            to_device(ordered_jacobian),
        )
        ordered_plan = prepare(
            PR.LiFT(
                iterations=1,
                mode_indices=(3, 1),
                solve_mode=PR.LiFTSolveNormalEquations(),
                weighting=PR.LiFTReadNoiseWeighting(),
                model_scaling=PR.LiFTPhysicalRatePreservation(),
                check_convergence=false,
            ),
            KernelExecution(
                PR.LiFTSpecification(
                    ordered_model,
                    PR.LiFTPhotonRate();
                    read_noise_std=1f0,
                ),
                backend;
                workgroup_size=64,
            ),
        )
        ordered_result = process(
            ordered_plan,
            PR.LiFTInputs(
                to_device(ordered_observation);
                initial_coefficients=to_device(Float32[0, 0.25, 0]),
            ),
        )
        @test Array(ordered_result.coefficients) ≈
            ordered_truth[[3, 1]] atol=2f-5


        dependent_model = AcceleratorLinearLiFTModel(
            to_device(fill(10f0, 4)),
            to_device(Float32[1 1; 2 2; 3 3; 4 4]),
        )
        dependent_plan = prepare(
            PR.LiFT(
                iterations=1,
                solve_mode=PR.LiFTSolveNormalEquations(),
                weighting=PR.LiFTReadNoiseWeighting(),
                model_scaling=PR.LiFTPhysicalRatePreservation(),
                check_convergence=false,
            ),
            KernelExecution(
                PR.LiFTSpecification(
                    dependent_model,
                    PR.LiFTPhotonRate();
                    read_noise_std=1f0,
                ),
                backend;
                workgroup_size=64,
            ),
        )
        dependent_result = process(
            dependent_plan,
            PR.LiFTInputs(to_device(fill(11f0, 4))),
        )
        # The accelerator path executes the explicitly selected normal
        # equations directly. A positive diagonal load makes this
        # rank-deficient system solvable, so it must not report the CPU
        # Auto/QR-to-normal fallback diagnostic.
        @test !dependent_result.diagnostics.used_fallback
        @test all(isfinite, Array(dependent_result.coefficients))


        large_reference = ones(Float32, 2)
        large_jacobian = ones(Float32, 2, 1)
        large_observation = fill(1f20, 2)
        large_host_model = AcceleratorLinearLiFTModel(
            large_reference,
            large_jacobian,
        )
        large_device_model = AcceleratorLinearLiFTModel(
            to_device(large_reference),
            to_device(large_jacobian),
        )
        large_method = PR.LiFT(
            iterations=1,
            solve_mode=PR.LiFTSolveNormalEquations(),
            weighting=PR.LiFTReadNoiseWeighting(),
            model_scaling=PR.LiFTPhysicalRatePreservation(),
            check_convergence=false,
        )
        large_expected = process(
            prepare(
                large_method,
                PR.LiFTSpecification(
                    large_host_model,
                    PR.LiFTPhotonRate();
                    read_noise_std=1f0,
                ),
            ),
            PR.LiFTInputs(large_observation),
        )
        large_actual = process(
            prepare(
                large_method,
                KernelExecution(
                    PR.LiFTSpecification(
                        large_device_model,
                        PR.LiFTPhotonRate();
                        read_noise_std=1f0,
                    ),
                    backend,
                ),
            ),
            PR.LiFTInputs(to_device(large_observation)),
        )
        @test isfinite(large_actual.diagnostics.residual_norm)
        @test large_actual.diagnostics.residual_norm ≈
            large_expected.diagnostics.residual_norm rtol=2f-6
        @test Array(large_actual.coefficients) ≈
            large_expected.coefficients rtol=2f-6


        atomic_plan = prepare(
            PR.LiFT(
                iterations=1,
                solve_mode=PR.LiFTSolveNormalEquations(),
                model_scaling=PR.LiFTPhysicalRatePreservation(),
            ),
            KernelExecution(
                PR.LiFTSpecification(model, PR.LiFTPhotonRate()),
                backend;
                workgroup_size=64,
            ),
        )
        atomic_result = allocate_result(atomic_plan)
        fill!(atomic_result.coefficients, 7f0)
        invalid_observation = copy(observation_rate)
        invalid_observation[1] = Float32(NaN)
        @test_throws ArgumentError process!(
            atomic_result,
            allocate_workspace(atomic_plan),
            atomic_plan,
            PR.LiFTInputs(to_device(invalid_observation)),
        )
        @test Array(atomic_result.coefficients) == fill(7f0, 2)
        @test_throws ArgumentError process!(
            atomic_result,
            allocate_workspace(atomic_plan),
            atomic_plan,
            PR.LiFTInputs(observation_rate),
        )
        @test Array(atomic_result.coefficients) == fill(7f0, 2)
        atomic_workspace = allocate_workspace(atomic_plan)
        aliased_reduction_workspace = PR.LiFTKernelWorkspace(
            atomic_workspace.inverse,
            atomic_workspace.reduction_first,
            atomic_workspace.reduction_first,
            atomic_workspace.invalid_first,
            atomic_workspace.invalid_second,
            atomic_workspace.host_scalar,
            atomic_workspace.host_invalid,
        )
        @test_throws ArgumentError process!(
            atomic_result,
            aliased_reduction_workspace,
            atomic_plan,
            PR.LiFTInputs(to_device(observation_rate)),
        )
        device_host_scalar_workspace = PR.LiFTKernelWorkspace(
            atomic_workspace.inverse,
            atomic_workspace.reduction_first,
            atomic_workspace.reduction_second,
            atomic_workspace.invalid_first,
            atomic_workspace.invalid_second,
            to_device(zeros(Float32, 1)),
            atomic_workspace.host_invalid,
        )
        @test_throws ArgumentError process!(
            atomic_result,
            device_host_scalar_workspace,
            atomic_plan,
            PR.LiFTInputs(to_device(observation_rate)),
        )
        @test Array(atomic_result.coefficients) == fill(7f0, 2)
        invalid_variance = fill(0.25f0, 4)
        invalid_variance[2] = Float32(NaN)
        @test_throws ArgumentError prepare(
            PR.LiFT(weighting=PR.LiFTVarianceMapWeighting(
                to_device(invalid_variance),
            )),
            KernelExecution(
                PR.LiFTSpecification(model, PR.LiFTPhotonRate()),
                backend,
            ),
        )
        @test_throws ArgumentError prepare(
            PR.LiFT(solve_mode=PR.LiFTSolveQR()),
            KernelExecution(
                PR.LiFTSpecification(model, PR.LiFTPhotonRate()),
                backend,
            ),
        )
    end
end
