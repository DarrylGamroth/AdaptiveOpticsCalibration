function test_accelerator_structured_interaction_matrices(backend, to_device, device_array_type)
    IM = AdaptiveOpticsCalibration.InteractionMatrices
    @testset "structured interaction matrices" begin
        specification = IM.ResponseSpecification(2)
        fixtures = (
            (
                IM.ZonalPushPull(Float32[0.5, 2, 1.5]),
                Float32[
                    10.5 -6.75
                    9.5 -7.25
                    14 -11
                    6 -3
                    8.5 -1
                    11.5 -13
                ],
                Float32[1 2 -1; 0.5 -2 4],
            ),
            (
                IM.HadamardPushPull(Float32[0.25, 2, 0.5]),
                Float32[
                    95.25 -22.875
                    104.75 -37.125
                    92.75 -21.125
                    107.25 -38.875
                    105.25 -36.875
                    94.75 -23.125
                    106.75 -39.125
                    93.25 -20.875
                ],
                Float32[1 -3 2; 0.5 4 -2],
            ),
        )
        for (method, host_responses, expected) in fixtures
            plan = prepare(
                method,
                KernelExecution(specification, backend; workgroup_size=64),
            )
            result = allocate_result(plan)
            workspace = allocate_workspace(plan)
            responses = to_device(host_responses)
            process!(result, workspace, plan, responses)
            @test result.matrix isa device_array_type
            @test Array(result.matrix) ≈ expected atol=2f-6
            @test plan.reciprocal_scales isa device_array_type
            @test workspace.invalid_first isa device_array_type
            @test workspace.invalid_second isa device_array_type

            fill!(result.matrix, 17f0)
            invalid_host = copy(host_responses)
            invalid_host[begin] = Float32(NaN)
            invalid_host[3, 1] = floatmax(Float32)
            invalid_host[4, 1] = -floatmax(Float32)
            invalid = to_device(invalid_host)
            @test process!(result, workspace, plan, invalid) === result
            @test result.status === IM.StructuredNonFiniteResponse
            @test Array(result.matrix) == fill(17f0, size(expected))
            @test process!(result.matrix, workspace, plan, invalid) ===
                IM.StructuredNonFiniteResponse
            @test process!(result, workspace, plan, responses) === result
            @test result.status === IM.StructuredValid
            @test Array(result.matrix) ≈ expected atol=2f-6
        end
        specification = IM.ResponseSpecification(1)
        for (method, samples) in (
            (IM.ZonalPushPull(Float32[2]), Float32[5, 1]),
            (IM.HadamardPushPull(Float32[2]), Float32[5, 1, 1, 5]),
        )
            plan = prepare(method, KernelExecution(specification, backend; workgroup_size=64))
            result = allocate_result(plan)
            workspace = allocate_workspace(plan)
            responses = to_device(reshape(samples, :, 1))
            process!(result, workspace, plan, responses)
            @test Array(result.matrix) == ones(Float32, 1, 1)
            @test length(workspace.invalid_first) == 1
            aliased = IM.InteractionMatrixProduct(reshape(plan.reciprocal_scales, 1, 1))
            @test_throws ArgumentError process!(aliased, workspace, plan, responses)
            @test aliased.status === IM.StructuredNotProcessed
            @test Array(plan.reciprocal_scales) == plan.plan.reciprocal_scales
            @test Array(process(plan, responses).matrix) == ones(Float32, 1, 1)
        end
    end
end


function test_accelerator_probe_bases(backend, to_device, device_array_type)
    PB = AdaptiveOpticsCalibration.ProbeBases
    @testset "probe command bases" begin
        fixtures = (
            (
                PB.ModalPushPull(Float32[0.5 -1 0; -0.25 0.5 2]),
                Float32[
                    0.5 -1 0
                    -0.5 1 -0.0
                    -0.25 0.5 2
                    0.25 -0.5 -2
                ],
            ),
            (PB.ZonalPushPull(Float32[1, 2]), Float32[1 0; -1 0; 0 2; 0 -2]),
            (
                PB.HadamardPushPull(Float32[1, 2, 3]),
                Float32[
                    1 2 3
                    -1 -2 -3
                    -1 2 -3
                    1 -2 3
                    1 -2 -3
                    -1 2 3
                    -1 -2 3
                    1 2 -3
                ],
            ),
        )
        for (method, expected) in fixtures
            plan = prepare(
                method,
                KernelExecution(nothing, backend; workgroup_size=64),
            )
            result = allocate_result(plan)
            process!(result, allocate_workspace(plan), plan, nothing)
            @test result.commands isa device_array_type
            @test Array(result.commands) == expected
        end
    end
end
