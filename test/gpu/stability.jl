function test_accelerator_interaction_matrix_stability(backend, to_device, device_array_type)
    DG = AdaptiveOpticsCalibration.Diagnostics
    @testset "interaction-matrix stability" begin
        first_window = to_device(Matrix{Float32}(I, 2, 2))
        second_window = to_device(2f0 .* Matrix{Float32}(I, 2, 2))
        input = DG.InteractionMatrixPair(first_window, second_window)
        method = DG.InteractionMatrixStability(0.1f0, 0.5f0, 0.5f0)
        plan = prepare(
            method,
            KernelExecution(input, backend; workgroup_size=64),
        )
        result = allocate_result(plan)
        workspace = allocate_workspace(plan)
        process!(result, workspace, plan, input)
        @test workspace.first_column_squares isa device_array_type
        @test result.status === DG.ExcessiveRelativeColumnDifference
        @test result.maximum_relative_column_difference ≈ 2f0 / 3f0 atol=2f-6
        @test result.relative_frobenius_difference ≈ 2f0 / 3f0 atol=2f-6
    end
end
