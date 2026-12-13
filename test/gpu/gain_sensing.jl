const GAIN_SENSING_FIXTURE = TOML.parsefile(joinpath(
    @__DIR__, "..", "fixtures", "aos_s6_gsc_cpu.toml"))

function gain_sensing_fixture_array(section, ::Type{T}) where {T<:AbstractFloat}
    return reshape(T.(section["values"]), Tuple(Int.(section["shape"])))
end

function gain_sensing_fixture_mask(::Type{T}) where {T<:AbstractFloat}
    real_part = gain_sensing_fixture_array(GAIN_SENSING_FIXTURE["mask"]["real"], T)
    imaginary_part = gain_sensing_fixture_array(GAIN_SENSING_FIXTURE["mask"]["imag"], T)
    return complex.(real_part, imaginary_part)
end

function gain_sensing_extended_inputs(::Type{T}) where {T<:AbstractFloat}
    side = 48
    mask = [complex(
        T(0.8) + T(0.02) * T(mod(13 * row + 7 * column +
            3 * row * column, 19)),
        T(0.05) + T(0.015) * T(mod(5 * row + 11 * column +
            row * column, 17)),
    ) for row in 1:side, column in 1:side]
    basis = Array{T}(undef, side, side, 3)
    for mode in 1:3, column in 1:side, row in 1:side
        basis[row, column, mode] = T(mod((row + 2 * mode) *
            (3 * column + 5 * mode), 23) - 11) / T(11)
    end
    reference = [T(20 + mod(7 * row + 11 * column +
        3 * row * column, 29)) for row in 1:side, column in 1:side]
    current = [reference[row, column] * (one(T) + T(0.1) *
        T(mod(17 * row + 5 * column + 2 * row * column, 31) - 15) /
        T(15)) for row in 1:side, column in 1:side]
    return mask, basis, reference, current
end

function test_accelerator_gain_sensing_frozen(backend, to_device, device_array_type)
    OG = AdaptiveOpticsCalibration.OpticalGains
    @testset "gain sensing on frozen AOS image" begin
        @test GAIN_SENSING_FIXTURE["schema"] ==
            "test.adaptive-optics-sim/gain-sensing-camera-cpu/1"
        for T in (Float32, Float64)
            mask = gain_sensing_fixture_mask(T)
            basis = gain_sensing_fixture_array(GAIN_SENSING_FIXTURE["basis"], T)
            reference = gain_sensing_fixture_array(
                GAIN_SENSING_FIXTURE["frames"]["reference"], T)
            current = gain_sensing_fixture_array(
                GAIN_SENSING_FIXTURE["frames"]["current"], T)
            specification = OG.GainSensingSpecification(mask, basis, reference)
            plan = prepare(
                OG.GainSensing(T(GAIN_SENSING_FIXTURE["sensitivity_floor"])),
                KernelExecution(specification, backend; workgroup_size=64),
            )
            product = allocate_result(plan)
            workspace = allocate_workspace(plan)
            input = OG.GainSensingInputs(to_device(current))
            @test (@inferred process!(product, workspace, plan, input)) === product
            @test product.optical_gains isa device_array_type
            @test product.current_sensitivities isa device_array_type
            @test product.weak_mode_mask isa device_array_type
            @test plan.mask isa device_array_type
            @test plan.basis_products isa device_array_type
            @test workspace.buffer isa device_array_type
            gain_tolerance = T === Float32 ? 2f-4 : 1e-9
            sensitivity_tolerance = T === Float32 ? 1f-7 : 1e-12
            expected_reference_ir = gain_sensing_fixture_array(
                GAIN_SENSING_FIXTURE["impulse_responses"]["reference"], T)
            @test Array(plan.reference_impulse_response) ≈
                expected_reference_ir atol=(T === Float32 ? 1f-7 : 1e-12)
            expected_reference_sensitivity =
                GAIN_SENSING_FIXTURE["sensitivities"]["reference"]
            @test Array(plan.reference_sensitivities) ≈ complex.(
                T.(expected_reference_sensitivity["real"]),
                T.(expected_reference_sensitivity["imag"]),
            ) atol=sensitivity_tolerance
            @test Array(product.optical_gains) ≈
                T.(GAIN_SENSING_FIXTURE["optical_gains"]) rtol=gain_tolerance
            expected_sensitivity = GAIN_SENSING_FIXTURE["sensitivities"]["current"]
            @test Array(product.current_sensitivities) ≈ complex.(
                T.(expected_sensitivity["real"]),
                T.(expected_sensitivity["imag"]),
            ) atol=sensitivity_tolerance
            @test Array(product.weak_mode_mask) ==
                Bool.(GAIN_SENSING_FIXTURE["weak_mode_mask"])
            @test product.diagnostics.current_total_flux ≈
                T(GAIN_SENSING_FIXTURE["frames"]["current"]["total_flux"]) rtol=gain_tolerance

            before = (copy(Array(product.optical_gains)),
                copy(Array(product.current_sensitivities)),
                copy(Array(product.weak_mode_mask)), product.diagnostics)
            @test_throws ArgumentError process!(product, workspace, plan,
                OG.GainSensingInputs(to_device(fill(T(NaN), size(current)))))
            @test_throws ArgumentError process!(product, workspace, plan,
                OG.GainSensingInputs(to_device(zeros(T, size(current)))))
            @test (Array(product.optical_gains),
                Array(product.current_sensitivities),
                Array(product.weak_mode_mask), product.diagnostics) == before

            offset_sensitivities = view(vec(plan.basis_products),
                2:(plan.mode_count + 1))
            aliased_product = OG.GainSensingProduct(product.optical_gains,
                offset_sensitivities, product.weak_mode_mask, product.diagnostics)
            basis_before = Array(plan.basis_products)
            @test_throws ArgumentError process!(aliased_product, workspace,
                plan, input)
            @test Array(plan.basis_products) == basis_before

            negative_gain_probe = zeros(T, size(current))
            negative_gain_probe[1, 1] = one(T)
            process!(product, workspace, plan,
                OG.GainSensingInputs(to_device(negative_gain_probe)))
            @test Array(product.optical_gains) ≈ T[-4.147768508503635,
                -9.572789888214944, 1] rtol=gain_tolerance
            @test Array(product.weak_mode_mask) == [false, false, true]
        end
    end
end


function test_accelerator_gain_sensing_parity(backend, to_device, device_array_type)
    OG = AdaptiveOpticsCalibration.OpticalGains
    @testset "gain sensing 48×48 CPU and device parity" begin
        for T in (Float32, Float64)
            mask, basis, reference, current = gain_sensing_extended_inputs(T)
            specification = OG.GainSensingSpecification(mask, basis, reference)
            method = OG.GainSensing(T(1e-9))
            cpu_plan = prepare(method, specification)
            @test !any(cpu_plan.weak_mode_mask)
            cpu_product = process(cpu_plan, OG.GainSensingInputs(current))
            gpu_plan = prepare(method,
                KernelExecution(specification, backend; workgroup_size=64))
            gpu_product = allocate_result(gpu_plan)
            gpu_workspace = allocate_workspace(gpu_plan)
            gpu_inputs = OG.GainSensingInputs(to_device(current))
            @test (@inferred process!(gpu_product, gpu_workspace,
                gpu_plan, gpu_inputs)) === gpu_product
            @test gpu_plan.basis_products isa device_array_type
            @test gpu_product.optical_gains isa device_array_type
            @test gpu_product.current_sensitivities isa device_array_type
            @test gpu_product.weak_mode_mask isa device_array_type
            rtol = T === Float32 ? 5f-3 : 2e-8
            ir_atol = T === Float32 ? 2f-6 : 1e-10
            sensitivity_atol = T === Float32 ? 1f-9 : 1e-13
            @test Array(gpu_plan.reference_impulse_response) ≈
                cpu_plan.reference_impulse_response rtol=rtol atol=ir_atol
            @test Array(gpu_plan.reference_sensitivities) ≈
                cpu_plan.reference_sensitivities rtol=rtol atol=sensitivity_atol
            @test Array(gpu_product.current_sensitivities) ≈
                cpu_product.current_sensitivities rtol=rtol atol=sensitivity_atol
            @test Array(gpu_product.optical_gains) ≈
                cpu_product.optical_gains rtol=rtol
            @test Array(gpu_product.weak_mode_mask) == cpu_product.weak_mode_mask
            @test gpu_product.diagnostics.current_total_flux ≈
                cpu_product.diagnostics.current_total_flux rtol=rtol
        end
    end
end
