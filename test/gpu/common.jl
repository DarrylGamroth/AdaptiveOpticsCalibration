using TOML

const PR = AdaptiveOpticsCalibration.PhaseRetrieval

include("tomography.jl")
include("gain_sensing.jl")
include("probes.jl")
include("stability.jl")
include("lift.jl")
include("srt_cpu_inputs.jl")

const ACCELERATOR_TEST_DOMAINS = (
    "tomography", "gain", "structured", "probes", "stability", "lift",
)

function run_accelerator_tests(
    backend, to_device, device_array_type; phase_retrieval=false, domain=nothing,
)
    if domain === nothing
        test_srt_cpu_inputs(to_device)
        test_accelerator_tomography_covariance(backend, to_device, device_array_type)
        test_accelerator_covariance_reconstructor(backend, to_device, device_array_type)
        test_accelerator_gain_sensing_frozen(backend, to_device, device_array_type)
        test_accelerator_gain_sensing_parity(backend, to_device, device_array_type)
        test_accelerator_structured_interaction_matrices(backend, to_device, device_array_type)
        test_accelerator_probe_bases(backend, to_device, device_array_type)
        test_accelerator_interaction_matrix_stability(backend, to_device, device_array_type)
        phase_retrieval && test_accelerator_lift(backend, to_device, device_array_type)
        return nothing
    end
    domain in ACCELERATOR_TEST_DOMAINS || error(
        "Unknown accelerator test domain '$domain'. Choose one of: " *
        join(ACCELERATOR_TEST_DOMAINS, ", "))
    if domain == "tomography"
        test_accelerator_tomography_covariance(backend, to_device, device_array_type)
        test_accelerator_covariance_reconstructor(backend, to_device, device_array_type)
    elseif domain == "gain"
        test_accelerator_gain_sensing_frozen(backend, to_device, device_array_type)
        test_accelerator_gain_sensing_parity(backend, to_device, device_array_type)
    elseif domain == "structured"
        test_accelerator_structured_interaction_matrices(backend, to_device, device_array_type)
    elseif domain == "probes"
        test_accelerator_probe_bases(backend, to_device, device_array_type)
    elseif domain == "stability"
        test_accelerator_interaction_matrix_stability(backend, to_device, device_array_type)
    elseif domain == "lift" && phase_retrieval
        test_accelerator_lift(backend, to_device, device_array_type)
    end
    return nothing
end
