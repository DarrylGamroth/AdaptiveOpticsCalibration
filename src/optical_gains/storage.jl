function _validate_gain_sensing_workspace(
        plan::GainSensingPlan{T},
        workspace::GainSensingWorkspace{T}
) where {T<:AbstractFloat}
    expected_matrix = (plan.side, plan.side)
    size(workspace.buffer) == expected_matrix || throw(DimensionMismatch(
        "gain-sensing FFT buffer has incompatible shape",
    ))
    length(workspace.buffer_vector) == plan.sample_count || throw(DimensionMismatch(
        "gain-sensing FFT buffer vector has incompatible length",
    ))
    pointer(workspace.buffer_vector) == pointer(workspace.buffer) || throw(ArgumentError(
        "gain-sensing FFT buffer vector must start at the FFT buffer",
    ))
    length(workspace.buffer_vector) == plan.sample_count || throw(DimensionMismatch(
        "gain-sensing FFT buffer vector has incompatible length",
    ))
    Base.mightalias(workspace.buffer_vector, workspace.buffer) || throw(ArgumentError(
        "gain-sensing FFT buffer vector must alias the FFT buffer",
    ))
    size(workspace.forward) == expected_matrix || throw(DimensionMismatch(
        "gain-sensing forward workspace has incompatible shape",
    ))
    size(workspace.inverse) == expected_matrix || throw(DimensionMismatch(
        "gain-sensing inverse workspace has incompatible shape",
    ))
    size(workspace.normalized_current_frame) == expected_matrix || throw(DimensionMismatch(
        "gain-sensing normalized-frame workspace has incompatible shape",
    ))
    size(workspace.current_impulse_response) == expected_matrix || throw(DimensionMismatch(
        "gain-sensing impulse-response workspace has incompatible shape",
    ))
    length(workspace.current_sensitivities) == plan.mode_count || throw(DimensionMismatch(
        "gain-sensing sensitivity workspace has incompatible length",
    ))
    length(workspace.candidate_gains) == plan.mode_count || throw(DimensionMismatch(
        "gain-sensing gain workspace has incompatible length",
    ))
    length(workspace.candidate_weak_mode_mask) == plan.mode_count ||
        throw(DimensionMismatch(
            "gain-sensing weak-mode workspace has incompatible length",
        ))
    return nothing
end

@inline function _gain_sensing_storage_parent(array::AbstractArray)
    owner = parent(array)
    return owner === array ? array : _gain_sensing_storage_parent(owner)
end

@inline _gain_sensing_storage_mightalias(first::AbstractArray,
    second::AbstractArray) = Base.mightalias(first, second)

@inline function _gain_sensing_mightalias(first::AbstractArray,
        second::AbstractArray)
    Base.mightalias(first, second) && return true
    return _gain_sensing_storage_mightalias(
        _gain_sensing_storage_parent(first),
        _gain_sensing_storage_parent(second))
end

@inline _require_gain_sensing_disjoint_one(
    ::AbstractArray, ::Tuple{}, ::AbstractString) = nothing

@inline function _require_gain_sensing_disjoint_one(
        array::AbstractArray,
        others::Tuple,
        message::AbstractString
)
    _gain_sensing_mightalias(array, first(others)) && throw(ArgumentError(message))
    _require_gain_sensing_disjoint_one(array, Base.tail(others), message)
    return nothing
end

@inline _require_gain_sensing_disjoint(::Tuple{}, ::Tuple, ::AbstractString) = nothing

@inline function _require_gain_sensing_disjoint(
        arrays::Tuple,
        others::Tuple,
        message::AbstractString
)
    _require_gain_sensing_disjoint_one(first(arrays), others, message)
    _require_gain_sensing_disjoint(Base.tail(arrays), others, message)
    return nothing
end

@inline _require_gain_sensing_pairwise_disjoint(::Tuple{}, ::AbstractString) = nothing

@inline function _require_gain_sensing_pairwise_disjoint(
        arrays::Tuple,
        message::AbstractString
)
    remaining = Base.tail(arrays)
    _require_gain_sensing_disjoint_one(first(arrays), remaining, message)
    _require_gain_sensing_pairwise_disjoint(remaining, message)
    return nothing
end

function _validate_gain_sensing_processing(
        product::GainSensingProduct{T},
        workspace::GainSensingWorkspace{T},
        plan::GainSensingPlan{T},
        inputs::GainSensingInputs{T}
) where {T<:AbstractFloat}
    frame = inputs.current_frame
    Base.require_one_based_indexing(
        product.optical_gains,
        product.current_sensitivities,
        product.weak_mode_mask,
        frame
    )
    _require_gain_sensing_cpu_storage("gain-sensing product gains", product.optical_gains)
    _require_gain_sensing_cpu_storage("gain-sensing product sensitivities",
        product.current_sensitivities)
    _require_gain_sensing_cpu_storage("gain-sensing product weak-mode mask",
        product.weak_mode_mask)
    _require_gain_sensing_cpu_storage("gain-sensing current_frame", frame)
    size(frame) == (plan.side, plan.side) || throw(DimensionMismatch(
        "gain-sensing current_frame must have shape $((plan.side, plan.side))",
    ))
    length(product.optical_gains) == plan.mode_count || throw(DimensionMismatch(
        "gain-sensing product gains have incompatible length",
    ))
    length(product.current_sensitivities) == plan.mode_count || throw(DimensionMismatch(
        "gain-sensing product sensitivities have incompatible length",
    ))
    length(product.weak_mode_mask) == plan.mode_count || throw(DimensionMismatch(
        "gain-sensing product weak-mode mask has incompatible length",
    ))
    _validate_gain_sensing_workspace(plan, workspace)
    product_arrays = (
        product.optical_gains, product.current_sensitivities,
        product.weak_mode_mask)
    workspace_arrays = (
        workspace.buffer, workspace.forward, workspace.inverse,
        workspace.normalized_current_frame, workspace.current_impulse_response,
        workspace.current_sensitivities, workspace.candidate_gains,
        workspace.candidate_weak_mode_mask)
    plan_arrays = (
        plan.mask, plan.mask_fft, plan.basis_products,
        plan.reference_impulse_response, plan.reference_sensitivities,
        plan.weak_mode_mask)
    _require_gain_sensing_pairwise_disjoint(product_arrays,
        "gain-sensing product arrays must not alias")
    _require_gain_sensing_pairwise_disjoint(workspace_arrays,
        "gain-sensing workspace arrays must not alias")
    _require_gain_sensing_disjoint(product_arrays, workspace_arrays,
        "gain-sensing product and workspace arrays must not alias")
    _require_gain_sensing_disjoint(product_arrays, plan_arrays,
        "gain-sensing product and plan arrays must not alias")
    _require_gain_sensing_disjoint(workspace_arrays, plan_arrays,
        "gain-sensing workspace and plan arrays must not alias")
    _require_gain_sensing_disjoint(product_arrays, (frame,),
        "gain-sensing product and current_frame must not alias")
    _require_gain_sensing_disjoint(workspace_arrays, (frame,),
        "gain-sensing workspace and current_frame must not alias")
    return nothing
end
