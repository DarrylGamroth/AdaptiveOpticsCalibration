# Chambouleyron et al. (2020, 2021), pyramid optical gains and focal-plane sensing. See docs/REFERENCES.md.
function _fftshift2d!(destination::Matrix, source::AbstractMatrix)
    side = size(destination, 1)
    half_side = div(side, 2)
    for column in 1:side
        source_column = mod1(column + half_side, side)
        for row in 1:side
            source_row = mod1(row + half_side, side)
            destination[row, column] = source[source_row, source_column]
        end
    end
    return destination
end

_execute_gain_sensing_fft_plan!(buffer, plan) = (mul!(buffer, plan, buffer); buffer)

function _centered_fft!(
        output::Matrix{Complex{T}},
        workspace::GainSensingWorkspace{T},
        input::AbstractMatrix
) where {T<:AbstractFloat}
    _fftshift2d!(workspace.buffer, input)
    mul!(workspace.buffer, workspace.fft_plan, workspace.buffer)
    _fftshift2d!(output, workspace.buffer)
    output ./= T(size(output, 1))
    return output
end

function _centered_ifft!(
        output::Matrix{Complex{T}},
        workspace::GainSensingWorkspace{T},
        input::AbstractMatrix
) where {T<:AbstractFloat}
    _fftshift2d!(workspace.buffer, input)
    mul!(workspace.buffer, workspace.ifft_plan, workspace.buffer)
    _fftshift2d!(output, workspace.buffer)
    output .*= T(size(output, 1))
    return output
end

function _normalize_frame!(
        destination::Matrix{T}, frame::AbstractMatrix{T}, total::T) where {T<:AbstractFloat}
    inverse_total = inv(total)
    @. destination = frame * inverse_total
    return destination
end

function _impulse_response!(
        output::Matrix{T},
        workspace::GainSensingWorkspace{T},
        mask::Matrix{Complex{T}},
        mask_fft::Matrix{Complex{T}},
        normalized_frame::AbstractMatrix{T}
) where {T<:AbstractFloat}
    @. workspace.forward = mask * normalized_frame
    _centered_fft!(workspace.inverse, workspace, workspace.forward)
    @. output = T(2) * imag(conj(mask_fft) * workspace.inverse)
    return output
end

function _sensitivity!(
        output::Vector{Complex{T}},
        workspace::GainSensingWorkspace{T},
        basis_products::Matrix{Complex{T}},
        first_ir::AbstractMatrix{T},
        second_ir::AbstractMatrix{T}
) where {T<:AbstractFloat}
    _centered_fft!(workspace.forward, workspace, first_ir)
    _centered_ifft!(workspace.inverse, workspace, second_ir)
    @. workspace.buffer = workspace.forward * workspace.inverse
    mul!(output, adjoint(basis_products), workspace.buffer_vector)
    return output
end
