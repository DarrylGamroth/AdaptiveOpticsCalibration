"""
    SpectralGainSensing(; block_size, cached=Int[], method=GainSensing())

Prepare with (mask, modes, reference_frame) on one CPU or CUDA device.
The real sample-by-mode matrix or ModalSynthesis plan is borrowed read-only.
Cache real power spectra for selected one-based columns. Generate the other
columns in blocks. Inputs and products follow GainSensing. No resampling,
padding or basis normalization is performed.
"""
struct SpectralGainSensing{M} <: AbstractCalibrationMethod
    block_size::Int
    cached::Vector{Int}
    method::M
end

function SpectralGainSensing(; block_size::Integer, cached=Int[], method::GainSensing=GainSensing())
    block_size > 0 || throw(ArgumentError("nonpositive spectral block size"))
    return SpectralGainSensing(Int(block_size), collect(Int, cached), method)
end

import ..ModalBases: CompositionPlan
import ..Tomography: _storage_device

struct SpectralGainPlan{T,B,M,C,R,V,I} <: AbstractCalibrationPlan
    modes::B
    mask::M
    mask_fft::M
    reference::M
    cache::C
    sensitivities::R
    weak::V
    slots::I
    width::Int
    total::T
    normalized::T
    floor::T
end

_spectral_work(::AbstractMatrix) = nothing
_spectral_work(b::CompositionPlan) = allocate_workspace(b)
_spectral_mode!(out, ::Nothing, b::AbstractMatrix, x) = mul!(out, b, x)
_spectral_mode!(out, w::NamedTuple, b::CompositionPlan, x) = process!(out, w, b, x)
_spectral_refs(b) = (b,)
_spectral_refs(b::CompositionPlan) = isnothing(b.support) ? (b.inner, b.outer) :
    (b.inner, b.outer, b.support)

function allocate_workspace(p::SpectralGainPlan{T}) where {T}
    buffer = similar(p.mask)
    k = length(p.slots)
    v(n) = similar(p.mask, T, n)
    return (; buffer, fft=FFTW.plan_fft!(buffer), unit=v(k), column=v(length(buffer)),
        mode=_spectral_work(p.modes), block=similar(p.cache, length(buffer), p.width),
        re=v(length(buffer)), im=v(length(buffer)), part_re=v(p.width), part_im=v(p.width),
        sensitivities=similar(p.sensitivities), gains=v(k))
end

function allocate_result(p::SpectralGainPlan{T}) where {T}
    return GainSensingProduct(similar(p.mask, T, length(p.slots)), similar(p.sensitivities),
        similar(p.weak), GainSensingFluxDiagnostics(p.total, p.normalized, zero(T), zero(T)))
end

# All three Fourier products pair a transform with a conjugate. Input
# half-grid shifts cancel as phases. Output shifts are common permutations
# in the final contraction. The intermediate IR may therefore be unshifted.
function _spectrum!(w, side)
    mul!(w.buffer, w.fft, w.buffer)
    w.buffer ./= side
    return w.buffer
end

function _ir_spectrum!(w, p, frame, total)
    @. w.buffer = p.mask * (frame / total)
    _spectrum!(w, size(p.mask, 1))
    @. w.buffer = 2 * imag(conj(p.mask_fft) * w.buffer)
    return _spectrum!(w, size(p.mask, 1))
end

function _mode_power!(out, p, w, j)
    T = eltype(w.unit)
    fill!(w.unit, zero(T))
    view(w.unit, j:j) .= one(T)
    _spectral_mode!(w.column, w.mode, p.modes, w.unit)
    vec(w.buffer) .= w.column
    _spectrum!(w, size(p.mask, 1))
    out .= abs2.(vec(w.buffer))
end

function _contract_spectra!(out, p, w)
    @. w.buffer *= conj(p.reference)
    w.re .= real.(vec(w.buffer))
    w.im .= imag.(vec(w.buffer))
    for first in 1:p.width:length(p.slots)
        rows = first:min(first+p.width-1, length(p.slots))
        for (i, j) in enumerate(rows)
            dest = view(w.block, :, i)
            slot = p.slots[j]
            if iszero(slot)
                _mode_power!(dest, p, w, j)
            else
                copyto!(dest, view(p.cache, :, slot))
            end
        end
        cols = 1:length(rows)
        block = view(w.block, :, cols)
        mul!(view(w.part_re, cols), block', w.re)
        mul!(view(w.part_im, cols), block', w.im)
        view(out, rows) .= complex.(view(w.part_re, cols), view(w.part_im, cols))
    end
    all(isfinite, out) || throw(ArgumentError("nonfinite modal sensitivities"))
    return out
end

function _spectral_flux(frame)
    total = sum(frame)
    all(isfinite, frame) && isfinite(total) && total > 0 ||
        throw(ArgumentError("invalid frame flux"))
    normalized = sum(x -> x / total, frame)
    isfinite(normalized) || throw(ArgumentError("invalid normalized flux"))
    return total, normalized
end

function prepare(method::SpectralGainSensing, (mask, modes, frame)::Tuple{
        AbstractMatrix{Complex{T}},Union{AbstractMatrix{T},CompositionPlan{T}},AbstractMatrix{T}}) where {T}
    _gain_sensing_float_type(T)
    Base.require_one_based_indexing(mask, frame, _spectral_refs(modes)...)
    device = _storage_device(mask)
    _storage_device(frame) == device &&
        all(a -> _storage_device(similar(a, T, (0,))) == device, _spectral_refs(modes)) ||
        throw(ArgumentError("gain preparation device mismatch"))
    side = size(mask, 1)
    k = size(modes, 2)
    size(frame) == size(mask) == (side, side) && size(modes, 1) == length(frame) ||
        throw(DimensionMismatch("incompatible gain grid"))
    side > 0 && iseven(side) && k > 0 && all(isfinite, mask) ||
        throw(ArgumentError("expected finite even grid and nonempty modes"))
    allunique(method.cached) && all(i -> 1 <= i <= k, method.cached) ||
        throw(ArgumentError("invalid spectral cache indices"))
    slots = zeros(Int, k)
    slots[method.cached] .= eachindex(method.cached)
    total, normalized = _spectral_flux(frame)
    owned = copy(mask)
    p = SpectralGainPlan(modes, owned, similar(owned), similar(owned),
        similar(owned, T, length(mask), length(method.cached)), similar(owned, k),
        similar(owned, Bool, k), slots, min(k, method.block_size), total, normalized,
        _prepared_sensitivity_floor(method.method, T))
    w = allocate_workspace(p)
    copyto!(w.buffer, mask)
    copyto!(p.mask_fft, _spectrum!(w, side))
    for (i, j) in enumerate(method.cached)
        _mode_power!(view(p.cache, :, i), p, w, j)
    end
    copyto!(p.reference, _ir_spectrum!(w, p, frame, total))
    _contract_spectra!(p.sensitivities, p, w)
    p.weak .= abs.(p.sensitivities) .<= p.floor
    return p
end

function process!(out::GainSensingProduct{T}, w::NamedTuple, p::SpectralGainPlan{T},
                  input::GainSensingInputs{T}) where {T}
    frame = input.current_frame
    n = length(p.slots)
    results = (out.optical_gains, out.current_sensitivities, out.weak_mode_mask)
    Base.require_one_based_indexing(frame, results...)
    size(frame) == size(p.mask) && all(a -> length(a) == n, results) ||
        throw(DimensionMismatch("gain product dimensions"))
    scratch = (w.buffer, w.unit, w.column, w.block, w.re, w.im, w.part_re, w.part_im,
        w.sensitivities, w.gains, (isnothing(w.mode) ? () : values(w.mode))...)
    writes = (results..., scratch...)
    all(a -> _storage_device(a) == _storage_device(p.mask), (frame, writes...)) ||
        throw(ArgumentError("gain execution device mismatch"))
    size(w.block) == (length(frame), p.width) && size(w.buffer) == size(frame) &&
        length(w.unit) == n == length(w.gains) == length(w.sensitivities) &&
        length(w.column) == length(frame) == length(w.re) == length(w.im) &&
        length(w.part_re) == p.width == length(w.part_im) ||
        throw(DimensionMismatch("spectral gain scratch"))
    reads = (frame, p.mask, p.mask_fft, p.reference, p.cache, p.sensitivities, p.weak,
        _spectral_refs(p.modes)...)
    (_any_pair_alias(writes) || _any_cross_alias(writes, reads)) &&
        throw(ArgumentError("spectral gain storage overlaps"))
    total, normalized = _spectral_flux(frame)
    _ir_spectrum!(w, p, frame, total)
    _contract_spectra!(w.sensitivities, p, w)
    @. w.gains = ifelse(p.weak, one(T), real(w.sensitivities / p.sensitivities))
    all(isfinite, w.gains) || throw(ArgumentError("nonfinite gain"))
    copyto!(out.optical_gains, w.gains)
    copyto!(out.current_sensitivities, w.sensitivities)
    copyto!(out.weak_mode_mask, p.weak)
    out.diagnostics = GainSensingFluxDiagnostics(p.total, p.normalized, total, normalized)
    return out
end
