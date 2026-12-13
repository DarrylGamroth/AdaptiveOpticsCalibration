# Welch (1967) periodograms and Gendron and Léna (1994) modal gain optimization. See docs/REFERENCES.md.
function _periodogram_power!(power, mode, workspace, record)
    samples = workspace.samples
    spectrum = workspace.spectrum
    segment_samples = length(samples)
    sample_count = size(record, 1)
    segments = div(sample_count, segment_samples)
    origin = Float64(record[1, mode])
    mean_offset = 0.0
    for t in axes(record, 1)
        sample = Float64(record[t, mode]) - origin
        isfinite(sample) ||
            throw(ArgumentError("modal records must contain finite Float64 samples"))
        # Keep a small mean offset separate from the possibly large reference.
        mean_offset += (sample - mean_offset) / t
    end
    inverse_count = inv(segment_samples)
    inverse_segments = inv(segments)
    nyquist = iseven(segment_samples) ? length(spectrum) : 0
    for bin in eachindex(spectrum)
        power[bin, mode] = 0.0
    end
    for start in 0:segment_samples:(sample_count - 1)
        for t in eachindex(samples)
            centered = (Float64(record[start + t, mode]) - origin) - mean_offset
            samples[t] = centered * inverse_count
        end
        mul!(spectrum, workspace.fft_plan, samples)
        for bin in eachindex(spectrum)
            weight = bin == 1 || bin == nyquist ? inverse_segments : 2 * inverse_segments
            power[bin, mode] = muladd(weight, abs2(spectrum[bin]), power[bin, mode])
        end
    end
    return nothing
end
