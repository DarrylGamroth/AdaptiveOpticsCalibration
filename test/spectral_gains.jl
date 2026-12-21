module SpectralGainTests

using Test
import AdaptiveOpticsCalibration as C
using AdaptiveOpticsCalibration.OpticalGains

function exercise(device)
    @testset "Real blocked gain spectra $T" for T in (Float32, Float64)
        mask = Complex{T}[cis(i/5 + j/7 + i*j/11) for i in 1:8, j in 1:8]
        modes = T[sin(i*j/11) + cos(i/7) for i in 1:64, j in 1:5]
        modes[:, 3] .= 0
        ref = T[1 + mod(i+j*j, 7) for i in 1:8, j in 1:8]
        input = T[1 + mod(i*i+j, 5) for i in 1:8, j in 1:8]
        spec = (device(mask), device(modes), device(ref))
        @test_throws ArgumentError SpectralGainSensing(; block_size=0)
        @test_throws ArgumentError C.prepare(SpectralGainSensing(; block_size=2, cached=[2,2]), spec)
        for cached in (Int[], [4,1], collect(1:5))
            method = GainSensing(T(1e-9))
            plan = C.prepare(SpectralGainSensing(; block_size=2, cached, method), spec)
            dense = C.prepare(method, GainSensingSpecification(mask, reshape(modes, 8, 8, 5), ref))
            @test eltype(plan.cache) === T
            @test size(plan.cache) == (64, length(cached))
            # The bounded path contracts in unshifted FFT order.
            centered = reshape(real.(dense.basis_products[:, cached]), 8, 8, length(cached))
            @test Array(plan.cache) ≈ reshape(circshift(centered, (4,4,0)), 64, length(cached)) rtol=300eps(T)
            w = C.allocate_workspace(plan)
            @test size(w.block) == (64, 2)
            out = C.allocate_result(plan)
            for image in (ref, input, reverse(input))
                expected = C.process(dense, GainSensingInputs(image))
                data = GainSensingInputs(device(image))
                @test C.process!(out, w, plan, data) === out
                @test Array(out.optical_gains) ≈ expected.optical_gains rtol=500eps(T)
                @test Array(out.current_sensitivities) ≈ expected.current_sensitivities rtol=500eps(T)
                @test Array(out.weak_mode_mask) == expected.weak_mode_mask
                @test Array(out.optical_gains)[3] == one(T)
                @test out.diagnostics.current_total_flux ≈ sum(image)
                @test out.diagnostics.normalized_current_total_flux ≈ one(T)
                @test C.process!(out, plan, data) === out
                @test Array(C.process(plan, data).optical_gains) ≈ Array(out.optical_gains)
            end
            before = Array(out.optical_gains)
            @test_throws ArgumentError C.process!(out, w, plan, GainSensingInputs(device(zeros(T,8,8))))
            @test_throws ArgumentError C.process!(out, merge(w, (; sensitivities=plan.sensitivities)),
                plan, GainSensingInputs(device(input)))
            @test Array(out.optical_gains) == before
            @test C.process!(out, w, plan, GainSensingInputs(device(input))) === out
        end
    end
end

end
