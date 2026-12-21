# Run in a paired environment. Pass cuda for synchronized hardware measurements.
using LinearAlgebra, Statistics
import AdaptiveOpticsCalibration as C

function measure(label, build, apply, sync; details...)
    function sample(f)
        sync()
        return @elapsed begin
            f()
            sync()
        end
    end
    sample(build)
    sample(apply)
    setup_us = 1e6 * median(sample(build) for _ in 1:3)
    apply_us = 1e6 * median(sample(apply) for _ in 1:7)
    host_bytes = @allocated apply()
    sync()
    println((; label, setup_us, apply_us, host_bytes, details...))
end

function calibration(device, sync)
    F = C.FocalPlaneWavefrontControl
    n, m = 4096, 16
    z = fill(1.0 + 2im, n, 1)
    pair(u) = F.PairwiseProbeInputs(device(abs2.(z .+ u)), device(abs2.(z .- u)),
        device(fill(u, n, 1)), device(fill(-u, n, 1)))
    pairs = (pair(1.0 + 0im), pair(0.0 + 1im))
    build() = C.prepare(F.PairwiseProbing(), F.ProbeSpecification(n, m))
    p = build()
    input = F.ProbeStream(device(zeros(n))) do consume!
        for j in 1:m
            consume!(pairs[1 + j%2])
        end
    end
    out = C.allocate_result(p)
    solve() = C.process!(out, p, input)
    error = maximum(abs, solve().field .- vec(z))
    @assert error < 1e-12
    measure(:probe_stream, build, solve, sync; n, m, error, qr_bytes=n*(6*8+sizeof(Int)),
        batch_input_bytes=n*m*6*8)
    # Complete projected fit, including the trial products and decompositions.
    R = C.Reconstructors
    D = device([sin(i*j/27) for i in 1:1024, j in 1:32])
    x = device(cos.(collect(1.0:32)))
    data = D*x
    for block_size in (1, 8)
        trial = R.ProjectedTrial(D, device(ones(1024)), device(zeros(1024, 0)),
            device(Matrix{Float64}(I, 32, 32)); valid=device(fill(true, 1024)), block_size)
        fit = () -> C.prepare(R.ProjectedAction(rtol=1e-9), trial)
        plan = fit()
        dest, work = C.allocate_result(plan), C.allocate_workspace(plan)
        run = () -> C.process!(dest, work, plan, data)
        error = norm(run()-x)/norm(x)
        @assert error < 1e-9
        measure(:projected, fit, run, sync; block_size, error, trial_bytes=sizeof(D))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1)
    calibration(Array, () -> nothing)
    if ARGS == ["cuda"]
        import CUDA
        CUDA.allowscalar(false)
        calibration(CUDA.CuArray, CUDA.synchronize)
    end
end
