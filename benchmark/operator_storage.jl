# Run with the paired environment. Add cuda for the synchronized device run.
using LinearAlgebra
import AdaptiveOpticsCalibration as C
import KernelAbstractions as KA
const R = C.Reconstructors
const P = C.ProbeBases
const G = C.OpticalGains

function timed(f, sync, n)
    f()
    sync()
    times = zeros(n)
    for i in 1:n
        start = time_ns()
        f()
        sync()
        times[i] = (time_ns()-start)/1000
    end
    return sort!(times)[cld(n, 2)]
end

function report(label, build, apply, sync; error, bytes, scratch, extra...)
    @assert error < 1e-7
    setup_us = timed(build, sync, 3)
    apply_us = timed(apply, sync, 7)
    host_bytes = @allocated apply()
    sync()
    println((; label, setup_us, apply_us, error, bytes, scratch, host_bytes, extra...))
end

function benchmark(device, sync)
    println("Backend ", device)
    m, n, k = 256, 16, 8
    D = [cos(i*j/13) for i in 1:m, j in 1:n]
    V = [sin(i*j/7) for i in 1:n, j in 1:k]
    A, B, x = device(D), device(V), device(collect(1.0:k))
    modal() = C.prepare(C.ModalBases.ModalSynthesis(), (A, B))
    p = modal()
    w, y = C.allocate_workspace(p), C.allocate_result(p)
    dense() = A * B
    Z = dense()
    ref = Z * x
    synth() = C.process!(y, w, p, x)
    error = norm(synth() - ref) / norm(ref)
    report(:modal, modal, synth, sync; error, bytes=sizeof(B), scratch=sum(sizeof, w))
    report(:sampled, dense, () -> mul!(y, Z, x), sync; error=0, bytes=sizeof(Z), scratch=0)

    method = R.StreamedCorrection(; rtol=1e-9, max_rank=4)
    block = P.ProbeBlocks(P.HadamardPushPull(collect(1.0:n)))
    target = device === Array ? nothing : C.KernelExecution(nothing, KA.get_backend(x))
    design = C.prepare(block, target)
    commands = device(copy(C.process(C.prepare(block), 1:design.exposure_count)[1:2:end,:]'))
    # Replay one measured pair per column. The reader owns the fixture.
    truth = copy(D)
    truth[:,end] .+= sin.(1.0:m)
    observed = device(truth) * commands
    reader!(out, j, sign) = (out .= sign .* view(observed, :, j))
    for (label, probes) in ((:explicit, commands), (:generated, design))
        build = () -> C.prepare(method, (A, nothing, probes))
        fit = build()
        acquire = () -> C.process(fit, reader!)
        result = acquire()
        q = device(ones(n))
        error = norm(Array(mul!(y, result, q)) - truth*ones(n)) / norm(truth*ones(n))
        bytes = probes isa AbstractMatrix ? sizeof(commands)+sizeof(fit.directions)+sizeof(fit.weights) :
            sizeof(first(probes.data))+sizeof(fit.directions.indices)+sizeof(fit.weights)
        report(label, build, acquire, sync; error, bytes, scratch=8*(3m+(label == :generated ? n+4 : 0)))
    end

    mask = ComplexF64[cis(i*j/7) for i in 1:16, j in 1:16]
    frame = [1.0+mod(i+j*j,7) for i in 1:16, j in 1:16]
    current = reverse(frame)
    reference = C.prepare(G.GainSensing(), G.GainSensingSpecification(mask, reshape(D*V,16,16,k), frame))
    expected = C.process(reference, G.GainSensingInputs(current)).optical_gains
    data = G.GainSensingInputs(device(current))
    dm, df = device(mask), device(frame)
    for count in (0, 2, k)
        build = () -> C.prepare(G.SpectralGainSensing(; block_size=2, cached=1:count), (dm, p, df))
        gain = build()
        work, out = C.allocate_workspace(gain), C.allocate_result(gain)
        apply = () -> C.process!(out, work, gain, data)
        error = norm(Array(apply().optical_gains)-expected) / norm(expected)
        report(:gain, build, apply, sync; error, bytes=sizeof(gain.cache), scratch=sizeof(work.block),
            cached=count, dense_bytes=sizeof(reference.basis_products))
    end

    # This fixture has orthogonal command directions. A held-out observation
    # lies in the retained subspace plus the rejected constant.
    F = [cospi((i-0.5)*j/m) for i in 1:m, j in 1:n]
    trial = Matrix{Float64}(I, n, k)
    held = device(F[:,1:k]*Array(x) .+ 0.1)
    spec = R.ProjectedTrial(device(F), device(ones(m)), device(ones(m,1)), device(trial);
        valid=device(fill(true,m)), scale=sqrt(m/2))
    projected() = C.prepare(R.ProjectedAction(; rtol=1e-9), spec)
    inverse = projected()
    scratch, out = C.allocate_workspace(inverse), C.allocate_result(inverse)
    solve() = C.process!(out, scratch, inverse, held)
    error = norm(Array(solve())-trial*Array(x))/norm(x)
    report(:projected, projected, solve, sync; error, bytes=8*(n+m)*k+m,
        scratch=sum(sizeof, scratch), inverse.diagnostics...)
end

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1)
    benchmark(Array, () -> nothing)
    if ARGS == ["cuda"]
        import CUDA
        CUDA.functional() || error("CUDA hardware required")
        CUDA.allowscalar(false)
        benchmark(CUDA.CuArray, CUDA.synchronize)
    end
end
