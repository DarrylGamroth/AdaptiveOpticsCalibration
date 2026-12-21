# Run directly, or include from the paired AOS benchmark.
module RepresentationCosts

using LinearAlgebra
using Random
import AdaptiveOpticsCalibration as C
const R = C.Reconstructors

if "cuda" in ARGS
    import CUDA
end

function environment(target)
    BLAS.set_num_threads(1)
    @assert Threads.nthreads() == 1
    println("# Julia ", VERSION, " AOC ", pkgversion(C), " ", Sys.CPU_NAME,
        " BLAS ", BLAS.get_config(), " threads ", BLAS.get_num_threads())
    if target == "cuda"
        CUDA.functional() || error("CUDA hardware required")
        CUDA.allowscalar(false)
        println("# CUDA ", pkgversion(CUDA), " ", CUDA.name(CUDA.device()),
            " runtime ", CUDA.runtime_version())
        blocking = get(ENV, "WP31_BLOCKING", "0") == "1"
        println("# final stream wait blocking=", blocking)
        return CUDA.CuArray, () -> CUDA.synchronize(; blocking)
    end
    target == "cpu" || error("select cpu or cuda")
    return Array, () -> nothing
end

function elapsed_us(f, sync, sink)
    start = time_ns()
    sink[] = f()
    sync()
    Base.donotdelete(sink)
    return (time_ns() - start) / 1000
end

# Alternate order across three rounds. Save the raw observations in run order.
function measure(label, cases, sync; count=11)
    for c in cases
        c.run()
        sync()
    end
    for round in 1:3
        for c in (iseven(round) ? reverse(cases) : cases)
            sink = Ref(c.run())
            sync()
            bytes = @allocated c.run()
            sync()
            times = [elapsed_us(c.run, sync, sink) for _ in 1:count]
            println(join((label, c.name, round, c.retained, c.scratch, bytes,
                c.error, join(times, ",")), '\t'))
            flush(stdout)
        end
    end
end

trial(name, run, retained=0, scratch=0, error=0.0) = (; name, run, retained, scratch, error)
relative(y, ref) = norm(Array(y) - ref) / norm(ref)

function checked(y, ref)
    err = relative(y, ref)
    @assert err < 2e-5
    return err
end

function modal(device, sync, m, n, k)
    rng = Xoshiro(3100 + k)
    M, V = randn(rng, Float32, m, k), randn(rng, Float32, k, n)
    x, z = randn(rng, Float32, n), randn(rng, Float32, m)
    ref = Float64.(M) * (Float64.(V) * x)
    ref_t = Float64.(V)' * (Float64.(M)' * z)
    A, B, u, v = device(M), device(V), device(x), device(z)
    function compose()
        plan = C.prepare(C.ModalBases.ModalSynthesis(), (A, B))
        return plan, C.allocate_workspace(plan)
    end
    p, work = compose()
    dense() = A * B
    D = dense()
    y = C.allocate_result(p)
    sampled() = mul!(y, D, u)
    action() = C.process!(y, work, p, u)
    ed = max(checked(sampled(), ref), checked(D' * v, ref_t))
    ef = max(checked(action(), ref), checked(C.process(p', v), ref_t))
    label = "modal-$m-$n-$k"
    measure(label * "-setup", (trial(:dense, dense), trial(:factored, compose)), sync;
        count=1)
    measure(label, (trial(:dense, sampled, sizeof(D), 0, ed),
        trial(:factored, action, sizeof(A) + sizeof(B), sum(sizeof, work), ef)), sync)
end

function structured(device, sync, side, rank)
    rng = Xoshiro(3170 + side)
    n = side^2
    A, B = ntuple(_ -> randn(rng, Float32, side, side) ./ sqrt(Float32(side)), 2)
    # A known residual acts on the first rank coordinates. Calibration sees
    # unit probes. Validation and noise probes have components outside that span.
    L = randn(rng, Float32, n, rank) ./ sqrt(Float32(n))
    X = Matrix{Float32}(I, n, rank)
    D = kron(B, A)
    Y = D[:, 1:rank] + L
    x, z = randn(rng, Float32, n), randn(rng, Float32, n)
    ref = vec(Float64.(A) * reshape(x, side, side) * Float64.(B)')
    ref_t = vec(Float64.(A)' * reshape(z, side, side) * Float64.(B))
    corrected = ref + Float64.(L) * x[1:rank]
    corrected_t = copy(ref_t)
    corrected_t[1:rank] .+= Float64.(L)' * z
    a, b, u, v = device(A), device(B), device(x), device(z)
    probes = (device(X), device(Y))
    grid() = R.SeparableMap(a, b)
    G = grid()
    function fit()
        calibration = C.prepare(R.EmpiricalCorrection(; rtol=1f-5, max_rank=rank), G)
        action = C.prepare(R.ResidualAction(), C.process(calibration, probes))
        return action, C.allocate_workspace(action)
    end
    p, w = fit()
    @assert size(p.left, 2) == rank
    # Construct the same calibrated dense action from the shared fit.
    dense() = device === Array ? kron(B, A) : device(kron(B, A))
    function fold()
        matrix = dense()
        return mul!(matrix, p.left, p.right', 1f0, 1f0)
    end
    H, F = dense(), fold()
    y = similar(u)
    base() = mul!(y, G, u)
    hybrid() = C.process!(y, w, p, u)
    ed = max(checked(H * u, ref), checked(H' * v, ref_t))
    eg = max(checked(base(), ref), checked(mul!(y, G', v), ref_t))
    eh = max(checked(hybrid(), corrected), checked(C.process(p', v), corrected_t))
    ec = max(checked(F * u, corrected), checked(F' * v, corrected_t))
    label = "grid-$side-$rank"
    noise = device(randn(rng, Float32, n))
    println("# ", label, " baseline_error=", relative(ref, corrected),
        " correction_error=", eh, " noise_gain=", norm(C.process(p, noise)) / norm(noise))
    measure(label * "-setup", (trial(:dense, dense), trial(:grid, grid),
        trial(:fit, fit), trial(:fold, fold)), sync; count=1)
    bytes = sizeof(a) + sizeof(b)
    measure(label, (trial(:dense, () -> mul!(y, H, u), sizeof(H), 0, ed),
        trial(:grid, base, bytes, sizeof(u), eg),
        trial(:folded, () -> mul!(y, F, u), sizeof(F), 0, ec),
        trial(:hybrid, hybrid, bytes + sizeof(p.left) + sizeof(p.right),
            sizeof(w.staged) + sizeof(w.rank) + sum(sizeof, w.product; init=0), eh)), sync)
end

function benchmark(target)
    device, sync = environment(target)
    for (m, n, ranks) in ((512, 256, (32, 192)), (4096, 2048, (64, 512, 1536)),
            (8192, 4096, (128, 1024)))
        for k in ranks
            modal(device, sync, m, n, k)
            GC.gc()
        end
    end
    for side in (16, 32, 48, 64)
        structured(device, sync, side, 8)
        GC.gc()
    end
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    RepresentationCosts.benchmark(only(ARGS))
end
