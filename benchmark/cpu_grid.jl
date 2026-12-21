using LinearAlgebra, Random, Statistics, Test, InteractiveUtils
import AdaptiveOpticsCalibration as C
const R = C.Reconstructors
BLAS.set_num_threads(1)
const width = Threads.nthreads(:default)
const portable_check = "check" in ARGS

function code_evidence(f, args...)
    types = Tuple{typeof.(args)...}
    asm = sprint(io -> code_native(io, f, types; debuginfo=:none))
    llvm = sprint(io -> code_llvm(io, f, types; debuginfo=:none))
    vectors = filter(l -> occursin(r"\b[xyz]mm\d+", l) && occursin(r"mul|add", l), split(asm, '\n'))
    println(stderr, f, " ", types, " ", unique(m.match for m in eachmatch(r"<\d+ x (float|double)>", llvm)))
    for reg in ("xmm", "ymm", "zmm")
        k = findfirst(l -> occursin(reg, l), vectors)
        isnothing(k) || println(stderr, strip(vectors[k]))
    end
end

function row_scale!(y, weights)
    y .*= weights
    return y
end

function profile_call(f, io, label, setup, bytes, work)
    f()
    trials = map(1:31) do _
        start = ccall(:clock, Clong, ())
        t = @timed f()
        (1e6t.time, ccall(:clock, Clong, ()) - start, t.bytes, 1e6t.gctime)
    end
    wall = first.(trials)
    println(io, join((label..., width, setup, bytes, Sys.maxrss(), minimum(wall),
        median(wall), maximum(wall), (median(getindex.(trials, k)) for k in 2:4)...,
        1e6work / median(wall)), ','))
end

function cases!(state, plan)
    if length(state) == 1
        s = only(state)
        C.process!(s.out, s.workspace, plan, s.input)
    else
        @sync for s in state
            Threads.@spawn C.process!(s.out, s.workspace, plan, s.input)
        end
    end
end

function grid(io, T, side)
    rng = Xoshiro(43)
    m, n = side^2, 5^2
    V, H = ntuple(_ -> randn(rng, T, side, 5) ./ sqrt(T(side)), 2)
    weights = [i % 7 == 0 ? zero(T) : T(0.9) for i in 1:m]
    x = randn(rng, T, n)
    setup = @elapsed begin
        M = R.SeparableMap(V, H; weights)
        p = C.prepare(R.ResidualAction(), M)
        w, y = C.allocate_workspace(p), C.allocate_result(p)
        fit = C.prepare(R.WeightedFit(; rtol=T === Float32 ? 1e-5 : 1e-11,
            max_iterations=60), (M, ones(T, m), ones(T, n), x))
        state = [(; input=randn(rng, T, m), workspace=C.allocate_workspace(fit),
            out=C.allocate_result(fit)) for _ in 1:width]
    end
    D = [Float64(weights[i]) * V[mod1(i, side), mod1(j, 5)] *
        H[cld(i, side), cld(j, 5)] for i in 1:m, j in 1:n]
    ref = D * Float64.(x)
    tol = T === Float32 ? 1e-4 : 1e-9
    @test_throws ArgumentError C.process!(weights, w, p, x)
    fill!(y, T(NaN))
    @test C.process!(y, w, p, x) ≈ ref rtol=tol
    @test all(iszero, y[7:7:end])
    strided = view(zeros(T, 2m), 2:2:2m)
    @test C.process!(strided, w, p, -x) ≈ -ref rtol=tol
    @test C.process(p', y) ≈ D' * ref rtol=tol
    s = first(state)
    @test_throws ArgumentError C.process!(s.out, s.workspace, fit, s.workspace.rhs)
    for sign in (1, -1)
        for t in state
            t.input .*= sign
            fill!(t.out.commands, T(NaN))
        end
        cases!(state, fit)
        for t in state
            @test t.out.commands ≈ (D' * D + I) \ (D' * Float64.(t.input)) rtol=tol
        end
    end
    portable_check && return
    if width == 1
        code_evidence(R._product!, y, w, M, x)
        code_evidence(row_scale!, y, weights)
        profile_call(() -> row_scale!(y, weights), io, (T,side,:scale), setup,
            sizeof(y)+sizeof(weights), 1)
        profile_call(() -> R._contract!(y, first(w), M, x), io, (T,side,:contract),
            setup, Base.summarysize((p,w,x,y)), 1)
        profile_call(() -> C.process!(y, w, p, x), io, (T,side,:action),
            setup, Base.summarysize((p,w,x,y)), 1)
    end
    profile_call(() -> cases!(state, fit), io, (T,side,:fit), setup,
        Base.summarysize((state,fit)), length(state))
end

println(stderr, VERSION, " ", Sys.CPU_NAME, " ", BLAS.get_config(), " ", width)
open(ARGS[1], "w") do io
    println(io, "type,side,stage,workers,setup_s,retained_B,rss_B,min_us,median_us,max_us,cpu_us,alloc_B,gc_us,per_s")
    for T in (Float32, Float64), side in (portable_check ? (13,) : (63, 128))
        grid(io, T, side)
    end
end
