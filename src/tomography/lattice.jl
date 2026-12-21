# A signed displacement occupies one slot of a doubled, zero-padded grid.
# Sum layers before transforming, but keep distinct guide-pair blocks.
function _lattice(g, points, l)
    T = eltype(g.fractional_cn2)
    z = view(g.guide_coordinates, :, :, l)
    origin = points[1]
    a = points[2] - origin
    k = findfirst(p -> a[1]*(p[2]-origin[2]) != a[2]*(p[1]-origin[1]), points)
    isnothing(k) && throw(ArgumentError("guide support must span a plane"))
    b = points[k] - origin
    det = T(a[1]*b[2] - a[2]*b[1])
    za, zb = z[2,1] - z[1,1], z[k,1] - z[1,1]
    u = (za * b[2] - zb * a[2]) / det
    v = (zb * a[1] - za * b[1]) / det
    tolerance = T(128) * eps(T) * maximum(abs, z)
    for j in axes(z, 2), i in eachindex(points)
        d = points[i] - origin
        abs(z[i,j] - (z[1,j] + u*d[1] + v*d[2])) <= tolerance ||
            throw(ArgumentError("guide grids do not share a layer lattice"))
    end
    return u, v
end

_grid_spectrum(g, ::Nothing) = nothing
function _grid_spectrum(g, mask)
    points = findall(mask)
    samples, guides, layers = size(g.guide_coordinates)
    length(points) == samples && samples >= 3 || throw(DimensionMismatch("guide mask"))
    lattice = [_lattice(g, points, l) for l in 1:layers]
    nr, nc = size(mask)
    T = eltype(g.fractional_cn2)
    kernel = zeros(Complex{T}, 2nr, 2nc, guides, guides)
    for src in 1:guides, dst in 1:guides, j in (1-nc):(nc-1), i in (1-nr):(nr-1)
        value = zero(T)
        for l in 1:layers
            u, v = lattice[l]
            a = g.guide_coordinates[1,dst,l] + u*i + v*j
            b = g.guide_coordinates[1,src,l]
            value += _von_karman_layer_covariance(a, b, g.covariance_constant,
                g.zero_separation_covariance, g.inverse_outer_scale_m, g.fractional_cn2[l])
        end
        kernel[mod(i,2nr)+1, mod(j,2nc)+1, dst, src] = value
    end
    FFTW.fft!(kernel, (1,2))
    all(isfinite, kernel) || throw(ArgumentError("nonfinite guide spectrum"))
    indices = [p[1] + (p[2]-1)*2nr + (j-1)*4nr*nc for j in 1:guides for p in points]
    return (; kernel, indices)
end

function _fft_workspace(grid)
    dims = size(grid.kernel)[1:3]
    input = similar(grid.kernel, dims)
    output = similar(input)
    return (; input, output, forward=FFTW.plan_fft!(input, (1,2)),
        inverse=FFTW.plan_ifft!(output, (1,2)))
end

function _fft_covariance!(y, grid, w, x)
    (; input, output) = w
    fill!(input, zero(eltype(input)))
    view(vec(input), grid.indices) .= x
    w.forward * input
    fill!(output, zero(eltype(output)))
    for src in axes(input, 3), dst in axes(grid.kernel, 3)
        @views output[:, :, dst] .+= grid.kernel[:, :, dst, src] .* input[:, :, src]
    end
    w.inverse * output
    y .= real.(view(vec(output), view(grid.indices, 1:length(y))))
    return y
end

function _measurement_covariance(g, rows, i, j)
    indices, values = rowvals(rows), nonzeros(rows)
    total = zero(eltype(rows))
    for a in nzrange(rows, i), b in nzrange(rows, j)
        total += values[a] * values[b] *
            _covariance_entry(g, indices[a], indices[b], Val(:auto))
    end
    return total
end

# Form only the requested diagonal blocks of P C Pᵀ + N. The last
# block may be shorter. Keep the inverse symmetric for PCG.
function _block_inverse(g, P, variance, width)
    width == 1 && return nothing
    m = length(variance)
    width <= m || throw(DimensionMismatch("preconditioner block exceeds measurement count"))
    rows = sparse(transpose(P))
    I, J, V = Int[], Int[], eltype(P)[]
    for first in 1:width:m
        block = first:min(m, first + width - 1)
        gram = [_measurement_covariance(g, rows, i, j) for i in block, j in block]
        for (k, i) in enumerate(block)
            gram[k,k] += variance[i]
        end
        B = inv(cholesky(Hermitian(gram)))
        all(isfinite, B) || throw(ArgumentError("invalid block preconditioner"))
        for (b, j) in enumerate(block), (a, i) in enumerate(block)
            push!(I, i)
            push!(J, j)
            push!(V, B[a,b])
        end
    end
    return sparse(I, J, V, m, m)
end

function _fit_spectrum(g, mask, weights)
    points = findall(mask)
    fit = g.fit_coordinates
    size(fit, 1) == length(points) || throw(DimensionMismatch("fit mask"))
    T = eltype(weights)
    nr, nc = size(mask)
    guides = size(g.guide_coordinates, 2)
    kernel = zeros(Complex{T}, 2nr, 2nc, 1, guides)
    for l in axes(fit, 3)
        u, v = _lattice(g, points, l)
        tol = 128eps(T) * maximum(abs, view(fit, :, :, l))
        for s in eachindex(weights)
            for (k, point) in enumerate(points)
                d = point - points[1]
                abs(fit[k,s,l] - (fit[1,s,l] + u*d[1] + v*d[2])) <= tol ||
                    throw(ArgumentError("fit and guide layer lattices differ"))
            end
            for src in 1:guides, j in (1-nc):(nc-1), i in (1-nr):(nr-1)
                a = fit[1,s,l] + u*i + v*j
                b = g.guide_coordinates[1,src,l]
                kernel[mod(i,2nr)+1,mod(j,2nc)+1,1,src] += weights[s] *
                    _von_karman_layer_covariance(a, b, g.covariance_constant,
                        g.zero_separation_covariance, g.inverse_outer_scale_m, g.fractional_cn2[l])
            end
        end
    end
    FFTW.fft!(kernel, (1,2))
    all(isfinite, kernel) || throw(ArgumentError("nonfinite fit spectrum"))
    indices = [p[1] + (p[2]-1)*2nr + (j-1)*4nr*nc for j in 1:guides for p in points]
    return (; kernel, indices)
end
