"""
    ProjectedReconstructor(; rtol)

Select noise-weighted least squares after rejecting supplied measurement
directions. Use a relative singular-value cutoff in (0,1) for the unprojected
fit and calibration bases. Apply the same absolute threshold from the
unprojected whitened spectrum to the projected fit. Prepare with a
`ReconstructorSpecification` for Float32 or Float64 CPU arithmetic.
"""
struct ProjectedReconstructor{T<:AbstractFloat} <: AbstractCalibrationMethod
    rtol::T
end

ProjectedReconstructor(; rtol::AbstractFloat) = ProjectedReconstructor(rtol)

struct ProjectedPlan{T<:AbstractFloat} <: AbstractCalibrationPlan
    specification::ReconstructorSpecification{T}
    rtol::T
end

function prepare(method::ProjectedReconstructor,
        spec::ReconstructorSpecification{T}) where
        {T<:Union{Float32,Float64}}
    rtol = T(method.rtol)
    zero(T) < rtol < one(T) || throw(ArgumentError("rtol must be in (0,1)"))
    return ProjectedPlan(spec, rtol)
end

"""
    ProjectedReconstructorInputs(D, covariance, nuisance; valid,
                                 command_modes=nothing, calibration_slopes=nothing)

Borrow the finite measurement-by-command response D, measurement covariance
in squared measurement units, Boolean row mask, and independent nuisance
columns in measurement order (zero columns disables rejection). Supply one
full-column-rank basis in command units per mode or its unsuppressed sensor
response in measurement units per mode. Its columns may differ in number
and meaning from the nuisance columns. Invalid rows are removed before fitting.
"""
struct ProjectedReconstructorInputs{D,C,N,V,B,S}
    interaction::D
    covariance::C
    nuisance::N
    valid::V
    command_modes::B
    calibration_slopes::S
end

function ProjectedReconstructorInputs(D::AbstractMatrix{<:Real}, C::AbstractMatrix{<:Real},
        nuisance::AbstractMatrix{<:Real}; valid::AbstractVector{Bool},
        command_modes = nothing, calibration_slopes = nothing)
    isnothing(command_modes) != isnothing(calibration_slopes) ||
        throw(ArgumentError("supply exactly one command basis or calibration response"))
    return ProjectedReconstructorInputs(
        D, C, nuisance, valid, command_modes, calibration_slopes)
end

"""
    ProjectedReconstructorProduct

Own the unprojected weighted inverse, nuisance-rejecting inverse R, matched
synthesis B and analysis A, and the optional fully folded inverse (I−BA)R.
For frequency-dependent removal use R followed by B H(z) A. Projected noise
is P C Pᵀ in original row order with excluded rows zero. Diagnostic matrices
are R D and A R D B, with output rows and injected columns. Singular values
are those of the retained, whitened interaction matrix before truncation.
"""
struct ProjectedReconstructorProduct{T<:AbstractFloat}
    unsuppressed::Matrix{T}
    matrix::Matrix{T}
    synthesis::Matrix{T}
    analysis::Matrix{T}
    folded::Matrix{T}
    projector::Matrix{T}
    projected_covariance::Matrix{T}
    recovery::Matrix{T}
    modal_response::Matrix{T}
    singular_values::Vector{T}
    rank::Int
end

reconstructor(result::ProjectedReconstructorProduct) = result.matrix
singular_values(result::ProjectedReconstructorProduct) = result.singular_values
effective_rank(result::ProjectedReconstructorProduct) = result.rank

function _projected_inverse(matrix::Matrix{T}; rtol = zero(T), atol = zero(T)) where {T}
    spec = ReconstructorSpecification(size(matrix)..., T)
    plan = prepare(TSVDInverse(; rtol, atol), spec)
    return process(plan, SVDReconstructorInputs(matrix))
end

function _retained_rows(U::Matrix{T}, rtol) where {T}
    m, k = size(U)
    k < m || throw(ArgumentError("no retained measurements"))
    iszero(k) && return Matrix{T}(I, m, m)
    basis = svd(U; full = true)
    last(basis.S) > rtol * first(basis.S) ||
        throw(ArgumentError("dependent nuisance directions on valid rows"))
    return basis.U[:, (k + 1):end]
end

function process(plan::ProjectedPlan{T}, inputs::ProjectedReconstructorInputs) where {T}
    (; interaction, covariance, nuisance, valid, command_modes, calibration_slopes) = inputs
    (; measurement_count, corrector_coordinate_count) = plan.specification
    m, n = measurement_count, corrector_coordinate_count
    length(valid) == m || throw(DimensionMismatch("measurement validity length"))
    supplied = isnothing(command_modes) ? calibration_slopes : command_modes
    supplied isa AbstractMatrix{<:Real} || throw(ArgumentError("expected a mode matrix"))
    _require_cpu_arrays(interaction, covariance, nuisance, valid, supplied)
    D = _validated_matrix(T, interaction, (m, n), "interaction")
    C = _validated_matrix(T, covariance, (m, m), "covariance")
    U = _validated_matrix(T, nuisance, (m, size(nuisance, 2)), "nuisance")
    rows = findall(valid)
    Q = _retained_rows(U[rows, :], plan.rtol)
    noise = C[rows, rows]
    factor, _ = _covariance_factor(noise, zero(T), "active covariance")
    raw = _projected_inverse(factor.L \ D[rows, :]; rtol = plan.rtol)
    R0 = zeros(T, n, m)
    R0[:, rows] = reconstructor(raw) / factor.L

    k = size(supplied, 2)
    0 < k <= n || throw(ArgumentError("invalid command mode count"))
    B = if isnothing(command_modes)
        R0 * _validated_matrix(T, supplied, (m, k), "calibration slopes")
    else
        _validated_matrix(T, supplied, (n, k), "command modes")
    end
    basis_fit = _projected_inverse(B; rtol = plan.rtol)
    effective_rank(basis_fit) == k || throw(ArgumentError("dependent command modes"))
    A = reconstructor(basis_fit)

    # Whiten only the complementary coordinates. P C Pᵀ is singular by design.
    retained, _ = _covariance_factor(Q' * noise * Q, sqrt(eps(T)), "retained covariance")
    W = retained.L \ Q'
    fit = _projected_inverse(W * D[rows, :]; atol = plan.rtol * first(singular_values(raw)))
    effective_rank(fit) > 0 || throw(ArgumentError("no observable command directions"))
    R = zeros(T, n, m)
    R[:, rows] = reconstructor(fit) * W
    P = zeros(T, m, m)
    P[rows, rows] = Q * Q'
    projected = P * C * P'
    folded = R - B * (A * R)
    recovery = R * D
    response = A * recovery * B
    all(x -> all(isfinite, x), (R0, R, A, B, folded, projected, recovery, response)) ||
        throw(ArgumentError("nonfinite projected calibration"))
    return ProjectedReconstructorProduct(R0, R, B, A, folded, P, projected, recovery,
        response, singular_values(fit), effective_rank(fit))
end
