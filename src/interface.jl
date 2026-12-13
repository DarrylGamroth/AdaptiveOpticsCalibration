"""
    AbstractCalibrationMethod

Supertype for a cold selection of one calibration method and its scientific
options.

A method describes which equations and policies to use. It does not own
prepared arrays, mutable execution state, workspace scratch, caller-visible
products, scheduling, transport, or artifact lifecycle. Concrete methods
participate in [`prepare`](@ref) through multiple dispatch.
"""
abstract type AbstractCalibrationMethod end

"""
    AbstractCalibrationPlan

Supertype for a run-immutable prepared calibration contract.

A concrete plan may retain validated dimensions, layouts, coordinate
conventions, coefficients, factorizations, and logically immutable prepared
arrays. It must not retain persistent mutable scientific state, replaceable
workspace scratch, a caller-visible result, or transient input and output
bindings.

A plan may be shared by concurrent calls only when each call has independent
workspace and result storage and the concrete plan documents that its retained
operators are reentrant.
"""
abstract type AbstractCalibrationPlan end

"""
    KernelExecution(specification, backend; workgroup_size=256)

Bind an ordinary scientific `specification` to an explicit
KernelAbstractions backend for preparation.

The KernelAbstractions extension supplies methods only for supported
calibration families and `KernelAbstractions.Backend` values. Its prepared
plans keep array-valued scientific storage and prepared coefficients on
`backend`. Small host mirrors may be used for validity decisions and compact
diagnostics. [`process!`](@ref) synchronizes before it returns. This target
does not request or imply CUDA Graph or HIP Graph capture.
"""
struct KernelExecution{S,B}
    specification::S
    backend::B
    workgroup_size::Int

    # Julia 1.12/1.13 can discard pointer stores in an intermediate boxed
    # specification while retaining its GC root (JuliaLang/julia#62524).
    # Keep this cold binding opaque so the specification is fully initialized.
    @noinline function KernelExecution(
        specification::S,
        backend::B;
        workgroup_size::Integer=256,
    ) where {S,B}
        size = Int(workgroup_size)
        size > 0 || throw(ArgumentError("workgroup_size must be positive"))
        return new{S,B}(specification, backend, size)
    end
end

"""
    prepare(method, specification) -> AbstractCalibrationPlan

Prepare a run-immutable numerical contract for `method` and `specification`.

Preparation is cold and may allocate, validate structural invariants, select an
implementation through dispatch, and construct reusable factorizations. It
must not perform equipment I/O, publish or activate an artifact, schedule a
workflow, or retain mutable execution state merely for later convenience.

Concrete packages extend this generic for their method and specification
types. Array and accelerator implementations should use ordinary dispatch on
the concrete specification, arrays, or an explicitly defined execution target;
the core interface does not define a backend registry.
"""
function prepare end

"""
    allocate_result(plan::AbstractCalibrationPlan)

Allocate caller-visible scientific result storage compatible with `plan`.

A result may contain several arrays and typed numerical diagnostics; it need
not be a single matrix. The result belongs to the caller and must not be
retained by the plan or workspace.

This advanced allocation seam is public but not exported. Callers normally use
[`process`](@ref), or construct compatible result storage when the concrete
algorithm documents that contract.
"""
function allocate_result end

"""
    allocate_workspace(plan::AbstractCalibrationPlan)

Allocate replaceable scratch storage compatible with `plan`.

Recreating a workspace must not change the deterministic scientific result.
An operation that needs no scratch may return `nothing`. Persistent values that
can affect a later result are state, not workspace, and require an
algorithm-specific owner outside this minimal interface.

This advanced allocation seam is public but not exported. Callers needing
repeatable scratch should retain and reuse the returned workspace with the
four-argument [`process!`](@ref) form.
"""
function allocate_workspace end

"""
    supports_inplace(plan::AbstractCalibrationPlan) -> Bool

Return whether the plan supports caller-owned results through `process!`.
Plans advertise this capability by providing both storage constructors,
including `allocate_workspace(plan) = nothing` when no scratch is needed.
Allocating-only plans implement `process` directly. This trait does not
guarantee allocation-free processing or validate a particular input.
"""
supports_inplace(plan::AbstractCalibrationPlan) =
    applicable(allocate_result, plan) && applicable(allocate_workspace, plan)

"""
    process(plan::AbstractCalibrationPlan, inputs) -> result

Return a new product for one complete calibration operation. The default
allocates a result and calls [`process!`](@ref). Plans that only return
fresh products specialize this method. Use [`supports_inplace`](@ref) to
check for caller-owned results.
"""
function process(plan::AbstractCalibrationPlan, inputs)
    return process!(allocate_result(plan), plan, inputs)
end

"""
    process!(result, plan::AbstractCalibrationPlan, inputs) -> result

Process one complete calibration operation into caller-owned `result`.

Check [`supports_inplace`](@ref) when working with an unfamiliar plan.
The default method allocates scratch and calls the four-argument form.
Extracting a completed reference state reads its statistics directly.

Typed products return the destination. For a bare output matrix, structured
push–pull and DO-CRIME return a status instead. DO-CRIME can also return a
representation failure. Always inspect that return value.
Use `process!(result, workspace, plan, inputs)` to reuse scratch or
control storage for KernelAbstractions execution.
"""
function process!(result, plan::AbstractCalibrationPlan, inputs)
    workspace = allocate_workspace(plan)
    return process!(result, workspace, plan, inputs)
end

"""
    process!(result, workspace, plan::AbstractCalibrationPlan, inputs) -> result

Process one complete calibration operation into caller-owned `result`.

An implementation may mutate `result` and replaceable `workspace`. It must not
mutate `plan` or retain the transient `inputs` or `result` after the call.
Expected numerical outcomes belong in the typed calibration product or its
diagnostics; exceptions indicate invalid input, a violated prepared invariant,
or an unexpected implementation failure.

For a bare output matrix, structured push–pull returns a status. DO-CRIME
returns a failure code or `nothing` on publication, with the status retained
in `workspace.diagnostics`. Use a typed product to keep both values together.

The operation is complete when the function returns. The output, workspace,
plan, and input roles match the complete-operation form of
`FilterGraphAlgorithms.process!`, but this interface does not imply FGA's
real-time boundedness, zero-allocation, progressive-publication, transactional,
or graph-capture contracts. It also does not imply artifact activation. A
concrete method may document and test stricter resource guarantees.
"""
function process! end

"""Return the stored measurement-by-command matrix of a structured or DO-CRIME
product. Check its status before using the matrix."""
function interaction_matrix end

"""Return the stored measurement-to-coordinate map of an SVD, weighted, modal
or tomographic reconstructor product."""
function reconstructor end

"""Return the method-specific condition diagnostic for an SVD inverse or
meta-sensitivity estimate. Tikhonov regularization floors the denominator
at the regularization scale."""
function condition_number end

"""Return the number of singular directions classified as effective by the
inverse method. For modal fits this precedes row selection. Tikhonov uses
the cutoff for diagnostics and applies all spectral gains."""
function effective_rank end
