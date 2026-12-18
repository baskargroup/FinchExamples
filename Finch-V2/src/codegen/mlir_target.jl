#==============================================================================
codegen/mlir_target.jl

`MLIRTarget` — emits a `.mlir` module plus an IREE-runtime C++ driver.
`iree-compile` lowers the module to a `.vmfb` for `llvm-cpu` (dispatched by
the `local-task` HAL) or CUDA. Every program phase becomes one `func.func`
kernel; Krylov and Newton loops are emitted inside the kernels (as solver
callables and `scf.while`), so the driver only sequences kernel calls,
threads buffers between them, advances time and writes results.

Structural conventions:
  • All mesh / refel dimensions are baked as static tensor shapes at
    emit time — the IREE compiler can vectorise + tile aggressively.
  • Julia arrays are column-major; MLIR tensors are row-major. We fix
    the layout mismatch by emitting REVERSED tensor shapes so a raw
    memcpy from the Julia `.bin` on disk lands correctly. Given a
    Julia array `A[i, j, k]` shaped `(N1, N2, N3)`, the MLIR tensor
    type is `tensor<N3 x N2 x N1 x f64>` and access uses reversed
    indices: `tensor.extract %A[%k, %j, %i]`. Every emit site that
    translates a Julia-order sequence (shape, index list, affine-map
    parts) to its MLIR-order sequence goes through `_mlir_axis_order`
    — one helper, one convention, no ad-hoc `reverse` calls.
  • Coefficient and state-coefficient functions are
    `func.func private`s (`_mlir_emit_scalar_fn`); IREE inlines them
    into `linalg.generic` payloads.
  • Every batched op is one function-scope `linalg.generic` with the
    element (or boundary face) as the outer parallel iterator — IREE
    tiles and distributes it.
  • Gather/scatter run through precomputed MFEM-style restriction maps
    (kernel inputs; built in grid/build.jl, exported by
    output/export_data.jl). Accumulating scatters (b_global, matvec y,
    Jacobi diag) use the CSR-transpose form — one parallel
    `linalg.generic` over output DOFs with an `scf.for` ragged sum in
    the payload — race-free and parallel. Only the unique-index
    Dirichlet value/mask scatters use `iree_linalg_ext.scatter`.
  • IREE miscompile workarounds (rank-0 barriers, split reductions,
    copies before scatters) are documented where they are emitted and in
    docs/specs/14_mlir_batched_linalg.md.

Sections: scalar helpers; the kernel walker (one emit function per IR
node type); operator verbs, Krylov and Newton emission; the C++ driver
and project files.
==============================================================================#

# ────────────────────────────────────────────────────────────────────────────
# Public entry — mirrors the CppTarget signature the old target used to
# expose. Returns a list of paths written to `target.out_dir`.
# ────────────────────────────────────────────────────────────────────────────

function generate(target::MLIRTarget, ctx::FinchContext, prog::IRProgram)
    out_dir = target.out_dir
    mkpath(out_dir)
    mkpath(joinpath(out_dir, "src"))
    mkpath(joinpath(out_dir, "helpers"))
    mkpath(joinpath(out_dir, "data"))
    mkpath(joinpath(out_dir, "results"))

    # 1. .mlir source
    mlir_path = joinpath(out_dir, "src", "$(target.func_name).mlir")
    em = @vstep ctx "solve: codegen" _mlir_write_source(mlir_path, target, ctx, prog)

    cmake_path = joinpath(out_dir, "CMakeLists.txt")
    build_path = joinpath(out_dir, "build.sh")
    run_path = joinpath(out_dir, "run.sh")
    manifest_path = joinpath(out_dir, "manifest.json")
    helper_paths = @vstep ctx "solve: emit code" begin
        # 2. C++ driver + helpers (main.cpp, iree_solve.hpp/.cpp, reused loader)
        written = _mlir_emit_helpers(target, ctx, em)

        # 3. CMakeLists, build.sh, run.sh, top-level manifest
        _mlir_write_cmake(cmake_path, target)
        _mlir_write_build_sh(build_path, target, ctx, prog)
        _mlir_write_run_sh(run_path, target)
        _mlir_write_top_manifest(manifest_path, target, ctx, prog)
        written
    end

    # 4. Export mesh / grid / refel disk data (same format as JuliaCPUTarget /
    #    old CppTarget). The driver's loader consumes them. Returns the dir
    #    path as a String (not a list) — we just push it.
    data_dir = @vstep ctx "solve: emit data" export_mesh_data(ctx, joinpath(out_dir, "data"))

    paths = String[mlir_path]
    append!(paths, helper_paths)
    push!(paths, cmake_path, build_path, run_path)
    push!(paths, data_dir)
    push!(paths, manifest_path)
    return paths
end

# ────────────────────────────────────────────────────────────────────────────
# .mlir emission
# ────────────────────────────────────────────────────────────────────────────

# Bookkeeping for MLIR emission — accumulates text, tracks SSA counters,
# stashes derived shape info.

# Metadata for a named tensor value in the emitted MLIR. Every operand
# read via `IRRef(:name, ...)` resolves against this registry.
struct _MlirTensor
    ssa_name::String              # e.g. "%Ke" or "%kr" (varies by scope)
    shape_julia::Vector{Int}      # shape in Julia column-major order
                                  # (i.e. matches the axis order used by
                                  # IRRef access on the Finch side)
    elt_type::String              # "f64", "i32", "i64"
end

# Operator handle — record of every SSA the matvec / solve helpers need
# to consume when they execute against a given `IRAssembleOperator`
# instance. Populated by `_mlir_emit_assemble_operator`; consumed by
# `_mlir_emit_matvec_operator` / `_mlir_emit_solve_operator` (which
# thread it into `_mlir_emit_matvec_from_handle!` / `_mlir_emit_cg!` /
# `_mlir_emit_bicgstab!`).
#
# Multiple `IRAssembleOperator` calls in the same kernel each produce a
# distinct handle — time-stepping's implicit Euler has `:A_op` (α=1, β=dt,
# with Dirichlet, used by solve) alongside `:M_matvec_op` (α=1, β=0, no
# Dirichlet, used by matvec). Every solver / matvec look up their own
# handle instead of reading emitter-global state.
#
# String fields default to `""` when the corresponding tensor wasn't
# emitted (e.g. no Dirichlet BCs, or preconditioner is `:none`).
# One Dirichlet BC's precomputed (indices, values) tensors. Dirichlet
# application scatters one BC at a time: indices are unique WITHIN a BC
# (grid construction dedups per bid), so each scatter carries
# `unique_indices(true)` and IREE parallelises it. Chaining the per-BC
# scatters through SSA preserves declaration-order overwrite at nodes
# shared between bids (corners in 2-D, edges in 3-D) — the same
# last-BC-wins semantics as the Julia backend's sequential per-BC loop.
struct _MlirDirichletSet
    bc_index::Int
    idx_ssa::String     # tensor<nb x i32> — 0-based flat DOFs
    val_ssa::String     # tensor<nb x f64> — the BC's values; "" while they
                        # are produced later, in the kernel that solves
    val_name::Symbol    # the IR buffer holding them (`dirichlet_values_bc_<i>`,
                        # or a Runge–Kutta stage's `…_at<k>`)
    bid::Int            # boundary id — for bdry_nodes_bid_<bid> lookups
    comp::Int           # the component this BC constrains
    nb::Int             # number of boundary nodes on bid
end
_with_values(ds::_MlirDirichletSet, val_ssa::String) =
    _MlirDirichletSet(ds.bc_index, ds.idx_ssa, val_ssa, ds.val_name, ds.bid, ds.comp, ds.nb)
_set_key(ds::_MlirDirichletSet) = (ds.bc_index, ds.bid, ds.comp, ds.nb, ds.val_name)

struct _MlirOpHandle
    shape::OperatorShape                            # α, β, K/M refs, dirichlet_bcs, config
    gather_map_vol_ssa::String                      # "" if no volume element contribution
    gather_map_face_bid_ssas::Vector{Tuple{Int,String}}   # (bid, ssa) — one per Robin K face
    dirichlet_sets::Vector{_MlirDirichletSet}       # one per Dirichlet BC; empty if none
    jacobi_diag_ssa::String                         # tensor<Nb x f64>, "" if precond === :none
    precond::Symbol                                 # :none | :jacobi
end

mutable struct _MlirEmitter
    ctx::FinchContext
    prog::IRProgram
    text::IOBuffer
    indent::Int
    ssa_counter::Int
    # Per-emit static dims baked from ctx.grid / ctx.refels — every
    # tensor shape below refers to these.
    nel::Int
    nnodes::Int
    Np::Int
    Nq::Int
    Nv::Int
    dim::Int
    components::Int
    Nq_face::Int
    nfaces::Int
    Nb::Int                       # length of a solution vector (D · nnodes)
    # Tensor registry: Finch name → SSA + shape + type.
    tensors::Dict{Symbol,_MlirTensor}
    # Loop-var bindings (Finch symbol → MLIR SSA name), e.g. :e => "%e_i".
    loop_bindings::Dict{Symbol,String}
    # The program's solve operator (the first one carrying Dirichlet BCs,
    # else any operator), read for the per-BC boundary-node inputs.
    # `nothing` for programs without an operator. One Dirichlet set per
    # program: operators with different BC lists are not supported yet.
    solve_shape::Union{Nothing,OperatorShape}
    # Problem-level assembly shape (`_compute_assembly_shape`): face bids,
    # face counts, components — `prog.info.shape`.
    shape::AssemblyShape
    # Operator-handle registry — `handle Symbol → OperatorShape`. Each
    # IRAssembleOperator populates this at emit time; IRMatVecOperator
    # and IRSolveOperator look up by name.
    op_handles::Dict{Symbol,Any}
    # Per-kernel solver outcomes (SSA names), reset per kernel; non-empty
    # means the kernel returns a status vector (see _mlir_emit_status!).
    status::Dict{Symbol,String}
    # For the driver render: the kernel-name prefix, the kernel schedule
    # (`_mlir_emit_phase_kernels!`), the @step arguments, whether @step
    # returns a status vector, and the solver callables the kernels call.
    func_name::String
    phase_plan::Vector{Any}
    step_args::Vector{Symbol}
    step_has_status::Bool
    solver_callables::Vector{Any}
end
_MlirEmitter(ctx, prog::IRProgram, func_name::AbstractString) = _MlirEmitter(
    ctx, prog, IOBuffer(), 0, 0,
    ctx.grid.nel, ctx.grid.nnodes,
    ctx.refels[1].Np, ctx.refels[1].Nq, ctx.refels[1].Nv,
    ctx.refels[1].dim,
    prog.info.components,
    ctx.refels[1].Nq_face,
    _mlir_infer_nfaces(ctx),
    0,      # Nb — set in `_mlir_emit_phase_kernels!`
    Dict{Symbol,_MlirTensor}(),
    Dict{Symbol,String}(),
    _mlir_find_solve_shape(prog),
    prog.info.shape,
    Dict{Symbol,Any}(),    # op_handles
    Dict{Symbol,String}(), # status
    String(func_name), Any[], Symbol[], false, Any[])

# Find the outermost IRAssembleOperator's shape in the IR body.
# Signature-emit reads `.dirichlet_bcs` from it for the per-BC
# boundary-node input tensors. `nothing` for IR bodies without an
# IRAssembleOperator.
# Flat iterator over a body, recursing into loop and nonlinear-solve
# sub-bodies (mirrors julia_target's `_iter_all_nodes`).
function _mlir_find_solve_shape(prog::IRProgram)
    # Operators may be assembled in any phase (:assemble for fixed ones,
    # :step for those that change) — scan them all, and
    # prefer the shape that carries the Dirichlet BC list (the solve
    # target) over matvec-only handles.
    fallback = nothing
    for ph in prog.phases, n in ir_nodes(ph.body)
        n isa IRAssembleOperator || continue
        isempty(n.shape.dirichlet_bcs) || return n.shape
        fallback === nothing && (fallback = n.shape)
    end
    return fallback
end

# nfaces for the reference element (constant per refel).
function _mlir_infer_nfaces(ctx::FinchContext)
    r = ctx.refels[1]
    # face_Q has shape (Nq_face, Np, nfaces); infer from length.
    Nq_face, Np = r.Nq_face, r.Np
    (Nq_face == 0 || Np == 0) && return 0
    return length(r.face_Q) ÷ (Nq_face * Np)
end

_ml_line!(em::_MlirEmitter, s::AbstractString) =
    (write(em.text, " "^em.indent, s, "\n"); nothing)
_ml_raw!(em::_MlirEmitter, s::AbstractString) =
    (write(em.text, s); nothing)
_ml_fresh_ssa!(em::_MlirEmitter, base::AbstractString = "v") =
    (em.ssa_counter += 1; "%$(base)_$(em.ssa_counter)")

# Emit a passthrough IRComment as MLIR `// text` (one line per input line
# so multi-line comments stay well-formed). Blank line before so it
# visually separates from prior compute.
_mlir_emit_ir_comment(em::_MlirEmitter, text::AbstractString) = begin
    _ml_line!(em, "")
    for ln in split(text, "\n")
        _ml_line!(em, "// $ln")
    end
end

# Short per-emit-point heading that names WHAT the following linalg
# ops compute, so the emitted MLIR is readable without cross-referencing
# the IR builder.
# `tag` is a category ("gather", "geo_factors", "coord", "gradients",
# "coef", "kernel Ke", "kernel be", "det/inv-J", "face metric", …),
# `detail` is a short math / shape summary.
_mlir_heading!(em::_MlirEmitter, tag::AbstractString, detail::AbstractString) =
    _ml_line!(em, "// [$tag] $detail")

# Compact printer for IR values used inside heading strings — avoids the
# noisy `Finch.IRRef(:name, Any[:i, :e])` default show(). Renders IRRef
# as `name[i, e]`, IRLit as its number, IRSym as its symbol, IRCall as
# `op(args)`.
function _mlir_pretty(node)
    if node isa IRRef
        idx_str = join(map(_mlir_pretty, node.idx), ", ")
        return string(node.name, "[", idx_str, "]")
    elseif node isa IRLit
        return string(node.val)
    elseif node isa IRSym
        return String(node.name)
    elseif node isa IRBdryFaceCount
        return string("n_faces_bid_", node.bid)
    elseif node isa IRCall
        arg_str = join(map(_mlir_pretty, node.args), ", ")
        return string(node.callee, "(", arg_str, ")")
    elseif node isa Symbol
        return String(node)
    end
    return string(node)
end

# ────────────────────────────────────────────────────────────────────────────
# Tensor registry helpers.
# ────────────────────────────────────────────────────────────────────────────

_mlir_register_tensor!(em::_MlirEmitter, name::Symbol, ssa::AbstractString,
                        shape_julia::Vector, elt::AbstractString) = begin
    em.tensors[name] = _MlirTensor(String(ssa), Int.(collect(shape_julia)),
                                    String(elt))
    return em.tensors[name]
end

# (Padding-based declared-shape scan removed. Root cause was the coefficient-
# call convention passing IRRef into `_xq[3, q]` in 2-D. Now
# `_xq_call_args` in `fem/build_ir.jl` emits IRLit(0.0) for
# dims that don't exist, so `_xq` / `_xq_face` allocate at natural
# `(dim, Nq)` shape and no MLIR-side zero-padding is required.)

_mlir_tensor(em::_MlirEmitter, name::Symbol) =
    haskey(em.tensors, name) ? em.tensors[name] :
    error("MLIR: unregistered tensor :$name (loop bindings: $(collect(keys(em.loop_bindings))); tensors: $(collect(keys(em.tensors))))")

# Julia column-major ↔ MLIR row-major layout translation.
#
# The IR carries every tensor shape / index list / axis list in **Julia
# order** (leftmost = fastest-varying = Julia native). MLIR (as IREE's
# pipeline bufferizes it) is row-major, i.e. the LAST tensor dimension
# is fastest-varying. So for any Julia col-major sequence — a shape, an
# index list, an axis list, an affine-map result — the MLIR-equivalent
# sequence is the reverse. Same underlying bytes on disk; different
# labelling per backend.
#
# EVERY MLIR emit site that translates a Julia-order sequence to its
# MLIR-order sequence goes through this helper. If you're writing new
# emit code and you catch yourself typing `reverse(...)` on a shape /
# index / axis list, use `_mlir_axis_order` instead — it names the
# WHY, not the mechanism.
_mlir_axis_order(julia_order::AbstractVector) = reverse(julia_order)

# MLIR tensor type string. Same bytes as Julia's col-major shape; the
# tensor type declares them in MLIR's row-major axis order.
_mlir_tensor_type_str(shape_julia::AbstractVector, elt::AbstractString) =
    isempty(shape_julia) ? "tensor<$elt>" :
    "tensor<" * join(_mlir_axis_order(shape_julia), " x ") * " x $elt>"
_mlir_tensor_type_str(t::_MlirTensor) = _mlir_tensor_type_str(t.shape_julia, t.elt_type)

# Static extent of an IR axis range (codegen requires static shapes).
_axis_range_int(em::_MlirEmitter, r) = axis_size(em.prog.dims, r)
_axis_symbol_int(em::_MlirEmitter, s::Symbol) = axis_size(em.prog.dims, s)

# Julia-order shape and MLIR element type of a declared buffer.
function _mlir_decl(em::_MlirEmitter, name::Symbol)
    b = get(em.prog.buffers, name, nothing)
    b === nothing && error("MLIR: buffer :$name has no declaration")
    return buffer_shape(b), _mlir_elt(b.eltype)
end
_mlir_elt(T::DataType) = T === Float64 ? "f64" : T === Int32 ? "i32" : T === Int64 ? "i64" :
                         error("MLIR: unsupported element type $T")

# `%name: tensor<…>` kernel argument for a declared input.
_mlir_input_arg(em::_MlirEmitter, name::Symbol) =
    "%$name: " * _mlir_tensor_type_str(_mlir_decl(em, name)...)

# For MLIR emit, resolve loop-var expressions to SSA index values.
# 0-based iterate offsets flow through as `IRIterOffset` — MLIR loop
# vars from `linalg.index` / `scf.for` are already 0-based, so the
# node lowers to `em.loop_bindings[sym]` directly. Any remaining
# `IRCall(:-, ..., IRLit(1))` in the IR is real integer subtraction
# and lowers to `arith.subi`.
function _mlir_lower_index_expr(em::_MlirEmitter, e)
    if e isa Integer
        v = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$v = arith.constant $(Int(e)) : index")
        return v
    elseif e isa IRLit
        v = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$v = arith.constant $(Int(e.val)) : index")
        return v
    elseif e isa Symbol && haskey(em.loop_bindings, e)
        return em.loop_bindings[e]
    elseif e isa Symbol
        # Julia axis symbol → constant int.
        v = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$v = arith.constant $(_axis_symbol_int(em, e)) : index")
        return v
    elseif e isa IRSym
        haskey(em.loop_bindings, e.name) && return em.loop_bindings[e.name]
        v = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$v = arith.constant $(_axis_symbol_int(em, e.name)) : index")
        return v
    elseif e isa IRCall && e.callee === :+
        acc = _mlir_lower_index_expr(em, e.args[1])
        for a in e.args[2:end]
            rhs = _mlir_lower_index_expr(em, a)
            r = _mlir_fresh_ssa_local(em)
            _ml_line!(em, "$r = arith.addi $acc, $rhs : index")
            acc = r
        end
        return acc
    elseif e isa IRCall && e.callee === :*
        acc = _mlir_lower_index_expr(em, e.args[1])
        for a in e.args[2:end]
            rhs = _mlir_lower_index_expr(em, a)
            r = _mlir_fresh_ssa_local(em)
            _ml_line!(em, "$r = arith.muli $acc, $rhs : index")
            acc = r
        end
        return acc
    elseif e isa IRCall && e.callee === :-
        if length(e.args) == 1
            v = _mlir_lower_index_expr(em, e.args[1])
            r = _mlir_fresh_ssa_local(em)
            # No arith.negi for signed index; use 0 - v.
            z = _mlir_fresh_ssa_local(em)
            _ml_line!(em, "$z = arith.constant 0 : index")
            _ml_line!(em, "$r = arith.subi $z, $v : index")
            return r
        end
        lhs_ssa = _mlir_lower_index_expr(em, e.args[1])
        rhs_ssa = _mlir_lower_index_expr(em, e.args[2])
        r = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$r = arith.subi $lhs_ssa, $rhs_ssa : index")
        return r
    elseif e isa IRIterOffset
        # 0-based offset of a bound iter axis. MLIR loop vars (from
        # `linalg.index` / `scf.for`) are already 0-based, so the bound
        # SSA IS the offset. Errors if the axis isn't bound in current
        # scope — that would mean the IR builder emitted the offset for
        # an iter axis that doesn't exist here.
        haskey(em.loop_bindings, e.sym) ||
            error("MLIR: IRIterOffset(:$(e.sym)) — iter axis not bound " *
                  "in current scope (loop_bindings=$(collect(keys(em.loop_bindings))))")
        return em.loop_bindings[e.sym]
    elseif e isa IRBdryFaceCount
        v = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$v = arith.constant $(get(em.shape.face_counts, e.bid, 0)) : index")
        return v
    end
    error("MLIR: unhandled index expression $(e) (type $(typeof(e)))")
end

# The first line of an emitted module: what it holds and the device it is built for.
_mlir_module_banner(target::MLIRTarget, what::AbstractString) =
    "// Auto-generated by Finch v2 (MLIRTarget): $what; built by iree-compile for " *
    (target.device === :cuda ? "CUDA ($(_mlir_cuda_arch(target)))" : "llvm-cpu (local-task HAL)") * "."

function _mlir_write_source(path::AbstractString, target::MLIRTarget,
                            ctx::FinchContext, prog::IRProgram)
    em = _MlirEmitter(ctx, prog, target.func_name)

    # Prologue banner + module wrapper.
    _ml_line!(em, _mlir_module_banner(target, "one program, a func.func per phase"))
    _ml_line!(em, "// Mesh and reference-element sizes are static shapes: " *
                  "dim=$(em.dim) Np=$(em.Np) Nq=$(em.Nq) Nv=$(em.Nv) nel=$(em.nel) " *
                  "nnodes=$(em.nnodes) components=$(em.components)")
    _ml_line!(em, "")
    _ml_line!(em, "module {")
    em.indent += 2

    # The scalar functions as func.func private.
    _mlir_emit_scalar_functions(em, prog.info.functions)
    _ml_line!(em, "")

    # One kernel per program phase, then the solver callables.
    _mlir_emit_assemble(em, target)

    em.indent -= 2
    _ml_line!(em, "}")
    write(path, String(take!(em.text)))
    return em
end

# ── Coefficient helpers ─────────────────────────────────────────────────────

_mlir_phase_doc!(em::_MlirEmitter, ph::IRPhase, name::AbstractString) =
    _ml_line!(em, "// $(phase_doc(em.prog, ph, name))")

# The program's scalar functions as `func.func private`s (IREE inlines them).
function _mlir_emit_scalar_functions(em::_MlirEmitter, functions::Vector{ScalarFn})
    isempty(functions) || _ml_line!(em, "// $SCALAR_FN_LEGEND")
    for f in functions
        isascii(String(f.name)) ||
            error("MLIR backend: helper name `$(f.name)` is non-ASCII; MLIR function " *
                  "and SSA identifiers must be ASCII. Rename the coefficient or " *
                  "variable (e.g. `kappa` instead of `κ`) or use the Julia backend.")
        _ml_line!(em, "// $(scalar_fn_doc(f))")
        _mlir_emit_scalar_fn(em, String(f.name), f.params, f.body)
    end
end

# `func.func private @fname(%p: f64, …) -> f64` returning `body` — a number
# or a normalised traced Expr over the parameters (`nothing` → 0).
function _mlir_emit_scalar_fn(em::_MlirEmitter, fname::String, params::Vector{Symbol}, body)
    added = filter(p -> !haskey(_MLIR_ARG_SYMS, p), params)
    for p in added
        _MLIR_ARG_SYMS[p] = "%$p"
    end
    _ml_line!(em, "func.func private @$fname(" *
                  join(("%$p: f64" for p in params), ", ") * ") -> f64 {")
    em.indent += 2
    body = something(body, 0.0)
    if body isa Number
        cs = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$cs = arith.constant $(_mlir_float_literal(Float64(body))) : f64")
        _ml_line!(em, "return $cs : f64")
    else
        _ml_line!(em, "return $(_mlir_lower_scalar_expr(em, body)) : f64")
    end
    em.indent -= 2
    _ml_line!(em, "}")
    _ml_line!(em, "")
    # Parameters are scoped to this function.
    foreach(p -> delete!(_MLIR_ARG_SYMS, p), added)
end

# Fresh SSA name local to the current function scope. Counter is
# emitter-global for simplicity; MLIR is fine with sparse SSA numbering.
_mlir_fresh_ssa_local(em::_MlirEmitter) =
    (em.ssa_counter += 1; "%v$(em.ssa_counter)")

# Format a Float64 literal for MLIR. Julia's `string` always prints a '.' or
# an exponent, which MLIR accepts; non-finite values need the hex form. (Going
# through `Int(v)` for integer values overflowed at |v| ≥ 2^63.)
_mlir_float_literal(v::Float64) =
    isfinite(v) ? string(v) :
    isnan(v) ? "0x7FF8000000000000" : v > 0 ? "0x7FF0000000000000" : "0xFFF0000000000000"

# ────────────────────────────────────────────────────────────────────────────
# Scalar-expression lowering — walks a Julia Expr / Symbol tree and emits
# a sequence of arith.* / math.* ops, returning the SSA name of the final
# value — the analogue of the Julia backend's expression lowering.
#
# Supported node kinds:
#   • Number (Int, Float) → arith.constant
#   • Symbol (:x, :y, :z, :t) → passed through as MLIR SSA args
#   • Expr(:call, f, args...) with f ∈ known ops
#   • Expr(:call, :^, base, exp) → math.powf (or fast paths for integer exps)
# ────────────────────────────────────────────────────────────────────────────

# Named args of the scalar helper functions: coordinate helpers take
# (x, y, z, t); `_mlir_emit_scalar_fn` adds other helpers' parameters
# while it emits them.
_MLIR_ARG_SYMS = Dict(:x => "%x", :y => "%y", :z => "%z", :t => "%t")

function _mlir_lower_scalar_expr(em::_MlirEmitter, node)
    if node isa Number
        v = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$v = arith.constant $(_mlir_float_literal(Float64(node))) : f64")
        return v
    elseif node isa Symbol
        # Named arg (x, y, z, t) — the func params.
        haskey(_MLIR_ARG_SYMS, node) && return _MLIR_ARG_SYMS[node]
        # `pi` / `e` — bake as arith.constant.
        node === :pi && return _mlir_emit_pi(em)
        error("MLIR: unresolved symbol :$node in coefficient body")
    elseif node isa Expr && node.head === :call
        return _mlir_lower_call(em, node.args[1], node.args[2:end])
    else
        error("MLIR: unhandled scalar expr node $(node) (typeof = $(typeof(node)))")
    end
end

function _mlir_emit_pi(em::_MlirEmitter)
    v = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$v = arith.constant $(_mlir_float_literal(Float64(π))) : f64")
    return v
end

# One function of UNARY_MATH of an f64 value (`abs` is `math.absf`).
function _mlir_unary_math!(em::_MlirEmitter, op::Symbol, arg)
    r = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$r = math.$(op === :abs ? :absf : op) $arg : f64")
    return r
end

function _mlir_lower_call(em::_MlirEmitter, op::Symbol, args)
    if op === :+
        return _mlir_reduce_binop(em, args, "arith.addf")
    elseif op === :-
        # Unary vs binary.
        if length(args) == 1
            v = _mlir_lower_scalar_expr(em, args[1])
            r = _mlir_fresh_ssa_local(em)
            _ml_line!(em, "$r = arith.negf $v : f64")
            return r
        end
        return _mlir_reduce_binop(em, args, "arith.subf")
    elseif op === :*
        return _mlir_reduce_binop(em, args, "arith.mulf")
    elseif op === :/
        return _mlir_reduce_binop(em, args, "arith.divf")
    elseif op === :^
        return _mlir_lower_pow(em, args)
    elseif op in UNARY_MATH
        return _mlir_unary_math!(em, op, _mlir_lower_scalar_expr(em, args[1]))
    elseif op === :min || op === :max
        mlir_name = op === :min ? "arith.minimumf" : "arith.maximumf"
        a = _mlir_lower_scalar_expr(em, args[1])
        b = _mlir_lower_scalar_expr(em, args[2])
        r = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$r = $mlir_name $a, $b : f64")
        return r
    elseif op === :ifelse
        # `ifelse(cond, a, b)` — the only branching construct traced
        # bodies can contain (see sym/func_trace.jl). Both branches are
        # evaluated; arith.select picks one. Fine for value functions.
        cond = _mlir_lower_bool_expr(em, args[1])
        a = _mlir_lower_scalar_expr(em, args[2])
        b = _mlir_lower_scalar_expr(em, args[3])
        r = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$r = arith.select $cond, $a, $b : f64")
        return r
    else
        error("MLIR: unhandled call op :$op in a scalar function")
    end
end

# Lower a boolean sub-expression (an `ifelse` condition) to an i1 SSA
# value: float comparisons plus `&` / `|` / `!` combinators.
const _MLIR_CMPF = Dict(:< => "olt", :<= => "ole", :> => "ogt",
                        :>= => "oge", :(==) => "oeq", :!= => "one",
                        :≤ => "ole", :≥ => "oge", :≠ => "one")

function _mlir_lower_bool_expr(em::_MlirEmitter, node)
    node isa Expr && node.head === :call ||
        error("MLIR: unsupported ifelse condition $(node) — expected a " *
              "comparison or a &/|/! combination of comparisons")
    op = node.args[1]
    args = node.args[2:end]
    if op === :signbit                    # from d/dx abs(x)
        node = Expr(:call, :<, args[1], 0.0)
        op, args = :<, node.args[2:end]
    end
    if haskey(_MLIR_CMPF, op)
        a = _mlir_lower_scalar_expr(em, args[1])
        b = _mlir_lower_scalar_expr(em, args[2])
        r = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$r = arith.cmpf $(_MLIR_CMPF[op]), $a, $b : f64")
        return r
    elseif op === :& || op === :|
        mlir_name = op === :& ? "arith.andi" : "arith.ori"
        acc = _mlir_lower_bool_expr(em, args[1])
        for a in args[2:end]
            rhs = _mlir_lower_bool_expr(em, a)
            r = _mlir_fresh_ssa_local(em)
            _ml_line!(em, "$r = $mlir_name $acc, $rhs : i1")
            acc = r
        end
        return acc
    elseif op === :!
        v = _mlir_lower_bool_expr(em, args[1])
        t = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$t = arith.constant true")
        r = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$r = arith.xori $v, $t : i1")
        return r
    else
        error("MLIR: unsupported boolean op :$op in ifelse condition")
    end
end

# Left-fold a variadic op (:+, :*, :-, :/) into pairwise MLIR binops.
function _mlir_reduce_binop(em::_MlirEmitter, args, mlir_op::AbstractString)
    acc = _mlir_lower_scalar_expr(em, args[1])
    for a in args[2:end]
        rhs = _mlir_lower_scalar_expr(em, a)
        r = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$r = $mlir_op $acc, $rhs : f64")
        acc = r
    end
    return acc
end

# `x ^ n`: integer exp → repeated mul (LLVM optimises trivially); non-int → math.powf.
function _mlir_lower_pow(em::_MlirEmitter, args)
    base_ssa = _mlir_lower_scalar_expr(em, args[1])
    exp_node = args[2]
    if exp_node isa Integer && 0 <= exp_node <= 8
        # Small integer power — inline multiplies.
        n = Int(exp_node)
        n == 0 && (v = _mlir_fresh_ssa_local(em);
                   _ml_line!(em, "$v = arith.constant 1.0 : f64"); return v)
        acc = base_ssa
        for _ in 2:n
            r = _mlir_fresh_ssa_local(em)
            _ml_line!(em, "$r = arith.mulf $acc, $base_ssa : f64")
            acc = r
        end
        return acc
    end
    exp_ssa = _mlir_lower_scalar_expr(em, exp_node)
    r = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$r = math.powf $base_ssa, $exp_ssa : f64")
    return r
end

# ────────────────────────────────────────────────────────────────────────────
# Program emission: one kernel per phase, then the solver callables.
#
# Walks each phase body node by node and emits linalg / tensor / scf /
# func / math ops (shapes reversed, see the file header). Nodes:
#   • IRGather              → linalg.generic with indirect indexing
#   • IRGenericLoop         → linalg.generic (parallel + reduction axes)
#   • IRDetInvPerQpt        → linalg.generic (dim-specialised closed form)
#   • IRFaceMetric          → linalg.generic (face J + normal, dim-spec)
#   • IRInsertBlock         → tensor.insert_slice into Ke_all/be_all
#   • operator verbs / IRNonlinearSolve → matrix-free assembly + Krylov /
#     Newton loops reading the block tensors
# `IRFnCall` inside a payload becomes a `func.call` on its function.
# ────────────────────────────────────────────────────────────────────────────

function _mlir_emit_assemble(em::_MlirEmitter, target::MLIRTarget)
    # One path for static and time-stepping alike: every program phase
    # becomes one kernel; the driver runs the schedule (with a time loop
    # only when a :step phase exists).
    _mlir_emit_phase_kernels!(em, target, em.prog)
    # Solver callables recorded by IRSolveOperator sites — emitted at
    # module scope after the kernel functions.
    _mlir_emit_solver_callables!(em, target)
end

# Emit the per-phase kernel split for time-stepping programs — one
# func.func per IRProgram phase; the C++ driver runs the schedule:
#     @<fname>_init_solution(mesh, t)                  -> u_curr
#     @<fname>_geometry(mesh, t)                       -> (detJ, grad_phys, ...)   [:once, optional]
#     @<fname>_assemble(mesh, geo_slots..., t)         -> (handle slots...)       [:once]
#     @<fname>_step(step_slots..., u_prev, hist..., t) -> u_next                  [:per_step]
#
# Handle plumbing across function boundaries: `_mlir_ts_return_slots`
# expands each phase's declared outputs into an ordered tensor-slot
# list (operator handles fan out into their element/face tensors, maps,
# Dirichlet sets, and Jacobi diag). Producing phases return the slots
# as a multi-value return; consuming phases receive them as `%arg`s and
# rebind `em.tensors` / `em.op_handles` before walking their body. The
# SAME slot list drives both sides so argument positions match by
# construction. The driver moves buffers between calls by slot NAME
# (`_MlirTsPhasePlan` below).
# Snapshot each op_handle's slot-relevant metadata so consumers
# (@step, the solver callables) can rebuild the handle from arg-bound
# tensor SSAs.  Taken right after each assemble kernel's walk, while
# em.op_handles still holds that kernel's handles.
struct _MlirTsHandleSnapshot
    handle_name::Symbol
    shape::OperatorShape              # from em.op_handles[name].shape
    face_bids::Vector{Int}            # from handle.gather_map_face_bid_ssas
    has_gather_map_vol::Bool
    dirichlet_bcs::Vector{Tuple{Int,Int,Int,Int,Symbol}}   # `_set_key` per Dirichlet BC
    has_diag::Bool
    precond::Symbol
end

struct _MlirTsPhasePlan
    name::Symbol
    schedule::Symbol                # :once | :per_step
    input_names::Vector{Symbol}     # slot args pushed between mesh inputs and t
    output_names::Vector{Symbol}    # popped in order, stored by name
    has_status::Bool                # a solver-status vector follows the outputs
end

function _mlir_emit_phase_kernels!(em::_MlirEmitter, target::MLIRTarget,
                                    prog::IRProgram)
    D = em.components
    em.Nb = D * em.nnodes

    init_ph = program_phase(prog, PHASE_INIT_SOLUTION)
    if init_ph !== nothing
        _mlir_emit_ts_init_solution(em, target, init_ph.body)
        _ml_line!(em, "")
    end

    plan       = _MlirTsPhasePlan[]
    snaps      = _MlirTsHandleSnapshot[]        # handles from BOTH assemble kernels
    geo_slots  = _MlirTsSlot[]                  # geometry outputs feed both assembles
    step_slots = _MlirTsSlot[]                  # geometry + assemble outputs, deduped
    seen_step  = Set{Symbol}()

    for phname in (PHASE_GEOMETRY, PHASE_ASSEMBLE)
        ph = program_phase(prog, phname)
        ph === nothing && continue
        inputs = phname === PHASE_GEOMETRY ? _MlirTsSlot[] : geo_slots
        slots, has_status = _mlir_emit_ts_body_kernel!(em, target, ph, inputs)
        _ml_line!(em, "")
        if phname === PHASE_GEOMETRY
            geo_slots = slots
            # Geometry outputs are part of @step's uniform slot contract
            # too — in-step assembly (the nonlinear Newton loop) reads
            # detJ / grad_phys / hoisted _cq directly.
            for sl in slots
                push!(step_slots, sl)
                push!(seen_step, sl.name)
            end
        else
            append!(snaps, _mlir_snapshot_handle_slots(em))
            for sl in slots
                sl.name in seen_step && continue
                push!(step_slots, sl)
                push!(seen_step, sl.name)
            end
        end
        push!(plan, _MlirTsPhasePlan(phname, ph.schedule,
                                     [sl.name for sl in inputs],
                                     [sl.name for sl in slots], has_status))
    end

    step_ph = program_phase(prog, PHASE_STEP)
    step_ph !== nothing &&
        _mlir_emit_ts_step!(em, target, step_ph.body, step_slots, snaps)

    # Stash the schedule for the C++ driver render
    # (`_mlir_render_main_cpp_phases`): which kernels to call in what
    # order, which named buffers each consumes/produces, and the @step
    # argument list (empty for static programs — no :step phase).
    em.phase_plan = plan
    em.step_args  = step_ph === nothing ? Symbol[] : [sl.name for sl in step_slots]
end

# ── Handle plumbing — canonical slot list ────────────────────────────────
#
# After @assemble walks its nodes, `em.op_handles` holds one entry per
# `IRAssembleOperator` and `em.tensors` holds every element/face tensor
# + gather maps + Dirichlet indices/values + jacobi diags + RHS.  This
# function collects them into a deterministic ordered list — the same
# order @step's arg list will use.  Deduped by tensor name (shared
# tensors like `:gather_map_vol` show up in multiple handles but ship
# once).
#
# The list DOES NOT include `u_prev` or `t` — those are separate `@step`
# args tacked on at the end.  Slot layout:
#
#   for each handle (in em.op_handles insertion order):
#     shape.K_element_tensor   (:Ke_all, etc.)
#     shape.K_face_tensors     (per-Robin bid)
#     gather_map_vol           (shared → deduped)
#     per-Robin-bid face gather maps (shared → deduped)
#     dirichlet_indices_bc_<i> / dirichlet_values_bc_<i> (per Dirichlet BC)
#     jacobi_diag              (per-handle → unique)
#   for each IRAssembleRHS output of the phase:
#     b_out (RHS tensor)
struct _MlirTsSlot
    name::Symbol        # em.tensors key (or synthetic for handle-scoped tensors)
    mlir_type::String   # tensor<...>
    ssa::String         # SSA name from @assemble (used by @assemble's return)
end

# Expand a phase's declared outputs into backend tensor slots: an
# output naming an operator handle expands to that handle's tensor set
# (element/face tensors, maps, Dirichlet sets, Jacobi diag); any other
# name is a plain named tensor. Plan-driven — nothing is scanned from
# bodies.
function _mlir_ts_return_slots(em::_MlirEmitter,
                               outputs::Vector{Symbol})::Vector{_MlirTsSlot}
    slots = _MlirTsSlot[]
    seen  = Set{Symbol}()

    push_named!(name::Symbol) = begin
        (name in seen) && return
        haskey(em.tensors, name) ||
            error("MLIR TS return-slots: tensor :$name not registered")
        t = em.tensors[name]
        push!(slots, _MlirTsSlot(name, _mlir_tensor_type_str(t), t.ssa_name))
        push!(seen, name)
    end

    for out in outputs
        handle = get(em.op_handles, out, nothing)
        if handle === nothing
            push_named!(out)
            continue
        end
        shape = handle.shape
        push_named!(shape.K_element_tensor)
        for (_, face_sym) in shape.K_face_tensors
            push_named!(face_sym)
        end
        if handle.gather_map_vol_ssa != ""
            push_named!(:gather_map_vol)
            push_named!(:scatter_vol_offsets)
            push_named!(:scatter_vol_indices)
        end
        for (bid, _) in handle.gather_map_face_bid_ssas
            push_named!(Symbol("gather_map_face_bid_", bid))
            push_named!(Symbol("scatter_face_offsets_bid_", bid))
            push_named!(Symbol("scatter_face_indices_bid_", bid))
        end
        for ds in handle.dirichlet_sets
            push_named!(Symbol("dirichlet_indices_bc_", ds.bc_index))
            # Values produced in a later kernel (t- or field-dependent)
            # are not part of the handle.
            ds.val_ssa == "" || push_named!(ds.val_name)
        end
        if handle.jacobi_diag_ssa != ""
            diag_sym = Symbol("jacobi_diag_", out)
            haskey(em.tensors, diag_sym) ||
                _mlir_register_tensor!(em, diag_sym, handle.jacobi_diag_ssa,
                                        [em.Nb], "f64")
            push_named!(diag_sym)
        end
    end

    return slots
end

# Kernel arguments of @init_solution and the time-stepping kernels: the
# shared inputs plus the Dirichlet boundary-node lists, the fields an
# entry reads, the buffers another program computes for it (a schedule's
# mesh geometry), and `t`.
function _mlir_ts_mesh_inputs(em::_MlirEmitter)
    names = _mlir_common_input_names(em)
    if em.solve_shape !== nothing
        append!(names, Symbol("bdry_nodes_bid_", bid) for bid in dirichlet_bids(em.solve_shape))
    end
    append!(names, _field_vec(f) for f in _mlir_fields(em))
    append!(names, em.prog.info.shared)
    return push!(String[_mlir_input_arg(em, n) for n in names], "%t: tensor<1 x f64>")
end

_mlir_fields(em::_MlirEmitter) = program_fields(em.prog)

# Mesh + restriction-map + refel + face arguments shared by every kernel.
_mlir_common_mesh_inputs(em::_MlirEmitter) =
    String[_mlir_input_arg(em, n) for n in _mlir_common_input_names(em)]

# Shared kernel inputs in the order the C++ driver pushes them. The maps
# (output/export_data.jl) are node-level; the :geometry kernel expands them
# for the program's components (fem/dofmap.jl).
function _mlir_common_input_names(em::_MlirEmitter)
    names = Symbol[:mesh_nodes, :mesh_elements, :grid_loc2glb,
                   :node_scatter_starts, :node_scatter_indices, :grid_nodes]
    append!(names, (:Q, :Qr, :Qs, :Qt)[1:em.dim + 1])
    push!(names, :vN, :vNgrad, :qweights)
    bids = face_all_bids(em.shape)
    if !isempty(bids)
        append!(names, (:face_Q, :face_Qr, :face_Qs, :face_Qt)[1:em.dim + 1])
        push!(names, :face_qweights, :face_vN, :face_vNgrad, :face_normal_ref)
        for bid in bids
            push!(names, Symbol("bdry_face_list_", bid), Symbol("face_nodes_bid_", bid),
                  Symbol("node_face_scatter_starts_bid_", bid),
                  Symbol("node_face_scatter_indices_bid_", bid))
        end
    end
    :Qhess in em.prog.inputs && push!(names, :Qhess)     # programs reading second derivatives
    return names
end

# @<fname>_init_solution — the :init_solution phase (the initial value at
# every node, component-major) walked like any other body; returns u_curr.
function _mlir_emit_ts_init_solution(em::_MlirEmitter, target::MLIRTarget,
                                       init_nodes::Vector{IRNode})
    fname = target.func_name
    Nb = em.Nb
    has_face_bc = !isempty(em.shape.face_b_bids) || !isempty(em.shape.face_K_bids)

    _mlir_phase_doc!(em, program_phase(em.prog, PHASE_INIT_SOLUTION), "@$(fname)_init_solution")
    _ml_line!(em, "func.func @$(fname)_init_solution(")
    em.indent += 2
    inputs = _mlir_ts_mesh_inputs(em)
    for (i, s) in enumerate(inputs)
        _ml_line!(em, s * (i < length(inputs) ? "," : ""))
    end
    em.indent -= 2
    _ml_line!(em, ") -> tensor<$Nb x f64> {")
    em.indent += 2

    # Register mesh + refel inputs so grid_nodes lookups work.
    empty!(em.tensors)
    empty!(em.op_handles)
    empty!(em.loop_bindings)
    _mlir_register_inputs!(em, has_face_bc)

    _ml_line!(em, "%c0_i32 = arith.constant 0 : i32")
    _ml_line!(em, "%c0_f64 = arith.constant 0.0 : f64")
    _ml_line!(em, "%c0_idx = arith.constant 0 : index")
    _ml_line!(em, "%c1_idx = arith.constant 1 : index")
    _ml_line!(em, "%t_scalar = tensor.extract %t[%c0_idx] : tensor<1 x f64>")
    _ml_line!(em, "")

    for n in init_nodes
        n isa IRReturn || _mlir_walk_top(em, n)
    end
    _ml_line!(em, "return $(em.tensors[SYM_U_CURR].ssa_name) : tensor<$Nb x f64>")
    em.indent -= 2
    _ml_line!(em, "}")
end

# Generic assemble-like phase kernel: `@<fname>_<phase>` with
# signature (mesh inputs, <input slot args>, t) -> (output slots...).
# Used for :geometry and :assemble — the phase's
# declared outputs drive the multi-value return via
# `_mlir_ts_return_slots`.
function _mlir_emit_ts_body_kernel!(em::_MlirEmitter, target::MLIRTarget,
                                    ph::IRPhase,
                                    input_slots::Vector{_MlirTsSlot})
    fname = target.func_name
    has_face_bc = !isempty(em.shape.face_b_bids) || !isempty(em.shape.face_K_bids)

    _mlir_phase_doc!(em, ph, "@$(fname)_$(ph.name)")
    _ml_line!(em, "func.func @$(fname)_$(ph.name)(")
    em.indent += 2
    inputs = _mlir_ts_mesh_inputs(em)
    t_decl = pop!(inputs)                  # "%t: tensor<1 x f64>" goes last
    for s_ in inputs
        _ml_line!(em, s_ * ",")
    end
    if reads_history(em.prog, ph)          # an update / monitor reading old(...)
        for (f, k) in em.prog.info.history
            _ml_line!(em, _mlir_input_arg(em, _hist_vec(f, k)) * ",")
        end
    end
    for sl in input_slots
        _ml_line!(em, "%arg_$(sl.name): $(sl.mlir_type),")
    end
    _ml_line!(em, t_decl)
    em.indent -= 2

    # Buffer body emit so the multi-value return types (known only
    # after the walk) can be spliced into the head.
    saved_indent = em.indent
    em.indent += 2
    orig_text = em.text
    body_scratch = IOBuffer()
    em.text = body_scratch

    empty!(em.tensors)
    empty!(em.op_handles)
    empty!(em.loop_bindings)
    empty!(em.status)
    _mlir_register_inputs!(em, has_face_bc)
    for sl in input_slots
        (shape_julia, elt) = _mlir_parse_tensor_type(sl.mlir_type)
        _mlir_register_tensor!(em, sl.name, "%arg_$(sl.name)", shape_julia, elt)
    end

    _ml_line!(em, "%c0_i32 = arith.constant 0 : i32")
    _ml_line!(em, "%c0_f64 = arith.constant 0.0 : f64")
    _ml_line!(em, "%c0_idx = arith.constant 0 : index")
    _ml_line!(em, "%c1_idx = arith.constant 1 : index")
    _ml_line!(em, "%t_scalar = tensor.extract %t[%c0_idx] : tensor<1 x f64>")
    _ml_line!(em, "")

    _mlir_walk_kernel_body(em, ph.body)
    status = _mlir_emit_status!(em)

    body_str = String(take!(body_scratch))
    em.text = orig_text
    em.indent = saved_indent

    slots = _mlir_ts_return_slots(em, ph.outputs)
    ssas  = [s_.ssa for s_ in slots]
    types = [s_.mlir_type for s_ in slots]
    if status !== nothing
        append!(ssas, status); append!(types, _MLIR_STATUS_TYPES)
    end
    _ml_line!(em, ") -> (" * join(types, ", ") * ") {")
    em.indent += 2
    _ml_raw!(em, body_str)
    _ml_line!(em, "return $(join(ssas, ", ")) : $(join(types, ", "))")
    em.indent -= 2
    _ml_line!(em, "}")

    return slots, status !== nothing
end

# @<fname>_step — walks the :step phase body.  Args are the deduped
# union of the assemble kernels' output slots plus `u_prev` + `t`.
# Before the walk, rebinds `em.tensors` slot names to the %arg
# positions and reconstructs `em.op_handles` from the snapshots taken
# after each assemble kernel's walk.
function _mlir_emit_ts_step!(em::_MlirEmitter, target::MLIRTarget,
                               step_nodes::Vector{IRNode},
                               slots::Vector{_MlirTsSlot},
                               handle_snapshots::Vector{_MlirTsHandleSnapshot})
    fname = target.func_name
    Nb    = em.Nb

    # Emit signature — the UNIFORM kernel prefix (mesh inputs) first,
    # then the assemble kernels' output slots, then (u_prev, t). Mesh
    # inputs give in-step emission access to grid coords / boundary
    # node lists (e.g. Dirichlet values evaluated at t_eval).
    _mlir_phase_doc!(em, program_phase(em.prog, PHASE_STEP), "@$(fname)_step")
    _ml_line!(em, "func.func @$(fname)_step(")
    em.indent += 2
    mesh_inputs = _mlir_ts_mesh_inputs(em)
    pop!(mesh_inputs)                      # trailing %t declared below
    for mi in mesh_inputs
        _ml_line!(em, mi * ",")
    end
    for (i, s) in enumerate(slots)
        _ml_line!(em, "%arg_$(s.name): $(s.mlir_type),")
    end
    _ml_line!(em, "%u_prev: tensor<$Nb x f64>,")
    for (f, k) in em.prog.info.history     # past levels the driver keeps
        _ml_line!(em, _mlir_input_arg(em, _hist_vec(f, k)) * ",")
    end
    _ml_line!(em, "%t:      tensor<1 x f64>")
    em.indent -= 2
    has_status = any(n -> n isa Union{IRSolveOperator,IRNonlinearSolve},
                     ir_nodes(step_nodes))
    st_type = join(_MLIR_STATUS_TYPES, ", ")
    _ml_line!(em, ") -> " * (has_status ? "(tensor<$Nb x f64>, $st_type)" :
                                           "tensor<$Nb x f64>") * " {")
    em.indent += 2
    em.step_has_status = has_status

    # Reset walker state; register mesh inputs, then rebind slot names
    # to arg SSAs.
    empty!(em.tensors)
    empty!(em.op_handles)
    empty!(em.loop_bindings)
    empty!(em.status)
    _mlir_register_inputs!(em, !isempty(em.shape.face_b_bids) ||
                               !isempty(em.shape.face_K_bids))

    # Bind every slot to its %arg — the slot NAME is the em.tensors key
    # the walker (matvec / solve / axpby / IRRef) reads by.  Slot's
    # shape comes from the assemble-time `_MlirTsSlot.mlir_type`; parse
    # it back to Julia-order for the tensor record, OR bypass by
    # recomputing from em.shape / em.Nb.  Simpler: derive shape_julia
    # by looking at the tensor type string; we already know the
    # dims fit these standard shapes:
    for s in slots
        (shape_julia, elt) = _mlir_parse_tensor_type(s.mlir_type)
        _mlir_register_tensor!(em, s.name, "%arg_$(s.name)", shape_julia, elt)
    end

    # Bind u_prev under :u_curr (step body reads :u_curr — u_prev in the
    # SSA sense).  Bind :t as a rank-1 tensor and extract %t_scalar so
    # any downstream IRSym(:t) / :t_scalar reads work.
    _mlir_register_tensor!(em, :u_curr, "%u_prev", [Nb], "f64")
    for (f, k) in em.prog.info.history
        h = _hist_vec(f, k)
        shape, elt = _mlir_decl(em, h)
        _mlir_register_tensor!(em, h, "%$h", shape, elt)
    end

    # Common constants + t_scalar for the step body.
    _ml_line!(em, "%c0_i32 = arith.constant 0 : i32")
    _ml_line!(em, "%c0_f64 = arith.constant 0.0 : f64")
    _ml_line!(em, "%c0_idx = arith.constant 0 : index")
    _ml_line!(em, "%c1_idx = arith.constant 1 : index")
    _ml_line!(em, "%t_scalar = tensor.extract %t[%c0_idx] : tensor<1 x f64>")
    _ml_line!(em, "")

    # Rebuild em.op_handles from the snapshot metadata + the freshly
    # bound tensor SSAs.
    for snap in handle_snapshots
        em.op_handles[snap.handle_name] = _mlir_rebuild_handle(em, snap)
    end

    # Walk the step body.  Emitters for IRMatVecOperator /
    # IRSolveOperator / IRVecAxpby already
    # exist (last two are no-ops / SSA rebinds).
    _mlir_walk_kernel_body(em, step_nodes)

    # Return u_next — populated by IRSolveOperator at the tail of the
    # step body.
    haskey(em.tensors, :u_next) ||
        error("MLIR TS @step: :u_next never bound (no IRSolveOperator in step body?)")

    u_next = em.tensors[:u_next].ssa_name
    if has_status
        si, sf = _mlir_emit_status!(em)
        _ml_line!(em, "return $u_next, $si, $sf : tensor<$Nb x f64>, $st_type")
    else
        _ml_line!(em, "return $u_next : tensor<$Nb x f64>")
    end
    em.indent -= 2
    _ml_line!(em, "}")
end

function _mlir_snapshot_handle_slots(em::_MlirEmitter)
    snaps = _MlirTsHandleSnapshot[]
    for (name, handle) in em.op_handles
        push!(snaps, _MlirTsHandleSnapshot(
            name,
            handle.shape,
            [bid for (bid, _) in handle.gather_map_face_bid_ssas],
            handle.gather_map_vol_ssa != "",
            _set_key.(handle.dirichlet_sets),
            handle.jacobi_diag_ssa != "",
            handle.precond,
        ))
    end
    return snaps
end

function _mlir_rebuild_handle(em::_MlirEmitter, snap::_MlirTsHandleSnapshot)
    gm_vol_ssa = snap.has_gather_map_vol ?
        em.tensors[:gather_map_vol].ssa_name : ""
    face_gm_ssas = Tuple{Int,String}[]
    for bid in snap.face_bids
        gm_sym = Symbol("gather_map_face_bid_", bid)
        push!(face_gm_ssas, (bid, em.tensors[gm_sym].ssa_name))
    end
    dirichlet_sets = _MlirDirichletSet[]
    for (bc_index, bid, comp, nb, val_key) in snap.dirichlet_bcs
        # Values produced in this kernel or passed in; "" if neither yet.
        val_ssa = haskey(em.tensors, val_key) ? em.tensors[val_key].ssa_name : ""
        push!(dirichlet_sets,
              _MlirDirichletSet(bc_index,
                  em.tensors[Symbol("dirichlet_indices_bc_", bc_index)].ssa_name,
                  val_ssa, val_key, bid, comp, nb))
    end
    diag_ssa = snap.has_diag ?
        em.tensors[Symbol("jacobi_diag_", snap.handle_name)].ssa_name : ""
    return _MlirOpHandle(snap.shape, gm_vol_ssa, face_gm_ssas,
                          dirichlet_sets,
                          diag_ssa, snap.precond)
end

# Parse an MLIR tensor type like "tensor<A x B x C x f64>" back to
# (shape_julia::Vector{Int}, elt::String).  MLIR order is reversed
# from Julia order (see `_mlir_axis_order`); returned shape is in
# Julia column-major order.
function _mlir_parse_tensor_type(ts::AbstractString)
    m = match(r"^tensor<(.+)>$", strip(ts))
    m === nothing && error("MLIR TS parse: not a tensor type: $ts")
    parts = split(m.captures[1], " x ")
    elt   = String(strip(parts[end]))
    dims_mlir = [parse(Int, strip(p)) for p in parts[1:end-1]]
    return (reverse(dims_mlir), elt)
end

# Register every declared kernel input under its argument name.
function _mlir_register_inputs!(em::_MlirEmitter, has_face_bc::Bool)
    for b in values(em.prog.buffers)
        b.role === :input || continue
        _mlir_register_tensor!(em, b.name, "%$(b.name)", buffer_shape(b), _mlir_elt(b.eltype))
    end
end

# ────────────────────────────────────────────────────────────────────────────
# Kernel-scope walker (batched linalg.generic at function scope)
#
# Every op is batched over its outer axis (`:e` for volume,
# `:face_idx` for face BCs). Each op emits ONE function-scope `linalg.generic`
# (or a small chain of them for the write ops); no outer `scf.for` scaffold.
# IREE tiles the resulting linalg ops into `scf.forall` at codegen.
# ────────────────────────────────────────────────────────────────────────────

_mlir_walk_kernel_body(em::_MlirEmitter, nodes) =
    foreach(n -> _mlir_walk_top(em, n), nodes)

# Uniformly bind per-iteration scalar derivations from an op's
# `body_bindings` list at the top of a linalg.generic payload. Each pair
# `(sym, expr)` yields a fresh SSA scalar in current scope, then
# `sym` is bound in `em.loop_bindings` so downstream `IRRef` references
# (e.g. `IRRef(:mesh_elements, :v, :e_face)` when `sym === :e_face`)
# resolve exactly as they would for a native iter axis. Returns the list
# of bound symbols — caller passes it to `_mlir_unbind_body_bindings!`
# after the payload closes.
#
# This replaces the older `_mlir_bind_face_captures!` "detect face-batched
# op, extract (e_face, lf)" cheat with a first-class mechanism: every op
# declares what it needs, walker just evaluates the list.
function _mlir_bind_body_bindings!(em::_MlirEmitter,
                                    body_bindings::Vector{Pair{Symbol,Any}},
                                    axis_ssa::Dict{Symbol,String})
    bound = Symbol[]
    for (sym, expr) in body_bindings
        v = _mlir_lower_body_binding_expr(em, expr, axis_ssa)
        em.loop_bindings[sym] = v
        push!(bound, sym)
    end
    return bound
end

function _mlir_unbind_body_bindings!(em::_MlirEmitter, bound::Vector{Symbol})
    for sym in bound
        delete!(em.loop_bindings, sym)
    end
end

# Lower a single body-binding expression to a scalar SSA in current
# payload scope. The expression yields a 1-based Julia index value; the
# walker converts to a 0-based MLIR index before binding.
#
# Today only `IRRef(tensor, iter_axis, IRLit(col))` is used (face path:
# `IRRef(:bdry_face_list_<bid>, :face_idx, IRLit(1))` for e_face,
# `IRLit(2)` for lf). Extend when the IR grows more binding shapes.
function _mlir_lower_body_binding_expr(em::_MlirEmitter, expr,
                                        axis_ssa::Dict{Symbol,String})
    if expr isa IRRef
        t = em.tensors[expr.name]
        idx_ssa = String[]
        for i in expr.idx
            if i isa Symbol && haskey(axis_ssa, i)
                push!(idx_ssa, axis_ssa[i])
            elseif i isa Symbol && haskey(em.loop_bindings, i)
                push!(idx_ssa, em.loop_bindings[i])
            elseif i isa IRLit
                c = _mlir_fresh_ssa_local(em)
                _ml_line!(em, "$c = arith.constant $(Int(i.val) - 1) : index")
                push!(idx_ssa, c)
            else
                error("MLIR body binding: unhandled IRRef idx $(i) in $(expr)")
            end
        end
        raw = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$raw = tensor.extract $(t.ssa_name)[" *
                       join(_mlir_axis_order(idx_ssa), ", ") * "] : $(_mlir_tensor_type_str(t))")
        # Cast tensor value → index (assumes i32 storage as is standard
        # for our runtime i32 index tensors like bdry_face_list_<bid>).
        i64 = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$i64 = arith.extsi $raw : i32 to i64")
        idx = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$idx = arith.index_cast $i64 : i64 to index")
        # 1-based Julia → 0-based MLIR.
        c1 = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$c1 = arith.constant 1 : index")
        v0 = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$v0 = arith.subi $idx, $c1 : index  // 1-based → 0-based")
        return v0
    else
        error("MLIR body binding: unsupported expression type $(typeof(expr))")
    end
end

# ────────────────────────────────────────────────────────────────────────────
# Top-level walker: iterate IR body nodes and dispatch on type.
# ────────────────────────────────────────────────────────────────────────────

function _mlir_walk_top(em::_MlirEmitter, node)
    if node isa IRComment
        _mlir_emit_ir_comment(em, node.text)
        return
    elseif node isa IRAlloc
        _mlir_emit_alloc(em, node)
        return
    elseif node isa IRGather
        _mlir_emit_gather(em, node)
        return
    elseif node isa IRGenericLoop
        _mlir_emit_generic_loop(em, node)
        return
    elseif node isa IRDetInvPerQpt
        _mlir_emit_det_inv_per_qpt(em, node)
        return
    elseif node isa IRFaceMetric
        _mlir_emit_face_metric(em, node)
        return
    elseif node isa Union{IRFactorise, IRLinearSolve, IRReturn}
        # Driver handles BCs, factorise, solve, and final return.
        return
    elseif node isa IRAssembleOperator
        _mlir_emit_assemble_operator(em, node)
        return
    elseif node isa IRAssembleRHS
        _mlir_emit_assemble_rhs(em, node)
        return
    elseif node isa IRMatVecOperator
        _mlir_emit_matvec_operator(em, node)
        return
    elseif node isa IRSolveOperator
        _mlir_emit_solve_operator(em, node)
        return
    elseif node isa IRNonlinearSolve
        _mlir_emit_nonlinear_solve(em, node)
        return
    elseif node isa IRInsertBlock
        _mlir_emit_insert_block(em, node)
        return
    elseif node isa IRVecAxpby
        _mlir_emit_vec_axpby(em, node)
        return
        return
    elseif node isa IRVecSum
        _mlir_emit_vec_sum(em, node)
        return
    end
    error("MLIR walker (top-level): unhandled node type $(typeof(node))")
end


# ────────────────────────────────────────────────────────────────────────────
# Indexing maps + payload compiler.
# ────────────────────────────────────────────────────────────────────────────

# Build an affine_map string for an affine input access.
#   iter_axes : canonical ordered list of iteration variables (Julia order)
#   ref_idx   : the input's indices (Julia order)
# Result parts are translated to MLIR order via `_mlir_axis_order`.
function _mlir_index_map(iter_axes::Vector{Symbol}, ref_idx::Vector)
    julia_parts = String[]
    for idx in ref_idx
        if idx isa Symbol
            pos = findfirst(==(idx), iter_axes)
            pos === nothing &&
                error("index :$idx not in iter_axes $iter_axes")
            push!(julia_parts, "d$(pos - 1)")
        elseif idx isa IRLit
            push!(julia_parts, string(Int(idx.val) - 1))
        elseif idx isa IRSym
            pos = findfirst(==(idx.name), iter_axes)
            pos === nothing &&
                error("IRSym :$(idx.name) not in iter_axes")
            push!(julia_parts, "d$(pos - 1)")
        else
            error("MLIR index_map: unhandled ref index $(idx) (type $(typeof(idx)))")
        end
    end
    mlir_parts = _mlir_axis_order(julia_parts)
    args = join(["d$i" for i in 0:(length(iter_axes) - 1)], ", ")
    body = isempty(mlir_parts) ? "" : join(mlir_parts, ", ")
    return "affine_map<($args) -> ($body)>"
end

# Compile a body expression tree into a sequence of arith/math/func ops.
# ref_to_arg : payload SSA of each input (`IRArg(k)` → ref_to_arg[k]).
# out_elt    : "f64" or "i32" — target element type
# Returns the SSA name of the final value.
function _mlir_compile_body(em::_MlirEmitter, expr, ref_to_arg::AbstractVector, out_elt::AbstractString = "f64")
    if expr isa IRArg
        return ref_to_arg[expr.k]
    elseif expr isa Symbol
        # Bare Symbol as a call argument — usually :t (current time).
        expr === :t && return "%t_scalar"
        # Loop-bound axis symbol? Very unusual, but for safety:
        haskey(em.loop_bindings, expr) && return em.loop_bindings[expr]
        error("MLIR body: unhandled bare Symbol :$expr")
    elseif expr isa IRLit
        v = _mlir_fresh_ssa_local(em)
        if out_elt == "f64" || (expr.val isa AbstractFloat)
            _ml_line!(em, "$v = arith.constant $(_mlir_float_literal(Float64(expr.val))) : f64")
        else
            _ml_line!(em, "$v = arith.constant $(Int(expr.val)) : $out_elt")
        end
        return v
    elseif expr isa IRSym
        expr.name === :t && return "%t_scalar"
        # Axis / dimension symbols (Np, Nq, nnodes, …) are compile-time
        # constants — emit as arith.constant of the target type.
        try
            v = _axis_symbol_int(em, expr.name)
            r = _mlir_fresh_ssa_local(em)
            if out_elt == "f64"
                _ml_line!(em, "$r = arith.constant $(_mlir_float_literal(Float64(v))) : f64")
            else
                _ml_line!(em, "$r = arith.constant $v : $out_elt")
            end
            return r
        catch
            error("MLIR body: unresolved IRSym :$(expr.name)")
        end
    elseif expr isa IRCall
        callee = expr.callee
        if callee === :+ || callee === :* || callee === :- || callee === :/
            return _mlir_compile_binop_chain(em, expr, ref_to_arg, out_elt)
        elseif callee in UNARY_MATH
            return _mlir_unary_math!(em, callee, _mlir_compile_body(em, expr.args[1], ref_to_arg, "f64"))
        elseif callee === :^
            return _mlir_compile_pow(em, expr.args, ref_to_arg)
        end
        error("MLIR body: unhandled call :$callee (expr $expr)")
    elseif expr isa IRFnCall
        fname = "@$(expr.fn)"
        arg_ssa = [_mlir_compile_body(em, a, ref_to_arg, "f64") for a in expr.args]
        r = _mlir_fresh_ssa_local(em)
        arg_str = join(arg_ssa, ", ")
        arg_types = join(fill("f64", length(arg_ssa)), ", ")
        _ml_line!(em, "$r = func.call $fname($arg_str) : ($arg_types) -> f64")
        return r
    end
    error("MLIR body: unhandled expr $(typeof(expr))")
end

function _mlir_compile_binop_chain(em, expr::IRCall, ref_to_arg, out_elt)
    callee = expr.callee
    args = expr.args
    if callee === :- && length(args) == 1
        v = _mlir_compile_body(em, args[1], ref_to_arg, out_elt)
        r = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$r = arith.negf $v : $out_elt")
        return r
    end
    op_str = callee === :+ ? "arith.addf" :
             callee === :* ? "arith.mulf" :
             callee === :- ? "arith.subf" :
             callee === :/ ? "arith.divf" :
             error("unknown binop $callee")
    if out_elt == "i32" || out_elt == "i64"
        # Integer flavor for pure-integer index arithmetic.
        op_str = callee === :+ ? "arith.addi" :
                 callee === :* ? "arith.muli" :
                 callee === :- ? "arith.subi" :
                 error("integer / not supported")
    end
    acc = _mlir_compile_body(em, args[1], ref_to_arg, out_elt)
    for a in args[2:end]
        rhs = _mlir_compile_body(em, a, ref_to_arg, out_elt)
        r = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$r = $op_str $acc, $rhs : $out_elt")
        acc = r
    end
    return acc
end

function _mlir_compile_pow(em, args, ref_to_arg)
    base = _mlir_compile_body(em, args[1], ref_to_arg, "f64")
    exp_node = args[2]
    if exp_node isa Integer && 0 <= exp_node <= 8
        n = Int(exp_node)
        if n == 0
            v = _mlir_fresh_ssa_local(em)
            _ml_line!(em, "$v = arith.constant 1.0 : f64")
            return v
        end
        acc = base
        for _ in 2:n
            r = _mlir_fresh_ssa_local(em)
            _ml_line!(em, "$r = arith.mulf $acc, $base : f64")
            acc = r
        end
        return acc
    end
    exp_ssa = _mlir_compile_body(em, exp_node, ref_to_arg, "f64")
    r = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$r = math.powf $base, $exp_ssa : f64")
    return r
end

# ────────────────────────────────────────────────────────────────────────────
# IRGenericLoop → linalg.generic
# ────────────────────────────────────────────────────────────────────────────

# Category tag by target buffer name — pattern-match on the Finch
# naming convention used in build_ir.jl and lower_fem_to_linalg.jl.
function _mlir_generic_loop_tag(name::Symbol)
    s = String(name)
    startswith(s, "_J_face")                                             && return "face J"
    startswith(s, "_J")                                                  && return "geo_factors"
    (s == "_detJ_inv" || s == "_detJ")                                   && return "det/inv-J"
    startswith(s, "detJ_s")                                              && return "face metric"
    startswith(s, "normal_phys")                                         && return "face metric"
    startswith(s, "_xq_face")                                            && return "coord (face)"
    startswith(s, "_xq")                                                 && return "coord"
    (startswith(s, "_grad_phys") || startswith(s, "grad_phys"))          && return "gradients"
    (startswith(s, "_ke_rows") || startswith(s, "_ke_cols"))             && return "ke_index"
    startswith(s, "_ke_rows_face") || startswith(s, "_ke_cols_face")     && return "ke_index (face)"
    startswith(s, "_be_indices_face")                                    && return "be_index (face)"
    startswith(s, "_be_indices")                                         && return "be_index"
    startswith(s, "Ke_face")                                             && return "kernel Ke (face)"
    startswith(s, "be_face")                                             && return "kernel be (face)"
    startswith(s, "cq_face")                                             && return "coef (face)"
    (startswith(s, "_alpha_face") || startswith(s, "_beta_face") ||
     startswith(s, "_gamma_face"))                                       && return "Robin coef"
    startswith(s, "Ke")                                                  && return "kernel Ke"
    startswith(s, "be")                                                  && return "kernel be"
    (startswith(s, "cq") || startswith(s, "_cq") || startswith(s, "_coef")) && return "coef"
    startswith(s, "vertex_coords")                                       && return "gather vc"
    return "compute"
end

# Compact math-style summary: "name[axes] = op body_hint  (reduce over …)".
function _mlir_generic_loop_detail(name, out_axes, reduce_axes, op, init)
    out_str = isempty(out_axes) ? "" : "[$(join(out_axes, ", "))]"
    op_str  = op === :accumulate ? "+=" : "="
    init_note = init === :no_init ? "  (carry existing)" : ""
    red_note  = isempty(reduce_axes) ? "" : "  (reduce over $(join(reduce_axes, ", ")))"
    return "$(name)$(out_str) $(op_str) …$(red_note)$(init_note)"
end

function _mlir_emit_generic_loop(em::_MlirEmitter, node::IRGenericLoop)
    name = node.name
    out_axes = collect(node.out_axes)
    axis_ranges = node.axis_ranges
    body = node.body
    op = node.op
    init = node.init

    reduce_axes = sort(collect(setdiff(Set(keys(axis_ranges)), Set(out_axes))))
    iter_axes = vcat(out_axes, reduce_axes)  # canonical order
    iter_axes_set = Set(iter_axes)

    # Heading — categorise by the target buffer name so readers can
    # spot geo-factor / coord / gradient / coef / element-matrix stages
    # at a glance in the emitted MLIR.
    _mlir_heading!(em, _mlir_generic_loop_tag(name),
                   _mlir_generic_loop_detail(name, out_axes, reduce_axes, op, init))

    out_shape_julia, elt = _mlir_decl(em, name)
    isempty(out_shape_julia) && error("MLIR: 0-dim IRGenericLoop output ($name) not supported yet")

    tensor_type_str = _mlir_tensor_type_str(out_shape_julia, elt)

    # Affine inputs become operands with an indexing map; the others are
    # read inside the payload (tensor.extract at the bound indices).
    affine = Bool[is_affine(inp, iter_axes_set) for inp in node.ins]
    ref_to_arg = Vector{String}(undef, length(node.ins))
    input_ssa = String[]
    input_types = String[]
    input_maps = String[]
    payload_arg_names = String[]
    payload_arg_types = String[]
    for (k, inp) in enumerate(node.ins)
        affine[k] || continue
        t = em.tensors[inp.name]
        push!(input_ssa,   t.ssa_name)
        push!(input_types, _mlir_tensor_type_str(t))
        push!(input_maps,  _mlir_index_map(iter_axes, inp.idx))
        an = "%arg$(length(input_ssa))"
        push!(payload_arg_names, an)
        push!(payload_arg_types, t.elt_type)
        ref_to_arg[k] = an
    end

    # Output indexing map.
    out_map = _mlir_index_map(iter_axes, Vector{Any}(out_axes))

    # Iterator types.
    iter_types_strs = [ax in out_axes ? "\"parallel\"" : "\"reduction\"" for ax in iter_axes]

    # Initialise the `outs` operand. Two independent choices:
    #   • Where does the initial value come from?
    #       – reduction axes present OR `init != :no_init` → linalg.fill
    #         with the initialiser (defaults to 0.0 when a reduction seeds
    #         a fresh accumulator).
    #       – `:accumulate` with `:no_init` AND the name is already
    #         registered → carry the previous SSA tensor as `outs`
    #         (matches Julia's "mutate the same buffer" semantics for
    #         phys_grad k=2 &c.).
    #       – Otherwise → tensor.empty (uninitialised, we overwrite).
    #   • How the payload combines with `%acc`:
    #       – When there is a reduction axis OR op=:accumulate, we
    #         accumulate via arith.addf (`yield %acc + body`).
    #       – Otherwise it's a pure :assign — `yield body`.
    has_reduction = !isempty(reduce_axes)
    name_exists   = haskey(em.tensors, name)

    empty_name = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$empty_name = tensor.empty() : $tensor_type_str")
    outs_name = empty_name

    need_fill = has_reduction || (op === :accumulate && init !== :no_init)
    carry_existing = op === :accumulate && init === :no_init && name_exists

    if need_fill
        init_val_raw = init === :no_init ? 0.0 :
                        (init isa Number ? init : (init isa IRLit ? init.val : nothing))
        init_val_raw === nothing &&
            error("MLIR IRGenericLoop($name): non-literal init not supported ($(init))")
        init_const = _mlir_fresh_ssa_local(em)
        if elt == "f64"
            _ml_line!(em, "$init_const = arith.constant $(_mlir_float_literal(Float64(init_val_raw))) : f64")
        else
            _ml_line!(em, "$init_const = arith.constant $(Int(init_val_raw)) : $elt")
        end
        fill_name = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$fill_name = linalg.fill ins($init_const : $elt) outs($empty_name : $tensor_type_str) -> $tensor_type_str")
        outs_name = fill_name
    elseif carry_existing
        outs_name = em.tensors[name].ssa_name
    end

    # For :assign with no reduction, we can use linalg.fill semantics —
    # but generic still works. Emit linalg.generic uniformly.
    result_name = _mlir_fresh_ssa_local(em)

    _ml_line!(em, "$result_name = linalg.generic {")
    _ml_line!(em, "  indexing_maps = [")
    for (i, m) in enumerate(input_maps)
        _ml_line!(em, "    $m,")
    end
    _ml_line!(em, "    $out_map")
    _ml_line!(em, "  ],")
    _ml_line!(em, "  iterator_types = [$(join(iter_types_strs, ", "))]")
    if isempty(input_ssa)
        _ml_line!(em, "} outs($outs_name : $tensor_type_str) {")
    else
        _ml_line!(em, "} ins(" * join(input_ssa, ", ") * " : " *
                       join(input_types, ", ") * ")")
        _ml_line!(em, "  outs($outs_name : $tensor_type_str) {")
    end

    # Payload region
    acc_arg = "%acc"
    args_decl = String[]
    for (an, at) in zip(payload_arg_names, payload_arg_types)
        push!(args_decl, "$an: $at")
    end
    push!(args_decl, "$acc_arg: $elt")
    _ml_line!(em, "  ^bb0(" * join(args_decl, ", ") * "):")
    em.indent += 4

    # Bind iter-axis symbols to `linalg.index` SSA names so captured-ref
    # tensor.extracts can resolve loop-var indices to values.
    axis_ssa = Dict{Symbol,String}()
    for (i, ax) in enumerate(iter_axes)
        an = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$an = linalg.index $(i - 1) : index")
        axis_ssa[ax] = an
    end

    # Uniform per-iteration bindings (e.g. face-path :e_face / :lf pulled
    # from bdry_face_list[face_idx]). Declared on the IR node itself; no
    # target-specific "is this face-batched?" detection.
    bound_syms = _mlir_bind_body_bindings!(em, node.body_bindings, axis_ssa)

    # Non-affine inputs: tensor.extract inside the payload.
    for (k, r) in enumerate(node.ins)
        affine[k] && continue
        t = em.tensors[r.name]
        idx_ssa = String[]
        for i in r.idx
            if i isa Symbol && haskey(axis_ssa, i)
                push!(idx_ssa, axis_ssa[i])
            elseif i isa Symbol && haskey(em.loop_bindings, i)
                push!(idx_ssa, em.loop_bindings[i])
            elseif i isa IRSym && haskey(axis_ssa, i.name)
                push!(idx_ssa, axis_ssa[i.name])
            elseif i isa IRSym && haskey(em.loop_bindings, i.name)
                push!(idx_ssa, em.loop_bindings[i.name])
            elseif i isa IRLit
                c = _mlir_fresh_ssa_local(em)
                _ml_line!(em, "$c = arith.constant $(Int(i.val) - 1) : index")
                push!(idx_ssa, c)
            else
                error("MLIR generic-loop input: unhandled index $(i) in :$(r.name)")
            end
        end
        v = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$v = tensor.extract $(t.ssa_name)[" *
                       join(_mlir_axis_order(idx_ssa), ", ") * "] : $(_mlir_tensor_type_str(t))")
        ref_to_arg[k] = v
    end

    body_val = _mlir_compile_body(em, body, ref_to_arg, elt)

    if has_reduction || op === :accumulate
        combined = _mlir_fresh_ssa_local(em)
        combine_op = elt == "f64" ? "arith.addf" : "arith.addi"
        _ml_line!(em, "$combined = $combine_op $acc_arg, $body_val : $elt")
        _ml_line!(em, "linalg.yield $combined : $elt")
    else
        # :assign, no reduction — pure overwrite (acc is unused).
        _ml_line!(em, "linalg.yield $body_val : $elt")
    end

    em.indent -= 4
    _ml_line!(em, "} -> $tensor_type_str")
    _ml_line!(em, "")

    _mlir_unbind_body_bindings!(em, bound_syms)
    _mlir_register_tensor!(em, name, result_name, out_shape_julia, elt)
end

# ────────────────────────────────────────────────────────────────────────────
# IRGather → linalg.generic with indirect indexing in the payload.
# ────────────────────────────────────────────────────────────────────────────

function _mlir_emit_gather(em::_MlirEmitter, node::IRGather)
    out_axes = collect(node.out_axes)
    axis_ranges = node.axis_ranges
    src_name = node.src
    src_axes = node.src_axes

    out_shape_julia, elt = _mlir_decl(em, node.name)
    src_tensor = em.tensors[src_name]

    out_type = _mlir_tensor_type_str(out_shape_julia, elt)

    _mlir_heading!(em, "gather",
                   "$(node.name)[$(join(out_axes, ", "))] ← $(src_name)[$(join(map(_mlir_pretty, src_axes), ", "))]")

    empty_n = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$empty_n = tensor.empty() : $out_type")
    result_n = _mlir_fresh_ssa_local(em)

    # linalg.generic with identity output map, no inputs (indirect reads
    # inside the payload) — use `outs` only.
    id_map = "affine_map<(" *
             join(["d$i" for i in 0:(length(out_axes) - 1)], ", ") *
             ") -> (" *
             join(["d$i" for i in (length(out_axes) - 1):-1:0], ", ") *
             ")>"
    _ml_line!(em, "$result_n = linalg.generic {")
    _ml_line!(em, "  indexing_maps = [$id_map],")
    _ml_line!(em, "  iterator_types = [" * join(fill("\"parallel\"", length(out_axes)), ", ") * "]")
    _ml_line!(em, "} outs($empty_n : $out_type) {")
    _ml_line!(em, "  ^bb0(%unused: $elt):")
    em.indent += 4

    # Bind out_axes to linalg.index N.
    axis_ssa = Dict{Symbol,String}()
    for (i, ax) in enumerate(out_axes)
        an = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$an = linalg.index $(i - 1) : index")
        axis_ssa[ax] = an
    end

    # Uniform per-iteration bindings — same mechanism as IRGenericLoop.
    bound_syms = _mlir_bind_body_bindings!(em, node.body_bindings, axis_ssa)

    src_idx_ssa = String[_mlir_gather_index(em, i, axis_ssa) for i in src_axes]
    _ml_line!(em, "%val = tensor.extract $(src_tensor.ssa_name)[" *
                   join(_mlir_axis_order(src_idx_ssa), ", ") *
                   "] : $(_mlir_tensor_type_str(src_tensor))")
    _ml_line!(em, "linalg.yield %val : $elt")

    em.indent -= 4
    _ml_line!(em, "} -> $out_type")
    _ml_line!(em, "")

    _mlir_unbind_body_bindings!(em, bound_syms)
    _mlir_register_tensor!(em, node.name, result_n, out_shape_julia, elt)
end

# 0-based `index` SSA for one gather source index: a loop axis (direct),
# a literal, an IRRef (indirect lookup like mesh_elements[v, e]), or
# `IRCall(:+, idx, IRLit(k))` — `idx` shifted by a constant (a vector
# field's component block).
function _mlir_gather_index(em::_MlirEmitter, i, axis_ssa::Dict{Symbol,String})
    i isa Symbol && haskey(axis_ssa, i) && return axis_ssa[i]
    i isa Symbol && haskey(em.loop_bindings, i) && return em.loop_bindings[i]
    if i isa IRSym
        haskey(em.loop_bindings, i.name) || error("MLIR gather: unbound loop var :$(i.name)")
        return em.loop_bindings[i.name]
    end
    i isa IRRef && return _mlir_emit_indirect_read(em, i, axis_ssa)
    v = _mlir_fresh_ssa_local(em)
    if i isa IRLit
        _ml_line!(em, "$v = arith.constant $(Int(i.val) - 1) : index")
    elseif i isa IRCall && i.callee === :+ && length(i.args) == 2 && i.args[2] isa IRLit
        base = _mlir_gather_index(em, i.args[1], axis_ssa)
        k = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$k = arith.constant $(Int(i.args[2].val)) : index")
        _ml_line!(em, "$v = arith.addi $base, $k : index")
    else
        error("MLIR gather: unhandled src index $i")
    end
    return v
end

# Emit tensor.extract for an IRRef with symbol indices (used by gather
# indirect indexing). Returns the SSA name of the loaded value (index-
# converted to `index` type).
function _mlir_emit_indirect_read(em::_MlirEmitter, ref::IRRef, axis_ssa::Dict{Symbol,String})
    t = em.tensors[ref.name]
    idx_ssa = String[]
    for i in ref.idx
        if i isa Symbol && haskey(axis_ssa, i)
            push!(idx_ssa, axis_ssa[i])
        elseif i isa Symbol && haskey(em.loop_bindings, i)
            push!(idx_ssa, em.loop_bindings[i])
        elseif i isa IRLit
            v = _mlir_fresh_ssa_local(em)
            _ml_line!(em, "$v = arith.constant $(Int(i.val) - 1) : index")
            push!(idx_ssa, v)
        elseif i isa IRSym
            haskey(em.loop_bindings, i.name) ||
                error("MLIR indirect: unbound :$(i.name)")
            push!(idx_ssa, em.loop_bindings[i.name])
        else
            error("MLIR indirect: unhandled idx $(i)")
        end
    end
    val_i32 = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$val_i32 = tensor.extract $(t.ssa_name)[" *
                   join(_mlir_axis_order(idx_ssa), ", ") *
                   "] : $(_mlir_tensor_type_str(t))")
    val_i64 = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$val_i64 = arith.extsi $val_i32 : i32 to i64")
    val_idx = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$val_idx = arith.index_cast $val_i64 : i64 to index")
    val_m1 = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$val_m1 = arith.subi $val_idx, %c1_idx : index  // Julia 1-based → MLIR 0-based")
    return val_m1
end

# ────────────────────────────────────────────────────────────────────────────
# IRDetInvPerQpt → linalg.generic (dim-specialised closed form).
# ────────────────────────────────────────────────────────────────────────────

function _mlir_emit_det_inv_per_qpt(em::_MlirEmitter, node::IRDetInvPerQpt)
    J_name = node.J
    detJ_name = node.detJ
    Jinv_name = node.Jinv
    J_t = em.tensors[J_name]
    dim = em.dim
    Nq = em.Nq

    # :e is batched onto both outputs (parallel outer axis). `_J_local`
    # is [nel, dim, dim, Nq] (Julia) → MLIR tensor<Nq x dim x dim x nel x f64>;
    # detJ/Jinv carry nel as their outer Julia axis. `%e = linalg.index 0`
    # inside every payload.
    (!isempty(node.out_axes) && first(node.out_axes) === :e) ||
        error("MLIR IRDetInvPerQpt: only :e-batched form is supported (got out_axes=$(node.out_axes))")

    detJ_shape = first(_mlir_decl(em, detJ_name))
    Jinv_shape = first(_mlir_decl(em, Jinv_name))
    detJ_type = _mlir_tensor_type_str(detJ_shape, "f64")
    Jinv_type = _mlir_tensor_type_str(Jinv_shape, "f64")
    J_type    = _mlir_tensor_type_str(J_t)

    _mlir_heading!(em, "det/inv-J",
                   "$(detJ_name)[e, q] = |$(J_name)[e,:,:,q]| ; $(Jinv_name)[e,:,:,q] = $(J_name)[e,:,:,q]^-1   (dim=$(dim))")

    # detJ[e, q] — iter_axes (Julia): [:e, :q]; MLIR map: (e, q) -> (q, e).
    det_empty = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$det_empty = tensor.empty() : $detJ_type")
    det_res = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$det_res = linalg.generic {")
    _ml_line!(em, "  indexing_maps = [affine_map<(e, q) -> (q, e)>],")
    _ml_line!(em, "  iterator_types = [\"parallel\", \"parallel\"]")
    _ml_line!(em, "} outs($det_empty : $detJ_type) {")
    _ml_line!(em, "  ^bb0(%unused: f64):")
    em.indent += 4
    _ml_line!(em, "%e = linalg.index 0 : index")
    _ml_line!(em, "%q = linalg.index 1 : index")
    if dim == 1
        _ml_line!(em, "%c0 = arith.constant 0 : index")
        _ml_line!(em, "%J11 = tensor.extract $(J_t.ssa_name)[%q, %c0, %c0, %e] : $J_type")
        _ml_line!(em, "linalg.yield %J11 : f64")
    elseif dim == 2
        _ml_line!(em, "%c0 = arith.constant 0 : index")
        _ml_line!(em, "%c1 = arith.constant 1 : index")
        # Julia _J_local[e, i, k, q] → MLIR access [q, k, i, e]. Labels:
        # J12 = J[i=1, k=0], J21 = J[i=0, k=1].
        _ml_line!(em, "%J11 = tensor.extract $(J_t.ssa_name)[%q, %c0, %c0, %e] : $J_type")
        _ml_line!(em, "%J12 = tensor.extract $(J_t.ssa_name)[%q, %c0, %c1, %e] : $J_type")
        _ml_line!(em, "%J21 = tensor.extract $(J_t.ssa_name)[%q, %c1, %c0, %e] : $J_type")
        _ml_line!(em, "%J22 = tensor.extract $(J_t.ssa_name)[%q, %c1, %c1, %e] : $J_type")
        _ml_line!(em, "%ad = arith.mulf %J11, %J22 : f64")
        _ml_line!(em, "%bc = arith.mulf %J12, %J21 : f64")
        _ml_line!(em, "%d  = arith.subf %ad, %bc : f64")
        _ml_line!(em, "linalg.yield %d : f64")
    elseif dim == 3
        _ml_line!(em, "%c0 = arith.constant 0 : index")
        _ml_line!(em, "%c1 = arith.constant 1 : index")
        _ml_line!(em, "%c2 = arith.constant 2 : index")
        # Julia _J_local[e, i, k, q] → MLIR access [q, k, i, e]. Label
        # J(i)(k) has i as the inner index and k as the outer, so extract
        # at [q, %c(k-1), %c(i-1), %e].
        for i in 0:2, k in 0:2
            iname = "%J$(i+1)$(k+1)"
            _ml_line!(em, "$iname = tensor.extract $(J_t.ssa_name)[%q, %c$(k), %c$(i), %e] : $J_type")
        end
        _ml_line!(em, "%m1 = arith.mulf %J22, %J33 : f64")
        _ml_line!(em, "%m2 = arith.mulf %J23, %J32 : f64")
        _ml_line!(em, "%c1v = arith.subf %m1, %m2 : f64")
        _ml_line!(em, "%m3 = arith.mulf %J21, %J33 : f64")
        _ml_line!(em, "%m4 = arith.mulf %J23, %J31 : f64")
        _ml_line!(em, "%c2v = arith.subf %m3, %m4 : f64")
        _ml_line!(em, "%m5 = arith.mulf %J21, %J32 : f64")
        _ml_line!(em, "%m6 = arith.mulf %J22, %J31 : f64")
        _ml_line!(em, "%c3v = arith.subf %m5, %m6 : f64")
        _ml_line!(em, "%t1 = arith.mulf %J11, %c1v : f64")
        _ml_line!(em, "%t2 = arith.mulf %J12, %c2v : f64")
        _ml_line!(em, "%t3 = arith.mulf %J13, %c3v : f64")
        _ml_line!(em, "%tt = arith.subf %t1, %t2 : f64")
        _ml_line!(em, "%d  = arith.addf %tt, %t3 : f64")
        _ml_line!(em, "linalg.yield %d : f64")
    end
    em.indent -= 4
    _ml_line!(em, "} -> $detJ_type")
    _ml_line!(em, "")
    _mlir_register_tensor!(em, detJ_name, det_res, detJ_shape, "f64")

    # Jinv[e, i, k, q] — iter_axes (Julia): [:e, :i, :k, :q];
    # MLIR map: (e, i, k, q) -> (q, k, i, e).
    ji_empty = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$ji_empty = tensor.empty() : $Jinv_type")
    ji_res = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$ji_res = linalg.generic {")
    _ml_line!(em, "  indexing_maps = [affine_map<(e, i, k, q) -> (q, k, i, e)>],")
    _ml_line!(em, "  iterator_types = [\"parallel\", \"parallel\", \"parallel\", \"parallel\"]")
    _ml_line!(em, "} outs($ji_empty : $Jinv_type) {")
    _ml_line!(em, "  ^bb0(%unused: f64):")
    em.indent += 4
    if dim == 1
        _ml_line!(em, "%e = linalg.index 0 : index")
        _ml_line!(em, "%q = linalg.index 3 : index")
        _ml_line!(em, "%c0 = arith.constant 0 : index")
        _ml_line!(em, "%J11 = tensor.extract $(J_t.ssa_name)[%q, %c0, %c0, %e] : $J_type")
        _ml_line!(em, "%c1_f = arith.constant 1.0 : f64")
        _ml_line!(em, "%inv = arith.divf %c1_f, %J11 : f64")
        _ml_line!(em, "linalg.yield %inv : f64")
    elseif dim == 2
        _ml_line!(em, "%e = linalg.index 0 : index")
        _ml_line!(em, "%i = linalg.index 1 : index")
        _ml_line!(em, "%k = linalg.index 2 : index")
        _ml_line!(em, "%q = linalg.index 3 : index")
        _ml_line!(em, "%c0 = arith.constant 0 : index")
        _ml_line!(em, "%c1 = arith.constant 1 : index")
        # Julia _J_local[e, i, k, q] → MLIR access [q, k, i, e]. Labels:
        # J12 = J[i=1, k=0], J21 = J[i=0, k=1].
        _ml_line!(em, "%J11 = tensor.extract $(J_t.ssa_name)[%q, %c0, %c0, %e] : $J_type")
        _ml_line!(em, "%J12 = tensor.extract $(J_t.ssa_name)[%q, %c0, %c1, %e] : $J_type")
        _ml_line!(em, "%J21 = tensor.extract $(J_t.ssa_name)[%q, %c1, %c0, %e] : $J_type")
        _ml_line!(em, "%J22 = tensor.extract $(J_t.ssa_name)[%q, %c1, %c1, %e] : $J_type")
        _ml_line!(em, "%d  = tensor.extract $det_res[%q, %e] : $detJ_type")
        _ml_line!(em, "%inv11 = arith.divf %J22, %d : f64")
        _ml_line!(em, "%nJ12 = arith.negf %J12 : f64")
        _ml_line!(em, "%inv21 = arith.divf %nJ12, %d : f64  // Jinv[i=1, k=0, q] = -J12/d")
        _ml_line!(em, "%nJ21 = arith.negf %J21 : f64")
        _ml_line!(em, "%inv12 = arith.divf %nJ21, %d : f64  // Jinv[i=0, k=1, q] = -J21/d")
        _ml_line!(em, "%inv22 = arith.divf %J11, %d : f64")
        _ml_line!(em, "// Select by (i, k): stores Jinv[i, k, q] = J^{-T}[i, k].")
        _ml_line!(em, "%k_is_0 = arith.cmpi eq, %k, %c0 : index")
        _ml_line!(em, "%i_is_0 = arith.cmpi eq, %i, %c0 : index")
        _ml_line!(em, "%r_k0 = arith.select %i_is_0, %inv11, %inv12 : f64")
        _ml_line!(em, "%r_k1 = arith.select %i_is_0, %inv21, %inv22 : f64")
        _ml_line!(em, "%r   = arith.select %k_is_0, %r_k0, %r_k1 : f64")
        _ml_line!(em, "linalg.yield %r : f64")
    elseif dim == 3
        _ml_line!(em, "%e = linalg.index 0 : index")
        _ml_line!(em, "%i = linalg.index 1 : index")
        _ml_line!(em, "%k = linalg.index 2 : index")
        _ml_line!(em, "%q = linalg.index 3 : index")
        _ml_line!(em, "%c0 = arith.constant 0 : index")
        _ml_line!(em, "%c1 = arith.constant 1 : index")
        _ml_line!(em, "%c2 = arith.constant 2 : index")
        # Julia _J_local[e, i, k, q] → MLIR access [q, k, i, e]. Label
        # convention: J(i)(k) has i as the inner index and k as the outer.
        for i in 0:2, k in 0:2
            iname = "%J$(i+1)$(k+1)"
            _ml_line!(em, "$iname = tensor.extract $(J_t.ssa_name)[%q, %c$(k), %c$(i), %e] : $J_type")
        end
        # detJ read (same tensor as detJ_res but that lives outside this
        # linalg.generic — re-derive via extract). Cheaper to just
        # extract the det tensor at (q, e).
        _ml_line!(em, "%d = tensor.extract $det_res[%q, %e] : $detJ_type")
        # Cofactor matrix C — J^{-T}[i,k] = C[i,k] / det. Nine cofactors:
        _ml_line!(em, "// Cofactors C_ij (1-based): C11..C33")
        _ml_line!(em, "%m11a = arith.mulf %J22, %J33 : f64")
        _ml_line!(em, "%m11b = arith.mulf %J23, %J32 : f64")
        _ml_line!(em, "%C11  = arith.subf %m11a, %m11b : f64")
        _ml_line!(em, "%m12a = arith.mulf %J21, %J33 : f64")
        _ml_line!(em, "%m12b = arith.mulf %J23, %J31 : f64")
        _ml_line!(em, "%m12  = arith.subf %m12a, %m12b : f64")
        _ml_line!(em, "%C12  = arith.negf %m12 : f64")
        _ml_line!(em, "%m13a = arith.mulf %J21, %J32 : f64")
        _ml_line!(em, "%m13b = arith.mulf %J22, %J31 : f64")
        _ml_line!(em, "%C13  = arith.subf %m13a, %m13b : f64")
        _ml_line!(em, "%m21a = arith.mulf %J12, %J33 : f64")
        _ml_line!(em, "%m21b = arith.mulf %J13, %J32 : f64")
        _ml_line!(em, "%m21  = arith.subf %m21a, %m21b : f64")
        _ml_line!(em, "%C21  = arith.negf %m21 : f64")
        _ml_line!(em, "%m22a = arith.mulf %J11, %J33 : f64")
        _ml_line!(em, "%m22b = arith.mulf %J13, %J31 : f64")
        _ml_line!(em, "%C22  = arith.subf %m22a, %m22b : f64")
        _ml_line!(em, "%m23a = arith.mulf %J11, %J32 : f64")
        _ml_line!(em, "%m23b = arith.mulf %J12, %J31 : f64")
        _ml_line!(em, "%m23  = arith.subf %m23a, %m23b : f64")
        _ml_line!(em, "%C23  = arith.negf %m23 : f64")
        _ml_line!(em, "%m31a = arith.mulf %J12, %J23 : f64")
        _ml_line!(em, "%m31b = arith.mulf %J13, %J22 : f64")
        _ml_line!(em, "%C31  = arith.subf %m31a, %m31b : f64")
        _ml_line!(em, "%m32a = arith.mulf %J11, %J23 : f64")
        _ml_line!(em, "%m32b = arith.mulf %J13, %J21 : f64")
        _ml_line!(em, "%m32  = arith.subf %m32a, %m32b : f64")
        _ml_line!(em, "%C32  = arith.negf %m32 : f64")
        _ml_line!(em, "%m33a = arith.mulf %J11, %J22 : f64")
        _ml_line!(em, "%m33b = arith.mulf %J12, %J21 : f64")
        _ml_line!(em, "%C33  = arith.subf %m33a, %m33b : f64")
        # Divide each cofactor by det → Jinv[i-1, k-1] = C(i,k) / d.
        # Store as inv(i)(k) where i, k are 1-based labels.
        for i in 1:3, k in 1:3
            _ml_line!(em, "%inv$(i)$(k) = arith.divf %C$(i)$(k), %d : f64")
        end
        # Select by (i, k) — nested arith.select cascades. i, k ∈ 0..2.
        _ml_line!(em, "%i_is_0 = arith.cmpi eq, %i, %c0 : index")
        _ml_line!(em, "%i_is_1 = arith.cmpi eq, %i, %c1 : index")
        _ml_line!(em, "%k_is_0 = arith.cmpi eq, %k, %c0 : index")
        _ml_line!(em, "%k_is_1 = arith.cmpi eq, %k, %c1 : index")
        # Row i=0 (which picks the inv1k values, i.e. row index 1 in 1-based):
        _ml_line!(em, "%r_i0_tail = arith.select %k_is_1, %inv12, %inv13 : f64")
        _ml_line!(em, "%r_i0      = arith.select %k_is_0, %inv11, %r_i0_tail : f64")
        # Row i=1 (inv2k):
        _ml_line!(em, "%r_i1_tail = arith.select %k_is_1, %inv22, %inv23 : f64")
        _ml_line!(em, "%r_i1      = arith.select %k_is_0, %inv21, %r_i1_tail : f64")
        # Row i=2 (inv3k):
        _ml_line!(em, "%r_i2_tail = arith.select %k_is_1, %inv32, %inv33 : f64")
        _ml_line!(em, "%r_i2      = arith.select %k_is_0, %inv31, %r_i2_tail : f64")
        # Select by i:
        _ml_line!(em, "%r_i12 = arith.select %i_is_1, %r_i1, %r_i2 : f64")
        _ml_line!(em, "%r    = arith.select %i_is_0, %r_i0, %r_i12 : f64")
        _ml_line!(em, "linalg.yield %r : f64")
    end
    em.indent -= 4
    _ml_line!(em, "} -> $Jinv_type")
    _ml_line!(em, "")
    _mlir_register_tensor!(em, Jinv_name, ji_res, Jinv_shape, "f64")
end

# ────────────────────────────────────────────────────────────────────────────
# IRFaceMetric → detJ_s + normal_phys per face qpt (dim-specialised).
#
# For a face with reference-frame outward normal `n_ref[:, lf]` and
# per-qpt face Jacobian `J[:, :, q]` (dim × dim):
#
#     Ji            = inverse(J[:, :, q])
#     n_unnormed[d] = Σ_k Ji[k, d] · n_ref[k, lf]
#     |n|           = ‖n_unnormed‖
#     normal_phys[:, q] = n_unnormed / |n|
#     detJ_s[q]        = det(J[:, :, q]) · |n|
# ────────────────────────────────────────────────────────────────────────────

function _mlir_emit_face_metric(em::_MlirEmitter, node::IRFaceMetric)
    J_t = em.tensors[node.J]
    n_ref_t = em.tensors[node.n_ref_buf]
    dim = em.dim
    Nq_face = em.Nq_face

    # :face_idx is batched onto both outputs. `_J_face` is
    # [n_faces, dim, dim, Nq_face] (Julia) → MLIR tensor
    # <Nq_face x dim x dim x n_faces x f64>. detJ_s/normal_phys gain
    # n_faces as their outer Julia axis. `lf` per face is looked up via
    # body_bindings (declared on the IR node).
    (!isempty(node.out_axes) && first(node.out_axes) === :face_idx) ||
        error("MLIR IRFaceMetric: only :face_idx-batched form is supported (got out_axes=$(node.out_axes))")
    r = get(node.axis_ranges, :face_idx, nothing)
    bid = r isa IRBdryFaceCount ? r.bid : nothing
    bid !== nothing ||
        error("MLIR IRFaceMetric: axis_ranges[:face_idx] must be IRBdryFaceCount")
    n_faces = get(em.shape.face_counts, bid, 0)
    n_faces == 0 && return   # no faces on this bid

    detJs_shape = first(_mlir_decl(em, node.detJ_s))
    nphys_shape = first(_mlir_decl(em, node.normal_phys))
    detJs_type  = _mlir_tensor_type_str(detJs_shape, "f64")
    nphys_type  = _mlir_tensor_type_str(nphys_shape, "f64")

    _mlir_heading!(em, "face metric",
                   "$(node.detJ_s)[face_idx, q] = |$(node.J)| · ‖n_unn‖ ; $(node.normal_phys)[face_idx, :, q] = n_unn/‖n_unn‖   (bid=$bid, lf via body_bindings)")

    # detJ_s[face_idx, q]. Iter_axes Julia: [:face_idx, :q]; MLIR map (fi, q) -> (q, fi).
    dj_empty = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$dj_empty = tensor.empty() : $detJs_type")
    dj_res = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$dj_res = linalg.generic {")
    _ml_line!(em, "  indexing_maps = [affine_map<(fi, q) -> (q, fi)>],")
    _ml_line!(em, "  iterator_types = [\"parallel\", \"parallel\"]")
    _ml_line!(em, "} outs($dj_empty : $detJs_type) {")
    _ml_line!(em, "  ^bb0(%u: f64):")
    em.indent += 4
    _ml_line!(em, "%face_idx = linalg.index 0 : index")
    _ml_line!(em, "%q        = linalg.index 1 : index")
    axis_ssa_dj = Dict{Symbol,String}(:face_idx => "%face_idx", :q => "%q")
    bound_syms_dj = _mlir_bind_body_bindings!(em, node.body_bindings, axis_ssa_dj)
    lf_idx_ssa = em.loop_bindings[:lf]
    _mlir_face_metric_body_detJs(em, J_t, n_ref_t, lf_idx_ssa, "%face_idx")
    _mlir_unbind_body_bindings!(em, bound_syms_dj)
    em.indent -= 4
    _ml_line!(em, "} -> $detJs_type")
    _ml_line!(em, "")
    _mlir_register_tensor!(em, node.detJ_s, dj_res, detJs_shape, "f64")

    # normal_phys[face_idx, d, q]. Iter_axes Julia: [:face_idx, :d, :q];
    # MLIR map (fi, d, q) -> (q, d, fi).
    np_empty = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$np_empty = tensor.empty() : $nphys_type")
    np_res = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$np_res = linalg.generic {")
    _ml_line!(em, "  indexing_maps = [affine_map<(fi, d, q) -> (q, d, fi)>],")
    _ml_line!(em, "  iterator_types = [\"parallel\", \"parallel\", \"parallel\"]")
    _ml_line!(em, "} outs($np_empty : $nphys_type) {")
    _ml_line!(em, "  ^bb0(%u: f64):")
    em.indent += 4
    _ml_line!(em, "%face_idx = linalg.index 0 : index")
    _ml_line!(em, "%d        = linalg.index 1 : index")
    _ml_line!(em, "%q        = linalg.index 2 : index")
    axis_ssa_np = Dict{Symbol,String}(:face_idx => "%face_idx", :d => "%d", :q => "%q")
    bound_syms_np = _mlir_bind_body_bindings!(em, node.body_bindings, axis_ssa_np)
    lf_idx_ssa = em.loop_bindings[:lf]
    _mlir_face_metric_body_normal(em, J_t, n_ref_t, lf_idx_ssa, "%face_idx")
    _mlir_unbind_body_bindings!(em, bound_syms_np)
    em.indent -= 4
    _ml_line!(em, "} -> $nphys_type")
    _ml_line!(em, "")
    _mlir_register_tensor!(em, node.normal_phys, np_res, nphys_shape, "f64")

    node.grad_phys === nothing && return

    # grad_phys[face_idx, d, i, q] = Σ_k Jinv[k, d] · face_Q*_k[q, i, lf].
    # Iter_axes Julia: [:face_idx, :d, :i, :q]; MLIR map (fi,d,i,q) -> (q,i,d,fi).
    Np = em.Np
    fq_ts = [em.tensors[nm] for nm in (:face_Qr, :face_Qs, :face_Qt)[1:dim]]
    gp_shape = first(_mlir_decl(em, node.grad_phys))
    gp_type  = _mlir_tensor_type_str(gp_shape, "f64")
    gp_empty = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$gp_empty = tensor.empty() : $gp_type")
    gp_res = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$gp_res = linalg.generic {")
    _ml_line!(em, "  indexing_maps = [affine_map<(fi, d, i, q) -> (q, i, d, fi)>],")
    _ml_line!(em, "  iterator_types = [\"parallel\", \"parallel\", \"parallel\", \"parallel\"]")
    _ml_line!(em, "} outs($gp_empty : $gp_type) {")
    _ml_line!(em, "  ^bb0(%u: f64):")
    em.indent += 4
    _ml_line!(em, "%face_idx = linalg.index 0 : index")
    _ml_line!(em, "%d        = linalg.index 1 : index")
    _ml_line!(em, "%i        = linalg.index 2 : index")
    _ml_line!(em, "%q        = linalg.index 3 : index")
    axis_ssa_gp = Dict{Symbol,String}(:face_idx => "%face_idx", :d => "%d",
                                      :i => "%i", :q => "%q")
    bound_syms_gp = _mlir_bind_body_bindings!(em, node.body_bindings, axis_ssa_gp)
    lf_idx_ssa = em.loop_bindings[:lf]
    _mlir_face_metric_body_gradp(em, J_t, n_ref_t, lf_idx_ssa, "%face_idx", fq_ts)
    _mlir_unbind_body_bindings!(em, bound_syms_gp)
    em.indent -= 4
    _ml_line!(em, "} -> $gp_type")
    _ml_line!(em, "")
    _mlir_register_tensor!(em, node.grad_phys, gp_res, gp_shape, "f64")
end

# Payload body: one entry of the physical face gradient. `%d` is a runtime
# loop index while the prelude's `%fm_Ji_<k>_<d>` are static SSA names, so the
# column is picked with a select chain — dim is 2 or 3, so that is at most two
# selects per k and the whole thing folds away after canonicalisation.
function _mlir_face_metric_body_gradp(em::_MlirEmitter, J_t::_MlirTensor,
                                       n_ref_t::_MlirTensor,
                                       lf_ssa::AbstractString,
                                       face_idx_ssa::AbstractString,
                                       fq_ts::Vector{_MlirTensor})
    dim = em.dim
    _mlir_face_metric_prelude!(em, J_t, n_ref_t, lf_ssa, face_idx_ssa)
    for k in 1:dim
        pick = "%fm_Ji_$(k)_$(dim)"
        for d in (dim - 1):-1:1
            _ml_line!(em, "%gp_eq_$(k)_$(d) = arith.cmpi eq, %d, %fm_c$(d-1) : index")
            sel = "%gp_sel_$(k)_$(d)"
            _ml_line!(em, "$sel = arith.select %gp_eq_$(k)_$(d), " *
                          "%fm_Ji_$(k)_$(d), $pick : f64")
            pick = sel
        end
        _ml_line!(em, "%gp_Ji_$k = arith.addf $pick, %fm_zero : f64")
    end
    acc = nothing
    for k in 1:dim
        ty = _mlir_tensor_type_str(fq_ts[k])
        _ml_line!(em, "%gp_q_$k = tensor.extract $(fq_ts[k].ssa_name)" *
                      "[$lf_ssa, %i, %q] : $ty")
        _ml_line!(em, "%gp_p_$k = arith.mulf %gp_Ji_$k, %gp_q_$k : f64")
        if acc === nothing
            acc = "%gp_p_$k"
        else
            _ml_line!(em, "%gp_s_$k = arith.addf $acc, %gp_p_$k : f64")
            acc = "%gp_s_$k"
        end
    end
    _ml_line!(em, "linalg.yield $acc : f64")
end

# Shared payload prelude for BOTH face-metric outputs. Emits, into the current
# `linalg.generic` body: `%fm_det` (det of the face Jacobian), `%fm_nrm`
# (‖n_unnormed‖) and `%fm_nu_<d>` for d = 1..dim.
#
# Index convention: `%fm_J_<i>_<k>` is Julia's `J[i, k]`. The Julia buffer is
# `_J_face[face_idx, i, k, q]`, which reverses to `tensor<q x k x i x fi>`, so
# the extract indices are `[q, k-1, i-1, face_idx]`. Naming them after the
# Julia entries lets the inverse/normal formulas below be read straight across
# from `julia_target.jl` instead of carrying a transposed label mapping.
function _mlir_face_metric_prelude!(em::_MlirEmitter, J_t::_MlirTensor,
                                     n_ref_t::_MlirTensor,
                                     lf_ssa::AbstractString,
                                     face_idx_ssa::AbstractString)
    dim   = em.dim
    Jty   = _mlir_tensor_type_str(J_t)
    nrty  = _mlir_tensor_type_str(n_ref_t)
    for c in 0:(dim - 1)
        _ml_line!(em, "%fm_c$c = arith.constant $c : index")
    end
    _ml_line!(em, "%fm_one = arith.constant 1.0 : f64")
    _ml_line!(em, "%fm_zero = arith.constant 0.0 : f64")

    # n_ref[:, lf]
    for k in 1:dim
        _ml_line!(em, "%fm_nr$k = tensor.extract $(n_ref_t.ssa_name)[$lf_ssa, %fm_c$(k-1)] : $nrty")
    end

    if dim == 1
        # Faces of a 1-D mesh are points: |J_s| = 1 and the normal is the sign
        # of the reference normal.
        _ml_line!(em, "%fm_det = arith.constant 1.0 : f64")
        _ml_line!(em, "%fm_nrm = arith.constant 1.0 : f64")
        _ml_line!(em, "%fm_pos = arith.cmpf oge, %fm_nr1, %fm_zero : f64")
        _ml_line!(em, "%fm_negone = arith.constant -1.0 : f64")
        _ml_line!(em, "%fm_nu_1 = arith.select %fm_pos, %fm_one, %fm_negone : f64")
        return nothing
    end

    for i in 1:dim, k in 1:dim
        _ml_line!(em, "%fm_J_$(i)_$(k) = tensor.extract $(J_t.ssa_name)" *
                      "[%q, %fm_c$(k-1), %fm_c$(i-1), $face_idx_ssa] : $Jty")
    end

    # det J, then the inverse via the adjugate — same formulas as the Julia
    # backend, entry for entry.
    if dim == 2
        _ml_line!(em, "%fm_t1 = arith.mulf %fm_J_1_1, %fm_J_2_2 : f64")
        _ml_line!(em, "%fm_t2 = arith.mulf %fm_J_1_2, %fm_J_2_1 : f64")
        _ml_line!(em, "%fm_det = arith.subf %fm_t1, %fm_t2 : f64")
        _ml_line!(em, "%fm_invd = arith.divf %fm_one, %fm_det : f64")
        _ml_line!(em, "%fm_Ji_1_1 = arith.mulf %fm_J_2_2, %fm_invd : f64")
        _ml_line!(em, "%fm_n12 = arith.negf %fm_J_1_2 : f64")
        _ml_line!(em, "%fm_Ji_1_2 = arith.mulf %fm_n12, %fm_invd : f64")
        _ml_line!(em, "%fm_n21 = arith.negf %fm_J_2_1 : f64")
        _ml_line!(em, "%fm_Ji_2_1 = arith.mulf %fm_n21, %fm_invd : f64")
        _ml_line!(em, "%fm_Ji_2_2 = arith.mulf %fm_J_1_1, %fm_invd : f64")
    else  # dim == 3
        for (nm, a, b, c, d) in (("m11","2_2","3_3","2_3","3_2"),
                                 ("m12","2_1","3_3","2_3","3_1"),
                                 ("m13","2_1","3_2","2_2","3_1"),
                                 ("m21","1_2","3_3","1_3","3_2"),
                                 ("m22","1_1","3_3","1_3","3_1"),
                                 ("m23","1_1","3_2","1_2","3_1"),
                                 ("m31","1_2","2_3","1_3","2_2"),
                                 ("m32","1_1","2_3","1_3","2_1"),
                                 ("m33","1_1","2_2","1_2","2_1"))
            _ml_line!(em, "%fm_$(nm)_a = arith.mulf %fm_J_$a, %fm_J_$b : f64")
            _ml_line!(em, "%fm_$(nm)_b = arith.mulf %fm_J_$c, %fm_J_$d : f64")
            _ml_line!(em, "%fm_$nm = arith.subf %fm_$(nm)_a, %fm_$(nm)_b : f64")
        end
        # det = J11·m11 − J12·m12 + J13·m13
        _ml_line!(em, "%fm_d1 = arith.mulf %fm_J_1_1, %fm_m11 : f64")
        _ml_line!(em, "%fm_d2 = arith.mulf %fm_J_1_2, %fm_m12 : f64")
        _ml_line!(em, "%fm_d3 = arith.mulf %fm_J_1_3, %fm_m13 : f64")
        _ml_line!(em, "%fm_d12 = arith.subf %fm_d1, %fm_d2 : f64")
        _ml_line!(em, "%fm_det = arith.addf %fm_d12, %fm_d3 : f64")
        _ml_line!(em, "%fm_invd = arith.divf %fm_one, %fm_det : f64")
        # Ji = adj(J)^T / det — cofactor signs folded in.
        for (i, k, cof, neg) in ((1,1,"m11",false), (1,2,"m21",true), (1,3,"m31",false),
                                 (2,1,"m12",true),  (2,2,"m22",false), (2,3,"m32",true),
                                 (3,1,"m13",false), (3,2,"m23",true),  (3,3,"m33",false))
            src = "%fm_$cof"
            if neg
                _ml_line!(em, "%fm_ng_$(i)_$(k) = arith.negf $src : f64")
                src = "%fm_ng_$(i)_$(k)"
            end
            _ml_line!(em, "%fm_Ji_$(i)_$(k) = arith.mulf $src, %fm_invd : f64")
        end
    end

    # n_unnormed[d] = Σ_k Ji[k, d] · n_ref[k]
    for d in 1:dim
        acc = nothing
        for k in 1:dim
            _ml_line!(em, "%fm_p_$(d)_$(k) = arith.mulf %fm_Ji_$(k)_$(d), %fm_nr$k : f64")
            if acc === nothing
                acc = "%fm_p_$(d)_$(k)"
            else
                _ml_line!(em, "%fm_s_$(d)_$(k) = arith.addf $acc, %fm_p_$(d)_$(k) : f64")
                acc = "%fm_s_$(d)_$(k)"
            end
        end
        _ml_line!(em, "%fm_nu_$d = arith.addf $acc, %fm_zero : f64")
    end

    # ‖n_unnormed‖
    acc = nothing
    for d in 1:dim
        _ml_line!(em, "%fm_sq$d = arith.mulf %fm_nu_$d, %fm_nu_$d : f64")
        if acc === nothing
            acc = "%fm_sq$d"
        else
            _ml_line!(em, "%fm_ss$d = arith.addf $acc, %fm_sq$d : f64")
            acc = "%fm_ss$d"
        end
    end
    _ml_line!(em, "%fm_nrm = math.sqrt $acc : f64")
    return nothing
end

# Payload body: `detJ_s[face_idx, q]` = det(J) · ‖n_unnormed‖.
function _mlir_face_metric_body_detJs(em::_MlirEmitter, J_t::_MlirTensor,
                                       n_ref_t::_MlirTensor,
                                       lf_ssa::AbstractString,
                                       face_idx_ssa::AbstractString)
    _mlir_face_metric_prelude!(em, J_t, n_ref_t, lf_ssa, face_idx_ssa)
    _ml_line!(em, "%val = arith.mulf %fm_det, %fm_nrm : f64")
    _ml_line!(em, "linalg.yield %val : f64")
end

# Payload body: `normal_phys[face_idx, d, q]` = n_unnormed[d] / ‖n_unnormed‖,
# with `%d` selecting the component.
function _mlir_face_metric_body_normal(em::_MlirEmitter, J_t::_MlirTensor,
                                        n_ref_t::_MlirTensor,
                                        lf_ssa::AbstractString,
                                        face_idx_ssa::AbstractString)
    dim = em.dim
    _mlir_face_metric_prelude!(em, J_t, n_ref_t, lf_ssa, face_idx_ssa)
    _ml_line!(em, "%inv_nrm = arith.divf %fm_one, %fm_nrm : f64")
    sel = "%fm_nu_$dim"
    for d in (dim - 1):-1:1
        _ml_line!(em, "%fm_is_$d = arith.cmpi eq, %d, %fm_c$(d-1) : index")
        _ml_line!(em, "%fm_sel_$d = arith.select %fm_is_$d, %fm_nu_$d, $sel : f64")
        sel = "%fm_sel_$d"
    end
    _ml_line!(em, "%val = arith.mulf $sel, %inv_nrm : f64")
    _ml_line!(em, "linalg.yield %val : f64")
end

# IRAlloc declares a zero-initialised buffer: materialise it at kernel scope.
function _mlir_emit_alloc(em::_MlirEmitter, node::IRAlloc)
    shape_julia, elt = _mlir_decl(em, node.name)
    type_str  = _mlir_tensor_type_str(shape_julia, elt)
    empty_ssa = _mlir_fresh_ssa_local(em)
    init_ssa  = _mlir_fresh_ssa_local(em)
    zero_lit  = elt == "f64" ? "%c0_f64" :
                elt == "i32" ? "%c0_i32" :
                error("MLIR IRAlloc: no zero constant registered for $elt")
    _mlir_heading!(em, "alloc block", "$(node.name)  shape_julia=$(shape_julia)")
    _ml_line!(em, "$empty_ssa = tensor.empty() : $type_str")
    _ml_line!(em, "$init_ssa  = linalg.fill ins($zero_lit : $elt) outs($empty_ssa : $type_str) -> $type_str")
    _mlir_register_tensor!(em, node.name, init_ssa, shape_julia, elt)
end

# Emit `tensor.insert_slice` for an IRInsertBlock, updating the SSA
# registry so downstream ops read the newest version of the block
# tensor. Semantics: `dst[dst_offsets + (0..src_dims)] = src[..]`.
# Since IRAlloc initialises `dst` to zeros and different InsertBlocks
# write into disjoint sub-blocks (distinct (test_comp, trial_comp)
# offsets), overwrite is functionally equivalent to accumulate — no
# elementwise reduction needed.
function _mlir_emit_insert_block(em::_MlirEmitter, node::IRInsertBlock)
    dst_t = em.tensors[node.dst]
    src_t = em.tensors[node.src]
    rank = length(dst_t.shape_julia)
    length(node.dst_offsets) == rank ||
        error("MLIR IRInsertBlock $(node.src)→$(node.dst): dst_offsets rank " *
              "$(length(node.dst_offsets)) ≠ dst rank $rank")

    # Julia-order sizes / offsets → MLIR-order for the insert_slice syntax.
    src_sizes_julia = [_axis_range_int(em, d) for d in node.src_dims]
    dst_offsets_julia = [_axis_range_int(em, o) for o in node.dst_offsets]
    src_sizes_mlir    = _mlir_axis_order(src_sizes_julia)
    dst_offsets_mlir  = _mlir_axis_order(dst_offsets_julia)
    strides_mlir      = fill(1, rank)

    src_type = _mlir_tensor_type_str(src_t)
    dst_type = _mlir_tensor_type_str(dst_t)

    _mlir_heading!(em, "insert block",
                   "$(node.src) → $(node.dst) at offsets $(dst_offsets_julia) " *
                   "(julia order; MLIR $(dst_offsets_mlir))")

    new_ssa = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$new_ssa = tensor.insert_slice $(src_t.ssa_name) into $(dst_t.ssa_name)" *
                   "[" * join(dst_offsets_mlir, ", ") * "]" *
                   " [" * join(src_sizes_mlir, ", ") * "]" *
                   " [" * join(strides_mlir, ", ") * "]" *
                   " : $src_type into $dst_type")

    # Update the registry — subsequent ops that read `node.dst` see the
    # newest SSA name. Shape / elt type are unchanged.
    _mlir_register_tensor!(em, node.dst, new_ssa,
                            dst_t.shape_julia, dst_t.elt_type)
end

# Emit the volume gather map — for each element `e` and each block-local
# row index `r ∈ 0..D·Np-1`, look up the global 0-based DOF index the
# corresponding row of `Ke_all` / `be_all` writes into.
#
# Julia shape is [nel, D·Np] — outer-first, matching `Ke_all` /
# `be_all` (IRAlloc dims [nel, D·Np, D·Np] / [nel, D·Np]). This is
# load-bearing: `tensor.collapse_shape` walks values and indices in the
# same flat order iff their MLIR shapes agree, which iff their Julia
# shapes agree.
#
# Registered as `:gather_map_vol` (i32) so downstream scatter-add /
# matvec can reuse it.
# Emit `b_global::tensor<D·nnodes x f64>` = scatter-add of `be_all` via
# the precomputed CSR scatter maps. Registers `:b_global` in `em.tensors`.
function _mlir_emit_assemble_b_global!(em::_MlirEmitter, D::Int)
    Np      = em.Np
    nel     = em.nel
    nnodes  = em.nnodes
    DNp     = D * Np
    Nb      = D * nnodes
    K       = DNp * nel

    be_all_t = em.tensors[:be_all]
    b_type   = "tensor<$Nb x f64>"

    _mlir_heading!(em, "assemble b_global",
                   "b_global (size $Nb) += be_all via CSR scatter (K=$K)")

    b_empty = _mlir_fresh_ssa_local(em)
    b_zero  = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$b_empty = tensor.empty() : $b_type")
    _ml_line!(em, "$b_zero  = linalg.fill ins(%c0_f64 : f64) outs($b_empty : $b_type) -> $b_type")

    b_global_ssa = _mlir_emit_scatter_add!(em,
        be_all_t.ssa_name, _mlir_tensor_type_str(be_all_t), K,
        :scatter_vol_offsets, :scatter_vol_indices,
        b_zero, b_type, Nb)
    _ml_line!(em, "")

    _mlir_register_tensor!(em, :b_global, b_global_ssa, [Nb], "f64")
    return b_global_ssa
end

# Scatter-add `be_face_bid_<bid>::tensor<n_faces x Np x f64>` into the
# current `b_global` SSA via the per-bid CSR face scatter maps. Returns
# the updated `b_global` SSA name so callers can chain across bids.
# The face tensors carry the D*Np block form, so the scatter runs over all
# D*nnodes entries of b_global just like the volume one.
function _mlir_emit_scatter_add_face!(em::_MlirEmitter, bid::Int,
                                       be_face_sym::Symbol,
                                       b_global_ssa::AbstractString)
    Np      = em.shape.components * em.Np
    n_faces = em.shape.face_counts[bid]
    Nb      = em.Nb
    K       = Np * n_faces

    be_t   = em.tensors[be_face_sym]
    b_type = "tensor<$Nb x f64>"

    _mlir_heading!(em, "scatter face bid=$bid",
                   "b_global += $be_face_sym (K=$K) via CSR face scatter maps")

    b_new = _mlir_emit_scatter_add!(em,
        be_t.ssa_name, _mlir_tensor_type_str(be_t), K,
        Symbol("scatter_face_offsets_bid_", bid),
        Symbol("scatter_face_indices_bid_", bid),
        b_global_ssa, b_type, Nb)
    _ml_line!(em, "")

    # Update the registry so downstream ops see the newest b_global SSA.
    _mlir_register_tensor!(em, :b_global, b_new, [Nb], "f64")
    return b_new
end

# `util.optimization_barrier` on the given SSA.  Splitting a barrier
# between a producer (linalg.generic / tensor.collapse_shape / …) and the
# `iree_linalg_ext.scatter` that consumes it prevents IREE from fusing
# the producer chain into the scatter dispatch.  Once fused, the
# producer's per-element intermediate becomes a dispatch-local
# `memref.alloca` sized like the whole element batch (`[nel · D·Np]` f64s
# → 4.5 MB at 250×250 quads order 2), which trips the 32 KB stack cap in
# IREE's `--iree-llvmcpu-fail-on-out-of-bounds-stack-allocation` check.
# With the barrier the intermediate materialises as a heap
# `!stream.resource<transient>` between two dispatches — no stack
# overflow and the transient allocator is pool-backed at runtime so the
# per-CG-iteration cost is a pointer bump, not a `malloc`.
#
# See IREE issue #22776 for the analogous FFT workaround.
#
# Also used on the rank-0 (`tensor<f64>`) solver scalars carried by the CG /
# BiCGSTAB / Newton `scf.while` loops, where it keeps IREE from packing them
# into a shared transient at a varying offset. Still required on IREE
# 3.12.0rc20260428 — dropping those barriers was retried and reverted. The
# failures are narrow, so a retry must cover BOTH devices AND time-stepping,
# not just one cell of that grid: CG breaks only on CPU time-stepping
# (`OUT_OF_RANGE`, garbage binding length) while BiCGSTAB breaks only on CUDA
# nonlinear time-stepping (`indirect buffer reference slot 0 ... capacity`).
# Static and CUDA-only CG cases pass either way.
function _mlir_scatter_ins_barrier!(em::_MlirEmitter,
                                     in_ssa::AbstractString,
                                     t_type::AbstractString)
    out = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$out = util.optimization_barrier $in_ssa : $t_type")
    return out
end

# Shared scatter-add helper — the CSR-transpose form. Collapses
# `values_2d` (shape `[outer, inner]` Julia = `[inner, outer]` MLIR) to a
# flat E-vector of length `K = outer · inner`, then emits ONE parallel
# `linalg.generic` over the `N` output DOFs whose payload runs the
# ragged accumulation
#
#   out[j] = dst[j] + Σ_{p = offsets[j] .. offsets[j+1]-1} evec[indices[p]]
#
# via an `scf.for` with bounds read from the precomputed CSR maps
# (kernel inputs; see grid/build.jl + output/export_data.jl). Race-free
# and parallel over j — replaces the serialised
# `iree_linalg_ext.scatter unique_indices(false)`.
#
# `off_key` / `idx_key` name the registered map tensors (volume or
# per-bid face). `N` must equal length(offsets) - 1 == the dst size.
# Returns the new `dst` SSA.
#
# Used by b_global assembly (dst = zero), face-b scatter-adds (dst =
# running b_global), matvec y accumulation, and Jacobi-diag assembly.
function _mlir_emit_scatter_add!(em::_MlirEmitter,
                                  values_ssa::AbstractString, values_type_2d::AbstractString,
                                  K::Int,
                                  off_key::Symbol, idx_key::Symbol,
                                  dst_ssa::AbstractString, dst_type::AbstractString,
                                  N::Int)
    flat_f = "tensor<$K x f64>"
    off_t  = em.tensors[off_key]
    idx_t  = em.tensors[idx_key]
    off_type = _mlir_tensor_type_str(off_t)
    idx_type = _mlir_tensor_type_str(idx_t)

    values_flat = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$values_flat = tensor.collapse_shape $values_ssa [[0, 1]] : $values_type_2d into $flat_f")

    out_empty = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$out_empty = tensor.empty() : $dst_type")
    new_dst = _mlir_fresh_ssa_local(em)
    # Payload-internal names are fresh SSAs — this generic can sit inside
    # the CG scf.while body, so fixed names would collide with the
    # enclosing region's bindings.
    prev = _mlir_fresh_ssa_local(em); u    = _mlir_fresh_ssa_local(em)
    j    = _mlir_fresh_ssa_local(em); c1   = _mlir_fresh_ssa_local(em)
    j1   = _mlir_fresh_ssa_local(em)
    lo_i = _mlir_fresh_ssa_local(em); hi_i = _mlir_fresh_ssa_local(em)
    lo   = _mlir_fresh_ssa_local(em); hi   = _mlir_fresh_ssa_local(em)
    sum  = _mlir_fresh_ssa_local(em)
    k    = _mlir_fresh_ssa_local(em); acc  = _mlir_fresh_ssa_local(em)
    p_i  = _mlir_fresh_ssa_local(em); pp   = _mlir_fresh_ssa_local(em)
    v    = _mlir_fresh_ssa_local(em); a    = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$new_dst = linalg.generic {")
    _ml_line!(em, "  indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],")
    _ml_line!(em, "  iterator_types = [\"parallel\"]")
    _ml_line!(em, "} ins($dst_ssa : $dst_type) outs($out_empty : $dst_type) {")
    _ml_line!(em, "  ^bb0($prev: f64, $u: f64):")
    em.indent += 4
    _ml_line!(em, "$j    = linalg.index 0 : index")
    _ml_line!(em, "$c1   = arith.constant 1 : index")
    _ml_line!(em, "$j1   = arith.addi $j, $c1 : index")
    _ml_line!(em, "$lo_i = tensor.extract $(off_t.ssa_name)[$j]  : $off_type")
    _ml_line!(em, "$hi_i = tensor.extract $(off_t.ssa_name)[$j1] : $off_type")
    _ml_line!(em, "$lo   = arith.index_cast $lo_i : i32 to index")
    _ml_line!(em, "$hi   = arith.index_cast $hi_i : i32 to index")
    _ml_line!(em, "$sum = scf.for $k = $lo to $hi step $c1 iter_args($acc = $prev) -> (f64) {")
    _ml_line!(em, "  $p_i = tensor.extract $(idx_t.ssa_name)[$k] : $idx_type")
    _ml_line!(em, "  $pp  = arith.index_cast $p_i : i32 to index")
    _ml_line!(em, "  $v   = tensor.extract $values_flat[$pp] : $flat_f")
    _ml_line!(em, "  $a   = arith.addf $acc, $v : f64")
    _ml_line!(em, "  scf.yield $a : f64")
    _ml_line!(em, "}")
    _ml_line!(em, "linalg.yield $sum : f64")
    em.indent -= 4
    _ml_line!(em, "} -> $dst_type")
    return new_dst
end

# Gather x[gm[iter]] into a local tensor of the same shape as `gm`. Emits
# one `linalg.generic` whose payload does the `tensor.extract` — portable
# across shapes and index bases.
#
# `gm_shape_julia` is the gather map's Julia-order shape (e.g. `[D·Np, nel]`
# for the volume, `[Np, n_faces]` for a face). Output is `tensor<...>` in
# MLIR order with f64 elements. Returns the SSA name.
# `gm_shape_julia` is the OUTPUT's Julia-order shape. `transpose_in`
# reads the gather map with swapped axes (the volume map ships as
# julia-(D·Np, nel) while matvec locals stay (nel, D·Np));
# `one_based` subtracts 1 from map values (mesh_elements contract).
function _mlir_emit_gather_local!(em::_MlirEmitter,
                                   x_ssa::AbstractString, x_type::AbstractString,
                                   gm_ssa::AbstractString, gm_type::AbstractString,
                                   gm_shape_julia::Vector{Int};
                                   transpose_in::Bool = false,
                                   one_based::Bool = false)
    out_type  = _mlir_tensor_type_str(gm_shape_julia, "f64")
    empty_ssa = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$empty_ssa = tensor.empty() : $out_type")

    n_axes = length(gm_shape_julia)
    args_str = join(("d$i" for i in 0:(n_axes - 1)), ", ")
    rev_str  = join(("d$i" for i in (n_axes - 1):-1:0), ", ")
    id_map = "affine_map<($args_str) -> ($args_str)>"
    in_map = transpose_in ? "affine_map<($args_str) -> ($rev_str)>" : id_map

    out_ssa = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$out_ssa = linalg.generic {")
    _ml_line!(em, "  indexing_maps = [$in_map, $id_map],")
    _ml_line!(em, "  iterator_types = [" * join(("\"parallel\"" for _ in 1:n_axes), ", ") * "]")
    _ml_line!(em, "} ins($gm_ssa : $gm_type) outs($empty_ssa : $out_type) {")
    _ml_line!(em, "  ^bb0(%gm: i32, %u: f64):")
    em.indent += 4
    if one_based
        _ml_line!(em, "%gm_c1 = arith.constant 1 : i32")
        _ml_line!(em, "%gm_0b = arith.subi %gm, %gm_c1 : i32")
        _ml_line!(em, "%gm_i64 = arith.extsi %gm_0b : i32 to i64")
    else
        _ml_line!(em, "%gm_i64 = arith.extsi %gm : i32 to i64")
    end
    _ml_line!(em, "%gm_idx = arith.index_cast %gm_i64 : i64 to index")
    _ml_line!(em, "%val = tensor.extract $x_ssa[%gm_idx] : $x_type")
    _ml_line!(em, "linalg.yield %val : f64")
    em.indent -= 4
    _ml_line!(em, "} -> $out_type")
    return out_ssa
end

# Batched local matmul: y_local[e, i] = Σ_j Ke[e, i, j] · x_local[e, j].
#
# Julia shapes (all outer-first — matches Ke_all / be_all / gather_map_*):
#   Ke      : [N_outer, DNp_row, DNp_col]  →  MLIR tensor<DNp_col x DNp_row x N_outer x f64>
#   x_local : [N_outer, DNp_col]           →  MLIR tensor<DNp_col x N_outer x f64>
#   y_local : [N_outer, DNp_row]           →  MLIR tensor<DNp_row x N_outer x f64>
#
# For Ke_all (nel, D·Np, D·Np): N_outer = nel, DNp_row = DNp_col = D·Np.
# For face contributions (n_faces, Np, Np): N_outer = n_faces, DNp_row = DNp_col = Np.
#
# Iterator space (linalg.generic): (e, i, j) — e, i parallel; j reduction.
# Ke MLIR position (j, i, e) reads Ke[e, i, j] Julia.
# x_local MLIR position (j, e) reads x_local[e, j] Julia.
# y_local MLIR position (i, e) writes y_local[e, i] Julia.
function _mlir_emit_local_matmul!(em::_MlirEmitter,
                                   Ke_ssa::AbstractString, Ke_type::AbstractString,
                                   x_local_ssa::AbstractString, x_local_type::AbstractString,
                                   DNp_row::Int, N_outer::Int)
    y_type  = _mlir_tensor_type_str([N_outer, DNp_row], "f64")
    y_empty = _mlir_fresh_ssa_local(em)
    y_init  = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$y_empty = tensor.empty() : $y_type")
    _ml_line!(em, "$y_init  = linalg.fill ins(%c0_f64 : f64) outs($y_empty : $y_type) -> $y_type")

    y_ssa = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$y_ssa = linalg.generic {")
    _ml_line!(em, "  indexing_maps = [")
    _ml_line!(em, "    affine_map<(e, i, j) -> (j, i, e)>,")
    _ml_line!(em, "    affine_map<(e, i, j) -> (j, e)>,")
    _ml_line!(em, "    affine_map<(e, i, j) -> (i, e)>")
    _ml_line!(em, "  ],")
    _ml_line!(em, "  iterator_types = [\"parallel\", \"parallel\", \"reduction\"]")
    _ml_line!(em, "} ins($Ke_ssa, $x_local_ssa : $Ke_type, $x_local_type)")
    _ml_line!(em, "  outs($y_init : $y_type) {")
    _ml_line!(em, "  ^bb0(%ke: f64, %xv: f64, %acc: f64):")
    _ml_line!(em, "    %mul = arith.mulf %ke, %xv : f64")
    _ml_line!(em, "    %add = arith.addf %acc, %mul : f64")
    _ml_line!(em, "    linalg.yield %add : f64")
    _ml_line!(em, "} -> $y_type")
    return y_ssa
end

# ── Matrix-free matvec ────────────────────────────────────────────────
# Handle-aware `y = K·x` (no Dirichlet mask — caller applies via
# `_mlir_emit_apply_dirichlet_mask!` using `handle.dirichlet_sets`).
#
# The handle carries the element / face tensor names and the precomputed
# gather-map SSAs (volume + per-boundary face). For each face bid the
# handle records the matching gather map SSA, so face iteration is
# bid-order-safe.
function _mlir_emit_matvec_from_handle!(em::_MlirEmitter,
                                         x_ssa::AbstractString,
                                         handle::_MlirOpHandle)
    shape  = handle.shape
    Np     = em.Np
    nel    = em.nel
    D      = shape.components
    DNp    = D * Np
    Nb     = D * em.nnodes
    b_type = "tensor<$Nb x f64>"

    _mlir_heading!(em, "matvec y = K·x",
                   "$(length(handle.gather_map_face_bid_ssas)) face K bid(s)")

    # Initialise y_global to zero.
    y_empty = _mlir_fresh_ssa_local(em)
    y_ssa   = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$y_empty = tensor.empty() : $b_type")
    _ml_line!(em, "$y_ssa   = linalg.fill ins(%c0_f64 : f64) outs($y_empty : $b_type) -> $b_type")

    # Julia shapes (outer-first): Ke_all [nel, DNp, DNp]; gm_vol [nel, DNp];
    #                             x_local / y_local [nel, DNp].
    begin
        # Volume
        ke_t     = em.tensors[shape.K_element_tensor]
        gm_vol_t = em.tensors[:gather_map_vol]
        x_local_ssa = _mlir_emit_gather_local!(em,
            x_ssa, b_type,
            handle.gather_map_vol_ssa, _mlir_tensor_type_str(gm_vol_t),
            [nel, DNp]; transpose_in = true, one_based = true)
        y_local_ssa = _mlir_emit_local_matmul!(em,
            ke_t.ssa_name, _mlir_tensor_type_str(ke_t),
            x_local_ssa, _mlir_tensor_type_str([nel, DNp], "f64"),
            DNp, nel)
        # `_mlir_emit_local_matmul!` returns julia shape
        # [N_outer, DNp_row] = [nel, DNp] here — matches gm_vol layout.
        y_local_shape = [nel, DNp]
        y_ssa = _mlir_emit_scatter_add!(em,
            y_local_ssa, _mlir_tensor_type_str(y_local_shape, "f64"),
            DNp * nel,
            :scatter_vol_offsets, :scatter_vol_indices,
            y_ssa, b_type, Nb)

        # Face K contributions — one per Robin K bid.
        for (bid, gm_f_ssa) in handle.gather_map_face_bid_ssas
            # Locate the face Ke tensor for this bid in shape.K_face_tensors.
            ke_face_sym = nothing
            for (b, sym) in shape.K_face_tensors
                if b == bid
                    ke_face_sym = sym
                    break
                end
            end
            ke_face_sym === nothing &&
                error("MLIR matvec: gather map for bid $bid has no matching Ke_face in shape.K_face_tensors")
            n_faces = em.shape.face_counts[bid]
            ke_f_t = em.tensors[ke_face_sym]
            gm_f_t = em.tensors[Symbol("gather_map_face_bid_", bid)]
            DNp_mv = D * Np      # face tensors carry the same block form as Ke_all

            xf_local_ssa = _mlir_emit_gather_local!(em,
                x_ssa, b_type,
                gm_f_ssa, _mlir_tensor_type_str(gm_f_t),
                [n_faces, DNp_mv])
            yf_local_ssa = _mlir_emit_local_matmul!(em,
                ke_f_t.ssa_name, _mlir_tensor_type_str(ke_f_t),
                xf_local_ssa, _mlir_tensor_type_str([n_faces, DNp_mv], "f64"),
                DNp_mv, n_faces)
            yf_local_shape = [n_faces, DNp_mv]
            y_ssa = _mlir_emit_scatter_add!(em,
                yf_local_ssa, _mlir_tensor_type_str(yf_local_shape, "f64"),
                DNp_mv * n_faces,
                Symbol("scatter_face_offsets_bid_", bid),
                Symbol("scatter_face_indices_bid_", bid),
                y_ssa, b_type, Nb)
        end
    end

    return y_ssa
end

# ────────────────────────────────────────────────────────────────────────────
# Jacobi preconditioner — global diagonal recovery + apply
# ────────────────────────────────────────────────────────────────────────────

# Extract the diagonal Ke[e, r, r] into a local tensor with shape
# `[N_outer, DNp]` (Julia; MLIR reversed to `<DNp x N_outer x f64>`).
# `Ke` has Julia shape `[N_outer, DNp, DNp]` (matches Ke_all + Ke_face
# convention). Emits ONE `linalg.generic` — d0 = r (DNp axis in MLIR
# output = fastest), d1 = e (N_outer axis) — that reads the (r, r, e)
# entry of the MLIR-ordered Ke tensor (which is Julia Ke[e, r, r]).
function _mlir_emit_extract_diag_local!(em::_MlirEmitter,
                                         Ke_ssa::AbstractString, Ke_type::AbstractString,
                                         N_outer::Int, DNp::Int)
    out_type  = _mlir_tensor_type_str([N_outer, DNp], "f64")
    empty_ssa = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$empty_ssa = tensor.empty() : $out_type")

    diag_ssa = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$diag_ssa = linalg.generic {")
    # Ke MLIR position (d0, d0, d1) reads Julia Ke[e=d1+1, r=d0+1, r=d0+1].
    # Output MLIR position (d0, d1) writes Julia diag[e=d1+1, r=d0+1].
    _ml_line!(em, "  indexing_maps = [")
    _ml_line!(em, "    affine_map<(d0, d1) -> (d0, d0, d1)>,")
    _ml_line!(em, "    affine_map<(d0, d1) -> (d0, d1)>")
    _ml_line!(em, "  ],")
    _ml_line!(em, "  iterator_types = [\"parallel\", \"parallel\"]")
    _ml_line!(em, "} ins($Ke_ssa : $Ke_type) outs($empty_ssa : $out_type) {")
    _ml_line!(em, "  ^bb0(%kd: f64, %u: f64):")
    _ml_line!(em, "    linalg.yield %kd : f64")
    _ml_line!(em, "} -> $out_type")
    return diag_ssa
end

# Recover the Jacobi diagonal `D = diag(K)` from the operator's element and
# face matrix diagonals via scatter-add. Handle-aware — consumes `shape`,
# `gm_vol_ssa`, `face_gm_ssas` from a specific handle so multi-handle
# kernels each recover their own diag.
#
#   D[gm_vol[e, r]]        += Ke_all[e, r, r]
#   D[gm_face_bid_B[f, i]] += Ke_face_bid_<B>[f, i, i]
#
# Returns the SSA of the assembled diagonal. Does NOT register in
# em.tensors (multiple handles would collide); the handle record
# stores the SSA.
function _mlir_emit_jacobi_diag_from_handle!(em::_MlirEmitter,
                                              shape::OperatorShape,
                                              gm_vol_ssa::AbstractString,
                                              face_gm_ssas::Vector{Tuple{Int,String}})
    Np   = em.Np
    nel  = em.nel
    D    = shape.components
    DNp  = D * Np
    Nb   = D * em.nnodes
    b_type = "tensor<$Nb x f64>"

    _mlir_heading!(em, "Jacobi diagonal precompute",
                   "D = diag(K) + $(length(face_gm_ssas)) face K diag(s)")

    # Zero-initialise D_diag.
    D_empty = _mlir_fresh_ssa_local(em)
    D_zero  = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$D_empty = tensor.empty() : $b_type")
    _ml_line!(em, "$D_zero  = linalg.fill ins(%c0_f64 : f64) outs($D_empty : $b_type) -> $b_type")
    D_ssa = D_zero

    begin
        ke_t     = em.tensors[shape.K_element_tensor]
        gm_vol_t = em.tensors[:gather_map_vol]
        diag_vol_ssa = _mlir_emit_extract_diag_local!(em,
            ke_t.ssa_name, _mlir_tensor_type_str(ke_t),
            nel, DNp)
        D_ssa = _mlir_emit_scatter_add!(em,
            diag_vol_ssa, _mlir_tensor_type_str([nel, DNp], "f64"),
            nel * DNp,
            :scatter_vol_offsets, :scatter_vol_indices,
            D_ssa, b_type, Nb)

        for (bid, gm_f_ssa) in face_gm_ssas
            ke_face_sym = nothing
            for (b, sym) in shape.K_face_tensors
                b == bid && (ke_face_sym = sym; break)
            end
            ke_face_sym === nothing &&
                error("MLIR jacobi_diag: gather map for bid $bid has no matching Ke_face in shape.K_face_tensors")
            n_faces = em.shape.face_counts[bid]
            ke_f_t  = em.tensors[ke_face_sym]
            diag_f_ssa = _mlir_emit_extract_diag_local!(em,
                ke_f_t.ssa_name, _mlir_tensor_type_str(ke_f_t),
                n_faces, DNp)
            D_ssa = _mlir_emit_scatter_add!(em,
                diag_f_ssa, _mlir_tensor_type_str([n_faces, DNp], "f64"),
                n_faces * DNp,
                Symbol("scatter_face_offsets_bid_", bid),
                Symbol("scatter_face_indices_bid_", bid),
                D_ssa, b_type, Nb)
        end
    end

    return D_ssa
end

# Apply the preconditioner `z = M⁻¹ · r`.
#
# `diag_ssa === nothing`  → identity preconditioner (returns `r_ssa`).
# Otherwise                → Jacobi: elementwise divide `z[k] = r[k] / D[k]`
#                             with a guard: if `D[k] == 0`, use `1.0` as
#                             the denominator (falls back to identity at
#                             that DOF).  Zero can occur at Dirichlet DOFs
#                             only if the element matrix isn't yet
#                             assembled there — CG's mask handles the
#                             residual side, but keeping the guard makes
#                             the preconditioner robust to future
#                             boundary handling changes.
#
# Signature is stable across preconditioner choices — future :chebyshev
# can slot in with an alternative implementation that takes the same
# `(em, r_ssa, ...)` shape and returns a z SSA. The `diag_ssa` here can
# be swapped for e.g. an eigenvalue-bound tensor when Chebyshev lands.
function _mlir_emit_precondition_apply!(em::_MlirEmitter,
                                         r_ssa::AbstractString,
                                         diag_ssa::Union{Nothing,AbstractString},
                                         Nb::Int)
    diag_ssa === nothing && return r_ssa    # identity — no emit

    b_type = "tensor<$Nb x f64>"
    z_empty = _mlir_fresh_ssa_local(em)
    z_ssa   = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$z_empty = tensor.empty() : $b_type")
    _ml_line!(em, "$z_ssa = linalg.generic {")
    _ml_line!(em, "  indexing_maps = [")
    _ml_line!(em, "    affine_map<(d0) -> (d0)>,")
    _ml_line!(em, "    affine_map<(d0) -> (d0)>,")
    _ml_line!(em, "    affine_map<(d0) -> (d0)>")
    _ml_line!(em, "  ],")
    _ml_line!(em, "  iterator_types = [\"parallel\"]")
    _ml_line!(em, "} ins($r_ssa, $diag_ssa : $b_type, $b_type)")
    _ml_line!(em, "  outs($z_empty : $b_type) {")
    _ml_line!(em, "  ^bb0(%rv: f64, %dv: f64, %u: f64):")
    _ml_line!(em, "    %one_f_pc = arith.constant 1.0 : f64")
    _ml_line!(em, "    %d_is_zero = arith.cmpf oeq, %dv, %c0_f64 : f64")
    _ml_line!(em, "    %denom = arith.select %d_is_zero, %one_f_pc, %dv : f64")
    _ml_line!(em, "    %quot = arith.divf %rv, %denom : f64")
    _ml_line!(em, "    linalg.yield %quot : f64")
    _ml_line!(em, "} -> $b_type")
    return z_ssa
end

# ────────────────────────────────────────────────────────────────────────────
# CG solver primitives — vector algebra + Dirichlet mask
# ────────────────────────────────────────────────────────────────────────────

# Emit per-BC Dirichlet index tensors — one `_MlirDirichletSet` per
# Dirichlet BC, the indices registered under `:dirichlet_indices_bc_<i>`;
# the values are the IR's `dirichlet_values_bc_<i>` buffers when already
# produced in this kernel.
#
# Indices are 0-based flat DOFs (component-major: for component c and
# boundary node n, flat = n - 1 + c·nnodes), unique within each BC.
# Returns the (empty when no Dirichlet BCs) vector of sets.
function _mlir_emit_dirichlet_sets!(em::_MlirEmitter, shape::OperatorShape)
    sets = _MlirDirichletSet[]
    nnodes = em.nnodes
    for (bc_index, bid, comp, val_key) in shape.dirichlet_bcs
        bn_t = em.tensors[Symbol("bdry_nodes_bid_", bid)]
        nb   = length(em.ctx.grid.bdry_nodes[bid])
        bn_type   = _mlir_tensor_type_str(bn_t)   # tensor<nb x i32>
        slab_type = "tensor<$nb x i32>"

        _mlir_heading!(em, "dirichlet_indices_bc_$bc_index",
                       "flat global DOFs for BC #$bc_index (bid=$bid, component $comp)")

        # flat[k] = bdry_nodes_bid_<bid>[k] - 1 + (comp-1)·nnodes
        slab_empty = _mlir_fresh_ssa_local(em)
        slab_ssa   = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$slab_empty = tensor.empty() : $slab_type")
        _ml_line!(em, "$slab_ssa = linalg.generic {")
        _ml_line!(em, "  indexing_maps = [affine_map<(k) -> (k)>],")
        _ml_line!(em, "  iterator_types = [\"parallel\"]")
        _ml_line!(em, "} outs($slab_empty : $slab_type) {")
        _ml_line!(em, "  ^bb0(%u: i32):")
        em.indent += 4
        _ml_line!(em, "%k_idx = linalg.index 0 : index    // local BC node 0..nb-1")
        _ml_line!(em, "%bn_i32 = tensor.extract $(bn_t.ssa_name)[%k_idx] : $bn_type")
        _ml_line!(em, "%off_di = arith.constant $(1 - (comp - 1) * nnodes) : i32")
        _ml_line!(em, "%flat = arith.subi %bn_i32, %off_di : i32    // 1-based node → 0-based DOF")
        _ml_line!(em, "linalg.yield %flat : i32")
        em.indent -= 4
        _ml_line!(em, "} -> $slab_type")
        _mlir_register_tensor!(em, Symbol("dirichlet_indices_bc_", bc_index),
                               slab_ssa, [nb], "i32")

        val_ssa = haskey(em.tensors, val_key) ? em.tensors[val_key].ssa_name : ""
        push!(sets, _MlirDirichletSet(bc_index, slab_ssa, val_ssa, val_key, bid, comp, nb))
    end
    return sets
end

# Overwrite `v[dirichlet_indices] = dirichlet_values`. Structural mirror
# of `_mlir_emit_apply_dirichlet_mask!` but the scatter source is the
# precomputed values tensor rather than a zero constant. Returns the
# updated SSA of `v`. No-op when `sets` is empty.
#
# One overwrite scatter per Dirichlet BC, chained through SSA: indices
# are unique within a BC so each scatter is `unique_indices(true)`
# (parallel batch dim, producer fusion allowed — no barriers needed);
# the chain order gives deterministic last-declared-BC-wins at nodes
# shared between bids.
function _mlir_emit_apply_dirichlet_values!(em::_MlirEmitter,
                                            v_ssa::AbstractString,
                                            v_type::AbstractString,
                                            sets::Vector{_MlirDirichletSet})
    for s in sets
        v_ssa = _mlir_emit_dirichlet_overwrite_scatter!(em, v_ssa, v_type,
                                                        s.idx_ssa, s.val_ssa, s.nb,
                                                        "dirichlet values bc #$(s.bc_index)")
    end
    return v_ssa
end

# Apply the homogeneous Dirichlet mask: overwrite `v[indices] = 0` for
# every Dirichlet BC. Same per-BC chaining as
# `_mlir_emit_apply_dirichlet_values!` (order is irrelevant here — all
# writes are zero — but uniqueness-per-BC is what legalises
# `unique_indices(true)`). No-op when `sets` is empty.
function _mlir_emit_apply_dirichlet_mask!(em::_MlirEmitter,
                                          v_ssa::AbstractString,
                                          v_type::AbstractString,
                                          sets::Vector{_MlirDirichletSet})
    for s in sets
        zeros_type  = "tensor<$(s.nb) x f64>"
        zeros_empty = _mlir_fresh_ssa_local(em)
        zeros_ssa   = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$zeros_empty = tensor.empty() : $zeros_type")
        _ml_line!(em, "$zeros_ssa = linalg.fill ins(%c0_f64 : f64) outs($zeros_empty : $zeros_type) -> $zeros_type")
        # Mask dests are compute results (matvec / residual outputs),
        # never fills — no barrier (see the barrier note above).
        v_ssa = _mlir_emit_dirichlet_overwrite_scatter!(em, v_ssa, v_type,
                                                        s.idx_ssa, zeros_ssa, s.nb,
                                                        "homogeneous mask bc #$(s.bc_index)";
                                                        barrier = false)
    end
    return v_ssa
end

# One `unique_indices(true)` overwrite scatter of `nd` values into `v`.
#
# The dest (`outs`) is barriered: with unique indices IREE may fuse the
# dest's producer (e.g. a full-size `linalg.fill`) into the scatter
# dispatch, which fails workgroup-distribution verification ("write
# affecting operations on global resources are restricted to workgroup
# distributed contexts") — the scatter dispatch only distributes over
# the nd updates, not the full dest. The `ins` operands fuse fine and
# stay un-barriered.
# `barrier`: pin the scatter dest with `util.optimization_barrier`.
# Needed ONLY when the dest producer is a `linalg.fill` (dest-fill
# fusion into a unique scatter trips IREE's workgroup-distribution
# verifier — the x0/guess value-preload case). For compute-produced
# dests (residual/matvec masks) the barrier must be OMITTED: barriers
# inside doubly-nested scf.while (BiCGSTAB inlined in the Newton loop)
# overflow IREE's stream timepoint solver ("failed to solve for
# timepoint coverage").
function _mlir_emit_dirichlet_overwrite_scatter!(em::_MlirEmitter,
                                                 v_ssa::AbstractString,
                                                 v_type::AbstractString,
                                                 idx_ssa::AbstractString,
                                                 val_ssa::AbstractString,
                                                 nd::Int,
                                                 what::AbstractString;
                                                 barrier::Bool = true)
    idx_type_1d = "tensor<$nd x i32>"
    val_type    = "tensor<$nd x f64>"
    idx2d       = "tensor<$nd x 1 x i32>"

    # Reshape indices (nd,) → (nd, 1) — required by iree_linalg_ext.scatter.
    idx2d_empty = _mlir_fresh_ssa_local(em)
    idx2d_ssa   = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$idx2d_empty = tensor.empty() : $idx2d")
    _ml_line!(em, "$idx2d_ssa = linalg.generic {")
    _ml_line!(em, "  indexing_maps = [affine_map<(d0, d1) -> (d0)>, affine_map<(d0, d1) -> (d0, d1)>],")
    _ml_line!(em, "  iterator_types = [\"parallel\", \"parallel\"]")
    _ml_line!(em, "} ins($idx_ssa : $idx_type_1d) outs($idx2d_empty : $idx2d) {")
    _ml_line!(em, "  ^bb0(%g: i32, %u: i32):")
    _ml_line!(em, "    linalg.yield %g : i32")
    _ml_line!(em, "} -> $idx2d")

    v_barr = barrier ? _mlir_scatter_ins_barrier!(em, v_ssa, v_type) : v_ssa
    v_updated = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$v_updated = iree_linalg_ext.scatter")
    _ml_line!(em, "  dimension_map = [0]")
    _ml_line!(em, "  unique_indices(true)")
    _ml_line!(em, "  ins($val_ssa, $idx2d_ssa : $val_type, $idx2d)")
    _ml_line!(em, "  outs($v_barr : $v_type) {")
    _ml_line!(em, "  ^bb0(%upd: f64, %cur: f64):")
    _ml_line!(em, "    iree_linalg_ext.yield %upd : f64    // overwrite: $what")
    _ml_line!(em, "} -> $v_type")
    return v_updated
end

# Dot product `a · b` → f64 SSA. Emitted as a `linalg.generic` reducing
# into a rank-0 tensor, then `tensor.extract` to a scalar.
# Wrap a scalar f64 SSA as a rank-0 tensor (and back). Krylov loop
# state is carried as tensor<f64> — bare f64 iter_args break IREE's
# stream conversion once the solver loop is inlined inside another
# scf.while (the Newton loop); see the nested-while notes in
# docs/specs/16_nonlinear.md.
function _mlir_scalar_to_t0!(em::_MlirEmitter, scalar_ssa::AbstractString)
    e = _mlir_fresh_ssa_local(em)
    t = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$e = tensor.empty() : tensor<f64>")
    _ml_line!(em, "$t = linalg.fill ins($scalar_ssa : f64) outs($e : tensor<f64>) -> tensor<f64>")
    return t
end
function _mlir_t0_to_scalar!(em::_MlirEmitter, t_ssa::AbstractString)
    v = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$v = tensor.extract $t_ssa[] : tensor<f64>")
    return v
end

# Rank-0 tensor arithmetic. Keeping Krylov scalars (rho, alpha, beta, omega)
# as `tensor<f64>` rather than extracting them keeps them on the device: each
# `tensor.extract` of a device value is a full host round trip — an 8-byte
# staging alloca, a DtoH copy and a pipeline stall. Only the `scf.while`
# condition genuinely needs a host value.
function _mlir_t0_binop!(em::_MlirEmitter, op::AbstractString,
                         a_ssa::AbstractString, b_ssa::AbstractString)
    s_type = "tensor<f64>"
    e = _mlir_fresh_ssa_local(em)
    o = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$e = tensor.empty() : $s_type")
    _ml_line!(em, "$o = linalg.generic {")
    _ml_line!(em, "  indexing_maps = [affine_map<() -> ()>, affine_map<() -> ()>, affine_map<() -> ()>],")
    _ml_line!(em, "  iterator_types = []")
    _ml_line!(em, "} ins($a_ssa, $b_ssa : $s_type, $s_type) outs($e : $s_type) {")
    _ml_line!(em, "  ^bb0(%xv: f64, %yv: f64, %ov: f64):")
    _ml_line!(em, "    %rv = $op %xv, %yv : f64")
    _ml_line!(em, "    linalg.yield %rv : f64")
    _ml_line!(em, "} -> $s_type")
    return o
end

function _mlir_t0_neg!(em::_MlirEmitter, a_ssa::AbstractString)
    s_type = "tensor<f64>"
    e = _mlir_fresh_ssa_local(em)
    o = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$e = tensor.empty() : $s_type")
    _ml_line!(em, "$o = linalg.generic {")
    _ml_line!(em, "  indexing_maps = [affine_map<() -> ()>, affine_map<() -> ()>],")
    _ml_line!(em, "  iterator_types = []")
    _ml_line!(em, "} ins($a_ssa : $s_type) outs($e : $s_type) {")
    _ml_line!(em, "  ^bb0(%xv: f64, %ov: f64):")
    _ml_line!(em, "    %rv = arith.negf %xv : f64")
    _ml_line!(em, "    linalg.yield %rv : f64")
    _ml_line!(em, "} -> $s_type")
    return o
end

# `out = alpha*x + beta*y` with alpha / beta as rank-0 tensors broadcast into
# the elementwise body (`affine_map<(k) -> ()>`), so no host scalar is needed.
function _mlir_emit_axpby_t!(em::_MlirEmitter,
                             alpha_ssa::AbstractString, x_ssa::AbstractString,
                             beta_ssa::AbstractString,  y_ssa::AbstractString,
                             N::Int)
    v_type = "tensor<$N x f64>"
    s_type = "tensor<f64>"
    out_empty = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$out_empty = tensor.empty() : $v_type")
    out_ssa = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$out_ssa = linalg.generic {")
    _ml_line!(em, "  indexing_maps = [affine_map<(k) -> (k)>, affine_map<(k) -> (k)>,")
    _ml_line!(em, "                   affine_map<(k) -> ()>,  affine_map<(k) -> ()>,")
    _ml_line!(em, "                   affine_map<(k) -> (k)>],")
    _ml_line!(em, "  iterator_types = [\"parallel\"]")
    _ml_line!(em, "} ins($x_ssa, $y_ssa, $alpha_ssa, $beta_ssa : $v_type, $v_type, $s_type, $s_type) outs($out_empty : $v_type) {")
    _ml_line!(em, "  ^bb0(%xv: f64, %yv: f64, %av: f64, %bv: f64, %uv: f64):")
    _ml_line!(em, "    %ax  = arith.mulf %av, %xv : f64")
    _ml_line!(em, "    %by  = arith.mulf %bv, %yv : f64")
    _ml_line!(em, "    %sum = arith.addf %ax, %by : f64")
    _ml_line!(em, "    linalg.yield %sum : f64")
    _ml_line!(em, "} -> $v_type")
    return out_ssa
end

# IREE's stock CUDA runtime takes at most 16 buffers per dispatch (setup_iree
# raises it to 64); dispatches with a variable number of operands are split to
# stay well under that.
const _MLIR_MAX_TERMS = 6

# `out = v0 ± Σ cᵢ·vᵢ` elementwise, the cᵢ rank-0 tensors (`v0 = nothing`:
# `out = Σ cᵢ·vᵢ`): `terms` holds (cᵢ, vᵢ), `op` is "arith.addf" or
# "arith.subf". One dispatch per `_MLIR_MAX_TERMS` terms.
function _mlir_emit_update_t!(em::_MlirEmitter, v0::Union{Nothing,AbstractString},
                              op::AbstractString,
                              terms::Vector{<:Tuple{AbstractString,AbstractString}}, N::Int)
    length(terms) > _MLIR_MAX_TERMS &&
        return _mlir_emit_update_t!(em, _mlir_emit_update_t!(em, v0, op, terms[1:_MLIR_MAX_TERMS], N),
                                    op, terms[_MLIR_MAX_TERMS+1:end], N)
    v_type = "tensor<$N x f64>"
    n  = length(terms)
    nv = n + (v0 === nothing ? 0 : 1)
    vecs = [v0 === nothing ? String[] : [v0]; [v for (_, v) in terms]]
    cs   = [c for (c, _) in terms]
    out_empty = _mlir_op!(em, "tensor.empty() : $v_type")
    out = _mlir_fresh_ssa_local(em)
    maps = join([fill("affine_map<(k) -> (k)>", nv); fill("affine_map<(k) -> ()>", n);
                 "affine_map<(k) -> (k)>"], ", ")
    _ml_line!(em, "$out = linalg.generic {indexing_maps = [$maps], iterator_types = [\"parallel\"]}")
    _ml_line!(em, "    ins($(join([vecs; cs], ", ")) : " *
                  join([fill(v_type, nv); fill("tensor<f64>", n)], ", ") * ")")
    _ml_line!(em, "    outs($out_empty : $v_type) {")
    _ml_line!(em, "  ^bb0(" * join([v0 === nothing ? String[] : ["%uv0: f64"];
                                    ["%uv$i: f64" for i in 1:n]; ["%uc$i: f64" for i in 1:n]], ", ") *
                  ", %uo: f64):")
    acc = v0 === nothing ? nothing : "%uv0"
    for i in 1:n
        _ml_line!(em, "    %ut$i = arith.mulf %uc$i, %uv$i : f64")
        acc === nothing && (acc = "%ut$i"; continue)
        _ml_line!(em, "    %ua$i = $op $acc, %ut$i : f64")
        acc = "%ua$i"
    end
    _ml_line!(em, "    linalg.yield $acc : f64")
    _ml_line!(em, "} -> $v_type")
    return out
end

# `a ± Σ xₚ·yₚ` on rank-0 tensors, one dispatch per `_MLIR_MAX_TERMS` pairs;
# `op` is "arith.addf" or "arith.subf".
function _mlir_t0_dotsum!(em::_MlirEmitter, a::AbstractString, op::AbstractString,
                          pairs::Vector{<:Tuple{AbstractString,AbstractString}})
    for chunk in Iterators.partition(pairs, _MLIR_MAX_TERMS)
        n = length(chunk)
        a = _mlir_t0_map!(em, String[a; first.(chunk); last.(chunk)], m -> begin
            lines = String[]; acc = m[1]
            for p in 1:n
                push!(lines, "%sp$p = arith.mulf $(m[1+p]), $(m[1+n+p]) : f64",
                             "%sa$p = $op $acc, %sp$p : f64")
                acc = "%sa$p"
            end
            push!(lines, "linalg.yield $acc : f64")
        end)
    end
    return a
end

# Tile width for the split-reduction hint.
const _MLIR_DOT_SPLIT_TILE = 256

# `<a, b>` as a rank-0 tensor.
#
# IREE will not distribute an f64 reduction-to-scalar by itself: its
# VectorDistribute pipeline needs `gpu.shuffle` at the element width, and
# upstream LLVM only grew >32-bit shuffle decomposition for ROCDL
# (llvm-project#136320, taken up by iree#24432 for AMD only). On NVIDIA every
# f64 dot therefore falls back to LLVMGPUDistribute at workgroup_size [1,1,1]
# — one thread walking the whole vector, measured 1.81 ms at N = 37249.
#
# So ask IREE to split the reduction: `iree_linalg_ext.split_reduction` tiles
# the reduction into `ceil(N / tile)` partials that run in parallel, then folds
# them. Measured 0.160 ms at the same N, matching a hand-written
# (K parallel x M reduction) split (0.156 ms) without emitting the
# extract_slice / expand_shape chain that split needed — that chain, inside a
# Krylov loop nested in Newton, made IREE record an indirect binding into a
# command buffer declared with no binding table (`OUT_OF_RANGE ... capacity`).
#
# Kept device-independent AND length-independent on purpose: splitting costs
# CPU a little (0.051 ms flat vs 0.060-0.076 ms split at 22801) but one code
# path is worth more than that margin. There used to be a length threshold
# below which the flat form was emitted; it was removed after the flat form
# was found to produce NONDETERMINISTIC wrong answers on CUDA inside the CG
# loop (see the `pAp` barrier below). Verified correct on both devices down to
# N = 9, where the tile exceeds the vector and the split degenerates to one
# tile. The size-dependent branch was also why that bug hid: the goldens run
# Nb = 2401 and took the split path, while a 2-D order-3 problem at Nb = 625
# took the flat one.
_mlir_emit_dot_t!(em::_MlirEmitter, a_ssa::AbstractString, b_ssa::AbstractString, N::Int) =
    _mlir_emit_reduce_t!(em, [a_ssa, b_ssa], N)

# `Σ a` (one input) or `Σ a·b` (two) over length-N vectors, as a rank-0
# tensor, split as described above.
function _mlir_emit_reduce_t!(em::_MlirEmitter, ins::Vector{<:AbstractString}, N::Int)
    v_type = "tensor<$N x f64>"
    s_type = "tensor<f64>"
    s_empty = _mlir_fresh_ssa_local(em)
    s_init  = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$s_empty = tensor.empty() : $s_type")
    _ml_line!(em, "$s_init  = linalg.fill ins(%c0_f64 : f64) outs($s_empty : $s_type) -> $s_type")
    s_out = _mlir_fresh_ssa_local(em)
    maps = join(fill("affine_map<(k) -> (k)>", length(ins)), ", ")
    _ml_line!(em, "$s_out = linalg.generic {")
    _ml_line!(em, "  indexing_maps = [$maps, affine_map<(k) -> ()>],")
    _ml_line!(em, "  iterator_types = [\"reduction\"]")
    _ml_line!(em, "} ins($(join(ins, ", ")) : $(join(fill(v_type, length(ins)), ", "))) outs($s_init : $s_type)")
    _ml_line!(em, "  attrs = {iree_linalg_ext.split_reduction = [$_MLIR_DOT_SPLIT_TILE]} {")
    if length(ins) == 2
        _ml_line!(em, "  ^bb0(%av: f64, %bv: f64, %acc: f64):")
        _ml_line!(em, "    %mul = arith.mulf %av, %bv : f64")
        _ml_line!(em, "    %add = arith.addf %acc, %mul : f64")
    else
        _ml_line!(em, "  ^bb0(%av: f64, %acc: f64):")
        _ml_line!(em, "    %add = arith.addf %acc, %av : f64")
    end
    _ml_line!(em, "    linalg.yield %add : f64")
    _ml_line!(em, "} -> $s_type")
    return s_out
end

# Host-scalar form. Only for call sites that genuinely need an `f64` SSA
# value; inside the Krylov loops the rank-0 tensor stays on the device.
function _mlir_emit_dot!(em::_MlirEmitter,
                         a_ssa::AbstractString, b_ssa::AbstractString, N::Int)
    return _mlir_t0_to_scalar!(em, _mlir_emit_dot_t!(em, a_ssa, b_ssa, N))
end

# Elementwise `out = alpha*x + beta*y`. `alpha` and `beta` are f64 SSA
# values (dynamic — typically from arith.divf on rho/pAp inside CG).
# Top-level IRVecAxpby handler: y ← α·x + β·y. SSA-rebinds `y` to the
# newly computed tensor via the axpby primitive.
function _mlir_emit_vec_axpby(em::_MlirEmitter, node::IRVecAxpby)
    haskey(em.tensors, node.x) ||
        error("MLIR IRVecAxpby: source :$(node.x) not registered")
    haskey(em.tensors, node.y) ||
        error("MLIR IRVecAxpby: dest :$(node.y) not registered")
    x_t = em.tensors[node.x]
    y_t = em.tensors[node.y]
    N = x_t.shape_julia[1]
    N == y_t.shape_julia[1] ||
        error("MLIR IRVecAxpby: :$(node.x) and :$(node.y) length mismatch " *
              "($N vs $(y_t.shape_julia[1]))")
    alpha_ssa = _mlir_lower_scalar_expr(em, _mlir_axpby_scalar_expr(node.α))
    beta_ssa  = _mlir_lower_scalar_expr(em, _mlir_axpby_scalar_expr(node.β))
    out_ssa = _mlir_emit_axpby!(em, alpha_ssa, x_t.ssa_name, beta_ssa, y_t.ssa_name, N)
    em.tensors[node.y] = _MlirTensor(out_ssa, [N], "f64")
end

# Top-level IRVecSum handler: `name = Σ x` as a rank-0 tensor. Barriered
# like CG's rank-0 dots: without it IREE's CUDA path can fuse the reduction
# into its producer and race.
function _mlir_emit_vec_sum(em::_MlirEmitter, node::IRVecSum)
    haskey(em.tensors, node.x) || error("MLIR IRVecSum: :$(node.x) not registered")
    x_t = em.tensors[node.x]
    length(x_t.shape_julia) == 1 || error("MLIR IRVecSum: :$(node.x) is not a vector")
    s_t = _mlir_scatter_ins_barrier!(em,
              _mlir_emit_reduce_t!(em, [x_t.ssa_name], x_t.shape_julia[1]), "tensor<f64>")
    _mlir_register_tensor!(em, node.name, s_t, Int[], "f64")
end

# Coerce an IR scalar (Number / IRLit / IRSym / IRCall) into the form
# `_mlir_lower_scalar_expr` accepts (raw Number or Julia Expr). Used by
# IRVecAxpby to lower its α / β coefficients.
_mlir_axpby_scalar_expr(v::Number) = v
_mlir_axpby_scalar_expr(v::IRLit)  = v.val
_mlir_axpby_scalar_expr(v::IRSym)  = v.name
_mlir_axpby_scalar_expr(v::IRCall) =
    Expr(:call, v.callee, (_mlir_axpby_scalar_expr(a) for a in v.args)...)
_mlir_axpby_scalar_expr(v::Symbol) = v
_mlir_axpby_scalar_expr(v)         = error("MLIR axpby: unhandled scalar $(v) (type $(typeof(v)))")

function _mlir_emit_axpby!(em::_MlirEmitter,
                            alpha_ssa::AbstractString, x_ssa::AbstractString,
                            beta_ssa::AbstractString,  y_ssa::AbstractString,
                            N::Int)
    v_type = "tensor<$N x f64>"
    out_empty = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$out_empty = tensor.empty() : $v_type")

    out_ssa = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$out_ssa = linalg.generic {")
    _ml_line!(em, "  indexing_maps = [affine_map<(k) -> (k)>, affine_map<(k) -> (k)>, affine_map<(k) -> (k)>],")
    _ml_line!(em, "  iterator_types = [\"parallel\"]")
    _ml_line!(em, "} ins($x_ssa, $y_ssa : $v_type, $v_type) outs($out_empty : $v_type) {")
    _ml_line!(em, "  ^bb0(%xv: f64, %yv: f64, %uv: f64):")
    _ml_line!(em, "    %ax  = arith.mulf $alpha_ssa, %xv : f64")
    _ml_line!(em, "    %by  = arith.mulf $beta_ssa, %yv : f64")
    _ml_line!(em, "    %sum = arith.addf %ax, %by : f64")
    _ml_line!(em, "    linalg.yield %sum : f64")
    _ml_line!(em, "} -> $v_type")
    return out_ssa
end

# Un-preconditioned Conjugate Gradient. Solves `K · x = b` with
# homogeneous Dirichlet enforced via masking Ap and r at Dirichlet DOFs.
#
# Standard CG:
#   r0 = b - K·x0 with x0 = 0 (Dirichlet DOFs already zero in b since we
#        mask r0 below — no separate x0 initialisation of Dirichlet
#        values in this homogeneous-Dirichlet fork).
#   p0 = r0
#   loop:
#     Ap    = mask(K·p)
#     α     = ρ / (p·Ap)
#     x    += α·p
#     r    -= α·Ap
#     ρ_new = r·r
#     if √(ρ_new)/√(‖b‖²) < tol: break
#     β     = ρ_new / ρ
#     p     = r + β·p
#     ρ     = ρ_new
#
# Returns the SSA name of the final `x`.
function _mlir_emit_cg!(em::_MlirEmitter,
                        b_global_ssa::AbstractString,
                        handle::_MlirOpHandle;
                        x0_ssa::Union{Nothing,AbstractString} = nothing)
    (; tol, max_iter) = handle.shape.config
    D  = handle.shape.components
    Nb = D * em.nnodes
    dsets = handle.dirichlet_sets
    Nd = sum(s -> s.nb, dsets; init = 0)
    diag_ssa  = handle.precond === :jacobi ? handle.jacobi_diag_ssa : nothing
    b_type = "tensor<$Nb x f64>"
    precond_label = diag_ssa === nothing ? "identity (un-preconditioned)" : "Jacobi (diag_ssa=$diag_ssa)"

    _mlir_heading!(em, "CG solver",
                   "preconditioner=$precond_label; tol=$tol; max_iter=$max_iter; " *
                   "Nb=$Nb; Nd(dirichlet)=$Nd; " *
                   (x0_ssa === nothing ? "x0=zeros" : "x0=$x0_ssa (dirichlet-preloaded)"))

    # Initial guess. Homogeneous Dirichlet path passes nothing → x0 = 0.
    # Non-zero Dirichlet path passes an SSA where Dirichlet DOFs already
    # carry their prescribed values.
    if x0_ssa === nothing
        x0_empty = _mlir_fresh_ssa_local(em)
        x0_local = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$x0_empty = tensor.empty() : $b_type")
        _ml_line!(em, "$x0_local = linalg.fill ins(%c0_f64 : f64) outs($x0_empty : $b_type) -> $b_type")
        x0_ssa = x0_local
    end

    # r0 = mask(b - K·x0). For x0=zeros this collapses to mask(b); when
    # x0 carries Dirichlet values, K·x0 contributes at the free-DOF rows
    # and the mask zeros the Dirichlet-row residual (which we don't
    # iterate over).
    Kx0_ssa = _mlir_emit_matvec_from_handle!(em, x0_ssa, handle)
    one_f_pre = _mlir_fresh_ssa_local(em)
    neg_one_f = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$one_f_pre = arith.constant 1.0 : f64")
    _ml_line!(em, "$neg_one_f = arith.constant -1.0 : f64")
    r0_raw = _mlir_emit_axpby!(em, one_f_pre, b_global_ssa, neg_one_f, Kx0_ssa, Nb)
    r0_ssa = _mlir_emit_apply_dirichlet_mask!(em, r0_raw, b_type, dsets)

    # z0 = M⁻¹ r0. Identity precond returns r0 unchanged; Jacobi divides
    # elementwise by the precomputed diagonal.
    z0_ssa = _mlir_emit_precondition_apply!(em, r0_ssa, diag_ssa, Nb)
    # p0 = z0
    p0_ssa = z0_ssa

    # ρ0 = <r0, z0>. Convergence check uses ρ / ρ0 < tol²; for identity
    # precond ρ = <r, r> and this is the standard 2-norm criterion. For
    # Jacobi it's the M-norm criterion, which is equally valid.
    rho0_t     = _mlir_scatter_ins_barrier!(em,
                     _mlir_emit_dot_t!(em, r0_ssa, z0_ssa, Nb), "tensor<f64>")
    rho0_ssa   = _mlir_t0_to_scalar!(em, rho0_t)

    tol2_ssa = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$tol2_ssa = arith.constant $(tol*tol) : f64    // squared relative tol")
    # One spare iteration: k > max_iter then means "not converged", read
    # from the host counter alone (see _mlir_status_linear!).
    max_iter_ssa = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$max_iter_ssa = arith.constant $(max_iter + 1) : i64")
    zero_k_ssa = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$zero_k_ssa = arith.constant 0 : i64")

    # scf.while(k, x, r, p, rho) — carries iteration state. `rho` is
    # <r, z> (drives α, β, convergence). Under identity precond z == r
    # so `rho == <r, r>` and this collapses to the standard un-precond
    # form.
    # Every vector the loop carries enters through its own barrier. IREE
    # otherwise may pack r0 / z0 (and ρ0) into one transient slab, and the
    # entry branch then passes that buffer for two carries whose back-edge
    # layout differs; the second arrives null and `copy_buffer` fails with
    # OUT_OF_RANGE (landmine 25 — the vector form of landmine 12). Which
    # kernels hit it depends on the packing, so the barrier is unconditional.
    x0_ssa, r0_in, p0_in = (_mlir_scatter_ins_barrier!(em, v, b_type)
                            for v in (x0_ssa, r0_ssa, p0_ssa))
    results = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$results:5 = scf.while (%k = $zero_k_ssa, %x = $x0_ssa, %r = $r0_in, %p = $p0_in, %rho = $rho0_t)")
    _ml_line!(em, "  : (i64, $b_type, $b_type, $b_type, tensor<f64>) -> (i64, $b_type, $b_type, $b_type, tensor<f64>) {")
    em.indent += 2
    # BEFORE region: check (¬converged) ∧ (k < max_iter).
    _ml_line!(em, "%true_1 = arith.constant true")
    _ml_line!(em, "%rho_s0 = tensor.extract %rho[] : tensor<f64>")
    _ml_line!(em, "%rho_over_rho0 = arith.divf %rho_s0, $rho0_ssa : f64")
    _ml_line!(em, "%conv_rel = arith.cmpf olt, %rho_over_rho0, $tol2_ssa : f64")
    # ρ = 0 exactly: x is exact (a zero RHS would otherwise give 0/0 → NaN).
    _ml_line!(em, "%rho_zero = arith.cmpf oeq, %rho_s0, %c0_f64 : f64")
    _ml_line!(em, "%converged = arith.ori %conv_rel, %rho_zero : i1")
    _ml_line!(em, "%not_converged = arith.xori %converged, %true_1 : i1")
    _ml_line!(em, "%k_lt_max = arith.cmpi slt, %k, $max_iter_ssa : i64")
    _ml_line!(em, "%cont = arith.andi %not_converged, %k_lt_max : i1")
    _ml_line!(em, "scf.condition(%cont) %k, %x, %r, %p, %rho : i64, $b_type, $b_type, $b_type, tensor<f64>")
    em.indent -= 2
    _ml_line!(em, "} do {")
    em.indent += 2
    _ml_line!(em, "^bb0(%k: i64, %x: $b_type, %r: $b_type, %p: $b_type, %rho: tensor<f64>):")
    em.indent += 2

    # Everything below stays in rank-0 tensors: ρ, α and β never reach the
    # host, so the only device→host transfer per iteration is the one the
    # `scf.condition` above genuinely needs.
    one_t = _mlir_fresh_ssa_local(em)
    one_e = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "%c1_f64_cg = arith.constant 1.0 : f64")
    _ml_line!(em, "$one_e = tensor.empty() : tensor<f64>")
    _ml_line!(em, "$one_t = linalg.fill ins(%c1_f64_cg : f64) outs($one_e : tensor<f64>) -> tensor<f64>")

    # Ap = mask(K · p).
    Ap_ssa = _mlir_emit_matvec_from_handle!(em, "%p", handle)
    Ap_masked = _mlir_emit_apply_dirichlet_mask!(em, Ap_ssa, b_type, dsets)

    # α = ρ / (p · Ap).
    # Barrier, like rho0/rho_new: a rank-0 reduction result consumed inside the
    # scf.while body gets fused into its producer by IREE's CUDA path and the
    # result is a RACE — same binary, different answers run to run. This one
    # was the odd man out (landmine 12 applied to two of CG's three rank-0
    # dots), and the omission produced silent wrong answers on GPU.
    pAp_t   = _mlir_scatter_ins_barrier!(em,
                  _mlir_emit_dot_t!(em, "%p", Ap_masked, Nb), "tensor<f64>")
    alpha_t = _mlir_t0_binop!(em, "arith.divf", "%rho", pAp_t)

    # x_new = x + α·p, r_new = r − α·Ap.
    x_new = _mlir_emit_axpby_t!(em, one_t, "%x", alpha_t, "%p", Nb)
    neg_alpha_t = _mlir_t0_neg!(em, alpha_t)
    r_new = _mlir_emit_axpby_t!(em, one_t, "%r", neg_alpha_t, Ap_masked, Nb)

    # z_new = M⁻¹ r_new (identity if diag_ssa === nothing).
    z_new = _mlir_emit_precondition_apply!(em, r_new, diag_ssa, Nb)
    rho_new_t = _mlir_scatter_ins_barrier!(em,
                    _mlir_emit_dot_t!(em, r_new, z_new, Nb), "tensor<f64>")

    # β = ρ_new / ρ; p_new = z_new + β·p.
    beta_t = _mlir_t0_binop!(em, "arith.divf", rho_new_t, "%rho")
    p_new = _mlir_emit_axpby_t!(em, one_t, z_new, beta_t, "%p", Nb)

    k_new = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "%c1_i64_cg = arith.constant 1 : i64")
    _ml_line!(em, "$k_new = arith.addi %k, %c1_i64_cg : i64")

    _ml_line!(em, "scf.yield $k_new, $x_new, $r_new, $p_new, $rho_new_t : i64, $b_type, $b_type, $b_type, tensor<f64>")
    em.indent -= 2
    em.indent -= 2
    _ml_line!(em, "}")
    _ml_line!(em, "")

    x_out = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$x_out = tensor.cast $(results)#1 : $b_type to $b_type")
    return x_out, "$(results)#0", _mlir_emit_relres_t!(em, "$(results)#4", rho0_t)
end

# Rank-0 f64 elementwise op on the device: out = f(ins...). `body(args)`
# returns payload lines over the block args, ending in a yield.
function _mlir_t0_map!(em::_MlirEmitter, ins::Vector{String}, body::Function)
    e = _mlir_op!(em, "tensor.empty() : tensor<f64>")
    o = _mlir_fresh_ssa_local(em)
    maps = join(fill("affine_map<() -> ()>", length(ins) + 1), ", ")
    args = ["%m$(i)" for i in 0:length(ins)-1]
    _ml_line!(em, "$o = linalg.generic {indexing_maps = [$maps], iterator_types = []}")
    _ml_line!(em, "    ins($(join(ins, ", ")) : $(join(fill("tensor<f64>", length(ins)), ", ")))")
    _ml_line!(em, "    outs($e : tensor<f64>) {")
    _ml_line!(em, "  ^bb0(" * join(("$a: f64" for a in args), ", ") * ", %mo: f64):")
    for l in body(args); _ml_line!(em, "    " * l); end
    _ml_line!(em, "} -> tensor<f64>")
    return o
end

# sqrt(res2/norm2), or 0 when the residual is exactly zero — on the device.
function _mlir_emit_relres_t!(em::_MlirEmitter, res2_t::String, norm2_t::String)
    return _mlir_t0_map!(em, [res2_t, norm2_t], a -> [
        "%mz = arith.constant 0.0 : f64",
        "%mq = arith.divf $(a[1]), $(a[2]) : f64",
        "%me = arith.cmpf oeq, $(a[1]), %mz : f64",
        "%ms = arith.select %me, %mz, %mq : f64",
        "%mr = math.sqrt %ms : f64",
        "linalg.yield %mr : f64"])
end

# Preconditioned BiCGSTAB. Solves `K · x = b` for non-SPD K (e.g. CDR
# with an advection term). Same matvec + Dirichlet-mask + preconditioner
# apply primitives as CG; different Krylov recurrence.
#
# Standard preconditioned BiCGSTAB (Saad §7.4.2):
#   r0     = mask(b - K·x0)
#   r_hat  = r0                      (fixed shadow residual, loop-invariant)
#   p0, v0 = 0, 0
#   ρ₋₁, α₋₁, ω₋₁ = 1, 1, 1
#   loop:
#     ρ      = <r_hat, r>
#     β      = (ρ / ρ_prev) · (α / ω)
#     p      = r + β·(p − ω·v)
#     p̂     = M⁻¹ p
#     v      = mask(K · p̂)
#     α      = ρ / <r_hat, v>
#     s      = r − α·v
#     ŝ     = M⁻¹ s
#     t      = mask(K · ŝ)
#     ω      = <t, s> / <t, t>
#     x     += α·p̂ + ω·ŝ
#     r      = s − ω·t
#     ρ_prev = ρ
#     converged if <r, r> / <r0, r0> < tol²
#
# `x0_ssa` = initial guess (Dirichlet values baked in). `diag_ssa` =
# Jacobi diagonal (nothing → identity precond).
#
# scf.while iter_args (8): `(k, x, r, p, v, rho_prev, alpha, omega)`.
# Convergence tested in the BEFORE region via `<r, r>` (recomputed each
# iter — cheap next to a matvec).
function _mlir_emit_bicgstab!(em::_MlirEmitter,
                               b_global_ssa::AbstractString,
                               handle::_MlirOpHandle;
                               x0_ssa::Union{Nothing,AbstractString} = nothing)
    (; tol, max_iter) = handle.shape.config
    D  = handle.shape.components
    Nb = D * em.nnodes
    dsets = handle.dirichlet_sets
    Nd = sum(s -> s.nb, dsets; init = 0)
    diag_ssa  = handle.precond === :jacobi ? handle.jacobi_diag_ssa : nothing
    b_type = "tensor<$Nb x f64>"
    precond_label = diag_ssa === nothing ? "identity (un-preconditioned)" : "Jacobi (diag_ssa=$diag_ssa)"

    _mlir_heading!(em, "BiCGSTAB solver",
                   "preconditioner=$precond_label; tol=$tol; max_iter=$max_iter; " *
                   "Nb=$Nb; Nd(dirichlet)=$Nd; " *
                   (x0_ssa === nothing ? "x0=zeros" : "x0=$x0_ssa (dirichlet-preloaded)"))

    if x0_ssa === nothing
        x0_empty = _mlir_fresh_ssa_local(em)
        x0_local = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$x0_empty = tensor.empty() : $b_type")
        _ml_line!(em, "$x0_local = linalg.fill ins(%c0_f64 : f64) outs($x0_empty : $b_type) -> $b_type")
        x0_ssa = x0_local
    end

    # r0 = mask(b − K·x0). r_hat = r0 (fixed).
    Kx0_ssa = _mlir_emit_matvec_from_handle!(em, x0_ssa, handle)
    one_f_pre = _mlir_fresh_ssa_local(em)
    neg_one_f = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$one_f_pre = arith.constant 1.0 : f64")
    _ml_line!(em, "$neg_one_f = arith.constant -1.0 : f64")
    r0_raw = _mlir_emit_axpby!(em, one_f_pre, b_global_ssa, neg_one_f, Kx0_ssa, Nb)
    r0_ssa = _mlir_emit_apply_dirichlet_mask!(em, r0_raw, b_type, dsets)

    # Every scf.while iter_arg below gets its OWN materialised tensor:
    # passing one SSA value into two loop-carried slots (r0 as both %r
    # and %rhat, one zero fill as both %p and %v) makes IREE's stream
    # pass insert a hal.command_buffer.copy_buffer that fails at runtime
    # with OUT_OF_RANGE "indirect buffer reference slot 0" (observed on
    # IREE 3.11 whenever the producer chain includes the in-callable
    # time-dependent Dirichlet evaluation). r_hat is therefore a real
    # elementwise copy of r0 (axpby with β = 0), and p0 / v0 are two
    # separate zero fills. r_hat is CAPTURED from the enclosing region
    # (not loop-carried): a pass-through tensor iter_arg breaks stream
    # scheduling ("failed to solve for timepoint coverage") once this
    # loop is inlined inside the Newton scf.while.
    zero_f_pre = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$zero_f_pre = arith.constant 0.0 : f64")
    rhat_ssa = _mlir_emit_axpby!(em, one_f_pre, r0_ssa, zero_f_pre, r0_ssa, Nb)

    # p0 = v0 = zeros — distinct buffers (see aliasing note above).
    p0_empty = _mlir_fresh_ssa_local(em)
    p0_zero  = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$p0_empty = tensor.empty() : $b_type")
    _ml_line!(em, "$p0_zero  = linalg.fill ins(%c0_f64 : f64) outs($p0_empty : $b_type) -> $b_type")
    v0_empty = _mlir_fresh_ssa_local(em)
    v0_zero  = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$v0_empty = tensor.empty() : $b_type")
    _ml_line!(em, "$v0_zero  = linalg.fill ins(%c0_f64 : f64) outs($v0_empty : $b_type) -> $b_type")
    v0_ssa = v0_zero
    p0_ssa = p0_zero

    # ρ_prev, α, ω = 1 — carried as rank-0 tensors (bare f64 iter_args
    # break stream conversion when this loop is inlined inside the
    # Newton scf.while).
    one_init = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$one_init = arith.constant 1.0 : f64")
    rho_prev0_ssa = _mlir_scalar_to_t0!(em, one_init)
    alpha0_ssa    = _mlir_scalar_to_t0!(em, one_init)
    omega0_ssa    = _mlir_scalar_to_t0!(em, one_init)

    # Relative to ‖r0‖², like CG. ‖b‖² is 0 for a Dirichlet-driven problem
    # with no source, which then never converged.
    b_norm2_ssa = _mlir_emit_dot!(em, r0_ssa, r0_ssa, Nb)

    tol2_ssa = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$tol2_ssa = arith.constant $(tol*tol) : f64    // squared relative tol")
    # One spare iteration: k > max_iter then means "not converged", read
    # from the host counter alone (see _mlir_status_linear!).
    max_iter_ssa = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$max_iter_ssa = arith.constant $(max_iter + 1) : i64")
    zero_k_ssa = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$zero_k_ssa = arith.constant 0 : i64")

    results = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$results:8 = scf.while (%k = $zero_k_ssa, %x = $x0_ssa, %r = $r0_ssa, " *
                  "%p = $p0_ssa, %v = $v0_ssa, %rho_prev = $rho_prev0_ssa, " *
                  "%alpha_it = $alpha0_ssa, %omega_it = $omega0_ssa)")
    _ml_line!(em, "  : (i64, $b_type, $b_type, $b_type, $b_type, tensor<f64>, tensor<f64>, tensor<f64>) " *
                  "-> (i64, $b_type, $b_type, $b_type, $b_type, tensor<f64>, tensor<f64>, tensor<f64>) {")
    em.indent += 2
    # BEFORE: convergence via <r, r> / <r0, r0> < tol², AND k < max_iter.
    rr_ssa = _mlir_emit_dot!(em, "%r", "%r", Nb)
    _ml_line!(em, "%true_bcg = arith.constant true")
    _ml_line!(em, "%rr_over_bb = arith.divf $rr_ssa, $b_norm2_ssa : f64")
    _ml_line!(em, "%conv_rel_bcg = arith.cmpf olt, %rr_over_bb, $tol2_ssa : f64")
    _ml_line!(em, "%rr_zero_bcg = arith.cmpf oeq, $rr_ssa, %c0_f64 : f64")
    _ml_line!(em, "%converged_bcg = arith.ori %conv_rel_bcg, %rr_zero_bcg : i1")
    _ml_line!(em, "%not_converged_bcg = arith.xori %converged_bcg, %true_bcg : i1")
    _ml_line!(em, "%k_lt_max_bcg = arith.cmpi slt, %k, $max_iter_ssa : i64")
    _ml_line!(em, "%cont_bcg = arith.andi %not_converged_bcg, %k_lt_max_bcg : i1")
    _ml_line!(em, "scf.condition(%cont_bcg) %k, %x, %r, %p, %v, %rho_prev, %alpha_it, %omega_it : " *
                  "i64, $b_type, $b_type, $b_type, $b_type, tensor<f64>, tensor<f64>, tensor<f64>")
    em.indent -= 2
    _ml_line!(em, "} do {")
    em.indent += 2
    _ml_line!(em, "^bb0(%k: i64, %x: $b_type, %r: $b_type, %p: $b_type, %v: $b_type, " *
                  "%rho_prev: tensor<f64>, %alpha_it: tensor<f64>, %omega_it: tensor<f64>):")
    em.indent += 2

    # ρ, α, ω stay as rank-0 tensors for the whole body: extracting them
    # would cost a device→host round trip each, and only the `scf.condition`
    # above genuinely needs a host value.
    one_t = _mlir_fresh_ssa_local(em)
    one_e = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "%c1_f64_bcg = arith.constant 1.0 : f64")
    _ml_line!(em, "$one_e = tensor.empty() : tensor<f64>")
    _ml_line!(em, "$one_t = linalg.fill ins(%c1_f64_bcg : f64) outs($one_e : tensor<f64>) -> tensor<f64>")

    # ρ = <r_hat, r>. r_hat is a loop-invariant capture (see note above).
    rho_t = _mlir_emit_dot_t!(em, rhat_ssa, "%r", Nb)

    # β = (ρ / ρ_prev) · (α / ω).
    rho_over_rhop_t   = _mlir_t0_binop!(em, "arith.divf", rho_t, "%rho_prev")
    alpha_over_omega_t = _mlir_t0_binop!(em, "arith.divf", "%alpha_it", "%omega_it")
    beta_t = _mlir_t0_binop!(em, "arith.mulf", rho_over_rhop_t, alpha_over_omega_t)

    # p_new = r + β·(p − ω·v)  = axpby(1, r, β, axpby(1, p, −ω, v))
    neg_omega_t = _mlir_t0_neg!(em, "%omega_it")
    p_minus_omega_v = _mlir_emit_axpby_t!(em, one_t, "%p", neg_omega_t, "%v", Nb)
    p_new = _mlir_emit_axpby_t!(em, one_t, "%r", beta_t, p_minus_omega_v, Nb)

    # p̂ = M⁻¹ p. v_new = mask(K · p̂).
    p_hat = _mlir_emit_precondition_apply!(em, p_new, diag_ssa, Nb)
    Kp_hat = _mlir_emit_matvec_from_handle!(em, p_hat, handle)
    v_new  = _mlir_emit_apply_dirichlet_mask!(em, Kp_hat, b_type, dsets)

    # α_new = ρ / <r_hat, v_new>.
    rhat_v_t = _mlir_emit_dot_t!(em, rhat_ssa, v_new, Nb)
    alpha_new_t = _mlir_t0_binop!(em, "arith.divf", rho_t, rhat_v_t)

    # s = r − α·v_new.
    neg_alpha_t = _mlir_t0_neg!(em, alpha_new_t)
    s_ssa = _mlir_emit_axpby_t!(em, one_t, "%r", neg_alpha_t, v_new, Nb)

    # ŝ = M⁻¹ s. t = mask(K · ŝ).
    s_hat = _mlir_emit_precondition_apply!(em, s_ssa, diag_ssa, Nb)
    Ks_hat = _mlir_emit_matvec_from_handle!(em, s_hat, handle)
    t_ssa  = _mlir_emit_apply_dirichlet_mask!(em, Ks_hat, b_type, dsets)

    # ω_new = <t, s> / <t, t>.
    ts_t = _mlir_emit_dot_t!(em, t_ssa, s_ssa, Nb)
    tt_t = _mlir_emit_dot_t!(em, t_ssa, t_ssa, Nb)
    omega_new_t = _mlir_t0_binop!(em, "arith.divf", ts_t, tt_t)

    # x_new = x + α·p̂ + ω·ŝ (two axpbys).
    x_tmp = _mlir_emit_axpby_t!(em, one_t, "%x", alpha_new_t, p_hat, Nb)
    x_new = _mlir_emit_axpby_t!(em, one_t, x_tmp, omega_new_t, s_hat, Nb)

    # r_new = s − ω·t.
    neg_omega_new_t = _mlir_t0_neg!(em, omega_new_t)
    r_new = _mlir_emit_axpby_t!(em, one_t, s_ssa, neg_omega_new_t, t_ssa, Nb)

    k_new = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "%c1_i64_bcg = arith.constant 1 : i64")
    _ml_line!(em, "$k_new = arith.addi %k, %c1_i64_bcg : i64")

    alpha_t = alpha_new_t
    omega_t = omega_new_t
    _ml_line!(em, "scf.yield $k_new, $x_new, $r_new, $p_new, $v_new, $rho_t, $alpha_t, $omega_t : " *
                  "i64, $b_type, $b_type, $b_type, $b_type, tensor<f64>, tensor<f64>, tensor<f64>")
    em.indent -= 2
    em.indent -= 2
    _ml_line!(em, "}")
    _ml_line!(em, "")

    x_out = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$x_out = tensor.cast $(results)#1 : $b_type to $b_type")
    r_f  = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$r_f = tensor.cast $(results)#2 : $b_type to $b_type")
    rr_f  = _mlir_emit_dot_t!(em, r_f, r_f, Nb)
    rr0_t = _mlir_emit_dot_t!(em, r0_ssa, r0_ssa, Nb)
    return x_out, "$(results)#0", _mlir_emit_relres_t!(em, rr_f, rr0_t)
end

# Preconditioned BiCGSTAB(ℓ) (Sleijpen & Fokkema 1993, their Algorithm 3.1),
# the same algorithm as the Julia backend's `__finch_bicgstabl`. BiCGSTAB's ω
# step is a degree-1 real polynomial: on eigenvalues near the imaginary axis —
# a Jacobi-preconditioned coupled group such as Cahn–Hilliard — ω → 0 and it
# breaks down. BiCGSTAB(ℓ) minimises the residual over a degree-ℓ polynomial.
#
# Right-preconditioned: the Krylov space is that of Â = mask(K·M⁻¹), and x
# takes the M⁻¹ image of each update. The R and U vectors are zero on
# Dirichlet DOFs, so x keeps the preloaded values.
#
#   r = mask(b − K·x0), r̃ = r (fixed shadow), x = x0, u = 0, ρ0 = ω = 1, α = 0
#   per cycle (ℓ iterations; the residual is tested between cycles):
#     ρ0 = −ω·ρ0;  R₀ = r, U₀ = u
#     for j = 0 … ℓ−1                                           (BiCG part)
#       ρ1 = ⟨R_j, r̃⟩;  β = α·ρ1/ρ0;  ρ0 = ρ1
#       U_i = R_i − β·U_i  (i ≤ j);    U_{j+1} = Â·U_j
#       α = ρ0 / ⟨U_{j+1}, r̃⟩
#       R_i = R_i − α·U_{i+1}  (i ≤ j); R_{j+1} = Â·R_j
#       x = x + α·M⁻¹U₀
#     for j = 1 … ℓ                                  (MR part, modified G–S)
#       τ_ij = ⟨R_j, R_i⟩/σ_i, R_j = R_j − τ_ij·R_i  (i < j)
#       σ_j = ⟨R_j, R_j⟩;  γ'_j = ⟨R₀, R_j⟩/σ_j
#     γ_ℓ = γ'_ℓ;  γ_j = γ'_j − Σ_{i>j} τ_ji·γ_i;  γ''_j = γ_{j+1} + Σ_{j<i<ℓ} τ_ji·γ_{i+1}
#     ω = γ_ℓ;  x += M⁻¹(γ₁·R₀ + Σ_{j<ℓ} γ''_j·R_j)
#     r = R₀ − Σ γ'_j·R_j;  u = U₀ − Σ γ_j·U_j
#
# The ℓ steps are unrolled at emission (ℓ is static), so the solve is one
# scf.while like BiCGSTAB's, carrying (k, x, r, u, ρ0, α, ω), and built from
# BiCGSTAB's pieces: dots, rank-0 maps and vector updates. The dots are not
# barriered, as in BiCGSTAB: a barrier on each (as CG has, landmine 12) makes
# iree-compile fail "to solve for timepoint coverage" from ℓ = 4. (Solving the
# normal equations G γ = c instead needs every Gram entry in one dispatch: past
# CUDA's 16 buffers when separate, and packing them into one tensor made
# iree-compile segfault in its stream affinity analysis, at random.)
#
# Iterations count BiCG steps (two products each, as for BiCGSTAB). The loop
# runs while unconverged, finite and k ≤ max_iter; on exit it reports
# min(k, max_iter) when converged and at least max_iter + 1 when not, so
# `k > max_iter` stays the failure test (`_mlir_status_linear!`).
function _mlir_emit_bicgstabl!(em::_MlirEmitter,
                               b_global_ssa::AbstractString,
                               handle::_MlirOpHandle;
                               x0_ssa::Union{Nothing,AbstractString} = nothing)
    (; tol, max_iter, ell) = handle.shape.config
    D  = handle.shape.components
    Nb = D * em.nnodes
    dsets = handle.dirichlet_sets
    diag_ssa = handle.precond === :jacobi ? handle.jacobi_diag_ssa : nothing
    b_type = "tensor<$Nb x f64>"
    t0 = "tensor<f64>"

    _mlir_heading!(em, "BiCGSTAB($ell) solver",
                   "preconditioner=$(diag_ssa === nothing ? "none" : "Jacobi"); tol=$tol; " *
                   "max_iter=$max_iter; Nb=$Nb; " *
                   (x0_ssa === nothing ? "x0=zeros" : "x0=$x0_ssa (dirichlet-preloaded)"))

    one_f  = _mlir_const_f64!(em, 1.0)
    zero_f = _mlir_const_f64!(em, 0.0)
    dot(a, b) = _mlir_emit_dot_t!(em, a, b, Nb)
    # Â·v = mask(K · M⁻¹v)
    op(v) = _mlir_emit_apply_dirichlet_mask!(em,
                _mlir_emit_matvec_from_handle!(em,
                    _mlir_emit_precondition_apply!(em, v, diag_ssa, Nb), handle),
                b_type, dsets)

    # r0 = mask(b − K·x0); r̃ is a real copy (never alias two loop slots — the
    # BiCGSTAB note), captured by the loop rather than carried.
    r0 = b_global_ssa
    if x0_ssa !== nothing
        Kx0 = _mlir_emit_matvec_from_handle!(em, x0_ssa, handle)
        r0 = _mlir_emit_axpby!(em, one_f, b_global_ssa, _mlir_const_f64!(em, -1.0), Kx0, Nb)
    end
    r0 = _mlir_emit_apply_dirichlet_mask!(em, r0, b_type, dsets)
    rt = _mlir_emit_axpby!(em, one_f, r0, zero_f, r0, Nb)
    rr0 = _mlir_emit_dot!(em, r0, r0, Nb)

    # Carries: each vector through its own barrier (landmine 25), each scalar
    # its own rank-0 tensor. x starts at x0 (zeros if none); the zero u is
    # (t·0)·r̃, never a compile-time constant: a zero fill is merged with the
    # x0 fill, and the Dirichlet preload's in-place scatter then writes x0
    # into u (landmine 20).
    zrt = _mlir_op!(em, "arith.mulf %t_scalar, $zero_f : f64")
    x_init = x0_ssa === nothing ? _mlir_emit_axpby!(em, zrt, r0, zrt, r0, Nb) : x0_ssa
    x_in, r_in, u_in = (_mlir_scatter_ins_barrier!(em, v, b_type) for v in
                        (x_init, r0, _mlir_emit_axpby!(em, zrt, rt, zrt, rt, Nb)))
    rho0_0, alpha_0, omega_0 = (_mlir_scalar_to_t0!(em, v) for v in (one_f, zero_f, one_f))
    tol2  = _mlir_const_f64!(em, tol^2)
    kmax  = _mlir_const_i64!(em, max_iter)
    kfail = _mlir_const_i64!(em, max_iter + 1)
    kell  = _mlir_const_i64!(em, ell)
    tys   = "i64, $b_type, $b_type, $b_type, $t0, $t0, $t0"

    res = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$res:7 = scf.while (%bl_k = $(_mlir_const_i64!(em, 0)), %bl_x = $x_in, %bl_r = $r_in, " *
                  "%bl_u = $u_in, %bl_rho0 = $rho0_0, %bl_alpha = $alpha_0, %bl_omega = $omega_0)")
    _ml_line!(em, "  : ($tys) -> ($tys) {")
    em.indent += 2
    # BEFORE: continue while unconverged, finite and k ≤ max_iter; report the
    # iteration count as described above.
    rr = _mlir_emit_dot!(em, "%bl_r", "%bl_r", Nb)
    q    = _mlir_op!(em, "arith.divf $rr, $rr0 : f64")
    conv = _mlir_op!(em, "arith.ori " * _mlir_op!(em, "arith.cmpf olt, $q, $tol2 : f64") * ", " *
                         _mlir_op!(em, "arith.cmpf oeq, $rr, %c0_f64 : f64") * " : i1")
    stop = _mlir_op!(em, "arith.ori " * _mlir_op!(em, "arith.ori $conv, " *
                         _mlir_op!(em, "arith.cmpf uno, $rr, $rr : f64") * " : i1") * ", " *
                         _mlir_op!(em, "arith.cmpi sgt, %bl_k, $kmax : i64") * " : i1")
    k_end = _mlir_op!(em, "arith.select $conv, " * _mlir_op!(em, "arith.minsi %bl_k, $kmax : i64") *
                          ", " * _mlir_op!(em, "arith.maxsi %bl_k, $kfail : i64") * " : i64")
    k_out = _mlir_op!(em, "arith.select $stop, $k_end, %bl_k : i64")
    cont  = _mlir_op!(em, "arith.xori $stop, " * _mlir_op!(em, "arith.constant true") * " : i1")
    _ml_line!(em, "scf.condition($cont) $k_out, %bl_x, %bl_r, %bl_u, %bl_rho0, %bl_alpha, %bl_omega : $tys")
    em.indent -= 2
    _ml_line!(em, "} do {")
    em.indent += 2
    _ml_line!(em, "^bb0(%bl_k: i64, %bl_x: $b_type, %bl_r: $b_type, %bl_u: $b_type, " *
                  "%bl_rho0: $t0, %bl_alpha: $t0, %bl_omega: $t0):")
    em.indent += 2

    # ρ0 = −ω·ρ0
    rho0 = _mlir_t0_map!(em, ["%bl_omega", "%bl_rho0"], a -> [
        "%bw = arith.mulf $(a[1]), $(a[2]) : f64", "%bn = arith.negf %bw : f64",
        "linalg.yield %bn : f64"])
    alpha = "%bl_alpha"
    R = Vector{String}(undef, ell + 1); U = Vector{String}(undef, ell + 1)
    R[1], U[1] = "%bl_r", "%bl_u"
    x = "%bl_x"
    Minv(v) = _mlir_emit_precondition_apply!(em, v, diag_ssa, Nb)
    for j in 1:ell                      # BiCG part; R[j] is R_{j-1}
        rho1 = dot(R[j], rt)
        beta = _mlir_t0_map!(em, [alpha, rho1, rho0], a -> [
            "%bm = arith.mulf $(a[1]), $(a[2]) : f64", "%bd = arith.divf %bm, $(a[3]) : f64",
            "linalg.yield %bd : f64"])
        rho0 = rho1
        for i in 1:j
            U[i] = _mlir_emit_update_t!(em, R[i], "arith.subf", [(beta, U[i])], Nb)
        end
        U[j+1] = op(U[j])
        alpha = _mlir_t0_binop!(em, "arith.divf", rho0, dot(U[j+1], rt))
        for i in 1:j
            R[i] = _mlir_emit_update_t!(em, R[i], "arith.subf", [(alpha, U[i+1])], Nb)
        end
        R[j+1] = op(R[j])
        x = _mlir_emit_update_t!(em, x, "arith.addf", [(alpha, Minv(U[1]))], Nb)
    end

    # MR part: R₁ … R_ℓ orthogonalised by modified Gram–Schmidt, then γ, γ', γ''
    # by short recurrences. γ and γ'' are barriered: each feeds several
    # updates, and IREE would otherwise fuse the scalar chain into dispatches
    # past CUDA's 16-buffer limit.
    bar(v) = _mlir_scatter_ins_barrier!(em, v, t0)
    tau = Dict{Tuple{Int,Int},String}(); sigma = Vector{String}(undef, ell)
    gp  = Vector{String}(undef, ell)                       # γ'
    for j in 1:ell
        for i in 1:j-1
            tau[(i, j)] = _mlir_t0_binop!(em, "arith.divf", dot(R[j+1], R[i+1]), sigma[i])
            R[j+1] = _mlir_emit_update_t!(em, R[j+1], "arith.subf", [(tau[(i, j)], R[i+1])], Nb)
        end
        sigma[j] = dot(R[j+1], R[j+1])
        gp[j] = _mlir_t0_binop!(em, "arith.divf", dot(R[1], R[j+1]), sigma[j])
    end
    g = Vector{String}(undef, ell)                         # γ
    g[ell] = bar(gp[ell])
    for j in ell-1:-1:1
        g[j] = bar(_mlir_t0_dotsum!(em, gp[j], "arith.subf", [(tau[(j, i)], g[i]) for i in j+1:ell]))
    end
    gpp = [bar(_mlir_t0_dotsum!(em, g[j+1], "arith.addf", [(tau[(j, i)], g[i+1]) for i in j+1:ell-1]))
           for j in 1:ell-1]                               # γ''
    w = _mlir_emit_update_t!(em, nothing, "arith.addf",
                             [(g[1], R[1]); [(gpp[j], R[j+1]) for j in 1:ell-1]], Nb)
    x = _mlir_emit_axpby!(em, one_f, x, one_f, Minv(w), Nb)
    r_new = _mlir_emit_update_t!(em, R[1], "arith.subf", [(gp[j], R[j+1]) for j in 1:ell], Nb)
    u_new = _mlir_emit_update_t!(em, U[1], "arith.subf", [(g[j], U[j+1]) for j in 1:ell], Nb)
    k_new = _mlir_op!(em, "arith.addi %bl_k, $kell : i64")
    _ml_line!(em, "scf.yield $k_new, $x, $r_new, $u_new, $rho0, $alpha, $(g[ell]) : $tys")
    em.indent -= 4
    _ml_line!(em, "}")
    _ml_line!(em, "")

    x = _mlir_op!(em, "tensor.cast $res#1 : $b_type to $b_type")
    r_f = _mlir_op!(em, "tensor.cast $res#2 : $b_type to $b_type")
    rel = _mlir_emit_relres_t!(em, _mlir_emit_dot_t!(em, r_f, r_f, Nb), _mlir_emit_dot_t!(em, r0, r0, Nb))
    return x, "$res#0", rel
end

# The emitted Krylov loop of each MLIR linear method, and its display name.
const _MLIR_KRYLOV = Dict(:cg => _mlir_emit_cg!, :bicgstab => _mlir_emit_bicgstab!,
                          :bicgstabl => _mlir_emit_bicgstabl!)
_krylov_name(cfg::LinearConfig) =
    cfg.method === :cg ? "CG" : cfg.method === :bicgstab ? "BiCGSTAB" : "BiCGSTAB($(cfg.ell))"

# ── Operator-verb MLIR handlers ─────────────────────────────────────────
#
# See docs/specs/15_operator_verbs.md. Each verb is a walker-dispatch case
# that emits its portion of the matrix-free precompute + CG/BiCGSTAB
# pipeline. Handles are registered in `em.op_handles[handle_sym]` and
# looked up by subsequent MatVec / Solve verbs.

# IRAssembleOperator: emit the precompute stage — gather maps,
# per-Robin-bid face gather maps, Dirichlet indices+values, Jacobi
# diagonal — and register a `_MlirOpHandle` so downstream MatVec /
# Solve verbs can look it up.
#
# Supports arbitrary `A = α_M · M + β_K · K` combinations. Zero α or β
# skips the corresponding contribution; unit α or β skips the scale.
# Multi-handle kernels (time-stepping: `:A_op` for solve + `:M_matvec_op` for
# matvec) each build an independent handle with its own precompute
# SSAs — no cross-handle sharing / clobbering.
function _mlir_emit_assemble_operator(em::_MlirEmitter, node::IRAssembleOperator)
    shape = node.shape
    D     = shape.components
    cfg   = shape.config
    _mlir_emit_ir_comment(em, "IRAssembleOperator $(node.handle) — " *
                              "method=$(cfg.method) precond=$(cfg.preconditioner)")

    # The method and preconditioner were checked when the entry was built
    # (`entry_solvers`, `linear_solver`).
    precond = cfg.preconditioner

    # Gather maps are precomputed kernel inputs (grid/build.jl +
    # output/export_data.jl) — registered by _mlir_register_inputs!.
    gm_vol_ssa = em.tensors[:gather_map_vol].ssa_name
    face_gm_ssas = Tuple{Int,String}[]
    for (bid, _) in shape.K_face_tensors
        push!(face_gm_ssas,
              (bid, em.tensors[Symbol("gather_map_face_bid_", bid)].ssa_name))
    end

    # Per-BC Dirichlet (indices, values) sets, if any. Registered
    # globally under `:dirichlet_indices_bc_<i>` / `:dirichlet_values_bc_<i>`;
    # only the FIRST handle with a non-empty dirichlet_bcs emits — later
    # handles sharing the same BC list rebuild their set vector from the
    # registrations. Handles with empty dirichlet_bcs (e.g. an M matvec
    # op inside implicit Euler) get an empty vector.
    #
    # Handles share the index sets (one per condition) and carry their own
    # values buffers (a Runge–Kutta stage's are at its stage time).
    dirichlet_sets = _MlirDirichletSet[]
    if !isempty(shape.dirichlet_bcs)
        first_key = Symbol("dirichlet_indices_bc_", shape.dirichlet_bcs[1][1])
        if haskey(em.tensors, first_key)
            dirichlet_sets = _mlir_rebuild_handle_dirichlet_sets(em, shape)
        else
            dirichlet_sets = _mlir_emit_dirichlet_sets!(em, shape)
        end
    end

    # Per-handle Jacobi diagonal (α·diag(M) + β·diag(K) + face K diags).
    diag_ssa = ""
    if precond === :jacobi
        diag_ssa = _mlir_emit_jacobi_diag_from_handle!(em, shape, gm_vol_ssa, face_gm_ssas)
    end

    em.op_handles[node.handle] = _MlirOpHandle(shape, gm_vol_ssa, face_gm_ssas,
                                                dirichlet_sets,
                                                diag_ssa, precond)
end

# IRAssembleRHS: assemble b_global = element source + face source.
function _mlir_emit_assemble_rhs(em::_MlirEmitter, node::IRAssembleRHS)
    shape = node.shape
    D     = shape.components
    _mlir_emit_ir_comment(em, "IRAssembleRHS $(node.b_out)")

    b_ssa = _mlir_emit_assemble_b_global!(em, D)
    for (bid, be_face_sym) in shape.b_face_tensors
        b_ssa = _mlir_emit_scatter_add_face!(em, bid, be_face_sym, b_ssa)
    end
    # Re-register under the requested output name.
    em.tensors[node.b_out] = _MlirTensor(b_ssa, [D * em.nnodes], "f64")
end

# IRMatVecOperator: y = handle · x (α·M + β·K), Dirichlet-masked output.
function _mlir_emit_matvec_operator(em::_MlirEmitter, node::IRMatVecOperator)
    handle = em.op_handles[node.handle]
    D      = handle.shape.components
    Nb     = D * em.nnodes
    b_type = "tensor<$Nb x f64>"
    _mlir_emit_ir_comment(em, "IRMatVecOperator $(node.y_out) = $(node.handle) · $(node.x_in)")

    x_t = em.tensors[node.x_in]
    y_raw = _mlir_emit_matvec_from_handle!(em, x_t.ssa_name, handle)
    y_ssa = _mlir_emit_apply_dirichlet_mask!(em, y_raw, b_type,
                                              handle.dirichlet_sets)
    em.tensors[node.y_out] = _MlirTensor(y_ssa, [Nb], "f64")
end

# IRSolveOperator: run the configured solver (CG or BiCGSTAB) with the
# operator handle's Dirichlet + preconditioner state.
# IRSolveOperator lowers to a `func.call` of the emitted solver
# callable `@<fname>_solve_<handle>` — a module-level function holding
# the x0 Dirichlet preload + CG/BiCGSTAB loop. The time stepper calls
# it per step; a future Newton loop is just another caller. The
# callable itself is emitted after the kernel functions (see
# `_mlir_emit_solver_callables!`); this site records what it needs.
function _mlir_emit_solve_operator(em::_MlirEmitter, node::IRSolveOperator)
    handle = em.op_handles[node.handle]
    D      = handle.shape.components
    Nb     = D * em.nnodes
    b_type = "tensor<$Nb x f64>"

    _mlir_emit_ir_comment(em, "IRSolveOperator $(node.x_out) = $(node.handle)⁻¹ · $(node.b_in) (via @solve callable)")

    slot_names = _mlir_handle_slot_names(node.handle, handle)
    diag_sym   = Symbol("jacobi_diag_", node.handle)
    arg_ssas  = String[]
    arg_types = String[]
    for name in slot_names
        if name === diag_sym && !haskey(em.tensors, name)
            push!(arg_ssas, handle.jacobi_diag_ssa)
            push!(arg_types, b_type)
        else
            t = em.tensors[name]
            push!(arg_ssas, t.ssa_name)
            push!(arg_types, _mlir_tensor_type_str(t))
        end
    end
    push!(arg_ssas, em.tensors[node.b_in].ssa_name)
    push!(arg_types, b_type)
    # Live time — the callable evaluates time-dependent Dirichlet values
    # at this t (constant BCs ignore it).
    push!(arg_ssas, "%t_scalar")
    push!(arg_types, "f64")

    # Record the callable request (deduped by handle) for emission
    # after the kernels.
    pending = em.solver_callables
    if !any(sc -> sc.handle === node.handle, pending)
        push!(pending, (homogeneous = false,
                        handle    = node.handle,
                        snap      = _MlirTsHandleSnapshot(
                            node.handle, handle.shape,
                            [bid for (bid, _) in handle.gather_map_face_bid_ssas],
                            handle.gather_map_vol_ssa != "",
                            _set_key.(handle.dirichlet_sets),
                            handle.jacobi_diag_ssa != "",
                            handle.precond),
                        slot_names = slot_names,
                        arg_types  = copy(arg_types),
                        Nb         = Nb))
    end

    fname = "$(em.func_name)_solve_$(node.handle)"
    res = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$res:3 = func.call @$fname($(join(arg_ssas, ", "))) : " *
                  "($(join(arg_types, ", "))) -> ($b_type, i32, tensor<f64>)")
    x_ssa = "$res#0"
    _mlir_status_linear!(em, "$res#1", handle.shape.config.max_iter)
    em.tensors[node.x_out] = _MlirTensor(x_ssa, [Nb], "f64")
end

# ── Solver outcomes ────────────────────────────────────────────────────────
# A kernel that solves returns two status vectors after its outputs — two
# because the host VM cannot convert i32↔f64; the f64 one is device-packed:
#   tensor<3 x i32>: [lin_fail, lin_iters, nl_iters]
#   tensor<4 x f64>: [nl_status, nl_r0, nl_r, nl_kfail]
# nl_status: 0 no Newton, 1 converged, 2 max_iter, 3 line search failed,
# 4 diverged, 5 non-finite initial residual. The driver checks them per call.
const _MLIR_STATUS_I = (:lin_fail, :lin_iters, :nl_iters)
const _MLIR_STATUS_F = (:nl_status, :nl_r0, :nl_r, :nl_kfail)
const _MLIR_STATUS_TYPES = ("tensor<$(length(_MLIR_STATUS_I)) x i32>",
                            "tensor<$(length(_MLIR_STATUS_F)) x f64>")

# Entries: i32 as host scalars, f64 as device rank-0 tensors.
function _mlir_status_init!(em::_MlirEmitter)
    isempty(em.status) || return
    zi = _mlir_const_i32!(em, 0)
    zf = _mlir_scalar_to_t0!(em, _mlir_const_f64!(em, 0.0))
    for k in _MLIR_STATUS_I; em.status[k] = zi; end
    for k in _MLIR_STATUS_F; em.status[k] = zf; end
end

# Fold one top-level linear solve into the kernel status, from its host
# iteration count alone. Any device use of a value derived from the Krylov
# loop's results after the loop can make IREE pack the loop carry at varying
# offsets (landmine 12) and fail at runtime with OUT_OF_RANGE; with nothing
# reading it, the callable's relres is dead code here. (Newton's δ-solves
# use it on the device, inside the Newton loop.)
function _mlir_status_linear!(em::_MlirEmitter, it::AbstractString, max_iter::Int)
    _mlir_status_init!(em)
    st = em.status
    f  = _mlir_op!(em, "arith.cmpi sgt, $it, $(_mlir_const_i32!(em, max_iter)) : i32")
    fi = _mlir_op!(em, "arith.extui $f : i1 to i32")
    st[:lin_fail]  = _mlir_op!(em, "arith.addi $(st[:lin_fail]), $fi : i32")
    st[:lin_iters] = _mlir_op!(em, "arith.maxsi $(st[:lin_iters]), $it : i32")
end

# Pack the status vectors; `nothing` when the kernel did no solve.
function _mlir_emit_status!(em::_MlirEmitter)
    isempty(em.status) && return nothing
    ti, tf = _MLIR_STATUS_TYPES
    si = _mlir_op!(em, "tensor.from_elements " *
                   join((em.status[k] for k in _MLIR_STATUS_I), ", ") * " : $ti")
    ins = [em.status[k] for k in _MLIR_STATUS_F]
    n = length(ins)
    e = _mlir_op!(em, "tensor.empty() : $tf")
    sf = _mlir_fresh_ssa_local(em)
    maps = join([fill("affine_map<(d0) -> ()>", n); "affine_map<(d0) -> (d0)>"], ", ")
    _ml_line!(em, "$sf = linalg.generic {indexing_maps = [$maps], iterator_types = [\"parallel\"]}")
    _ml_line!(em, "    ins($(join(ins, ", ")) : $(join(fill("tensor<f64>", n), ", ")))")
    _ml_line!(em, "    outs($e : $tf) {")
    _ml_line!(em, "  ^bb0(" * join(("%s$i: f64" for i in 0:n-1), ", ") * ", %so: f64):")
    _ml_line!(em, "    %si = linalg.index 0 : index")
    acc = "%s$(n-1)"
    for i in n-2:-1:0
        _ml_line!(em, "    %sc$i = arith.constant $i : index")
        _ml_line!(em, "    %se$i = arith.cmpi eq, %si, %sc$i : index")
        _ml_line!(em, "    %sv$i = arith.select %se$i, %s$i, $acc : f64")
        acc = "%sv$i"
    end
    _ml_line!(em, "    linalg.yield $acc : f64")
    _ml_line!(em, "} -> $tf")
    return (si, sf)
end

# Emit `%x = <rhs>` with a fresh SSA name and return it. Arguments built by
# nested calls (e.g. a constant) are emitted first, during interpolation.
function _mlir_op!(em::_MlirEmitter, rhs::AbstractString)
    x = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$x = $rhs")
    return x
end
_mlir_const_f64!(em::_MlirEmitter, v) =
    _mlir_op!(em, "arith.constant $(_mlir_float_literal(Float64(v))) : f64")
_mlir_const_i32!(em::_MlirEmitter, v::Integer) = _mlir_op!(em, "arith.constant $v : i32")

# Loop counters are i64. An i32 carried beside i64 values on a loop's branch can
# be overwritten: the VM orders a branch's moves without seeing that an i32
# register overlaps an i64 pair. The counter then never advances, so max_iter
# stops working (landmine 26). Counts become i32 where they leave the loop.
_mlir_const_i64!(em::_MlirEmitter, v::Integer) = _mlir_op!(em, "arith.constant $v : i64")

# IRNonlinearSolve — the whole Newton loop, in-kernel; same algorithm as the
# Julia lowering: J, δ-solve, Armijo line search (inner scf.while). The loop
# shape follows the IREE rules in docs/specs/16_nonlinear.md: loop state is
# device rank-0 tensors, extracted only in scf.condition; every iter_arg has
# its own init and every after-arg is read; invariants are captured as
# distinct copies; rank-0 values entering a loop are barriered.
function _mlir_emit_nonlinear_solve(em::_MlirEmitter, node::IRNonlinearSolve)
    cfg = node.config
    cfg.jacobian_every == 1 ||
        error("MLIRTarget: quasi-Newton (jacobian_every > 1) is not supported " *
              "on the MLIR backend — use jacobian_every = 1, or the Julia backend")
    Nb = em.components * em.nnodes
    b_type = "tensor<$Nb x f64>"
    _mlir_emit_ir_comment(em, "IRNonlinearSolve $(node.x_out) — Newton, " *
        "rtol=$(cfg.rtol) atol=$(cfg.atol) stol=$(cfg.stol) " *
        "max_iter=$(cfg.max_iter) linesearch=$(cfg.linesearch)")

    sets = if em.solve_shape !== nothing && !isempty(em.solve_shape.dirichlet_bcs)
        haskey(em.tensors, Symbol("dirichlet_indices_bc_",
                                  em.solve_shape.dirichlet_bcs[1][1])) ?
            _mlir_rebuild_handle_dirichlet_sets(em, em.solve_shape) :
            _mlir_emit_dirichlet_sets!(em, em.solve_shape)
    else
        _MlirDirichletSet[]
    end
    for ds in sets
        ds.val_ssa == "" &&
            error("MLIR Newton: Dirichlet values of BC $(ds.bc_index) are not produced before the solve")
    end

    f64c(v) = _mlir_const_f64!(em, v)
    i64c(v) = _mlir_const_i64!(em, v)
    t0(v)   = _mlir_scalar_to_t0!(em, f64c(v))
    # Every rank-0 value entering a loop (init or yield) is barriered.
    bar(x)  = _mlir_scatter_ins_barrier!(em, x, "tensor<f64>")
    one_f = f64c(1.0); zero_f = f64c(0.0)
    lin_tol = _mlir_nl_lin_tol(em, node)
    fl(v) = _mlir_float_literal(Float64(v))

    # Guess: prior iterate or declared IC (else zeros), as x0 + (t·0)·x0 so it
    # is never a compile-time constant — IREE merges a constant with the
    # δ-solve's x0 fill and the Dirichlet scatter clobbers it.
    zrt    = _mlir_op!(em, "arith.mulf %t_scalar, $zero_f : f64")
    x0_src = em.tensors[node.x0].ssa_name
    x0_local = _mlir_emit_axpby!(em, one_f, x0_src, zrt, x0_src, Nb)
    u0 = isempty(sets) ? x0_local :
        _mlir_emit_apply_dirichlet_values!(em, x0_local, b_type, sets)

    R0, rr0_t = _mlir_nl_residual!(em, node, u0, sets, b_type, Nb)
    rr0  = _mlir_t0_to_scalar!(em, rr0_t)
    r0   = _mlir_op!(em, "math.sqrt $rr0 : f64")
    thrm = _mlir_op!(em, "arith.maximumf $(_mlir_op!(em, "arith.mulf $(f64c(cfg.rtol)), $r0 : f64")), $(f64c(cfg.atol)) : f64")
    thr2 = _mlir_op!(em, "arith.mulf $thrm, $thrm : f64")
    code0 = bar(_mlir_t0_map!(em, [rr0_t], a -> [
        "%mi = arith.constant $(fl(Inf)) : f64",
        "%mf = arith.cmpf olt, $(a[1]), %mi : f64",
        "%mz = arith.constant 0.0 : f64", "%mfive = arith.constant 5.0 : f64",
        "%mr = arith.select %mf, %mz, %mfive : f64", "linalg.yield %mr : f64"]))
    k0 = i64c(0); kmax = i64c(cfg.max_iter); kf0 = bar(t0(0.0))

    W  = _mlir_fresh_ssa_local(em)
    ty = "i64, $b_type, $b_type, tensor<f64>, tensor<f64>, tensor<f64>"
    _ml_line!(em, "$W:6 = scf.while (%nl_k = $k0, %nl_u = $u0, %nl_R = $R0, " *
                  "%nl_rr = $rr0_t, %nl_st = $code0, %nl_kf = $kf0) : ($ty) -> ($ty) {")
    em.indent += 2
    _ml_line!(em, "%nl_rr_s = tensor.extract %nl_rr[] : tensor<f64>")
    _ml_line!(em, "%nl_st_s = tensor.extract %nl_st[] : tensor<f64>")
    _ml_line!(em, "%nl_big = arith.cmpf ugt, %nl_rr_s, $thr2 : f64")
    _ml_line!(em, "%nl_klt = arith.cmpi slt, %nl_k, $kmax : i64")
    _ml_line!(em, "%nl_ok = arith.cmpf oeq, %nl_st_s, $zero_f : f64")
    _ml_line!(em, "%nl_c1 = arith.andi %nl_big, %nl_klt : i1")
    _ml_line!(em, "%nl_cont = arith.andi %nl_c1, %nl_ok : i1")
    _ml_line!(em, "scf.condition(%nl_cont) %nl_k, %nl_u, %nl_R, %nl_rr, %nl_st, %nl_kf : $ty")
    em.indent -= 2
    _ml_line!(em, "} do {")
    em.indent += 2
    _ml_line!(em, "^bb0(%nl_k: i64, %nl_u: $b_type, %nl_R: $b_type, %nl_rr: tensor<f64>, " *
                  "%nl_st: tensor<f64>, %nl_kf: tensor<f64>):")
    em.indent += 2

    # Jacobian at the current iterate, then the homogeneous δ-solve.
    _mlir_register_tensor!(em, :u_iter, "%nl_u", [Nb], "f64")
    _mlir_walk_kernel_body(em, node.jac_body)
    delta, _, rel_t = _mlir_nl_delta_solve!(em, node, "%nl_R", b_type, Nb)
    kf1 = bar(_mlir_t0_map!(em, ["%nl_kf", rel_t], a -> [
        "%mt = arith.constant $(fl(lin_tol)) : f64",
        "%mf = arith.cmpf uge, $(a[2]), %mt : f64",
        "%mone = arith.constant 1.0 : f64", "%mz = arith.constant 0.0 : f64",
        "%ma = arith.select %mf, %mone, %mz : f64",
        "%mr = arith.addf $(a[1]), %ma : f64", "linalg.yield %mr : f64"]))

    # Line search: first trial evaluated before the loop; each backtrack picks
    # λ by safeguarded quadratic interpolation. `acc` is 1.0 once accepted.
    u_base = _mlir_emit_axpby!(em, one_f, "%nl_u", zero_f, "%nl_u", Nb)
    d_base = _mlir_emit_axpby!(em, one_f, delta, zero_f, delta, Nb)
    rr_old = bar(_mlir_t0_map!(em, ["%nl_rr"], a -> ["linalg.yield $(a[1]) : f64"]))
    lam0_t = bar(t0(cfg.damping)); one_t = t0(1.0)
    jmax   = i64c(NL_MAX_BACKTRACKS)
    armijo(rr_t, lam_t, prev = nothing) = bar(_mlir_t0_map!(em,
        prev === nothing ? [rr_t, lam_t, rr_old] : [rr_t, lam_t, rr_old, prev], a -> [
        (cfg.linesearch ? [
            "%mc = arith.constant $(fl(NL_ARMIJO_C)) : f64",
            "%mo1 = arith.constant 1.0 : f64",
            "%mcl = arith.mulf %mc, $(a[2]) : f64",
            "%mfa = arith.subf %mo1, %mcl : f64",
            "%mf2 = arith.mulf %mfa, %mfa : f64",
            "%mth = arith.mulf %mf2, $(a[3]) : f64",
            "%mok = arith.cmpf ole, $(a[1]), %mth : f64"] :
            ["%mok = arith.constant true"])...,
        "%mv = arith.uitofp %mok : i1 to f64",
        (prev === nothing ? ["linalg.yield %mv : f64"] :
            ["%mx = arith.maximumf %mv, $(a[4]) : f64", "linalg.yield %mx : f64"])...]))

    u_t0 = _mlir_emit_axpby_t!(em, lam0_t, d_base, one_t, u_base, Nb)
    R_t0, rr_t0 = _mlir_nl_residual!(em, node, u_t0, sets, b_type, Nb)
    acc0 = armijo(rr_t0, lam0_t)

    if !cfg.linesearch
        # Fixed step, no inner loop: a constant acceptance folds the loop into
        # pass-throughs (runtime OUT_OF_RANGE).
        lam_f = lam0_t; u_acc = u_t0; R_acc = R_t0; acc_f = acc0; rr_acc = rr_t0
    else
    LS  = _mlir_fresh_ssa_local(em)
    lty = "i64, tensor<f64>, $b_type, $b_type, tensor<f64>"
    _ml_line!(em, "$LS:5 = scf.while (%ls_j = $(i64c(0)), %ls_lam = $lam0_t, %ls_u = $u_t0, " *
                  "%ls_R = $R_t0, %ls_acc = $acc0) : ($lty) -> ($lty) {")
    em.indent += 2
    _ml_line!(em, "%ls_acc_s = tensor.extract %ls_acc[] : tensor<f64>")
    _ml_line!(em, "%ls_rej = arith.cmpf oeq, %ls_acc_s, $zero_f : f64")
    _ml_line!(em, "%ls_more = arith.cmpi slt, %ls_j, $jmax : i64")
    _ml_line!(em, "%ls_cont = arith.andi %ls_rej, %ls_more : i1")
    _ml_line!(em, "scf.condition(%ls_cont) %ls_j, %ls_lam, %ls_u, %ls_R, %ls_acc : $lty")
    em.indent -= 2
    _ml_line!(em, "} do {")
    em.indent += 2
    _ml_line!(em, "^bb0(%ls_j: i64, %ls_lam: tensor<f64>, %ls_u: $b_type, %ls_R: $b_type, " *
                  "%ls_acc: tensor<f64>):")
    em.indent += 2
    _ml_line!(em, "%ls_c1 = arith.constant 1 : i64")
    _ml_line!(em, "%ls_j1 = arith.addi %ls_j, %ls_c1 : i64")
    phi  = bar(_mlir_emit_dot_t!(em, "%ls_R", "%ls_R", Nb))
    lam1 = bar(_mlir_nl_next_lambda!(em, "%ls_lam", phi, rr_old))
    dlam = _mlir_t0_binop!(em, "arith.subf", lam1, "%ls_lam")
    u1   = _mlir_emit_axpby_t!(em, dlam, d_base, one_t, "%ls_u", Nb)
    R1, rr1 = _mlir_nl_residual!(em, node, u1, sets, b_type, Nb)
    acc1 = armijo(rr1, lam1, "%ls_acc")
    _ml_line!(em, "scf.yield %ls_j1, $lam1, $u1, $R1, $acc1 : $lty")
    em.indent -= 4
    _ml_line!(em, "}")
    lam_f = "$LS#1"; u_acc = "$LS#2"; R_acc = "$LS#3"; acc_f = "$LS#4"
    rr_acc = bar(_mlir_emit_dot_t!(em, R_acc, R_acc, Nb))
    end

    # This iteration's code, on the device: 3 if the line search failed,
    # 4 if the residual is non-finite, 1 if the full step was negligible
    # (also when the line search failed: at the round-off floor no trial
    # can decrease ‖R‖, but a negligible Newton step means converged).
    # max() with the previous code keeps %nl_st read (see above).
    dd_t = bar(_mlir_emit_dot_t!(em, d_base, d_base, Nb))
    uu_t = bar(_mlir_emit_dot_t!(em, u_acc, u_acc, Nb))
    st1 = bar(_mlir_t0_map!(em, [acc_f, rr_acc, lam_f, rel_t, dd_t, uu_t, "%nl_st"], a -> [
        "%mz = arith.constant 0.0 : f64",
        "%macc = arith.cmpf one, $(a[1]), %mz : f64",
        "%mi = arith.constant $(fl(Inf)) : f64",
        "%mfin = arith.cmpf olt, $(a[2]), %mi : f64",
        "%mst = arith.constant $(fl(cfg.stol^2)) : f64",
        "%msu = arith.mulf %mst, $(a[6]) : f64",
        "%msm = arith.cmpf ole, $(a[5]), %msu : f64",
        "%mlt = arith.constant $(fl(lin_tol)) : f64",
        "%mlo = arith.cmpf olt, $(a[4]), %mlt : f64",
        "%mdp = arith.constant $(fl(cfg.damping)) : f64",
        "%mfu = arith.cmpf oeq, $(a[3]), %mdp : f64",
        "%ms1 = arith.andi %msm, %mlo : i1",
        "%msc = arith.andi %ms1, %mfu : i1",
        "%mv1 = arith.constant 1.0 : f64",
        "%mv3 = arith.constant 3.0 : f64", "%mv4 = arith.constant 4.0 : f64",
        "%mca = arith.select %msc, %mv1, %mz : f64",
        "%mcb = arith.select %mfin, %mca, %mv4 : f64",
        "%mls = arith.select %ms1, %mv1, %mv3 : f64",
        "%mcc = arith.select %macc, %mcb, %mls : f64",
        "%mmx = arith.maximumf %mcc, $(a[7]) : f64",
        "linalg.yield %mmx : f64"]))
    _ml_line!(em, "%nl_one = arith.constant 1 : i64")
    _ml_line!(em, "%nl_k1 = arith.addi %nl_k, %nl_one : i64")
    _ml_line!(em, "scf.yield %nl_k1, $u_acc, $R_acc, $rr_acc, $st1, $kf1 : $ty")
    em.indent -= 4
    _ml_line!(em, "}")

    # Final code, on the device: a stop code set in the loop, else
    # converged / max_iter.
    thr2_t = _mlir_scalar_to_t0!(em, thr2)
    W3 = "$W#3"; W4 = "$W#4"; W5 = "$W#5"
    code_t = _mlir_t0_map!(em, [W3, W4, thr2_t], a -> [
        "%mz = arith.constant 0.0 : f64", "%mone = arith.constant 1.0 : f64",
        "%mtwo = arith.constant 2.0 : f64",
        "%mcv = arith.cmpf ole, $(a[1]), $(a[3]) : f64",
        "%mrn = arith.cmpf oeq, $(a[2]), %mz : f64",
        "%msc = arith.select %mcv, %mone, %mtwo : f64",
        "%mr = arith.select %mrn, %msc, $(a[2]) : f64", "linalg.yield %mr : f64"])
    r_t = _mlir_t0_map!(em, [W3], a -> [
        "%mr = math.sqrt $(a[1]) : f64", "linalg.yield %mr : f64"])
    _mlir_status_init!(em)
    em.status[:nl_status] = code_t
    em.status[:nl_iters]  = _mlir_op!(em, "arith.trunci $W#0 : i64 to i32")
    em.status[:nl_r0]     = _mlir_scalar_to_t0!(em, r0)
    em.status[:nl_r]      = r_t
    em.status[:nl_kfail]  = _mlir_t0_map!(em, [W5], a -> ["linalg.yield $(a[1]) : f64"])

    out = _mlir_op!(em, "tensor.cast $W#1 : $b_type to $b_type")
    _mlir_register_tensor!(em, node.x_out, out, [Nb], "f64")
end

# Next backtracking step: minimiser of the quadratic through φ(0) = ‖R‖²,
# φ'(0) = −2φ(0) (Newton direction) and φ(λ), clamped to [0.1λ, 0.5λ];
# halving when the model is unusable (non-positive curvature, NaN/Inf).
function _mlir_nl_next_lambda!(em::_MlirEmitter, lam_t::String, phi_t::String,
                               phi0_t::String)
    return _mlir_t0_map!(em, [lam_t, phi_t, phi0_t], a -> [
        "%ml2 = arith.mulf $(a[1]), $(a[1]) : f64",
        "%mnum = arith.mulf $(a[3]), %ml2 : f64",
        "%mtwo = arith.constant 2.0 : f64",
        "%m2pl = arith.mulf %mtwo, $(a[3]) : f64",
        "%m2pll = arith.mulf %m2pl, $(a[1]) : f64",
        "%mdif = arith.subf $(a[2]), $(a[3]) : f64",
        "%mden = arith.addf %mdif, %m2pll : f64",
        "%mlq = arith.divf %mnum, %mden : f64",
        "%mp1 = arith.constant 0.1 : f64", "%mp5 = arith.constant 0.5 : f64",
        "%mlo = arith.mulf %mp1, $(a[1]) : f64",
        "%mhi = arith.mulf %mp5, $(a[1]) : f64",
        "%mz = arith.constant 0.0 : f64",
        "%mok = arith.cmpf ogt, %mden, %mz : f64",
        "%mc1 = arith.maximumf %mlq, %mlo : f64",
        "%mc2 = arith.minimumf %mc1, %mhi : f64",
        "%mfin = arith.cmpf ord, %mc2, %mc2 : f64",
        "%mg = arith.andi %mok, %mfin : i1",
        "%mr = arith.select %mg, %mc2, %mhi : f64",
        "linalg.yield %mr : f64"])
end

# Masked residual at `u`, and ‖R‖² as a barriered rank-0 tensor.
function _mlir_nl_residual!(em::_MlirEmitter, node::IRNonlinearSolve, u::AbstractString,
                            sets, b_type::AbstractString, Nb::Int)
    _mlir_register_tensor!(em, :u_iter, u, [Nb], "f64")
    _mlir_walk_kernel_body(em, node.res_body)
    r  = em.tensors[node.r_sym].ssa_name
    rm = isempty(sets) ? r : _mlir_emit_apply_dirichlet_mask!(em, r, b_type, sets)
    rr = _mlir_scatter_ins_barrier!(em, _mlir_emit_dot_t!(em, rm, rm, Nb), "tensor<f64>")
    return rm, rr
end

# Krylov tolerance of the Jacobian handle (read from the IR: the handle is
# only walked inside the loop).
function _mlir_nl_lin_tol(em::_MlirEmitter, node::IRNonlinearSolve)
    for n in ir_nodes(node.jac_body)
        n isa IRAssembleOperator && n.handle === node.handle &&
            return n.shape.config.tol
    end
    error("IRNonlinearSolve: no IRAssembleOperator for :$(node.handle) in jac_body")
end

# Homogeneous δ-solve J δ = r via the handle's solver callable.
function _mlir_nl_delta_solve!(em::_MlirEmitter, node::IRNonlinearSolve,
                               r::AbstractString, b_type::AbstractString, Nb::Int)
    jhandle = em.op_handles[node.handle]
    slot_names = _mlir_handle_slot_names(node.handle, jhandle; homogeneous = true)
    diag_sym   = Symbol("jacobi_diag_", node.handle)
    arg_ssas  = String[]; arg_types = String[]
    for name in slot_names
        if name === diag_sym && !haskey(em.tensors, name)
            push!(arg_ssas, jhandle.jacobi_diag_ssa); push!(arg_types, b_type)
        else
            t = em.tensors[name]
            push!(arg_ssas, t.ssa_name); push!(arg_types, _mlir_tensor_type_str(t))
        end
    end
    push!(arg_ssas, r);           push!(arg_types, b_type)
    push!(arg_ssas, "%t_scalar"); push!(arg_types, "f64")
    pending = em.solver_callables
    if !any(sc -> sc.handle === node.handle, pending)
        push!(pending, (homogeneous = true,
                        handle    = node.handle,
                        snap      = _MlirTsHandleSnapshot(
                            node.handle, jhandle.shape,
                            [bid for (bid, _) in jhandle.gather_map_face_bid_ssas],
                            jhandle.gather_map_vol_ssa != "",
                            _set_key.(jhandle.dirichlet_sets),
                            jhandle.jacobi_diag_ssa != "",
                            jhandle.precond),
                        slot_names = slot_names,
                        arg_types  = copy(arg_types[1:end-2]),
                        Nb         = Nb))
    end
    fname = "$(em.func_name)_solve_$(node.handle)"
    res = _mlir_fresh_ssa_local(em)
    _ml_line!(em, "$res:3 = func.call @$fname($(join(arg_ssas, ", "))) : " *
                  "($(join(arg_types, ", "))) -> ($b_type, i32, tensor<f64>)")
    return "$res#0", "$res#1", "$res#2"
end

# Rebuild the per-BC Dirichlet sets from already-registered tensors
# (values may be absent — "" marks a set whose values live elsewhere).
function _mlir_rebuild_handle_dirichlet_sets(em::_MlirEmitter, shape::OperatorShape)
    sets = _MlirDirichletSet[]
    for (bc_index, bid, comp, val_key) in shape.dirichlet_bcs
        idx_t = em.tensors[Symbol("dirichlet_indices_bc_", bc_index)]
        val_ssa = haskey(em.tensors, val_key) ? em.tensors[val_key].ssa_name : ""
        push!(sets, _MlirDirichletSet(bc_index, idx_t.ssa_name, val_ssa, val_key,
                                      bid, comp, idx_t.shape_julia[1]))
    end
    return sets
end

# Deterministic per-handle tensor slot list — the solver callable's
# argument contract, shared by the call site and the callable emission.
function _mlir_handle_slot_names(handle_name::Symbol, handle::_MlirOpHandle;
                                  homogeneous::Bool = false)
    names = Symbol[]
    sh = handle.shape
    push!(names, sh.K_element_tensor)
    for (_, fs) in sh.K_face_tensors
        push!(names, fs)
    end
    if handle.gather_map_vol_ssa != ""
        push!(names, :gather_map_vol, :scatter_vol_offsets, :scatter_vol_indices)
    end
    for (bid, _) in handle.gather_map_face_bid_ssas
        push!(names, Symbol("gather_map_face_bid_", bid),
                     Symbol("scatter_face_offsets_bid_", bid),
                     Symbol("scatter_face_indices_bid_", bid))
    end
    for ds in handle.dirichlet_sets
        push!(names, Symbol("dirichlet_indices_bc_", ds.bc_index))
        homogeneous || push!(names, ds.val_name)   # δ-solve: masks only
    end
    handle.jacobi_diag_ssa != "" && push!(names, Symbol("jacobi_diag_", handle_name))
    return names
end

# Emit every recorded solver callable as a module-level func.func.
function _mlir_emit_solver_callables!(em::_MlirEmitter, target::MLIRTarget)
    for sc in em.solver_callables
        _mlir_emit_one_solver_callable!(em, target, sc)
    end
end

function _mlir_emit_one_solver_callable!(em::_MlirEmitter, target::MLIRTarget, sc)
    shape = sc.snap.shape
    cfg   = shape.config
    Nb    = sc.Nb
    b_type = "tensor<$Nb x f64>"
    fname  = "$(target.func_name)_solve_$(sc.handle)"

    _ml_line!(em, "")
    _ml_line!(em, "// Solver callable for :$(sc.handle) — $(_krylov_name(cfg)); " *
                  "returns (x, iterations, relative residual).")
    _ml_line!(em, "func.func private @$fname(")
    em.indent += 2
    for (name, ty) in zip(sc.slot_names, sc.arg_types)
        _ml_line!(em, "%arg_$name: $ty,")
    end
    _ml_line!(em, "%b: $b_type,")
    _ml_line!(em, "%t_scalar: f64")
    em.indent -= 2
    _ml_line!(em, ") -> ($b_type, i32, tensor<f64>) {")
    em.indent += 2

    # Fresh walker state; bind args by slot name and rebuild the handle.
    empty!(em.tensors)
    empty!(em.op_handles)
    for (name, ty) in zip(sc.slot_names, sc.arg_types)
        (shape_julia, elt) = _mlir_parse_tensor_type(ty)
        _mlir_register_tensor!(em, name, "%arg_$name", shape_julia, elt)
    end
    _ml_line!(em, "%c0_i32 = arith.constant 0 : i32")
    _ml_line!(em, "%c0_f64 = arith.constant 0.0 : f64")
    _ml_line!(em, "%c0_idx = arith.constant 0 : index")
    _ml_line!(em, "%c1_idx = arith.constant 1 : index")
    handle = _mlir_rebuild_handle(em, sc.snap)
    homogeneous = get(sc, :homogeneous, false)
    # Dirichlet handling — two clean modes:
    #
    #   • homogeneous (Newton δ-solve): rows solve δ = 0; the iterate
    #     already carries the BC values. The sets keep indices only
    #     (masks); no values, no x0 preload.
    #
    #   • standard: every set gets a LOCAL values tensor for the x0
    #     preload. The values are a slot ARGUMENT — copy it, because
    #     feeding an argument directly as an `iree_linalg_ext.scatter`
    #     update operand triggers the IREE stream bug family (runtime
    #     OUT_OF_RANGE in hal.command_buffer.copy_buffer) once the
    #     BiCGSTAB loop is inlined around it.
    if !isempty(handle.dirichlet_sets)
        sets = _MlirDirichletSet[]
        if homogeneous
            append!(sets, _with_values.(handle.dirichlet_sets, ""))
        else
            one_cp  = _mlir_fresh_ssa_local(em)
            zero_cp = _mlir_fresh_ssa_local(em)
            _ml_line!(em, "$one_cp = arith.constant 1.0 : f64")
            _ml_line!(em, "$zero_cp = arith.constant 0.0 : f64")
            for ds in handle.dirichlet_sets
                push!(sets, _with_values(ds, _mlir_emit_axpby!(em, one_cp, ds.val_ssa,
                                                               zero_cp, ds.val_ssa, ds.nb)))
            end
        end
        handle = _MlirOpHandle(handle.shape, handle.gather_map_vol_ssa,
                                handle.gather_map_face_bid_ssas, sets,
                                handle.jacobi_diag_ssa, handle.precond)
    end
    em.op_handles[sc.handle] = handle

    # x0 with Dirichlet values baked in — CG/BiCGSTAB masking keeps
    # Dirichlet DOFs fixed across iterations. Homogeneous mode keeps
    # x0 = zeros (`x0_ssa === nothing`).
    x0_ssa = nothing
    if !homogeneous && !isempty(handle.dirichlet_sets)
        x0_empty = _mlir_fresh_ssa_local(em)
        x0_zero  = _mlir_fresh_ssa_local(em)
        _ml_line!(em, "$x0_empty = tensor.empty() : $b_type")
        _ml_line!(em, "$x0_zero  = linalg.fill ins(%c0_f64 : f64) outs($x0_empty : $b_type) -> $b_type")
        x0_ssa = _mlir_emit_apply_dirichlet_values!(em, x0_zero, b_type,
                                                     handle.dirichlet_sets)
    end

    x_ssa, it, rel = _MLIR_KRYLOV[cfg.method](em, "%b", handle; x0_ssa = x0_ssa)
    it32 = _mlir_op!(em, "arith.trunci $it : i64 to i32")
    _ml_line!(em, "return $x_ssa, $it32, $rel : $b_type, i32, tensor<f64>")
    em.indent -= 2
    _ml_line!(em, "}")
end

# ────────────────────────────────────────────────────────────────────────────
# Driver helpers — main.cpp + iree_solve.{hpp,cpp}. Reuse the existing
# disk loader in helpers/cpp/ so we don't duplicate the mesh-format
# knowledge. The driver includes those as ordinary C++ headers.
# ────────────────────────────────────────────────────────────────────────────

function _mlir_emit_helpers(target::MLIRTarget, ctx::FinchContext, em::_MlirEmitter)
    src_dir = joinpath(target.out_dir, "helpers")
    paths = String[]

    # 1. main.cpp — the IREE-runtime driver. One renderer for static
    #    and time-stepping programs: once-phases in order, then (when a
    #    :step phase exists) the C++ time loop over the per-step phases.
    main_path = joinpath(src_dir, "main.cpp")
    main_src = _mlir_render_main_cpp_phases(target, ctx, em)
    write(main_path, main_src)
    push!(paths, main_path)

    # 2. Copy the disk loader (depends only on nlohmann/json, vendored
    #    as json.hpp).
    for helper_file in ("finch_loader.hpp", "finch_loader.cpp", "json.hpp")
        src = joinpath(@__DIR__, "helpers", "cpp", helper_file)
        dst = joinpath(src_dir, helper_file)
        cp(src, dst; force = true)
        push!(paths, dst)
    end

    return paths
end

function _mlir_render_face_input_pushes(ctx::FinchContext, prog::IRProgram)
    # Emits driver-side push_input lines for face-BC tensors — mirrored
    # exactly against the vmfb signature `has_face_bc` branch. Returns
    # empty string if no face BCs are declared.
    # Face inputs are needed exactly when the kernels take them.
    shape = prog.info.shape
    dim   = ctx.refels[1].dim
    # Reference second derivatives follow the face inputs, when the kernels take them.
    hess = :Qhess in prog.inputs ?
        "        push_input(make_bv_f64(session, {kNp, kNq, kDim, kDim}, r.Qhess.data(), r.Qhess.size()));\n" : ""
    isempty(face_all_bids(shape)) && return hess

    buf = IOBuffer()
    println(buf, "        // face BC inputs: face_Q / face_qweights / face_vN / face_vNgrad / face_normal_ref")
    println(buf, "        push_input(make_bv_f64(session, {k_nfaces, kNp, kNq_face},")
    println(buf, "                               r.face_Q.data(), r.face_Q.size()));")
    for (d, nm) in enumerate(("face_Qr", "face_Qs", "face_Qt"))
        d <= dim || break
        println(buf, "        push_input(make_bv_f64(session, {k_nfaces, kNp, kNq_face},")
        println(buf, "                               r.$nm.data(), r.$nm.size()));")
    end
    println(buf, "        push_input(make_bv_f64(session, {kNq_face},")
    println(buf, "                               r.face_qweights.data(), r.face_qweights.size()));")
    println(buf, "        push_input(make_bv_f64(session, {k_nfaces, kNv, kNq_face},")
    println(buf, "                               r.face_vN.data(), r.face_vN.size()));")
    println(buf, "        push_input(make_bv_f64(session, {k_nfaces, kNv, kNq_face, kDim},")
    println(buf, "                               r.face_vNgrad.data(), r.face_vNgrad.size()));")
    println(buf, "        push_input(make_bv_f64(session, {k_nfaces, kDim},")
    println(buf, "                               r.face_normal_ref.data(), r.face_normal_ref.size()));")
    # Per-BID face lists + node-level face restriction maps — mirrors the
    # signature order: bdry_face_list, face_nodes, node_face_scatter_starts,
    # node_face_scatter_indices per bid.
    for bid in face_all_bids(shape)
        println(buf, "        // bdry_face_list + face maps, bid=$bid")
        println(buf, "        {")
        println(buf, "            const auto& fl = grid.bdry_face_list[$(bid - 1)];")
        println(buf, "            push_input(make_bv_i32(session,")
        println(buf, "                {static_cast<int64_t>(fl.size() / 2), 2},")
        println(buf, "                fl.data(), fl.size()));")
        println(buf, "            const auto& fgm  = grid.face_nodes[$(bid - 1)];")
        println(buf, "            const auto& foff = grid.node_face_scatter_starts[$(bid - 1)];")
        println(buf, "            const auto& fidx = grid.node_face_scatter_indices[$(bid - 1)];")
        println(buf, "            push_input(make_bv_i32(session, {kNp, static_cast<int64_t>(fgm.size()) / kNp},")
        println(buf, "                fgm.data(), fgm.size()));")
        println(buf, "            push_input(make_bv_i32(session, {static_cast<int64_t>(foff.size())},")
        println(buf, "                foff.data(), foff.size()));")
        println(buf, "            push_input(make_bv_i32(session, {static_cast<int64_t>(fidx.size())},")
        println(buf, "                fidx.data(), fidx.size()));")
        println(buf, "        }")
    end
    print(buf, hess)
    return String(take!(buf))
end

# Time-stepping driver: three IREE-runtime calls (@init_solution + @assemble
# + @step-in-loop) plus snapshot export. Constants (`Nsteps`, `dt`,
# `snapshot_every`, `NUM_HANDLE_TENSORS`) are baked at emit time from
# `prog.info` and `ctx.config`.
function _mlir_render_main_cpp_phases(target::MLIRTarget, ctx::FinchContext, em::_MlirEmitter)
    prog = em.prog
    fname = target.func_name
    Np = ctx.refels[1].Np
    Nq = ctx.refels[1].Nq
    Nv = ctx.refels[1].Nv
    dim = ctx.refels[1].dim
    nel = ctx.grid.nel
    nnodes = ctx.grid.nnodes
    D = prog.info.components
    Nb = D * nnodes


    # Static programs have no time loop — the driver then runs only the
    # :once phases and writes the single result.
    tinfo  = prog.info.time
    has_time = tinfo !== nothing
    dt     = has_time ? tinfo.dt : 0.0
    Nsteps = has_time ? tinfo.Nsteps : 0
    store_trajectory = prog.info.output === nothing ? ctx.config.store_trajectory :
                                                      prog.info.output.store
    snapshot_every = ctx.config.snapshot_every

    # Kernel schedule (populated by `_mlir_emit_time_stepping_skeleton`
    # at .mlir emit time): which kernels to call in what order, which
    # named buffers each consumes/produces, and the @step arg list.
    plan = em.phase_plan
    isempty(plan) &&
        error("MLIR driver: no kernel schedule — the program's kernels must be emitted " *
              "before the driver is rendered.")
    step_args = em.step_args
    t0 = has_time ? tinfo.t0 : 0.0
    time_shift = has_time ? tinfo.shift : 0.0

    # Dirichlet bids for the driver-side push of bdry_nodes_bid_<B>.
    # Scan the first IRAssembleOperator (all handles share the same
    # Dirichlet bid list for now — implicit Euler has A_op carrying it
    # and M_op with empty dirichlet).
    diri_bids = Int[]
    for ph in prog.phases, n in ir_nodes(ph.body)
        if n isa IRAssembleOperator && !isempty(n.shape.dirichlet_bcs)
            diri_bids = dirichlet_bids(n.shape)
            break
        end
    end
    dirichlet_bid_pushes = IOBuffer()
    for bid in diri_bids
        println(dirichlet_bid_pushes, "        {")
        println(dirichlet_bid_pushes, "            const auto& bn = grid.bdry_nodes[$(bid - 1)];")
        println(dirichlet_bid_pushes, "            mesh_inputs.push_back(make_bv_i32(session,")
        println(dirichlet_bid_pushes, "                {static_cast<int64_t>(bn.size())},")
        println(dirichlet_bid_pushes, "                bn.data(), bn.size()));")
        println(dirichlet_bid_pushes, "        }")
    end
    dirichlet_pushes_str = String(take!(dirichlet_bid_pushes))

    # Face BC input pushes — reuse the existing helper's body but wrapped
    # with call_ptr rather than the outer-scope `call`.
    face_pushes = _mlir_render_face_input_pushes(ctx, prog)
    # The face helper uses `push_input(...)` as a free lambda; keep that
    # convention by defining `push_input` as `[call_ptr](iree_hal_buffer_view_t*)`
    # inside our push_all_mesh_inputs lambda scope.

    # Comma-separated Q/Qs/Qt push lines matching kernel signature.
    q_pushes = string(
        "        mesh_inputs.push_back(make_bv_f64(session, {kNp, kNq}, r.Q.data(), r.Q.size()));\n",
        "        mesh_inputs.push_back(make_bv_f64(session, {kNp, kNq}, r.Qr.data(), r.Qr.size()));\n",
        dim >= 2 ? "        mesh_inputs.push_back(make_bv_f64(session, {kNp, kNq}, r.Qs.data(), r.Qs.size()));\n" : "",
        dim >= 3 ? "        mesh_inputs.push_back(make_bv_f64(session, {kNp, kNq}, r.Qt.data(), r.Qt.size()));\n" : "",
    )

    # Mesh / refel / face / bdry inputs are the same bytes on every call, so
    # they are built once into `mesh_inputs` and thereafter pushed by pointer.
    # The shared helpers emit `push_input(make_bv_*(...))`; retarget them at
    # the vector.
    face_pushes_call = replace(face_pushes,
                               "push_input(make_bv" => "mesh_inputs.push_back(make_bv")

    # HAL driver + the device parameters that have to reach IREE's flag
    # registry before the instance is created.
    hal_driver = target.device === :cuda ? "cuda" : "local-task"
    # Static programs evaluate everything at t0; only a time loop needs a
    # second, mutable time buffer — and hence the in-place update helper.
    t_bv_decl = has_time ? string(
        "        // Per-step time: rewritten in place each iteration rather\n",
        "        // than reallocated (see set_scalar).\n",
        "        iree_hal_buffer_view_t* t_bv  = keep(make_bv_f64_scalar(session, kT0));\n") : ""
    set_scalar_fn = has_time ? """
    // Overwrite a 1-element f64 buffer in place. Invocations are synchronous
    // (iree_vm_invoke runs the function to completion), so the previous call
    // has fully consumed the buffer by the time we get here. Reusing it keeps
    // the time loop free of per-step device allocations.
    static void set_scalar(iree_hal_buffer_view_t* bv, double v) {
        check_ok(iree_hal_device_transfer_h2d(
            g_device, &v, iree_hal_buffer_view_buffer(bv), /*target_offset=*/0,
            sizeof(double), IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT,
            iree_infinite_timeout()),
            "transfer_h2d scalar");
    }
""" : ""
    flag_lines = _mlir_runtime_flag_lines(target)

    # One C++ call block per assemble-like kernel: mesh inputs, then the
    # consumed slot buffers by name, then t; outputs popped back into
    # slot_map by name.
    function phase_block(entry::_MlirTsPhasePlan, t_bv::String, t_expr::String,
                         ind::String)
        io = IOBuffer()
        n = entry.name
        println(io, "$(ind)// @$(fname)_$(n) [$(entry.schedule)]")
        println(io, "$(ind){")
        println(io, "$(ind)    iree_runtime_call_t call;")
        println(io, "$(ind)    check_ok(iree_runtime_call_initialize_by_name(")
        println(io, "$(ind)        session, iree_make_cstring_view(\"module.$(fname)_$(n)\"), &call),")
        println(io, "$(ind)        \"$(n) call_initialize\");")
        println(io, "$(ind)    push_mesh_inputs(&call);")
        for nm in entry.input_names
            println(io, "$(ind)    push_input(&call, slot_map.at(\"$(nm)\"));")
        end
        println(io, "$(ind)    push_input(&call, $(t_bv));")
        println(io, "$(ind)    check_ok(iree_runtime_call_invoke(&call, /*flags=*/0), \"invoke $(n)\");")
        for nm in entry.output_names
            println(io, "$(ind)    pop_into_slot(&call, \"$(nm)\");")
        end
        entry.has_status &&
            println(io, "$(ind)    pop_check_status(&call, \"$(n)\", $(t_expr));")
        println(io, "$(ind)    iree_runtime_call_deinitialize(&call);")
        println(io, "$(ind)}")
        return String(take!(io))
    end
    once_blocks = join(phase_block(e, "t0_bv", "kT0", "        ")
                       for e in plan if e.schedule === SCHEDULE_ONCE)
    per_step_blocks = join(phase_block(e, "t_bv", "t_eval", "            ")
                           for e in plan if e.schedule === SCHEDULE_PER_STEP)
    step_status = em.step_has_status ?
        "            pop_check_status(&call, \"step\", t_eval);\n" : ""
    step_arg_pushes = join("            push_input(&call, slot_map.at(\"$(nm)\"));\n"
                           for nm in step_args)
    # Past levels 2..K of u (`hist[k - 2]`), all the initial value at first,
    # rotated after every step.
    K = maximum((k for (_, k) in em.prog.info.history); init = 1)
    hist_init = K < 2 ? "" : """
        iree_hal_buffer_view_t* hist[$(K - 1)];
        for (int i = 0; i < $(K - 1); ++i) { hist[i] = u_bv; iree_hal_buffer_view_retain(u_bv); }
"""
    hist_pushes = join("            push_input(&call, hist[$(k - 2)]);\n" for (_, k) in em.prog.info.history)
    hist_rotate = K < 2 ? "            iree_hal_buffer_view_release(u_bv);\n" : """
            iree_hal_buffer_view_release(hist[$(K - 2)]);
            for (int i = $(K - 2); i > 0; --i) hist[i] = hist[i - 1];
            hist[0] = u_bv;
"""
    hist_release = K < 2 ? "" : "        for (int i = 0; i < $(K - 1); ++i) iree_hal_buffer_view_release(hist[i]);\n"

    # Sections present only for time-stepping programs: @init_solution
    # + step-0 snapshot before the once-phases, and the time loop +
    # manifest after them. Static programs instead write the :assemble
    # output (u_curr) as the single step-0 result.
    init_section = !has_time ? "" : """
        // 3. Call @$(fname)_init_solution → initial u.
        std::printf(\"[trace] calling @$(fname)_init_solution...\\n\");
        iree_hal_buffer_view_t* u_bv = nullptr;
        {
            iree_runtime_call_t call;
            check_ok(iree_runtime_call_initialize_by_name(
                session, iree_make_cstring_view(\"module.$(fname)_init_solution\"), &call),
                \"init_solution call_initialize\");
            push_mesh_inputs(&call);
            push_input(&call, t0_bv);
            check_ok(iree_runtime_call_invoke(&call, /*flags=*/0), \"invoke init_solution\");
            check_ok(iree_runtime_call_outputs_pop_front_buffer_view(&call, &u_bv), \"pop u_curr\");
            iree_runtime_call_deinitialize(&call);
        }
$hist_init
        // 4. Write step-0 snapshot (initial condition) — always dumped.
        std::vector<int> snapshot_steps;
        std::vector<double> snapshot_times;
        {
            std::vector<double> u_host;
            bv_to_vec(u_bv, u_host);
            write_snapshot(u_host, 0, results_dir);
            snapshot_steps.push_back(0);
            snapshot_times.push_back(kT0);
            std::printf(\"[trace] step 0 snapshot written (%zu doubles)\\n\", u_host.size());
        }

"""

    post_section = has_time ? """
        // 6. Time loop. Time-dependent quantities evaluate at
        // t_eval = t + kTimeShift (t_{n+1} for implicit steppers, t_n for
        // explicit) — mirrors the Julia driver's schedule.
        double t = kT0;
        for (int k = 1; k <= kNsteps; ++k) {
            double t_eval = t + kTimeShift;
            set_scalar(t_bv, t_eval);
$per_step_blocks
            iree_runtime_call_t call;
            check_ok(iree_runtime_call_initialize_by_name(
                session, iree_make_cstring_view(\"module.$(fname)_step\"), &call),
                \"step call_initialize\");
            push_mesh_inputs(&call);
$step_arg_pushes            push_input(&call, u_bv);
$hist_pushes            push_input(&call, t_bv);
            check_ok(iree_runtime_call_invoke(&call, /*flags=*/0), \"invoke step\");
            iree_hal_buffer_view_t* u_next_bv = nullptr;
            check_ok(iree_runtime_call_outputs_pop_front_buffer_view(&call, &u_next_bv),
                     \"pop u_next\");
$step_status            iree_runtime_call_deinitialize(&call);

            // The runtime holds refs on the inputs it consumed during
            // invoke, so releasing (or keeping as a past level) is safe.
$hist_rotate            u_bv = u_next_bv;
            t += kDt;

            if (k % kSnapshotEvery == 0 || k == kNsteps) {
                std::vector<double> u_host;
                bv_to_vec(u_bv, u_host);
                write_snapshot(u_host, k, results_dir);
                snapshot_steps.push_back(k);
                snapshot_times.push_back(t);
                std::printf(\"[trace] step %d snapshot written\\n\", k);
            }
        }

        // 7. manifest.json with the full snapshot list.
        {
            std::ofstream mf(results_dir + \"/manifest.json\");
            mf << \"{\\n\";
            mf << \"  \\\"format_version\\\": \\\"1.0\\\",\\n\";
            mf << \"  \\\"variables\\\": [ { \\\"name\\\": \\\"u\\\", \\\"components\\\": \" << kD
               << \", \\\"dofs\\\": \" << kNb << \", \\\"layout\\\": \\\"component_major\\\" } ],\\n\";
            mf << \"  \\\"snapshots\\\": [\\n\";
            for (size_t i = 0; i < snapshot_steps.size(); ++i) {
                mf << \"    { \\\"step\\\": \" << snapshot_steps[i]
                   << \", \\\"t\\\": \" << snapshot_times[i]
                   << \", \\\"files\\\": { \\\"u\\\": \\\"u_step\" << snapshot_steps[i] << \".bin\\\" } }\";
                if (i + 1 < snapshot_steps.size()) mf << \",\";
                mf << \"\\n\";
            }
            mf << \"  ]\\n}\\n\";
        }

        std::printf(\"[$fname] wrote %zu snapshots to %s\\n\",
                    snapshot_steps.size(), results_dir.c_str());

$hist_release        iree_hal_buffer_view_release(u_bv);
""" : """
        // Final: write the :assemble output (u_curr) as the step-0
        // result + the single-snapshot manifest finch_export reads.
        {
            std::vector<double> u_host;
            bv_to_vec(slot_map.at(\"u_curr\"), u_host);
            write_snapshot(u_host, 0, results_dir);
            std::ofstream mf(results_dir + \"/manifest.json\");
            mf << \"{\\n\";
            mf << \"  \\\"format_version\\\": \\\"1.0\\\",\\n\";
            mf << \"  \\\"variables\\\": [ { \\\"name\\\": \\\"u\\\", \\\"components\\\": \" << kD
               << \", \\\"dofs\\\": \" << kNb << \", \\\"layout\\\": \\\"component_major\\\" } ],\\n\";
            mf << \"  \\\"snapshots\\\": [ { \\\"step\\\": 0, \\\"t\\\": 0.0, \\\"files\\\": { \\\"u\\\": \\\"u_step0.bin\\\" } } ]\\n}\\n\";
            std::printf(\"[$fname] wrote %zu doubles to results/u_step0.bin\\n\", u_host.size());
        }
"""

    return """
    // Auto-generated by Finch v2 (MLIRTarget). IREE-runtime C++ driver.
    // Runs the program schedule: :once phase kernels in order (geometry,
    // assemble, ...); for time-stepping programs additionally
    // @init_solution up front and the time loop over the :per_step
    // kernels + @step, with snapshots per kSnapshotEvery.

    #include <cstdio>
    #include <cstdlib>
    #include <cstring>
    #include <string>
    #include <vector>
    #include <fstream>
    #include <map>
    #include <sstream>
    #include <thread>

    #include "iree/runtime/api.h"
    #include "iree/base/tooling/flags.h"
    #include "iree/hal/utils/caching_allocator.h"

    #include "finch_loader.hpp"

    // Baked mesh dimensions.
    static constexpr int64_t kNp     = $Np;
    static constexpr int64_t kNq     = $Nq;
    static constexpr int64_t kNv     = $Nv;
    static constexpr int64_t kDim    = $dim;
    static constexpr int64_t kNel    = $nel;
    static constexpr int64_t kNnodes = $nnodes;
    static constexpr int64_t kNb     = $Nb;
    static constexpr int64_t kNq_face = $(ctx.refels[1].Nq_face);
    static constexpr int64_t k_nfaces = $(_mlir_infer_nfaces(ctx));

    // Baked stepper config.
    static constexpr int    kNsteps         = $Nsteps;
    static constexpr double kDt             = $dt;
    static constexpr double kT0             = $t0;
    static constexpr double kTimeShift      = $time_shift;
    static constexpr int    kSnapshotEvery  = $snapshot_every;
    static constexpr bool   kStoreTrajectory  = $(store_trajectory ? "true" : "false");
    static constexpr int    kD              = $D;

    // HAL driver this project was generated for (see MLIRTarget.device).
    static constexpr const char* kHalDriver = \"$hal_driver\";

$(_mlir_cpp_helpers(fname, has_time, set_scalar_fn))
    // Runs the program: uploads data/, calls the phase kernels in order, writes results/.
    int main(int argc, char** argv) {
        // All driver output goes to stdout, line-buffered so nothing is lost
        // when it is piped to a file and the run crashes.
        std::setvbuf(stdout, nullptr, _IOLBF, 0);
        std::string project = argc > 1 ? argv[1] : \".\";
        std::string data_dir = project + \"/data\";
        std::string results_dir = project + \"/results\";
        std::printf(\"[trace] project=%s\\n\", project.c_str());

        // 1. Load mesh from disk.
        finch::Mesh  mesh  = finch::load_mesh(data_dir);
        finch::Grid  grid  = finch::load_grid(data_dir);
        finch::Refel r     = finch::load_refel(data_dir, 1);

        // 2. IREE runtime + session.
        //
        // HAL device parameters (worker counts, CUDA allocation mode) are
        // only reachable through IREE's global flag registry, so the driver
        // builds its own flag vector. Anything after the project directory on
        // our command line is appended, letting a run be re-tuned without
        // regenerating; unknown flags are rejected by the parser.
        {
            std::vector<std::string> flags;
$flag_lines            std::vector<char*> flag_argv;
            flag_argv.push_back(argv[0]);
            for (auto& f : flags) flag_argv.push_back(const_cast<char*>(f.c_str()));
            for (int i = 2; i < argc; ++i) flag_argv.push_back(argv[i]);
            char** flag_argv_ptr = flag_argv.data();
            int flag_argc = static_cast<int>(flag_argv.size());
            iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_DEFAULT,
                                     &flag_argc, &flag_argv_ptr);
            for (auto& f : flags) std::printf(\"[trace] %s\\n\", f.c_str());
        }

        iree_runtime_instance_options_t inst_opts;
        iree_runtime_instance_options_initialize(&inst_opts);
        iree_runtime_instance_options_use_all_available_drivers(&inst_opts);
        iree_runtime_instance_t* instance = nullptr;
        check_ok(iree_runtime_instance_create(&inst_opts,
            iree_allocator_system(), &instance), \"instance_create\");

        iree_hal_device_t* device = nullptr;
        check_ok(iree_runtime_instance_try_create_default_device(
            instance, iree_make_cstring_view(kHalDriver), &device),
            \"try_create_default_device\");
        // Held until teardown: the readback path transfers through it.
        g_device = device;

        // Pool device allocations.
        //
        // The Krylov loops read a scalar back per iteration to test
        // convergence; IREE lowers each read to a fresh 8-byte
        // `stream.resource<staging>` alloca, which on CUDA is a pinned
        // cuMemHostAlloc (~1.1 ms) plus a matching cuMemFreeHost. Transient
        // device buffers inside the loop churn the same way. Every shape in
        // a Finch program is static and each iteration allocates exactly the
        // same set of sizes, which is the workload IREE documents unbounded
        // caching for — the pool converges after one iteration and never
        // grows. Measured 2.0x end-to-end on a 22801-DOF CUDA heat solve,
        // and it cuts the per-iteration readback cost ~49x.
        {
            iree_hal_allocator_t* base = iree_hal_device_allocator(device);
            iree_hal_allocator_retain(base);
            iree_hal_allocator_t* cached = nullptr;
            check_ok(iree_hal_caching_allocator_create_unbounded(
                base, iree_allocator_system(), &cached),
                \"caching_allocator_create\");
            iree_hal_device_replace_allocator(device, cached);
            iree_hal_allocator_release(cached);
            iree_hal_allocator_release(base);
        }

        iree_runtime_session_options_t sess_opts;
        iree_runtime_session_options_initialize(&sess_opts);
        iree_runtime_session_t* session = nullptr;
        check_ok(iree_runtime_session_create_with_device(
            instance, &sess_opts, device,
            iree_runtime_instance_host_allocator(instance), &session),
            \"session_create\");

        std::string vmfb_path = project + \"/src/$fname.vmfb\";
        check_ok(iree_runtime_session_append_bytecode_module_from_file(
            session, vmfb_path.c_str()), \"append_bytecode_module\");

        // The mesh / refel / face / bdry prefix every kernel takes is
        // identical on every call, so upload it once and replay the buffer
        // views by pointer. Re-uploading per step would move megabytes of
        // unchanged data each iteration — on a discrete GPU that is a real
        // PCIe transfer, and it dwarfs the solution vector that actually
        // changes. `owned` releases everything at teardown.
        std::vector<iree_hal_buffer_view_t*> owned;
        // Records a buffer for release at teardown, and returns it.
        auto keep = [&](iree_hal_buffer_view_t* bv) {
            owned.push_back(bv);
            return bv;
        };

        std::vector<iree_hal_buffer_view_t*> mesh_inputs;
        mesh_inputs.push_back(make_bv_f64(session, {static_cast<int64_t>(mesh.nx), kDim},
                                          mesh.nodes.data(), mesh.nodes.size()));
        mesh_inputs.push_back(make_bv_i32(session, {kNel, kNv},
                                          mesh.elements.data(), mesh.elements.size()));
        // node-level restriction maps (see grid/types.jl ElemRestriction)
        mesh_inputs.push_back(make_bv_i32(session, {kNel, kNp},
            grid.loc2glb.data(), grid.loc2glb.size()));
        mesh_inputs.push_back(make_bv_i32(session,
            {static_cast<int64_t>(grid.node_scatter_starts.size())},
            grid.node_scatter_starts.data(), grid.node_scatter_starts.size()));
        mesh_inputs.push_back(make_bv_i32(session,
            {static_cast<int64_t>(grid.node_scatter_indices.size())},
            grid.node_scatter_indices.data(), grid.node_scatter_indices.size()));
        mesh_inputs.push_back(make_bv_f64(session, {kNnodes, kDim},
                                          grid.nodes.data(), grid.nodes.size()));
$q_pushes        mesh_inputs.push_back(make_bv_f64(session, {kNv, kNq},
                                          r.vN.data(), r.vN.size()));
        mesh_inputs.push_back(make_bv_f64(session, {kNv, kNq, kDim},
                                          r.vNgrad.data(), r.vNgrad.size()));
        mesh_inputs.push_back(make_bv_f64(session, {kNq},
                                          r.qweights.data(), r.qweights.size()));
$face_pushes_call
$dirichlet_pushes_str        for (auto* bv : mesh_inputs) owned.push_back(bv);

        // Pushes the mesh inputs every kernel takes first.
        auto push_mesh_inputs = [&](iree_runtime_call_t* call_ptr) {
            for (auto* bv : mesh_inputs) push_input(call_ptr, bv);
        };

        // Time argument for the once-phases.
        iree_hal_buffer_view_t* t0_bv = keep(make_bv_f64_scalar(session, kT0));
$t_bv_decl
$(init_section)        // 5. Named slot buffers moved between kernels. pop_into_slot
        // releases any prior buffer under the same name (per-step phases
        // overwrite their outputs every iteration).
        std::map<std::string, iree_hal_buffer_view_t*> slot_map;
        // Stores a kernel output under `name` for later kernels, releasing the old one.
        auto pop_into_slot = [&](iree_runtime_call_t* call_ptr, const char* name) {
            iree_hal_buffer_view_t* bv = nullptr;
            check_ok(iree_runtime_call_outputs_pop_front_buffer_view(call_ptr, &bv), name);
            auto it = slot_map.find(name);
            if (it != slot_map.end()) iree_hal_buffer_view_release(it->second);
            slot_map[name] = bv;
        };
        // Reads a kernel's two status vectors and stops the run on a solver failure.
        auto pop_check_status = [&](iree_runtime_call_t* call_ptr, const char* kernel,
                                    double t) {
            iree_hal_buffer_view_t* si = nullptr;
            iree_hal_buffer_view_t* sf = nullptr;
            check_ok(iree_runtime_call_outputs_pop_front_buffer_view(call_ptr, &si),
                     \"pop status (i32)\");
            check_ok(iree_runtime_call_outputs_pop_front_buffer_view(call_ptr, &sf),
                     \"pop status (f64)\");
            std::vector<int32_t> n;
            std::vector<double> r;
            bv_to_vec_i32(si, n);
            bv_to_vec(sf, r);
            iree_hal_buffer_view_release(si);
            iree_hal_buffer_view_release(sf);
            check_solver_status(n, r, kernel, t, "$(solver_summary(em.prog))");
        };

        // :once phases — geometry hoisting + constant operators / RHS.
$once_blocks
$(post_section)        for (auto& kv : slot_map) iree_hal_buffer_view_release(kv.second);
        for (auto* bv : owned) iree_hal_buffer_view_release(bv);
        iree_runtime_session_release(session);
        g_device = nullptr;
        iree_hal_device_release(device);
        iree_runtime_instance_release(instance);
        return 0;
    }
    """
end

# Runtime flags the drivers pass to IREE, one `flags.push_back` per line.
function _mlir_runtime_flag_lines(target::MLIRTarget)
    if target.device === :cuda
        # IREE's CUDA HAL frees stream-ordered pool allocations on the dispatch
        # stream while deferred command buffers still read them from another
        # stream, which faults inside cuMemcpyAsync on programs with as many
        # transient buffers as a Krylov loop. Disabling stream-ordered
        # allocation is the documented mitigation
        # (https://iree.dev/developers/debugging/gpu/); graph command buffers
        # hit a separate cuGraphAddMemcpyNode failure, so streams stay on.
        """
            flags.push_back(\"--cuda_async_allocations=false\");
"""
    else
        """
            flags.push_back(\"--task_topology_group_count=$(target.cpu_workers)\");
"""
    end
end

# The driver's C++ helper functions (buffer views, readback, status checks),
# shared by the single-program and step-schedule drivers.
function _mlir_cpp_helpers(fname, has_time::Bool, set_scalar_fn::AbstractString)
    return """
    // Prints a failed IREE status, labelled `where`, and exits.
    static void check_ok(iree_status_t status, const char* where) {
        if (!iree_status_is_ok(status)) {
            char* buf = nullptr;
            iree_host_size_t len = 0;
            iree_allocator_t alloc = iree_allocator_system();
            iree_status_to_string(status, &alloc, &buf, &len);
            std::printf(\"[$fname] %s FAILED: %.*s\\n\", where, (int)len, buf);
            iree_allocator_free(alloc, buf);
            std::exit(1);
        }
    }

    // A device buffer of doubles with this shape, copied from `data`.
    static iree_hal_buffer_view_t* make_bv_f64(
        iree_runtime_session_t* session,
        const std::vector<int64_t>& shape,
        const double* data, size_t nelts) {
        iree_hal_buffer_view_t* bv = nullptr;
        std::vector<iree_hal_dim_t> shape_dims(shape.begin(), shape.end());
        check_ok(iree_hal_buffer_view_allocate_buffer_copy(
            iree_runtime_session_device(session),
            iree_runtime_session_device_allocator(session),
            shape_dims.size(), shape_dims.data(),
            IREE_HAL_ELEMENT_TYPE_FLOAT_64,
            IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
            iree_hal_buffer_params_t{
                .usage  = IREE_HAL_BUFFER_USAGE_DEFAULT,
                .access = IREE_HAL_MEMORY_ACCESS_ALL,
                .type   = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
            },
            iree_make_const_byte_span(data, nelts * sizeof(double)),
            &bv), \"buffer_view f64\");
        return bv;
    }

    // A device buffer of 32-bit integers with this shape, copied from `data`.
    static iree_hal_buffer_view_t* make_bv_i32(
        iree_runtime_session_t* session,
        const std::vector<int64_t>& shape,
        const int32_t* data, size_t nelts) {
        iree_hal_buffer_view_t* bv = nullptr;
        std::vector<iree_hal_dim_t> shape_dims(shape.begin(), shape.end());
        check_ok(iree_hal_buffer_view_allocate_buffer_copy(
            iree_runtime_session_device(session),
            iree_runtime_session_device_allocator(session),
            shape_dims.size(), shape_dims.data(),
            IREE_HAL_ELEMENT_TYPE_SINT_32,
            IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR,
            iree_hal_buffer_params_t{
                .usage  = IREE_HAL_BUFFER_USAGE_DEFAULT,
                .access = IREE_HAL_MEMORY_ACCESS_ALL,
                .type   = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
            },
            iree_make_const_byte_span(data, nelts * sizeof(int32_t)),
            &bv), \"buffer_view i32\");
        return bv;
    }

    // A device buffer holding one double, as the kernels take `t`.
    static iree_hal_buffer_view_t* make_bv_f64_scalar(
        iree_runtime_session_t* session, double v) {
        return make_bv_f64(session, {1}, &v, 1);
    }

    // The device the session runs on. Set once at startup; needed for the
    // host<->device transfers below, which are the only portable way to move
    // data in and out of DEVICE_LOCAL buffers.
    static iree_hal_device_t* g_device = nullptr;

    // Appends one argument to a kernel call.
    static void push_input(iree_runtime_call_t* call, iree_hal_buffer_view_t* bv) {
        check_ok(iree_runtime_call_inputs_push_back_buffer_view(call, bv), \"push_input\");
    }

    // Copy a buffer view back to the host.
    //
    // NOT iree_hal_buffer_map_range: mapping requires HOST_VISIBLE memory and
    // the MAPPING usage bit. The local heap allocator quietly adds both to
    // every allocation, so mapping appears to work on CPU; the CUDA allocator
    // does not, and mapping a DEVICE_LOCAL buffer there fails with
    // PERMISSION_DENIED. transfer_d2h is the device-agnostic path and lets us
    // keep inputs DEVICE_LOCAL (i.e. real VRAM, not managed memory).
    static void bv_to_vec(iree_hal_buffer_view_t* bv, std::vector<double>& out) {
        iree_hal_buffer_t* buf = iree_hal_buffer_view_buffer(bv);
        size_t nbytes = iree_hal_buffer_byte_length(buf);
        out.resize(nbytes / sizeof(double));
        check_ok(iree_hal_device_transfer_d2h(
            g_device, buf, /*source_offset=*/0, out.data(), nbytes,
            IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout()),
            \"transfer_d2h\");
    }

    // bv_to_vec for integers: the status vector.
    static void bv_to_vec_i32(iree_hal_buffer_view_t* bv, std::vector<int32_t>& out) {
        iree_hal_buffer_t* buf = iree_hal_buffer_view_buffer(bv);
        size_t nbytes = iree_hal_buffer_byte_length(buf);
        out.resize(nbytes / sizeof(int32_t));
        check_ok(iree_hal_device_transfer_d2h(
            g_device, buf, /*source_offset=*/0, out.data(), nbytes,
            IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout()),
            \"transfer_d2h\");
    }

$set_scalar_fn
    // Writes one state vector to <results_dir>/u_step<step>.bin.
    static void write_snapshot(const std::vector<double>& u, int step,
                                const std::string& results_dir) {
        std::ostringstream oss;
        oss << results_dir << \"/u_step\" << step << \".bin\";
        std::ofstream f(oss.str(), std::ios::binary);
        f.write(reinterpret_cast<const char*>(u.data()), u.size() * sizeof(double));
    }

    // Solver outcomes reported by a kernel; layout = _MLIR_STATUS_I / _F in
    // mlir_target.jl:  n = [lin_fail, lin_iters, nl_iters]
    //                  r = [nl_status, nl_r0, nl_r, nl_kfail]
    // A failure is fatal: exit 2 (linear) or 3 (Newton). `settings` are the
    // kernel's solver settings, in words.
    static void check_solver_status(const std::vector<int32_t>& n,
                                    const std::vector<double>& r,
                                    const char* kernel, double t, const char* settings) {
        if (n[0] > 0) {
            std::printf(\"[$fname] %s: linear solve did not converge at t = %g: \"
                \"%d solve(s) reached max_iter without meeting tol (%s)\\n\",
                kernel, t, n[0], settings);
            std::exit(2);
        }
        const int nl = (int)r[0];
        if (nl >= 2) {
            const char* why =
                nl == 2 ? \"hit max_iter\" :
                nl == 3 ? \"line search found no decrease\" :
                nl == 4 ? \"the residual became non-finite (diverged)\" :
                          \"the residual is non-finite at the initial guess \"
                          \"(supply one with initial(u, ...))\";
            std::printf(\"[$fname] %s: Newton did not converge at t = %g: %s \"
                \"after %d iterations, |R| %.6e -> %.6e; \"
                \"%d inner linear solve(s) did not converge (%s)\\n\",
                kernel, t, why, n[2], r[1], r[2], (int)r[3], settings);
            std::exit(3);
        }
        if (nl == 1 && $(has_time ? "false" : "true"))   // static solves only
            std::printf(\"[trace] %s: Newton converged in %d iterations, \"
                \"|R| %.3e -> %.3e\\n\", kernel, n[2], r[1], r[2]);
    }
"""
end

# NVPTX target for `--iree-cuda-target`. `nvidia-smi` reports the compute
# capability as "6.1"; iree-compile wants "sm_61". Detection is best-effort
# and only consulted for :cuda targets with no explicit `cuda_arch` — a
# cross-compile just sets `cuda_arch` and never runs this.
function _mlir_detect_cuda_arch()
    out = try
        read(`nvidia-smi --query-gpu=compute_cap --format=csv,noheader`, String)
    catch
        return nothing
    end
    for line in eachline(IOBuffer(out))
        cap = strip(line)
        m = match(r"^(\d+)\.(\d+)$", cap)
        m === nothing && continue
        return "sm_$(m.captures[1])$(m.captures[2])"
    end
    return nothing
end

# The pinned IREE has no target above sm_87 (sm_89 and sm_90+ fail to compile).
# Newer GPUs run sm_80 code: IREE embeds PTX, which the driver JITs for the local
# GPU, and our f64 kernels gain nothing from newer codegen. Never map upward.
function _mlir_usable_cuda_arch(arch::AbstractString)
    m = match(r"^sm_(\d+)", arch)
    return m !== nothing && parse(Int, m[1]) > 87 ? "sm_80" : String(arch)
end

# Resolved once per emit; errors loudly rather than guessing an arch, since a
# wrong `sm_XX` produces a module the driver cannot load.
function _mlir_cuda_arch(target::MLIRTarget)
    arch = isempty(target.cuda_arch) ? _mlir_detect_cuda_arch() : target.cuda_arch
    arch === nothing && error(
        "MLIRTarget(device = :cuda): could not detect the local GPU compute " *
        "capability via `nvidia-smi`. Pass it explicitly, e.g. " *
        "MLIRTarget(device = :cuda, cuda_arch = \"sm_80\").")
    return _mlir_usable_cuda_arch(arch)
end

function _mlir_write_cmake(path::AbstractString, target::MLIRTarget)
    fname = target.func_name

    iree_root = target.iree_root
    # The CUDA HAL is compiled into the runtime only when it is the target
    # device: enabling it unconditionally would make every CPU-only build
    # depend on a CUDA toolkit (IREE otherwise downloads an SDK).
    cuda_default = target.device === :cuda ? "ON" : "OFF"
    runtime_cache = iree_runtime_cache(target.device; iree_root)
    write(path, """
    # Auto-generated by Finch v2 (MLIRTarget). Builds the IREE-runtime C++
    # driver. Every input is fixed here at generation time (no cache
    # options) and build.sh configures from scratch, so nothing carries over
    # from an earlier build — to change device or runtime, re-emit.
    cmake_minimum_required(VERSION 3.21...3.24)
    project(finch_mlir_driver LANGUAGES CXX C)

    # A prebuilt IREE runtime (see `build_iree_runtime` in Julia) turns a
    # driver build from ~1 min into ~7 s. When it is absent the vendored
    # runtime is compiled from source instead, so this project still builds
    # anywhere on its own.
    set(FINCH_IREE_RUNTIME "$runtime_cache")
    set(FINCH_IREE_SOURCE "$iree_root")

    if(EXISTS "\${FINCH_IREE_RUNTIME}/lib/cmake/IREE/IREERuntimeConfig.cmake")
        message(STATUS "Using prebuilt IREE runtime: \${FINCH_IREE_RUNTIME}")
        # IREE's package config references Threads::Threads without finding it.
        find_package(Threads REQUIRED)
        # Included directly rather than via find_package, which would cache
        # its location.
        include("\${FINCH_IREE_RUNTIME}/lib/cmake/IREE/IREERuntimeConfig.cmake")
        # The install tree ships only declared public headers, so take them
        # from the checkout, plus the cache's generated ones.
        set(FINCH_IREE_INCLUDES "\${FINCH_IREE_SOURCE}/runtime/src"
                                "\${FINCH_IREE_RUNTIME}/runtime/src")
    else()
        message(STATUS "No prebuilt IREE runtime at \${FINCH_IREE_RUNTIME}; "
                       "building the vendored runtime from source")
        # IREE runtime knobs (compiler build disabled — we invoke prebuilt
        # iree-compile from build.sh separately).
        set(IREE_BUILD_COMPILER OFF)
        set(IREE_BUILD_TESTS    OFF)
        set(IREE_BUILD_SAMPLES  OFF)
        set(IREE_HAL_DRIVER_DEFAULTS ON)
        set(IREE_HAL_DRIVER_LOCAL_SYNC ON)
        set(IREE_HAL_DRIVER_LOCAL_TASK ON)
        set(IREE_HAL_DRIVER_CUDA $cuda_default)
        set(IREE_HAL_EXECUTABLE_LOADER_DEFAULTS ON)
        set(IREE_HAL_EXECUTABLE_LOADER_EMBEDDED_ELF ON)

        add_subdirectory(\${FINCH_IREE_SOURCE}
                         \${CMAKE_BINARY_DIR}/iree EXCLUDE_FROM_ALL)
        set(FINCH_IREE_INCLUDES "")
    endif()

    add_executable($fname
        helpers/main.cpp
        helpers/finch_loader.cpp)
    target_include_directories($fname PRIVATE helpers \${FINCH_IREE_INCLUDES})
    target_compile_features($fname PRIVATE cxx_std_17)
    target_compile_options($fname PRIVATE \${IREE_DEFAULT_COPTS})
    target_link_libraries($fname PRIVATE iree_runtime_runtime
                                     iree_hal_utils_caching_allocator)
    """)
    return path
end

# Distribution tile size for `--iree-llvmcpu-distribution-size`.
#
# IREE's default is 64 (KernelDispatch.cpp), which is tuned for ML tensor
# shapes. For FEM vectors it is pathological: a 58k-DOF solve is split into
# ~900 tiny tiles per dispatch, and the per-tile overhead dominates. Measured
# on a nonlinear Poisson solve (Newton + CG), best-of interleaved rounds:
#
#     DOFs      default(64)   tuned      speedup
#       6,561       838 ms     809 ms     1.04x
#      58,081      8937 ms    4963 ms     1.80x
#     160,801     29010 ms   18137 ms     1.60x
#
# The penalty grows with problem size and ANY value >= ~1024 recovers it —
# the curve is flat above that, so this does not need to be precise. We size
# it so each worker gets a couple of tiles (load balance) while keeping tiles
# large enough to amortise overhead, then clamp to the range the measurements
# cover. `workers` is the driver's worker count (`MLIRTarget.cpu_workers`).
function _mlir_distribution_tile(ndofs::Int, workers::Int)
    # two tiles per worker: enough for balance, few enough to stay cheap
    raw = max(ndofs ÷ (2 * workers), 1)
    return clamp(nextpow(2, raw), 1024, 65536)
end

function _mlir_write_build_sh(path::AbstractString, target::MLIRTarget,
                              ctx::FinchContext, prog::IRProgram)
    fname = target.func_name
    iree_tools = target.iree_tools
    iree_root = target.iree_root
    runtime_cache = iree_runtime_cache(target.device; iree_root)
    cuda_default = target.device === :cuda ? "ON" : "OFF"
    dist_tile = _mlir_distribution_tile(ctx.grid.nnodes * prog.info.components, target.cpu_workers)

    # Target-specific `iree-compile` flags. Everything else — including the
    # f64/i64 guards, which matter on both — is shared.
    target_flags = if target.device === :cuda
        """
        --iree-hal-target-device=cuda \\
            --iree-cuda-target=$(_mlir_cuda_arch(target)) \\"""
    else
        # `--iree-llvmcpu-link-embedded=false` lets the emitted executable use
        # the system libm for `sin` / `cos` / `exp` &c. that coefficient bodies
        # lower to via `math.*`; portable-ELF mode cannot pull those in.
        #
        # `--iree-llvmcpu-distribution-size` overrides IREE's default of 64,
        # which is tuned for ML tensor shapes and splits FEM vectors into
        # thousands of tiny tiles (1.6-1.8x slower on large solves).
        """
        --iree-hal-target-device=local \\
            --iree-hal-local-target-device-backends=llvm-cpu \\
            --iree-llvmcpu-target-cpu=host \\
            --iree-llvmcpu-debug-symbols=false \\
            --iree-llvmcpu-link-embedded=false \\
            --iree-llvmcpu-distribution-size=$dist_tile \\"""
    end

    write(path, """
    #!/usr/bin/env bash
    set -e
    # Auto-generated. Runs `iree-compile` on src/$fname.mlir, then builds the
    # driver via CMake.
    # Target device: $(target.device).

    PROJECT_DIR=\"\$(cd \"\$(dirname \"\$0\")\" && pwd)\"
    export LD_LIBRARY_PATH=\"$iree_tools:\${LD_LIBRARY_PATH:-}\"
    export PATH=\"$iree_tools:\${PATH}\"

    if ! command -v iree-compile > /dev/null || [ ! -d \"$iree_root/runtime\" ]; then
        echo \"[build.sh] No IREE toolchain. Run setup_iree() in Julia, or set \" \
             \"FINCH_IREE_TOOLS and FINCH_IREE_ROOT, then re-emit.\" >&2
        exit 1
    fi

    echo \"[build.sh] Compiling MLIR → vmfb ($(target.device)) …\"
    # Finch is a numerical-precision FEM code — keep f64/i64 as declared;
    # IREE's default is to demote to f32/i32 for ML workloads.
    iree-compile \\
        $target_flags
        --iree-input-demote-f64-to-f32=false \\
        --iree-input-demote-i64-to-i32=false \\
        \"\$PROJECT_DIR/src/$fname.mlir\" \\
        -o \"\$PROJECT_DIR/src/$fname.vmfb\"

    # Build the shared IREE runtime once per IREE checkout and device so this
    # and every later driver link against it instead of recompiling IREE.
    # Best-effort: if it fails, CMakeLists falls back to the vendored runtime.
    FINCH_IREE_RUNTIME=\"$runtime_cache\"
    if [ ! -f \"\$FINCH_IREE_RUNTIME/lib/cmake/IREE/IREERuntimeConfig.cmake\" ]; then
        echo \"[build.sh] Building the shared IREE runtime (one time) …\"
        cmake -S \"$iree_root\" -B \"\$FINCH_IREE_RUNTIME\" -G Ninja \\
            -DCMAKE_BUILD_TYPE=RelWithDebInfo \\
            -DIREE_BUILD_COMPILER=OFF -DIREE_BUILD_TESTS=OFF -DIREE_BUILD_SAMPLES=OFF \\
            -DIREE_HAL_DRIVER_DEFAULTS=ON \\
            -DIREE_HAL_DRIVER_LOCAL_SYNC=ON -DIREE_HAL_DRIVER_LOCAL_TASK=ON \\
            -DIREE_HAL_DRIVER_CUDA=$cuda_default \\
            -DIREE_HAL_EXECUTABLE_LOADER_DEFAULTS=ON \\
            -DIREE_HAL_EXECUTABLE_LOADER_EMBEDDED_ELF=ON \\
            && cmake --build \"\$FINCH_IREE_RUNTIME\" -j \"\$(nproc)\" \\
            || echo \"[build.sh] shared runtime build failed; using the vendored one\"
    fi

    echo \"[build.sh] Building driver via CMake …\"
    # Configure from scratch: a cache left by an earlier build (another
    # device, another compiler) must not leak into this one.
    rm -f \"\$PROJECT_DIR/build/CMakeCache.txt\"
    cmake -S \"\$PROJECT_DIR\" -B \"\$PROJECT_DIR/build\" -DCMAKE_BUILD_TYPE=RelWithDebInfo
    cmake --build \"\$PROJECT_DIR/build\" -j \"\$(nproc)\"

    echo \"[build.sh] Driver at build/$fname\"
    """)
    chmod(path, 0o755)
    return path
end

function _mlir_write_run_sh(path::AbstractString, target::MLIRTarget)
    fname = target.func_name
    iree_tools = target.iree_tools
    finch_root = normpath(joinpath(@__DIR__, "..", ".."))
    write(path, """
    #!/usr/bin/env bash
    set -e
    # Auto-generated. Runs the compiled driver, then finch_export → VTU.

    PROJECT_DIR=\"\$(cd \"\$(dirname \"\$0\")\" && pwd)\"
    export LD_LIBRARY_PATH=\"$iree_tools:\${LD_LIBRARY_PATH:-}\"

    \"\$PROJECT_DIR/build/$fname\" \"\$PROJECT_DIR\"

    echo \"[run.sh] Running Finch.finch_export to convert results/*.bin to VTU…\"
    julia --project=\"$finch_root\" -e 'using Finch; finch_export(ARGS[1])' \"\$PROJECT_DIR\"
    echo \"[run.sh] Export complete.\"
    """)
    chmod(path, 0o755)
    return path
end

function _mlir_write_top_manifest(path::AbstractString, target::MLIRTarget,
                                   ctx::FinchContext, prog::IRProgram)
    D = prog.info.components
    var_names = String.(collect(keys(ctx.problem.variables)))
    var_line = isempty(var_names) ? "u" : var_names[1]
    write(path, """
    {
      "format_version": "1.0",
      "problem": "$(target.func_name)",
      "target": "mlir",
      "dim": $(ctx.refels[1].dim),
      "components": $D,
      "variables": [
        { "name": "$var_line", "components": $D, "kind": "scalar" }
      ],
      "time_stepping": null,
      "paths": {
        "data":     "data/",
        "results":  "results/",
        "src":      "src/",
        "helpers":  "helpers/",
        "main":     "helpers/main.cpp",
        "build":    "build.sh",
        "run":      "run.sh"
      },
      "exporter": {
        "tool":    "finch_export",
        "default_format": "vtu"
      }
    }
    """)
    return path
end
