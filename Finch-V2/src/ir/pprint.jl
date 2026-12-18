#==============================================================================
ir/pprint.jl

Tree-style pretty-printer for the typed IR (`IRProgram` + `IRNode` tree).
Structural blocks (loops, conditionals, face-list iteration) display
their bodies as tree children using box-drawing connectors — the
visual indentation tells you where each block ends, so there is no
`end` keyword in the output. Value-level expressions (the bodies of
`IRGenericLoop`, RHS of assignments, etc.) stay inline via
`_pp_value`, since infix math reads better than a deeply nested
call tree.

Used by verbose-mode `solve` to dump what each lowering pass produced.
==============================================================================#

const _BRANCH = "├─ "
const _LAST   = "└─ "
const _VLINE  = "│  "
const _SPACE  = "   "

function pretty_print(io::IO, prog::IRProgram)
    println(io, "IRProgram :", prog.name,
            isempty(prog.solver_handles) ? "" :
            "  (solver callables: " * join(("solve_$h" for h in prog.solver_handles), ", ") * ")")
    println(io, _VLINE, "inputs: (", join(prog.inputs, ", "), ")")
    for ph in prog.phases
        println(io, _VLINE)
        println(io, _VLINE, "phase :", ph.name, "  [", ph.schedule,
                "] → (", join(ph.outputs, ", "), ")")
        n = length(ph.body)
        for (i, c) in enumerate(ph.body)
            _pp_tree(io, c, "", i == n)
        end
    end
    return nothing
end
pretty_print(prog::IRProgram) = pretty_print(stdout, prog)

# Render `node` as one tree row plus a recursive subtree for its
# children.
function _pp_tree(io::IO, node, prefix::AbstractString, is_last::Bool)
    connector    = is_last ? _LAST : _BRANCH
    child_prefix = prefix * (is_last ? _SPACE : _VLINE)
    println(io, prefix, connector, _ir_header(node))
    children = _ir_children(node)
    n = length(children)
    for (i, c) in enumerate(children)
        _pp_tree(io, c, child_prefix, i == n)
    end
    return nothing
end

# ---- children ------------------------------------------------------------
# Default: leaf (no children). Block-structured nodes override below.

_ir_children(::Any)                  = Any[]

# ---- headers -------------------------------------------------------------
# One-line summary of a node, NOT including its children. The tree
# walker prefixes the connector; this function returns just the text.

function _ir_header(node::IRNode)
    if node isa IRComment
        return string("# ", node.text)
    elseif node isa IRAlloc
        return string(node.name, " = zeros($(node.T), ",
                      join((_pp_value(d) for d in node.dims), ", "), ")")
    elseif node isa IRReturn
        return string("return ",
                      join((_pp_value(v) for v in node.vals), ", "))
    elseif node isa IRSpecial
        info_str = isempty(node.info) ? "" :
            "  {" * join(("$k=$(_pp_value(v))" for (k, v) in node.info), ", ") * "}"
        return string("«", node.op, "»", info_str)
    elseif node isa IRVecAxpby
        return string(node.y, " = ", _pp_value(node.α), " .* ", node.x,
                      "  +  ", _pp_value(node.β), " .* ", node.y)
    elseif node isa IRVecSum
        return string(node.name, " = sum(", node.x, ")")
    elseif node isa IRFactorise
        return string(node.factor, " = factorise(", node.A, ")  [alg=:$(node.alg)]")
    elseif node isa IRLinearSolve
        return string(node.out, " = ", node.factor, " \\ ", node.rhs, "  [alg=:$(node.config.method)]")
    elseif node isa IRGenericLoop
        op  = node.op === :accumulate ? "+=" : "="
        out_str = isempty(node.out_axes) ? string(node.name) :
                  string(node.name, "[", join(node.out_axes, ", "), "]")
        # Parallel axes — show as a leading `for` clause with bounds, so
        # readers see the iteration space the statement runs over, not
        # just the index symbols sitting inside the output ref.
        par_str = if isempty(node.out_axes)
            ""
        else
            parts = [string(ax, " in 1:", _pp_value(node.axis_ranges[ax]))
                     for ax in node.out_axes]
            "for " * join(parts, ", ") * ":  "
        end
        # Reduction axes — bounds shown alongside the symbols in Σ_{...}.
        ras = sort(collect(setdiff(Set(keys(node.axis_ranges)),
                                    Set(node.out_axes))))
        red_str = if isempty(ras)
            ""
        else
            parts = [string(ax, " in 1:", _pp_value(node.axis_ranges[ax]))
                     for ax in ras]
            " Σ_{" * join(parts, ", ") * "}"
        end
        init_str = node.init === :no_init ? "" :
                   "  [init=$(_pp_value(node.init))]"
        return string(par_str, out_str, " ", op, red_str, " ",
                      _pp_value(input_reads(node)), init_str)
    elseif node isa IRGather
        return string("gather ", node.name, "[",
                      join(node.out_axes, ", "), "] = ",
                      node.src, "[",
                      join((_pp_value(a) for a in node.src_axes), ", "), "]")
    elseif node isa IRInsertBlock
        offs = "[" * join((_pp_value(o) for o in node.dst_offsets), ", ") * "]"
        return string(node.dst, "[", offs, " + ..] += ", node.src)
    elseif node isa IRAssembleOperator
        shape = node.shape
        return string(node.handle, " = assemble_operator(method=:", shape.config.method,
                       ", precond=:", shape.config.preconditioner, ")")
    elseif node isa IRAssembleRHS
        return string(node.b_out, " = assemble_rhs(D=", node.shape.components, ")")
    elseif node isa IRMatVecOperator
        return string(node.y_out, " = matvec(", node.handle, ", ", node.x_in, ")")
    elseif node isa IRSolveOperator
        return string(node.x_out, " = solve(", node.handle, ", ", node.b_in, ")")
    elseif node isa IRDetInvPerQpt
        outer = isempty(node.out_axes) ? "" :
            string("for ", join(
                ("$(ax) in 1:$(_pp_value(node.axis_ranges[ax]))"
                 for ax in node.out_axes), ", "), ":  ")
        return string(outer, "det_inv_per_qpt(", node.J, ")  →  ",
                      node.detJ, ", ", node.Jinv)
    elseif node isa IRFaceMetric
        outer = isempty(node.out_axes) ? "" :
            string("for ", join(
                ("$(ax) in 1:$(_pp_value(node.axis_ranges[ax]))"
                 for ax in node.out_axes), ", "), ":  ")
        return string(outer, "face_metric(", node.J, ", ", node.n_ref_buf,
                      "[:,", _pp_value(node.lf), "])  →  ",
                      node.detJ_s, ", ", node.normal_phys,
                      node.grad_phys === nothing ? "" :
                          string(", ", node.grad_phys))
    elseif node isa IRBdryFaceCount
        return string("bdry_face_count(", node.bid, ")")
    else
        return string(typeof(node).name.name, " ", node)
    end
end

function _pp_value(x)
    if x isa IRRef
        return string(x.name, "[",
                      join((_pp_value(i) for i in x.idx), ", "),
                      "]")
    elseif x isa IRSym
        return String(x.name)
    elseif x isa IRLit
        return string(x.val)
    elseif x isa Symbol
        return String(x)
    elseif x isa IRFnCall
        return string(x.fn, "(",
                      join((_pp_value(a) for a in x.args), ", "), ")")
    elseif x isa IRBdryFaceCount
        return string("bdry_face_count(", x.bid, ")")
    elseif x isa IRIterOffset
        return string("offset(", x.sym, ")")
    elseif x isa IRCall
        # Render :+ :- :* :/ infix so the IR reads like the math.
        callee = x.callee
        args   = [_pp_value(a) for a in x.args]
        if callee in (:+, :-, :*, :/) && length(args) >= 2
            return "(" * join(args, " $callee ") * ")"
        elseif callee === :- && length(args) == 1
            return "(-$(args[1]))"
        else
            return string(callee, "(", join(args, ", "), ")")
        end
    elseif x isa AbstractVector && length(x) > 8
        # Avoid drowning IR dumps with long captured arrays (most often
        # boundary-node lists). Show element type + length only.
        return string("Vec{", eltype(x), "}(", length(x), " entries)")
    else
        return string(x)
    end
end
