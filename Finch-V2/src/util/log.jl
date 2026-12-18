#==============================================================================
util/log.jl

Tiny verbose-step logger. One toggle (`ctx.config.verbose`); when on,
every public API call prints a line like

    [Finch] mesh: built MESH_LINE — 40 elements, 41 vertices (1-D)
    [Finch] solve: codegen  (4.32 ms)

The intent is "which step is the user currently in" — not structured
logging, not log levels. We deliberately do *not* use stdlib `Logging`:
adding `@info` calls would make the output filterable but adds a layer
of indirection that obscures the on/off semantics the user asked for.
==============================================================================#

@inline _vlog(ctx::FinchContext, msg::AbstractString) =
    ctx.config.verbose ? (println("[Finch] ", msg); nothing) : nothing

# Run an expression and emit one log line with elapsed wall time.
# Use as:  result = @vstep ctx "solve: build FEM IR" build_fem_ir(ctx, weak)
macro vstep(ctx, label, expr)
    quote
        local _ctx = $(esc(ctx))
        local _t0  = time_ns()
        local _r   = $(esc(expr))
        if _ctx.config.verbose
            local _ms = (time_ns() - _t0) / 1e6
            println("[Finch] ", $(esc(label)), "  (", round(_ms; digits = 2), " ms)")
        end
        _r
    end
end
