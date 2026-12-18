#==============================================================================
state/init.jl

init_finch / finalize_finch — context lifecycle.
==============================================================================#

const _TASK_LOCAL_KEY = :finch_current_context

"""
    init_finch(name::AbstractString = ""; verbose = false,
               target = JuliaCPUTarget(), linear = nothing, nonlinear = nothing)

Create and return a fresh `FinchContext`. The context is also stored in
task-local storage so user scripts can omit the explicit `ctx` argument
to public API calls.

Keyword args:
  - `verbose`   — toggle `[Finch] step: …` step logs.
  - `target`    — code target (`JuliaCPUTarget()` / `MLIRTarget(...)`).
  - `linear`    — the default linear solver of every solve:
                  `linear_solver(; method, preconditioner, tol, max_iter, ell)`,
                  or a method Symbol (`:default` — LU on Julia, BiCGSTAB on
                  MLIR — `:lu`, `:cholesky`, `:cg`, `:gmres`, `:bicgstab`,
                  `:bicgstabl`).
  - `nonlinear` — the default Newton settings: `nonlinear_solver(; …)` or
                  `NL_NEWTON` / `NL_QUASI_NEWTON`.
A schedule entry overrides them for its own solve (`with`, `monolithic`).

Internal builders never read task-local storage — they always take `ctx`
as their first argument.
"""
function init_finch(name::AbstractString = "";
                    verbose::Bool = false,
                    target::AbstractCodeTarget = JuliaCPUTarget(),
                    linear = nothing, nonlinear = nothing)
    cfg = FinchConfig()
    cfg.verbose   = verbose
    cfg.linear    = resolve(LinearConfig(), solver_settings(LinearConfig, linear, "init_finch"))
    cfg.nonlinear = resolve(NonlinearConfig(), solver_settings(NonlinearConfig, nonlinear, "init_finch"))
    ctx = FinchContext(
        String(name),
        cfg,
        FinchProblem(),
        nothing,
        nothing,
        AbstractRefel[],
        target,
    )
    task_local_storage(_TASK_LOCAL_KEY, ctx)
    _vlog(ctx, "init_finch: context \"$(ctx.name)\" ready (target=$(typeof(target).name.name))")
    return ctx
end

"""
    finalize_finch!(ctx)

Flush logs, close output handles, clear task-local storage.
"""
function finalize_finch!(ctx::FinchContext)
    if haskey(task_local_storage(), _TASK_LOCAL_KEY) &&
       task_local_storage(_TASK_LOCAL_KEY) === ctx
        delete!(task_local_storage(), _TASK_LOCAL_KEY)
    end
    nothing
end

"""
    current_context() :: FinchContext

Return the task-local context. Throws if `init_finch` was not called.
"""
function current_context()::FinchContext
    if !haskey(task_local_storage(), _TASK_LOCAL_KEY)
        error("init_finch() has not been called on this task. " *
              "Call init_finch(\"name\") first, or pass a FinchContext explicitly.")
    end
    return task_local_storage(_TASK_LOCAL_KEY)
end
