#==============================================================================
codegen/schedule_julia.jl

Julia project for a step schedule (`solve()`). Each schedule entry's
program is emitted into its own module `S<k>` (src/S<k>.jl); main.jl runs
the field initialisations, each entry's one-time phases, then the time
loop calling the entries in order and threading the field vectors.
==============================================================================#

# The past levels the driver keeps per variable: those read with `old`, and
# level 1 of every variable a :step entry solves, which that entry receives as
# `u_curr` — its own `old(u)` is the start of the step, however often u has
# changed in the step before it runs. A group keeps none: its members' past
# levels are their own, and its :step gets the group field as `u_curr`,
# which it does not read.
function schedule_history(sched::ScheduleProgram)
    rings = Dict{Symbol,Int}()
    for it in schedule_programs(sched)
        it.kind === :step && is_variable(sched, it.name) && (rings[it.name] = max(get(rings, it.name, 0), 1))
        for (f, k) in it.prog.info.history
            rings[f] = max(get(rings, f, 0), k)
        end
    end
    return sort!(collect(rings))
end

# Whether `f` is a variable of the schedule (not a field Finch keeps).
is_variable(sched::ScheduleProgram, f::Symbol) = f in view(sched.fields, 1:sched.noutputs)

# Which phases of an entry run once at setup, and which run at its
# position in every step.
function schedule_phases(item::ScheduleItem)
    once = item.kind === :step ? (PHASE_GEOMETRY, PHASE_ASSEMBLE) :
           item.kind in (:geometry, :solve, :monitor, :norm) ? (PHASE_GEOMETRY,) : ()
    call = item.kind === :step ? (PHASE_STEP,) : (PHASE_ASSEMBLE,)
    pick(names) = IRPhase[ph for ph in item.prog.phases if ph.name in names]
    return pick(once), pick(call)
end

function _solve_schedule_dispatch(target::JuliaCPUTarget, ctx::FinchContext,
                                  sched::ScheduleProgram)
    out_dir = target.out_dir::String
    src_dir = joinpath(out_dir, "src");     mkpath(src_dir)
    helpers = joinpath(out_dir, "helpers"); mkpath(helpers)
    mkpath(joinpath(out_dir, "results"))
    paths = String[]
    @vstep ctx "solve: emit data" export_mesh_data(ctx, joinpath(out_dir, "data"))
    items = schedule_programs(sched)
    kernels = @vstep ctx "solve: codegen" [generate(target, ctx, it.prog)[2] for it in items]
    @vstep ctx "solve: emit code" begin
        push!(paths, _write_julia_preamble(joinpath(src_dir, "preamble.jl"),
                                           _build_julia_preamble(merged_functions(it.prog for it in items))))
        for (k, fns) in enumerate(kernels)
            push!(paths, _write_julia_kernel_file(joinpath(src_dir, "S$k.jl"), fns;
                                                  module_name = Symbol("S", k)))
        end
        push!(paths, _write_julia_loader(helpers))
        main_path = joinpath(out_dir, "main.jl")
        write(main_path, _julia_schedule_main(ctx, sched, items))
        push!(paths, main_path)
        append!(paths, _write_julia_scripts(out_dir))
        push!(paths, write_top_manifest(out_dir;
            problem = target.func_name, target = "julia", dim = ctx.config.dimension,
            components = maximum(sched.components),
            variables = schedule_manifest_vars(sched),
            time_stepping = _julia_time_stepping_dict(ctx),
            paths = Dict("data" => "data/", "results" => "results/", "src" => "src/",
                         "helpers" => "helpers/", "main" => "main.jl",
                         "build" => "build.sh", "run" => "run.sh")))
    end
    _vlog(ctx, "julia: wrote step-schedule project at $out_dir ($(length(items)) programs)")
    return paths
end

function _julia_schedule_main(ctx::FinchContext, sched::ScheduleProgram,
                              items::Vector{ScheduleItem})
    tm = sched.time
    shared = Set(items[1].prog.inputs)
    monitors = sched.monitors
    store = ctx.config.store_trajectory
    every = ctx.config.snapshot_every

    # Name of an argument symbol in main.jl's scope, for entry k.
    function argname(k, item, s, t)
        s === :t && return t
        s === SYM_COMPONENTS && return string(item.prog.info.components)
        s in shared && return string(s)
        s in item.prog.info.shared && return "S1__$(s)"   # the mesh geometry, entry 1
        str = String(s)
        (startswith(str, "field_") || startswith(str, "hist_")) && return str
        s === SYM_U_CURR && item.kind === :step &&
            return is_variable(sched, item.name) ? String(_hist_vec(item.name, 1)) : "field_$(item.name)"
        return "S$(k)__$(s)"
    end
    call(k, item, ph, t) = "S$k.$(ph.name)(" *
        join((argname(k, item, a, t) for a in _phase_args(item.prog, ph)), ", ") * ")"
    lhs(k, ph) = length(ph.outputs) == 1 ? "S$(k)__$(ph.outputs[1])" :
                 "(" * join(("S$(k)__$o" for o in ph.outputs), ", ") * ")"

    io = IOBuffer()
    println(io, "# Auto-generated by Finch v2. Step-schedule driver.\n")
    println(io, "using Finch\n")
    println(io, "include(joinpath(@__DIR__, \"helpers\", \"loader.jl\"))")
    for k in eachindex(items)
        println(io, "include(joinpath(@__DIR__, \"src\", \"S$k.jl\"))")
    end
    println(io, """

const PROJECT_DIR = length(ARGS) >= 1 ? abspath(ARGS[1]) : @__DIR__
const DATA_DIR    = joinpath(PROJECT_DIR, "data")
const RESULTS_DIR = joinpath(PROJECT_DIR, "results")
rm(RESULTS_DIR; force = true, recursive = true)
mkpath(RESULTS_DIR)

mesh, grid, refel = load_problem(DATA_DIR)""")
    # Restriction maps for the largest variable serve every entry (prefix).
    print(io, _julia_main_args_list(items[1].prog.inputs, maximum(sched.components)))
    # `values` is (components × nnodes); the field vectors are blocked by component.
    fieldvars = join(("Finch.Variable(:$f, $D, Finch.$(D == 1 ? "VAR_SCALAR" : "VAR_VECTOR"), " *
                      "permutedims(reshape(field_$f, :, $D)))"
                      for (f, D) in zip(sched.fields[1:sched.noutputs], sched.components[1:sched.noutputs])), ", ")
    println(io, """

# Runs the schedule: initial fields, one-time phases, then every entry of each step.
function __finch_schedule()
    t = $(tm === nothing ? 0.0 : tm.t0)
    # Writes every field to results/ for this step.
    snapshot(step, append) = Finch.write_results_dump(RESULTS_DIR, [$fieldvars];
                                                      t = t, step = step, append = append)""")
    if tm !== nothing   # progress line: step, t, monitors
        mons = join(("\"  $m = \", round(__m[$i]; sigdigits = 6), " for (i, m) in enumerate(monitors)), "")
        println(io, "    # Prints the step, t and the monitors.")
        println(io, "    progress(step, snap) = (println(\"[$(ctx.name)] step \", step, \"/$(tm.Nsteps)  t = \", " *
                    "round(t; sigdigits = 6), $(mons)snap ? \"  (snapshot)\" : \"\"); flush(stdout))")
    end
    if !isempty(monitors)
        println(io, "    mon = open(joinpath(RESULTS_DIR, \"monitors.csv\"), \"w\")")
        println(io, "    println(mon, \"step,t,", join(monitors, ","), "\")")
        println(io, "    __m = zeros($(length(monitors)))")
    end
    # Fields start from their initial conditions.
    for (k, item) in enumerate(items)
        item.kind === :init || continue
        println(io, "    field_$(item.name) = ", call(k, item, item.prog.phases[1], "t"))
    end
    # Past levels 1..K of each variable read with `old` (`hist_<f>_<k>`: the
    # value at the start of the step k − 1 steps back), all the initial
    # value at first; rotated at the start of every step.
    rings = schedule_history(sched)
    for (f, K) in rings, k in 1:K
        println(io, "    $(_hist_vec(f, k)) = field_$f")
    end
    # One-time phases (the mesh geometry first).
    for (k, item) in enumerate(items)
        item.kind === :init && continue
        once, _ = schedule_phases(item)
        for ph in once
            println(io, "    ", lhs(k, ph), " = ", call(k, item, ph, "t"))
        end
    end
    # The entries of one step, in order; a segregated group is a loop
    # (monitors are also evaluated at step 0).
    step_io = IOBuffer()
    mon0_io = IOBuffer()
    mi = 0
    function item_call(x)       # a :norm item's per-step call
        k = program_number(sched, x)
        return call(k, items[k], only(last(schedule_phases(items[k]))), "t_eval")
    end
    function emit(x::Int, ind)
        k = program_number(sched, x)
        item = items[k]
        _, calls = schedule_phases(item)
        for ph in calls
            out = item.kind === :monitor ? "__m[$(mi += 1)]" : "field_$(item.name)"
            rhs = call(k, item, ph, "t_eval")
            println(step_io, ind, out, " = ", rhs)
            item.kind === :monitor &&
                println(mon0_io, "    ", out, " = ", replace(rhs, "t_eval" => "t"))
        end
    end
    function emit(l::SweepLoop, ind)
        println(step_io, ind, "let __pass = 0, __done = false   # $(l.label), at most $(l.max_iter) passes")
        println(step_io, ind, "    while !__done && __pass < $(l.max_iter)")
        println(step_io, ind, "        __pass += 1")
        foreach(c -> println(step_io, ind, "        field_$(c.prev) = field_$(c.field)"), l.checks)
        foreach(x -> emit(x, ind * "        "), l.body)
        if !isempty(l.checks)
            for (j, c) in enumerate(l.checks)
                println(step_io, ind, "        __change$j, __size$j = ", item_call(c.change), ", ", item_call(c.size))
            end
            println(step_io, ind, "        __done = ", join(("sqrt(__change$j) <= max($(l.atol), $(l.tol) * sqrt(__size$j))"
                                                         for j in eachindex(l.checks)), " && "))
        end
        println(step_io, ind, "    end")
        println(step_io, ind, "    __m[$(l.column)] = __pass")
        isempty(l.checks) || println(step_io, ind, "    __done || println(\"[$(ctx.name)] $(l.label): ",
                                     "not converged in $(l.max_iter) passes at t = \", t_eval)")
        println(step_io, ind, "end")
    end
    foreach(x -> emit(x, "        "), sched.steps)
    monitor_row = isempty(monitors) ? "" :
        "        println(mon, step, \",\", t, \",\", join(__m, \",\"))\n"
    steps = String(take!(step_io))
    if tm === nothing
        println(io, "    let t_eval = t, step = 0")
        print(io, steps, monitor_row)
        println(io, "    end")
        println(io, "    snapshot(0, false)")
    else
        store && println(io, "    snapshot(0, false)")
        if !isempty(monitors)
            print(io, String(take!(mon0_io)))
            println(io, "    println(mon, 0, \",\", t, \",\", join(__m, \",\"))")
        end
        println(io, "    progress(0, $store)")
        println(io, "    for step in 1:$(tm.Nsteps)")
        println(io, "        t_eval = t + $(tm.shift)")
        for (f, K) in rings, k in K:-1:1
            println(io, "        $(_hist_vec(f, k)) = ", k == 1 ? "field_$f" : _hist_vec(f, k - 1))
        end
        print(io, steps)
        println(io, "        t += $(tm.dt)")
        print(io, monitor_row)
        due = "(step % $every == 0 || step == $(tm.Nsteps))"
        println(io, "        snap = ", store ? due : "false")
        println(io, "        snap && snapshot(step, true)")
        println(io, "        $due && progress(step, snap)")
        println(io, "    end")
        store || println(io, "    snapshot($(tm.Nsteps), false)")
    end
    isempty(monitors) || println(io, "    close(mon)")
    println(io, "    return nothing\nend\n\n__finch_schedule()")
    return String(take!(io))
end
