#==============================================================================
codegen/schedule_mlir.jl

MLIR project for a step schedule (`solve()`). Every entry's program is
emitted into ONE module under its own prefix (`<fname>_s<k>_<phase>`), so a
single iree-compile builds them all; helpers shared by every entry
(coefficients, BC/IC values, state prefactors) are emitted once. The C++
driver keeps one slot map per entry and one buffer per field, and runs the
schedule exactly like the Julia driver.
==============================================================================#

_entry_target(t::MLIRTarget, k::Int) =
    MLIRTarget(t.out_dir, "$(t.func_name)_s$k", t.iree_root, t.iree_tools,
               t.device, t.cuda_arch, t.cpu_workers)

function _solve_schedule_dispatch(target::MLIRTarget, ctx::FinchContext,
                                  sched::ScheduleProgram)
    out_dir = target.out_dir
    for d in ("src", "helpers", "data", "results")
        mkpath(joinpath(out_dir, d))
    end
    items = schedule_programs(sched)

    # 1. One module, one prefix per entry.
    text = IOBuffer()
    ems = _MlirEmitter[]
    @vstep ctx "solve: codegen" begin
        println(text, _mlir_module_banner(target, "step schedule, $(length(items)) programs"),
                "\nmodule {")
        for (k, item) in enumerate(items)
            prog = item.prog
            tk = _entry_target(target, k)
            em = _MlirEmitter(ctx, prog, tk.func_name)
            em.text = text
            em.indent = 2
            k == 1 && (_mlir_emit_scalar_functions(em, merged_functions(it.prog for it in items));
                       _ml_line!(em, ""))
            _ml_line!(em, "// ── entry $k: $(item.kind) :$(item.name) ──")
            _mlir_emit_assemble(em, tk)
            push!(ems, em)
        end
        println(text, "}")
    end

    mlir_path = joinpath(out_dir, "src", "$(target.func_name).mlir")
    main_path = joinpath(out_dir, "helpers", "main.cpp")
    paths = String[mlir_path, main_path]
    @vstep ctx "solve: emit code" begin
        write(mlir_path, String(take!(text)))

        # 2. Driver + loader helpers.
        write(main_path, _mlir_render_schedule_main(target, ctx, sched, items, ems))
        for f in ("finch_loader.hpp", "finch_loader.cpp", "json.hpp")
            dst = joinpath(out_dir, "helpers", f)
            cp(joinpath(@__DIR__, "helpers", "cpp", f), dst; force = true)
            push!(paths, dst)
        end

        # 3. Build files, manifest.
        _mlir_write_cmake(joinpath(out_dir, "CMakeLists.txt"), target)
        _mlir_write_build_sh(joinpath(out_dir, "build.sh"), target, ctx, items[1].prog)
        _mlir_write_run_sh(joinpath(out_dir, "run.sh"), target)
        push!(paths, write_top_manifest(out_dir;
            problem = target.func_name, target = "mlir", dim = ctx.config.dimension,
            components = maximum(sched.components),
            variables = schedule_manifest_vars(sched),
            time_stepping = _julia_time_stepping_dict(ctx),
            paths = Dict("data" => "data/", "results" => "results/", "src" => "src/",
                         "helpers" => "helpers/", "build" => "build.sh", "run" => "run.sh")))
        append!(paths, joinpath.(out_dir, ("CMakeLists.txt", "build.sh", "run.sh")))
    end

    # 4. Data.
    @vstep ctx "solve: emit data" export_mesh_data(ctx, joinpath(out_dir, "data"))
    _vlog(ctx, "mlir: wrote step-schedule project at $out_dir ($(length(items)) programs)")
    return paths
end

function _mlir_render_schedule_main(target::MLIRTarget, ctx::FinchContext,
                                    sched::ScheduleProgram, items, ems)
    fname  = target.func_name
    r1     = ctx.refels[1]
    dim    = r1.dim
    nnodes = ctx.grid.nnodes
    tm     = sched.time
    has_time = tm !== nothing
    store  = ctx.config.store_trajectory
    every  = ctx.config.snapshot_every
    monitors = sched.monitors
    hal_driver = target.device === :cuda ? "cuda" : "local-task"
    flag_lines = _mlir_runtime_flag_lines(target)
    set_scalar_fn = """
    // Overwrites a one-double buffer in place, so the time loop allocates nothing.
    static void set_scalar(iree_hal_buffer_view_t* bv, double v) {
        check_ok(iree_hal_device_transfer_h2d(
            g_device, &v, iree_hal_buffer_view_buffer(bv), 0, sizeof(double),
            IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT, iree_infinite_timeout()),
            "transfer_h2d scalar");
    }
"""
    helpers = _mlir_cpp_helpers(fname, has_time, "")
    q_pushes = join(("        base.push_back(make_bv_f64(session, {kNp, kNq}, r.$q.data(), r.$q.size()));\n"
                     for q in ("Q", "Qr", "Qs", "Qt")[1:dim+1]), "")

    io = IOBuffer()
    # Per-entry extra inputs (face data, Dirichlet node lists) after the base.
    for (k, em) in enumerate(ems)
        println(io, "        // entry $k extra inputs")
        face = _mlir_render_face_input_pushes(ctx, em.prog)
        print(io, replace(face, "push_input(make_bv" => "extra[$(k-1)].push_back(make_bv"))
        if em.solve_shape !== nothing
            for bid in dirichlet_bids(em.solve_shape)
                println(io, "        { const auto& bn = grid.bdry_nodes[$(bid - 1)];")
                println(io, "          extra[$(k-1)].push_back(make_bv_i32(session, " *
                            "{static_cast<int64_t>(bn.size())}, bn.data(), bn.size())); }")
            end
        end
    end
    extra_pushes = String(take!(io))

    fidx(f) = findfirst(==(f), sched.fields) - 1
    # One kernel call: mesh inputs, fields, shared buffers (the mesh geometry,
    # entry 1's slots), named slots, [`own`: a step's u_curr], t.
    function kernel(k, item, entry_name, inputs, outputs, t_bv, t_expr, has_status;
                    own = nothing)
        b = IOBuffer()
        println(b, "        {   // entry $k $(item.kind) :$(item.name) — $entry_name")
        println(b, "            iree_runtime_call_t call;")
        println(b, "            check_ok(iree_runtime_call_initialize_by_name(session, " *
                   "iree_make_cstring_view(\"module.$(fname)_s$(k)_$(entry_name)\"), &call), \"init $k\");")
        println(b, "            push_entry_inputs(&call, $(k-1));")
        for f in item.fields
            println(b, "            push_input(&call, fields[$(fidx(f))]);")
        end
        for nm in item.prog.info.shared
            println(b, "            push_input(&call, slots[0].at(\"$nm\"));")
        end
        if entry_name == "assemble" && reads_history(item.prog, program_phase(item.prog, PHASE_ASSEMBLE))
            for (f, lev) in item.prog.info.history       # an update / monitor reading old(...)
                println(b, "            push_input(&call, hist_$(f)[$(lev - 1)]);")
            end
        end
        for nm in inputs
            println(b, "            push_input(&call, slots[$(k-1)].at(\"$nm\"));")
        end
        own === nothing || println(b, "            push_input(&call, $own);")   # u_curr
        if entry_name == "step"                  # the past levels :step reads
            for (f, lev) in item.prog.info.history
                println(b, "            push_input(&call, hist_$(f)[$(lev - 1)]);")
            end
        end
        println(b, "            push_input(&call, $t_bv);")
        println(b, "            check_ok(iree_runtime_call_invoke(&call, 0), \"invoke $k $entry_name\");")
        for o in outputs
            println(b, "            ", o)
        end
        has_status && println(b, "            pop_check_status(&call, \"s$(k)_$entry_name\", $t_expr, " *
                                 "\"$(solver_summary(item.prog))\");")
        println(b, "            iree_runtime_call_deinitialize(&call);")
        println(b, "        }")
        return String(take!(b))
    end
    pop_slot(k, nm)  = "pop_into(&call, slots[$(k-1)], \"$nm\");"
    pop_field(f)     = "pop_field(&call, $(fidx(f)));"

    init_io = IOBuffer(); once_io = IOBuffer(); step_io = IOBuffer(); mon0_io = IOBuffer()
    phase_entry(k, name) = only(e for e in ems[k].phase_plan if e.name === name)
    for (k, item) in enumerate(items)
        if item.kind === :init
            e = phase_entry(k, PHASE_ASSEMBLE)
            print(init_io, kernel(k, item, "assemble", e.input_names,
                                  [pop_field(item.name)], "t0_bv", "kT0", e.has_status))
            continue
        end
        for ph in first(schedule_phases(item))
            e = phase_entry(k, ph.name)
            print(once_io, kernel(k, item, String(ph.name), e.input_names,
                                  [pop_slot(k, o) for o in e.output_names],
                                  "t0_bv", "kT0", e.has_status))
        end
    end
    # One step: the entries in order; a segregated group is a loop.
    mi = 0
    indented(str, ind) = replace(str, r"^"m => ind)
    function emit(x::Int, ind)
        k = program_number(sched, x)
        item = items[k]
        for ph in last(schedule_phases(item))
            if ph.name === PHASE_STEP
                print(step_io, indented(kernel(k, item, "step", ems[k].step_args, [pop_field(item.name)],
                                               "t_bv", "t_eval", ems[k].step_has_status;
                                               own = is_variable(sched, item.name) ? "hist_$(item.name)[0]" :
                                                                                     "fields[$(fidx(item.name))]"), ind))
                continue
            end
            e = phase_entry(k, ph.name)
            outs = item.kind === :monitor ? ["mon_value(&call, mon[$(mi += 1) - 1]);"] :
                   [pop_field(item.name)]
            print(step_io, indented(kernel(k, item, String(ph.name), e.input_names, outs,
                                           "t_bv", "t_eval", e.has_status), ind))
            item.kind === :monitor &&
                print(mon0_io, kernel(k, item, "assemble", e.input_names,
                                      ["mon_value(&call, mon[$mi - 1]);"], "t0_bv", "kT0", false))
        end
    end
    function norm_call(x, out, ind)          # a :norm item's value into `out`
        k = program_number(sched, x)
        e = phase_entry(k, PHASE_ASSEMBLE)
        print(step_io, indented(kernel(k, items[k], "assemble", e.input_names, ["mon_value(&call, $out);"],
                                       "t_bv", "t_eval", e.has_status), ind))
    end
    function emit(l::SweepLoop, ind)
        n = length(l.checks)
        println(step_io, ind, "{   // $(l.label), at most $(l.max_iter) passes")
        println(step_io, ind, "    int pass = 0; bool done = false;")
        println(step_io, ind, "    while (!done && pass < $(l.max_iter)) {")
        println(step_io, ind, "        ++pass;")
        foreach(c -> println(step_io, ind, "        copy_field($(fidx(c.prev)), $(fidx(c.field)));"), l.checks)
        foreach(x -> emit(x, ind * "        "), l.body)
        if n > 0
            println(step_io, ind, "        double change[$n], size[$n];")
            for (j, c) in enumerate(l.checks)
                norm_call(c.change, "change[$(j - 1)]", ind * "        ")
                norm_call(c.size, "size[$(j - 1)]", ind * "        ")
            end
            println(step_io, ind, "        done = ", join(("std::sqrt(change[$j]) <= std::max($(l.atol), " *
                                                         "$(l.tol) * std::sqrt(size[$j]))" for j in 0:n-1), " && "), ";")
        end
        println(step_io, ind, "    }")
        println(step_io, ind, "    mon[$(l.column - 1)] = pass;")
        n > 0 && println(step_io, ind, "    if (!done) std::printf(\"[$fname] $(l.label): not converged in ",
                         "$(l.max_iter) passes at t = %g\\n\", t_eval);")
        println(step_io, ind, "}")
    end
    foreach(x -> emit(x, ""), sched.steps)
    field_names = join(("\"$f\"" for f in sched.fields), ", ")
    # Past levels 1..K of each variable read with `old` (`hist_<f>[k - 1]`:
    # its value at the start of the step k − 1 steps back), all the initial
    # value at first; rotated at the start of every step.
    rings = schedule_history(sched)
    hist_init = join("""
        iree_hal_buffer_view_t* hist_$(f)[$K];
        for (int i = 0; i < $K; ++i) { hist_$(f)[i] = fields[$(fidx(f))]; iree_hal_buffer_view_retain(fields[$(fidx(f))]); }
""" for (f, K) in rings)
    hist_rotate = join("""
            iree_hal_buffer_view_release(hist_$(f)[$(K - 1)]);
            for (int i = $(K - 1); i > 0; --i) hist_$(f)[i] = hist_$(f)[i - 1];
            hist_$(f)[0] = fields[$(fidx(f))]; iree_hal_buffer_view_retain(fields[$(fidx(f))]);
""" for (f, K) in rings)
    mon_header = join(monitors, ",")
    nfields = length(sched.fields)
    nmon = length(monitors)
    mon_row = nmon == 0 ? "" : """
            mf_csv << step << "," << t;
            for (double m : mon) mf_csv << "," << m;
            mf_csv << "\\n";
"""

    return """
    // Auto-generated by Finch v2 (MLIRTarget). Step-schedule driver: runs
    // the entries of one step in order, threading the field buffers.
    #include <algorithm>
    #include <cmath>
    #include <cstdio>
    #include <cstdlib>
    #include <string>
    #include <vector>
    #include <fstream>
    #include <map>
    #include <sstream>
    #include "iree/runtime/api.h"
    #include "iree/base/tooling/flags.h"
    #include "iree/hal/utils/caching_allocator.h"
    #include "finch_loader.hpp"

    static constexpr int64_t kNp = $(r1.Np), kNq = $(r1.Nq), kNv = $(r1.Nv), kDim = $dim;
    static constexpr int64_t kNel = $(ctx.grid.nel), kNnodes = $nnodes;
    static constexpr int64_t kNq_face = $(r1.Nq_face), k_nfaces = $(_mlir_infer_nfaces(ctx));
    static constexpr int    kNsteps = $(has_time ? tm.Nsteps : 0);
    static constexpr double kDt = $(has_time ? tm.dt : 0.0), kT0 = $(has_time ? tm.t0 : 0.0);
    static constexpr double kTimeShift = $(has_time ? tm.shift : 0.0);
    static constexpr int    kNfields = $nfields, kNoutputs = $(sched.noutputs);
    static constexpr const char* kFieldNames[] = { $field_names };
    static constexpr int    kFieldComps[] = { $(join(sched.components, ", ")) };
    static constexpr const char* kHalDriver = "$hal_driver";

$helpers
$set_scalar_fn
    // Writes one field to <dir>/<name>_step<step>.bin.
    static void write_field(iree_hal_buffer_view_t* bv, const char* name, int step,
                            const std::string& dir) {
        std::vector<double> u;
        bv_to_vec(bv, u);
        std::ofstream f(dir + "/" + name + "_step" + std::to_string(step) + ".bin",
                        std::ios::binary);
        f.write(reinterpret_cast<const char*>(u.data()), u.size() * sizeof(double));
    }

    // Runs the schedule: uploads data/, runs the one-time phases, then every entry of each step.
    int main(int argc, char** argv) {
        std::setvbuf(stdout, nullptr, _IOLBF, 0);   // see the single-program driver
        std::string project = argc > 1 ? argv[1] : ".";
        std::string data_dir = project + "/data", results_dir = project + "/results";
        finch::Mesh  mesh = finch::load_mesh(data_dir);
        finch::Grid  grid = finch::load_grid(data_dir);
        finch::Refel r    = finch::load_refel(data_dir, 1);
        {
            std::vector<std::string> flags;
$flag_lines            std::vector<char*> argv2{argv[0]};
            for (auto& f : flags) argv2.push_back(const_cast<char*>(f.c_str()));
            for (int i = 2; i < argc; ++i) argv2.push_back(argv[i]);
            int argc2 = static_cast<int>(argv2.size());
            char** argv2p = argv2.data();
            iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc2, &argv2p);
        }
        iree_runtime_instance_options_t inst_opts;
        iree_runtime_instance_options_initialize(&inst_opts);
        iree_runtime_instance_options_use_all_available_drivers(&inst_opts);
        iree_runtime_instance_t* instance = nullptr;
        check_ok(iree_runtime_instance_create(&inst_opts, iree_allocator_system(), &instance),
                 "instance_create");
        iree_hal_device_t* device = nullptr;
        check_ok(iree_runtime_instance_try_create_default_device(
            instance, iree_make_cstring_view(kHalDriver), &device), "create_device");
        g_device = device;
        {   // pooled device allocations (see the single-program driver)
            iree_hal_allocator_t* base = iree_hal_device_allocator(device);
            iree_hal_allocator_retain(base);
            iree_hal_allocator_t* cached = nullptr;
            check_ok(iree_hal_caching_allocator_create_unbounded(
                base, iree_allocator_system(), &cached), "caching_allocator");
            iree_hal_device_replace_allocator(device, cached);
            iree_hal_allocator_release(cached);
            iree_hal_allocator_release(base);
        }
        iree_runtime_session_options_t sess_opts;
        iree_runtime_session_options_initialize(&sess_opts);
        iree_runtime_session_t* session = nullptr;
        check_ok(iree_runtime_session_create_with_device(instance, &sess_opts, device,
            iree_runtime_instance_host_allocator(instance), &session), "session_create");
        check_ok(iree_runtime_session_append_bytecode_module_from_file(
            session, (project + "/src/$fname.vmfb").c_str()), "append_module");

        // Mesh / refel inputs shared by every entry, uploaded once.
        std::vector<iree_hal_buffer_view_t*> base;
        base.push_back(make_bv_f64(session, {static_cast<int64_t>(mesh.nx), kDim},
                                   mesh.nodes.data(), mesh.nodes.size()));
        base.push_back(make_bv_i32(session, {kNel, kNv}, mesh.elements.data(), mesh.elements.size()));
        base.push_back(make_bv_i32(session, {kNel, kNp}, grid.loc2glb.data(), grid.loc2glb.size()));
        base.push_back(make_bv_i32(session, {static_cast<int64_t>(grid.node_scatter_starts.size())},
                                   grid.node_scatter_starts.data(), grid.node_scatter_starts.size()));
        base.push_back(make_bv_i32(session, {static_cast<int64_t>(grid.node_scatter_indices.size())},
                                   grid.node_scatter_indices.data(), grid.node_scatter_indices.size()));
        base.push_back(make_bv_f64(session, {kNnodes, kDim}, grid.nodes.data(), grid.nodes.size()));
$q_pushes        base.push_back(make_bv_f64(session, {kNv, kNq}, r.vN.data(), r.vN.size()));
        base.push_back(make_bv_f64(session, {kNv, kNq, kDim}, r.vNgrad.data(), r.vNgrad.size()));
        base.push_back(make_bv_f64(session, {kNq}, r.qweights.data(), r.qweights.size()));
        std::vector<std::vector<iree_hal_buffer_view_t*>> extra($(length(items)));
$extra_pushes
        // Pushes the inputs of entry k: the common mesh data, then its own.
        auto push_entry_inputs = [&](iree_runtime_call_t* call, int k) {
            for (auto* bv : base) push_input(call, bv);
            for (auto* bv : extra[k]) push_input(call, bv);
        };

        std::vector<std::map<std::string, iree_hal_buffer_view_t*>> slots($(length(items)));
        std::vector<iree_hal_buffer_view_t*> fields(kNfields, nullptr);
        std::vector<double> mon($nmon, 0.0);
        // Stores a kernel output in slot map `m`, releasing the old one.
        auto pop_into = [&](iree_runtime_call_t* call,
                            std::map<std::string, iree_hal_buffer_view_t*>& m, const char* nm) {
            iree_hal_buffer_view_t* bv = nullptr;
            check_ok(iree_runtime_call_outputs_pop_front_buffer_view(call, &bv), nm);
            auto it = m.find(nm);
            if (it != m.end()) iree_hal_buffer_view_release(it->second);
            m[nm] = bv;
        };
        // Stores a kernel output as the new value of field f.
        auto pop_field = [&](iree_runtime_call_t* call, int f) {
            iree_hal_buffer_view_t* bv = nullptr;
            check_ok(iree_runtime_call_outputs_pop_front_buffer_view(call, &bv), kFieldNames[f]);
            if (fields[f]) iree_hal_buffer_view_release(fields[f]);
            fields[f] = bv;
        };
        // Makes field `to` the current value of field `from` (no copy: kernels never write their inputs).
        auto copy_field = [&](int to, int from) {
            if (fields[to]) iree_hal_buffer_view_release(fields[to]);
            fields[to] = fields[from];
            iree_hal_buffer_view_retain(fields[to]);
        };
        // Reads a monitor kernel's scalar back to the host.
        auto mon_value = [&](iree_runtime_call_t* call, double& out) {
            iree_hal_buffer_view_t* bv = nullptr;
            check_ok(iree_runtime_call_outputs_pop_front_buffer_view(call, &bv), "monitor");
            std::vector<double> e;
            bv_to_vec(bv, e);
            iree_hal_buffer_view_release(bv);
            out = e.at(0);
        };
        // Reads a kernel's two status vectors and stops the run on a solver failure.
        auto pop_check_status = [&](iree_runtime_call_t* call, const char* kernel, double t,
                                    const char* settings) {
            iree_hal_buffer_view_t *si = nullptr, *sf = nullptr;
            check_ok(iree_runtime_call_outputs_pop_front_buffer_view(call, &si), "status i32");
            check_ok(iree_runtime_call_outputs_pop_front_buffer_view(call, &sf), "status f64");
            std::vector<int32_t> n; std::vector<double> rr;
            bv_to_vec_i32(si, n); bv_to_vec(sf, rr);
            iree_hal_buffer_view_release(si); iree_hal_buffer_view_release(sf);
            check_solver_status(n, rr, kernel, t, settings);
        };
        const std::vector<std::string> mon_names = { $(join(("\"$m\"" for m in monitors), ", ")) };
        // Prints the step, t and the monitors.
        auto progress = [&](int step, double t, bool snap) {
            std::printf("[$fname] step %d/%d  t = %.6g", step, kNsteps, t);
            for (size_t m = 0; m < mon.size(); ++m)
                std::printf("  %s = %.6g", mon_names[m].c_str(), mon[m]);
            std::printf("%s\\n", snap ? "  (snapshot)" : "");
        };
        std::vector<int> snap_steps; std::vector<double> snap_times;
        // Writes every field to results/ and records the step for the manifest.
        auto snapshot = [&](int step, double t) {
            for (int f = 0; f < kNoutputs; ++f) write_field(fields[f], kFieldNames[f], step, results_dir);
            snap_steps.push_back(step); snap_times.push_back(t);
        };

        iree_hal_buffer_view_t* t0_bv = make_bv_f64_scalar(session, kT0);
        iree_hal_buffer_view_t* t_bv  = make_bv_f64_scalar(session, kT0);
        double t = kT0, t_eval = kT0;
        int step = 0;
        std::ofstream mf_csv;
        $(nmon == 0 ? "" : "mf_csv.open(results_dir + \"/monitors.csv\"); mf_csv.precision(17); mf_csv << \"step,t,$mon_header\\n\";")

        // Fields start from their initial conditions.
$(String(take!(init_io)))$hist_init
        // One-time phases.
$(String(take!(once_io)))
$(has_time ? """
$(store ? "        snapshot(0, t);" : "")
$(String(take!(mon0_io)))$(nmon == 0 ? "" : "        mf_csv << 0 << \",\" << t; for (double m : mon) mf_csv << \",\" << m; mf_csv << \"\\n\";")
        progress(0, t, $store);
        for (step = 1; step <= kNsteps; ++step) {
            t_eval = t + kTimeShift;
            set_scalar(t_bv, t_eval);
$hist_rotate$(String(take!(step_io)))
            t += kDt;
$mon_row
            const bool due = step % $every == 0 || step == kNsteps;
            const bool snap = $(store ? "due" : "false");
            if (snap) snapshot(step, t);
            if (due) progress(step, t, snap);
        }
$(store ? "" : "        snapshot(kNsteps, t);")""" : """
        set_scalar(t_bv, t_eval);
$(String(take!(step_io)))$mon_row
        snapshot(0, t);""")
        {
            std::ofstream mf(results_dir + "/manifest.json");
            mf << "{\\n  \\"format_version\\": \\"1.0\\",\\n  \\"variables\\": [";
            for (int f = 0; f < kNoutputs; ++f)
                mf << (f ? ", " : " ") << "{ \\"name\\": \\"" << kFieldNames[f]
                   << "\\", \\"components\\": " << kFieldComps[f]
                   << ", \\"dofs\\": " << kFieldComps[f] * kNnodes
                   << ", \\"layout\\": \\"component_major\\" }";
            mf << " ],\\n  \\"snapshots\\": [\\n";
            for (size_t i = 0; i < snap_steps.size(); ++i) {
                mf << "    { \\"step\\": " << snap_steps[i] << ", \\"t\\": " << snap_times[i]
                   << ", \\"files\\": {";
                for (int f = 0; f < kNoutputs; ++f)
                    mf << (f ? ", " : " ") << "\\"" << kFieldNames[f] << "\\": \\"" << kFieldNames[f]
                       << "_step" << snap_steps[i] << ".bin\\"";
                mf << " } }" << (i + 1 < snap_steps.size() ? "," : "") << "\\n";
            }
            mf << "  ]\\n}\\n";
        }
        std::printf("[$fname] wrote %zu snapshots of %d fields to %s\\n",
                    snap_steps.size(), kNoutputs, results_dir.c_str());
        return 0;
    }
    """
end
