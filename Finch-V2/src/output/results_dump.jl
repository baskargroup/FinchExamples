#==============================================================================
output/results_dump.jl

Solution-side disk format + shared exporter.

Every codegen target writes solutions in the same on-disk shape:

  <project>/results/manifest.json    — variable + snapshot metadata (JSON)
  <project>/results/u_step<k>.bin    — Float64 binaries, one per (var, step)

…and `Finch.finch_export(project_dir; format = :vtu)` reads the dump
and produces VTU / PVD via the existing `vtk.jl` writers. Backends
therefore never depend on a VTK library; this file is the **only**
place visualisation-format code lives now.

See `docs/specs/07_output.md` for the schema.
==============================================================================#

using JSON

const _DUMP_FORMAT_VERSION = "1.0"

# ---------------------------------------------------------------------------
# Writer (Julia-side; used by the in-process JuliaCPUTarget path and by tests)
# ---------------------------------------------------------------------------

"""
    write_results_dump(dir, vars; t = 0.0, step = 0, append = false, layout = "component_major")

Write one snapshot of `vars` (a `Variable` or vector of them) to a
`results/`-style directory. Creates / extends:

  - `<dir>/u_step<step>.bin` (one per variable)
  - `<dir>/manifest.json`

If `append = true` and a manifest already exists, the new snapshot is
appended to its `snapshots` list (used by trajectory writers). Without
`append`, the manifest is overwritten with a single-snapshot list.
"""
function write_results_dump(dir::AbstractString, vars;
                            t::Real            = 0.0,
                            step::Integer      = 0,
                            append::Bool       = false,
                            layout::AbstractString = "component_major")
    mkpath(dir)
    vlist = vars isa Variable ? [vars] : collect(vars)

    files_this_snapshot = Dict{String,String}()
    var_entries = Vector{Dict{String,Any}}()

    for v in vlist
        components = size(v.values, 1)
        nnodes     = size(v.values, 2)
        dofs       = components * nnodes
        # The `.values` matrix is (components × nnodes). We dump it in
        # the component-major linear layout that the IR / kernels use:
        # u[(c-1) * nnodes + n].
        flat = Vector{Float64}(undef, dofs)
        @inbounds for c in 1:components, n in 1:nnodes
            flat[(c - 1) * nnodes + n] = v.values[c, n]
        end

        fname = string(v.name, "_step", step, ".bin")
        open(joinpath(dir, fname), "w") do io
            write(io, flat)
        end

        files_this_snapshot[String(v.name)] = fname
        push!(var_entries, Dict{String,Any}(
            "name"       => String(v.name),
            "components" => components,
            "dofs"       => dofs,
            "layout"     => layout,
        ))
    end

    new_snapshot = Dict{String,Any}(
        "step"  => Int(step),
        "t"     => Float64(t),
        "files" => files_this_snapshot,
    )

    manifest_path = joinpath(dir, "manifest.json")
    manifest = if append && isfile(manifest_path)
        m = JSON.parsefile(manifest_path)
        # Honour the existing variables list; just push the snapshot.
        push!(m["snapshots"], new_snapshot)
        m
    else
        Dict{String,Any}(
            "format_version" => _DUMP_FORMAT_VERSION,
            "variables"      => var_entries,
            "snapshots"      => Any[new_snapshot],
        )
    end

    open(manifest_path, "w") do io
        JSON.print(io, manifest, 2)
    end
    return manifest_path
end

# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------

"""
    read_results_manifest(dir) -> (variables, snapshot_metas)

Parse only `<dir>/manifest.json` — does NOT touch any `.bin` files.
Use together with `load_snapshot_values` to stream through snapshots
one at a time. Returns:

  - `variables :: Vector{Dict}`        — name / components / dofs / layout
  - `snapshot_metas :: Vector{Dict}`   — each carries `"step"`, `"t"`,
                                          and `"files"` (var → filename)
                                          straight from the JSON, no
                                          buffers materialised.
"""
function read_results_manifest(dir::AbstractString)
    manifest_path = joinpath(dir, "manifest.json")
    isfile(manifest_path) || error("read_results_manifest: $manifest_path missing")
    m = JSON.parsefile(manifest_path)
    return m["variables"], m["snapshots"]
end

"""
    load_snapshot_values(dir, snap_meta) -> Dict{String, Vector{Float64}}

Load a single snapshot's binary buffers from disk. `snap_meta` is a
JSON dict (as returned by `read_results_manifest`) with a `"files"`
key mapping variable name → filename.
"""
function load_snapshot_values(dir::AbstractString, snap_meta::AbstractDict)
    values = Dict{String, Vector{Float64}}()
    for (var_name, fname) in snap_meta["files"]
        path = joinpath(dir, fname)
        isfile(path) || error("load_snapshot_values: $path missing")
        bytes = read(path)
        values[var_name] = collect(reinterpret(Float64, bytes))
    end
    return values
end


# ---------------------------------------------------------------------------
# Shared exporter — reads top-level + data + results manifests, writes VTU/PVD
# ---------------------------------------------------------------------------

"""
    finch_export(project_dir; format = :vtu, viz_mode = :sub_cells)

Read the Finch project at `project_dir` (containing `manifest.json`,
`data/`, and `results/`) and write the user-facing visualisation:

  - For a single snapshot   → `results/<problem>.vtu`
  - For a time series       → `results/<problem>.pvd` plus
                               `results/<problem>_<frame>.vtu` per frame

**Memory**: snapshots are loaded **one at a time** through a Julia
generator passed to `write_vtk_series` — each `.bin` is GC-eligible
as soon as the writer finishes its frame, so peak resident memory is
`~per-snapshot × 1` instead of `~per-snapshot × num_snapshots`. For
long trajectories this is the key win over the previous eager-load
implementation.

(An earlier draft also threaded the per-frame work; benchmarks
showed the lock + scheduler overhead dwarfed the per-frame cost for
typical FEM sizes, so the exporter is intentionally sequential.
If a future workload genuinely needs parallel emission, do it on
top of this — keep this layer simple.)

The exporter is the only consumer of `WriteVTK.jl` in the
post-iter-2k design — backends only know how to dump
`results/<var>_step<k>.bin` and the small JSON manifest.
"""
function finch_export(project_dir::AbstractString;
                      format::Symbol     = :vtu,
                      viz_mode::Symbol   = :sub_cells)
    isdir(project_dir) || error("finch_export: directory $project_dir does not exist")

    top_path = joinpath(project_dir, "manifest.json")
    isfile(top_path) || error("finch_export: top-level $top_path missing")
    top = JSON.parsefile(top_path)
    problem = get(top, "problem", "finch_problem")::AbstractString

    data_dir = joinpath(project_dir, top["paths"]["data"])
    _, _, grid, refels = load_finch_data(data_dir)

    results_dir = joinpath(project_dir, top["paths"]["results"])
    isdir(results_dir) || error(
        "finch_export: results dir $results_dir not present — run `bash $project_dir/run.sh` first")

    # Manifest-only read; per-snapshot bins are loaded lazily inside
    # the generator below.
    var_meta, snap_metas = read_results_manifest(results_dir)
    n = length(snap_metas)
    n == 0 && error("finch_export: $results_dir/manifest.json has no snapshots")

    format === :vtu || error("finch_export: unsupported format :$format (only :vtu for now)")

    if n == 1
        snap   = snap_metas[1]
        values = load_snapshot_values(results_dir, snap)
        vars   = _build_snapshot_vars(grid, var_meta, values)
        path   = joinpath(results_dir, problem)
        return write_vtk(path, grid, refels[1], vars;
                         viz_mode = viz_mode,
                         time     = Float64(snap["t"]))
    end

    # Time series — lazy generator. Each iteration loads one `.bin`
    # and yields a `(t, vars)` tuple; the previous iteration's
    # buffers become GC-eligible before the next read starts.
    basename = joinpath(results_dir, problem)
    snap_iter = ((Float64(s["t"]),
                  _build_snapshot_vars(grid, var_meta,
                                        load_snapshot_values(results_dir, s)))
                 for s in snap_metas)
    return write_vtk_series(basename, grid, refels[1], snap_iter; viz_mode = viz_mode)
end

# Build temporary `Variable`s from a snapshot's flat Float64 buffers.
# The writer (`vtk.jl::_attach_point_data!`) only reads `.name` and
# `.values`; the other fields just need to exist with valid types.
function _build_snapshot_vars(grid::Grid,
                               var_meta::AbstractVector,
                               values::Dict{String, Vector{Float64}})
    out = Variable[]
    for vm in var_meta
        name       = Symbol(vm["name"])
        components = Int(vm["components"])
        nnodes     = grid.nnodes
        flat = values[String(name)]
        length(flat) == components * nnodes || error(
            "finch_export: variable :$(name) has $(length(flat)) values; expected $(components * nnodes)")
        mat = Matrix{Float64}(undef, components, nnodes)
        @inbounds for c in 1:components, n in 1:nnodes
            mat[c, n] = flat[(c - 1) * nnodes + n]
        end
        # Synthetic Variable — only `name` + `values` are read by the writer.
        push!(out, Variable(name, components, components == 1 ? VAR_SCALAR : VAR_VECTOR, mat))
    end
    return out
end

# ---------------------------------------------------------------------------
# Top-level manifest helpers
# ---------------------------------------------------------------------------

"""
    write_top_manifest(project_dir; problem, target, dim, components,
                       variables, time_stepping, paths)

Write `<project_dir>/manifest.json` (the top-level project manifest,
see `docs/specs/07_output.md`). All backends call this when they emit
a project so the shared exporter can locate everything.
"""
function write_top_manifest(project_dir::AbstractString;
                            problem::AbstractString,
                            target::AbstractString,
                            dim::Integer,
                            components::Integer,
                            variables::AbstractVector,
                            time_stepping = nothing,
                            paths::AbstractDict)
    m = Dict{String,Any}(
        "format_version" => _DUMP_FORMAT_VERSION,
        "problem"        => String(problem),
        "target"         => String(target),
        "dim"            => Int(dim),
        "components"     => Int(components),
        "variables"      => collect(variables),
        "time_stepping"  => time_stepping,
        "paths"          => Dict{String,String}(String(k) => String(v) for (k, v) in paths),
        "exporter"       => Dict{String,Any}(
            "tool"           => "finch_export",
            "default_format" => "vtu",
        ),
    )
    mkpath(project_dir)
    path = joinpath(project_dir, "manifest.json")
    open(path, "w") do io
        JSON.print(io, m, 2)
    end
    return path
end
