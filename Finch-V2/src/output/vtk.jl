#==============================================================================
output/vtk.jl

VTK output via WriteVTK.jl.

Supports unstructured grids in 1/2/3-D. Two visualization modes:

  :sub_cells (default)
      For an order-N element, emit the linear sub-cells of its node
      lattice (N^dim of them), whose corners are the solution nodes.
      ParaView shows the order-N polynomial as a refined linear-cell grid
      that exactly hits every nodal value — the standard "linear
      sub-tessellation" trick.

  :element
      Emit one VTK cell per FEM element using the element's *vertex* nodes
      (no high-order nodes). Useful for inspecting mesh structure and
      boundary tagging — node values are sampled at corners only, so the
      polynomial is undersampled.

We deliberately do *not* emit `VTK_LAGRANGE_*` higher-order cells: their
node-ordering convention has historically varied across ParaView/VisIt/
VTK 8.x/9.x and is a recurring cross-tool bug source. Sub-tessellation is
dim-agnostic, lightweight, and reads correctly everywhere.

Time-series: pass a `WriteVTK.paraview_collection(...)` as `collection`.
==============================================================================#

using WriteVTK

"""
    write_vtk(path, grid, refel, vars;
              viz_mode  = :sub_cells,
              collection = nothing,
              time       = 0.0)
        -> Vector{String}     # absolute paths of files written

Write `vars` (a `Variable` or vector of variables) on `grid`, whose
elements are `refel`'s, to a VTK unstructured-grid file (`.vtu`). WriteVTK adds the `.vtu` suffix.

`viz_mode` chooses how high-order elements are emitted:

  - `:sub_cells` (default) — refined linear-cell sub-tessellation
                              that hits every LGL solution node
  - `:element`             — one VTK cell per FEM element (corners only)

`collection` may be a `WriteVTK.CollectionFile` for time-series (`.pvd`)
output; the frame is appended at `time`.
"""
function write_vtk(path::AbstractString,
                    grid::Grid,
                    refel::Refel,
                    vars;
                    viz_mode::Symbol = :sub_cells,
                    collection       = nothing,
                    time::Real       = 0.0)
    points, cells, point_filter = _vtk_geometry(grid, refel, viz_mode)
    paths = _emit_one_vtu(path, points, cells, point_filter, vars;
                          collection = collection, time = time)
    collection !== nothing && append!(paths, WriteVTK.vtk_save(collection))
    return paths
end

"""
    write_vtk_series(basename, grid, refel, snap_iter; viz_mode = :sub_cells)

Write a time series. `snap_iter` is any iterable yielding
`(time::Real, vars)` pairs — a `Vector` (eager caller) or a Julia
generator (lazy caller). Geometry is built **once** before the loop;
per-frame work is just one fresh `.vtu` write + a `.pvd` registration.
"""
function write_vtk_series(basename::AbstractString, grid::Grid, refel::Refel, snap_iter;
                          viz_mode::Symbol = :sub_cells)
    paths = String[]
    points, cells, point_filter = _vtk_geometry(grid, refel, viz_mode)
    pvd = WriteVTK.paraview_collection(basename)
    for (i, (t, vars)) in enumerate(snap_iter)
        frame = string(basename, "_", lpad(i, 5, '0'))
        append!(paths, _emit_one_vtu(frame, points, cells, point_filter, vars;
                                      collection = pvd, time = t))
    end
    append!(paths, WriteVTK.vtk_save(pvd))
    return paths
end

# Emit one `.vtu` from pre-built geometry. Caller computes
# (`points`, `cells`, `point_filter`) **once** via `_vtk_geometry` and
# threads them through; this helper just allocates a fresh VTU file,
# attaches the snapshot's per-variable data, optionally registers the
# frame in a `.pvd` collection, and closes the VTU. Used by both
# `write_vtk` (single snapshot) and `write_vtk_series` (loop body) so
# geometry construction never happens twice.
function _emit_one_vtu(path, points, cells, point_filter, vars;
                       collection = nothing, time::Real = 0.0)
    vlist = vars isa Variable ? [vars] : collect(vars)
    vtk = WriteVTK.vtk_grid(path, points, cells)
    for v in vlist
        _attach_point_data!(vtk, v, point_filter)
    end
    if collection !== nothing
        collection[Float64(time)] = vtk
    end
    return WriteVTK.vtk_save(vtk)
end

# ---- internals -----------------------------------------------------------

const _MeshCellVec = Vector{WriteVTK.MeshCell{WriteVTK.VTKCellType, Vector{Int}}}

# Returns (points::Matrix{Float64}, cells::_MeshCellVec, point_filter)
# where point_filter is either nothing (use all grid nodes) or a
# Vector{Int} mapping VTK-point-id → grid-node-id. Cells are built on the
# geometric nodes, so on a periodic grid both copies of a seam node are
# points (with the same value) and no cell wraps across the domain.
function _vtk_geometry(grid::Grid, refel::Refel, viz_mode::Symbol)
    if viz_mode === :sub_cells
        nodes  = geo_nodes(grid)
        points = _pad_to_3d(nodes, grid.dim, size(nodes, 2))
        cells  = _build_subcells(grid, refel)
        return points, cells, is_periodic(grid) ? grid.geo2dof : nothing
    elseif viz_mode === :element
        return _build_element_view(grid, refel)
    else
        error("write_vtk: unknown viz_mode $(repr(viz_mode)) — use :sub_cells or :element")
    end
end

function _pad_to_3d(coords::AbstractMatrix, dim::Int, n::Int)
    out = zeros(Float64, 3, n)
    @inbounds for i in 1:n, d in 1:dim
        out[d, i] = coords[d, i]
    end
    return out
end

const _VTK_CELL = Dict(MESH_LINE => WriteVTK.VTKCellTypes.VTK_LINE,
                       MESH_QUAD => WriteVTK.VTKCellTypes.VTK_QUAD,
                       MESH_HEX  => WriteVTK.VTKCellTypes.VTK_HEXAHEDRON,
                       MESH_TRI  => WriteVTK.VTKCellTypes.VTK_TRIANGLE,
                       MESH_TET  => WriteVTK.VTKCellTypes.VTK_TETRA)

# ---- :sub_cells mode -----------------------------------------------------

function _build_subcells(grid::Grid, refel::Refel)
    l2g = loc2geo(grid)
    ctype = _VTK_CELL[refel.kind]
    local_cells = _local_subcells(refel.kind, refel.N)
    cells = _MeshCellVec()
    sizehint!(cells, grid.nel * length(local_cells))
    @inbounds for e in 1:grid.nel, c in local_cells
        push!(cells, WriteVTK.MeshCell(ctype, [l2g[i, e] for i in c]))
    end
    return cells
end

# The linear sub-cells of one element, as local node ids: the cells of its
# node lattice (refel/lattice.jl). Tensor elements give N^dim segments,
# quads or hexes; a triangle N² triangles (upright and inverted); a tet N³
# tets — an upright one at every lattice point, an inverted one where it
# fits, and the octahedron between them cut into four along a diagonal.
function _local_subcells(kind::MeshKind, N::Int)
    L = node_lattice(kind, N)
    id = Dict(Tuple(L[:, i]) => i for i in axes(L, 2))
    at(p...) = id[p]
    kind == MESH_LINE && return [[at(a), at(a + 1)] for a in 0:N-1]
    kind == MESH_QUAD && return [[at(a, b), at(a + 1, b), at(a + 1, b + 1), at(a, b + 1)]
                                 for b in 0:N-1 for a in 0:N-1]
    kind == MESH_HEX  && return [[at(a, b, c), at(a + 1, b, c), at(a + 1, b + 1, c), at(a, b + 1, c),
                                  at(a, b, c + 1), at(a + 1, b, c + 1), at(a + 1, b + 1, c + 1),
                                  at(a, b + 1, c + 1)]
                                 for c in 0:N-1 for b in 0:N-1 for a in 0:N-1]
    if kind == MESH_TRI
        up   = [[at(i, j), at(i + 1, j), at(i, j + 1)] for j in 0:N-1 for i in 0:N-1-j]
        down = [[at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)] for j in 0:N-2 for i in 0:N-2-j]
        return [up; down]
    end
    cells = Vector{Vector{Int}}()
    tet!(ps...) = push!(cells, _positive_tet(L, [id[p] for p in ps]))
    for k in 0:N-1, j in 0:N-1-k, i in 0:N-1-j-k
        p = (i, j, k)
        e1, e2, e3 = p .+ (1, 0, 0), p .+ (0, 1, 0), p .+ (0, 0, 1)
        tet!(p, e1, e2, e3)
        i + j + k <= N - 2 || continue
        d, f, g = p .+ (1, 1, 0), p .+ (1, 0, 1), p .+ (0, 1, 1)      # octahedron e1 e2 e3 d f g
        for (b, c) in ((e2, d), (d, f), (f, e3), (e3, e2))             # around the diagonal e1–g
            tet!(e1, g, b, c)
        end
        i + j + k <= N - 3 && tet!(d, f, g, p .+ (1, 1, 1))
    end
    return cells
end

# Order a sub-tet's nodes so its volume is positive (VTK_TETRA's convention).
function _positive_tet(L::Matrix{Int}, c::Vector{Int})
    a, b, d, e = (L[:, i] for i in c)
    det(hcat(b - a, d - a, e - a)) > 0 ? c : c[[1, 2, 4, 3]]
end

# ---- :element mode ------------------------------------------------------
#
# One VTK cell per element on its vertex nodes only (in vertex order, which
# is VTK's for every kind); data are sampled at the vertices.

function _build_element_view(grid::Grid, refel::Refel)
    l2g, nodes = loc2geo(grid), geo_nodes(grid)
    W = vertex_weights(refel.kind, refel.N)
    corner_locals = [findfirst(i -> W[v, i] > 0 && count(>(0), W[:, i]) == 1, axes(W, 2))
                     for v in axes(W, 1)]

    # Distinct grid nodes at the corners, numbered densely as VTK points.
    grid2vtk = Dict{Int,Int}()
    vtk_node_ids = Int[]   # vtk-id → grid-id
    @inbounds for e in 1:grid.nel, li in corner_locals
        gi = l2g[li, e]
        if !haskey(grid2vtk, gi)
            push!(vtk_node_ids, gi)
            grid2vtk[gi] = length(vtk_node_ids)
        end
    end
    points = _pad_to_3d(nodes[:, vtk_node_ids], grid.dim, length(vtk_node_ids))
    ctype = _VTK_CELL[refel.kind]
    cells = _MeshCellVec([WriteVTK.MeshCell(ctype, [grid2vtk[l2g[li, e]] for li in corner_locals])
                          for e in 1:grid.nel])
    return points, cells, is_periodic(grid) ? grid.geo2dof[vtk_node_ids] : vtk_node_ids
end

# ============================================================================
#                  Streaming trajectory writer (time-stepping)
# ============================================================================
#
# The trajectory writer dumps `<var>_step<k>.bin` and extends
# `results/manifest.json` per snapshot; `Finch.finch_export` turns the
# dump into VTU / PVD after the run (no WriteVTK at run time).

mutable struct TrajectoryWriter
    results_dir::String                     # target directory for *.bin + manifest
    var_name::Symbol
    D::Int
    snapshot_every::Int
    step_counter::Int                       # next step index (0-based)
    times::Vector{Float64}                  # times of frames actually written
end

# Initialise the streaming writer. `results_dir` is the project's
# `results/` directory (passed in as a kernel arg from main.jl).
function __finch_init_trajectory_writer(results_dir::AbstractString,
                                        var_name::Symbol,
                                        D::Int,
                                        snapshot_every::Int)
    mkpath(results_dir)
    return TrajectoryWriter(String(results_dir), var_name, D,
                             snapshot_every, 0, Float64[])
end

# Capture the IC snapshot (always written).
function __finch_capture_ic_frame!(state::TrajectoryWriter,
                                   t::Float64,
                                   u_curr::Vector{Float64})
    _dump_one_trajectory_frame!(state, t, u_curr; first_snapshot = true)
    return nothing
end

# Per-step snapshot — only writes when `ti % snapshot_every == 0`
# OR when this is the final step.
function __finch_maybe_write_step_frame!(state::TrajectoryWriter,
                                        ti::Int, Nsteps::Int,
                                        t::Float64,
                                        u_curr::Vector{Float64})
    if (ti % state.snapshot_every == 0) || (ti == Nsteps)
        _dump_one_trajectory_frame!(state, t, u_curr; first_snapshot = false)
    end
    return nothing
end

# No-op for the dump-format writer — every snapshot is already on disk.
function __finch_finalize_trajectory_writer!(state::TrajectoryWriter)
    return state.results_dir
end

# Internal: write `<var>_step<k>.bin` and extend `manifest.json`.
function _dump_one_trajectory_frame!(state::TrajectoryWriter,
                                      t::Float64,
                                      u_curr::Vector{Float64};
                                      first_snapshot::Bool)
    step = state.step_counter
    nnodes = div(length(u_curr), state.D)
    name = String(state.var_name)

    fname = string(name, "_step", step, ".bin")
    open(joinpath(state.results_dir, fname), "w") do io
        write(io, u_curr)
    end

    snap = Dict{String,Any}(
        "step"  => step,
        "t"     => Float64(t),
        "files" => Dict{String,String}(name => fname),
    )

    manifest_path = joinpath(state.results_dir, "manifest.json")
    manifest = if first_snapshot || !isfile(manifest_path)
        Dict{String,Any}(
            "format_version" => "1.0",
            "variables"      => Any[Dict{String,Any}(
                "name"       => name,
                "components" => state.D,
                "dofs"       => length(u_curr),
                "layout"     => "component_major",
            )],
            "snapshots"      => Any[snap],
        )
    else
        m = JSON.parsefile(manifest_path)
        push!(m["snapshots"], snap)
        m
    end
    open(manifest_path, "w") do io
        JSON.print(io, manifest, 2)
    end

    push!(state.times, Float64(t))
    state.step_counter += 1
    return nothing
end

# ---- point data ---------------------------------------------------------

function _attach_point_data!(vtk, v::Variable, point_filter)
    name = String(v.name)
    if point_filter === nothing
        if v.components == 1
            vtk[name] = vec(v.values[1, :])
        else
            vtk[name] = v.values
        end
    else
        if v.components == 1
            vtk[name] = [v.values[1, gi] for gi in point_filter]
        else
            sliced = zeros(Float64, v.components, length(point_filter))
            @inbounds for (vi, gi) in enumerate(point_filter), c in 1:v.components
                sliced[c, vi] = v.values[c, gi]
            end
            vtk[name] = sliced
        end
    end
end
