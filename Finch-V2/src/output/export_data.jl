#==============================================================================
output/export_data.jl

Disk export of mesh / grid / refel data and restriction maps. The format
is documented in `docs/specs/06_data_export.md`: one directory per
problem, holding `manifest.json` plus raw little-endian binary arrays.

Every emitted project carries it: `solve(...)` writes the data once, and
the project's loader (Julia `load_problem`, C++ `finch_loader`) reads it
back at run time.

Mirrors `load_finch_data.jl`, which is the round-trip / inspection
loader on the Julia side.
==============================================================================#

using JSON

# The manifest carries only finite numbers (sizes, ids), so strict JSON
# (what the C++ `nlohmann/json` loader expects) needs no NaN/Inf encoding.

"""
    export_mesh_data(ctx, dir)

Write the FinchContext's mesh / grid / refel(s) and the node-level
restriction maps to `dir` (programs add their components themselves, see
fem/dofmap.jl). The directory is created if it doesn't exist; existing
files are overwritten.
"""
function export_mesh_data(ctx::FinchContext, dir::AbstractString)
    isdir(dir) || mkpath(dir)
    ctx.mesh  === nothing && error("export_mesh_data: no mesh built")
    ctx.grid  === nothing && error("export_mesh_data: no grid built")
    isempty(ctx.refels)  && error("export_mesh_data: no refel registered")

    mesh  = ctx.mesh::MeshData
    grid  = ctx.grid::Grid
    files = Dict{String,Any}()

    # ---- mesh arrays ------------------------------------------------------
    _write_binary(files, dir, "mesh_nodes",        mesh.nodes,        "f64")
    _write_int_array(files, dir, "mesh_elements",  mesh.elements)
    _write_int_array(files, dir, "mesh_nv_per_elem", mesh.nv_per_elem)
    _write_int_array(files, dir, "mesh_elem_kind", Int32[Int32(Int(k)) for k in mesh.elem_kind])
    for (bid, faces) in enumerate(mesh.bdry_faces)
        _export_bdry_faces!(files, dir, bid, faces)
    end

    # ---- grid arrays ------------------------------------------------------
    _write_binary(files, dir, "grid_nodes",       grid.nodes,        "f64")
    _write_int_array(files, dir, "grid_loc2glb",  grid.loc2glb)
    _write_int_array(files, dir, "grid_elem_refel", grid.elem_refel)
    if is_periodic(grid)          # geometric view, for output (see Grid)
        _write_binary(files, dir, "grid_geo_nodes",  grid.geo_nodes, "f64")
        _write_int_array(files, dir, "grid_loc2geo", grid.loc2geo)
        _write_int_array(files, dir, "grid_geo2dof", grid.geo2dof)
    end
    for (bid, nodes) in enumerate(grid.bdry_nodes)
        _write_int_array(files, dir, "grid_bdry_nodes_$bid", nodes)
    end
    for (bid, faces) in enumerate(grid.bdry_face_list)
        # Flatten Vector{Tuple{Int,Int}} → 2 × N Int32 matrix.
        n = length(faces)
        flat = zeros(Int32, 2, n)
        @inbounds for (i, (e, lf)) in enumerate(faces)
            flat[1, i] = Int32(e); flat[2, i] = Int32(lf)
        end
        _write_binary(files, dir, "grid_bdry_face_list_$bid", flat, "i32")
    end

    # ---- node-level restriction maps (grid/types.jl `ElemRestriction`) ----
    _export_restriction_maps!(files, dir, grid)

    # ---- refel arrays -----------------------------------------------------
    refel_list = []
    for (idx, refel) in enumerate(ctx.refels)
        push!(refel_list, _export_refel!(files, dir, idx, refel))
    end

    # ---- assemble manifest ------------------------------------------------
    manifest = Dict{String,Any}(
        "finch_format_version" => 3,
        "dim"                  => mesh.dim,
        "nx"                   => mesh.nx,
        "nel"                  => mesh.nel,
        "nnodes"               => grid.nnodes,
        "max_nv_per_elem"      => size(mesh.elements, 1),
        "n_bids"               => length(mesh.bdry_faces),
        "refel"                => Dict("count" => length(ctx.refels), "list" => refel_list),
        "files"                => files,
    )
    open(joinpath(dir, "manifest.json"), "w") do io
        JSON.print(io, manifest, 2)
        write(io, "\n")
    end
    _vlog(ctx, "export_mesh_data: wrote $(length(files)) binary files + manifest.json to $dir")
    return dir
end

# ---- per-piece helpers --------------------------------------------------

# `_write_binary` writes the underlying buffer of an AbstractArray in
# native (column-major) layout. Shape goes into the manifest.
function _write_binary(files, dir, name::String, arr::AbstractArray, dtype::String)
    path = name * ".bin"
    open(joinpath(dir, path), "w") do io
        write(io, arr)
    end
    files[name] = Dict("path" => path, "dtype" => dtype, "shape" => collect(size(arr)))
end

# Int → Int32 before writing (so the binary layout is portable to C++/Cuda/etc.
# without 8-byte integers everywhere). Index data holds node / DOF ids and
# element-vector positions, which stay below 2³¹ until the element matrices
# alone would need about a terabyte; IREE itself indexes larger tensors fine.
function _write_int_array(files, dir, name::String, arr)
    eltype(arr) === Int32 && return _write_binary(files, dir, name, arr, "i32")
    isempty(arr) || maximum(abs, arr) <= typemax(Int32) ||
        error("export: $name holds values past 2³¹ — larger than Finch's 32-bit index data allows")
    _write_binary(files, dir, name, Int32.(arr), "i32")
end

# Boundary faces: flat layout per BID.
#   header_int :  N (number of faces)
#   per face   :  element id, local_face_id, n_verts, vert_1, …, vert_{n_verts}
# All Int32. We emit each BID into a separate file so the layout is
# trivial to read; the per-BID format is "header N, then N face records".
function _export_bdry_faces!(files, dir, bid::Int, faces::Vector{BdryFace})
    name = "mesh_bdry_face_$bid"
    path = name * ".bin"
    total_ints = 1
    for f in faces
        total_ints += 3 + length(f.verts)
    end
    buf = zeros(Int32, total_ints)
    buf[1] = Int32(length(faces))
    pos = 2
    @inbounds for f in faces
        buf[pos]   = Int32(f.element); pos += 1
        buf[pos]   = Int32(f.local_face); pos += 1
        buf[pos]   = Int32(length(f.verts)); pos += 1
        for v in f.verts
            buf[pos] = Int32(v); pos += 1
        end
    end
    open(joinpath(dir, path), "w") do io
        write(io, buf)
    end
    files[name] = Dict("path" => path, "dtype" => "i32",
                      "shape" => [total_ints], "n_faces" => length(faces))
end

# Refel: write every shape-function matrix + quadrature weights + face
# data into separate files. Manifest entry summarises sizes.
function _export_refel!(files, dir, idx::Int, refel::Refel)
    prefix = "refel_$idx"
    _write_binary(files, dir, "$(prefix)_Q",        refel.Q,        "f64")
    _write_binary(files, dir, "$(prefix)_Qr",       refel.Qr,       "f64")
    _write_binary(files, dir, "$(prefix)_Qs",       refel.Qs,       "f64")
    _write_binary(files, dir, "$(prefix)_Qt",       refel.Qt,       "f64")
    _write_binary(files, dir, "$(prefix)_Qhess",    refel.Qhess,    "f64")
    _write_binary(files, dir, "$(prefix)_qweights", refel.qweights, "f64")
    _write_binary(files, dir, "$(prefix)_qnodes",   refel.qnodes,   "f64")
    _write_binary(files, dir, "$(prefix)_nodes",    refel.nodes,    "f64")
    _write_binary(files, dir, "$(prefix)_vN",       refel.vN,       "f64")
    _write_binary(files, dir, "$(prefix)_vNgrad",   refel.vNgrad,   "f64")
    _write_binary(files, dir, "$(prefix)_face_qweights", refel.face_qweights, "f64")
    _write_binary(files, dir, "$(prefix)_face_qnodes",   refel.face_qnodes,   "f64")
    _write_binary(files, dir, "$(prefix)_face_Q",        refel.face_Q,        "f64")
    _write_binary(files, dir, "$(prefix)_face_Qr",       refel.face_Qr,       "f64")
    _write_binary(files, dir, "$(prefix)_face_Qs",       refel.face_Qs,       "f64")
    _write_binary(files, dir, "$(prefix)_face_Qt",       refel.face_Qt,       "f64")
    _write_binary(files, dir, "$(prefix)_face_vN",       refel.face_vN,       "f64")
    _write_binary(files, dir, "$(prefix)_face_vNgrad",   refel.face_vNgrad,   "f64")
    _write_binary(files, dir, "$(prefix)_face_normal_ref", refel.face_normal_ref, "f64")

    return Dict{String,Any}(
        "index"    => idx,
        "kind"     => string(refel.kind),
        "N"        => refel.N,
        "Np"       => refel.Np,
        "Nq"       => refel.Nq,
        "Nv"       => refel.Nv,
        "nfaces"   => refel.nfaces,
        "Nq_face"  => refel.Nq_face,
        "dim"      => refel.dim,
    )
end

# Node-level restriction maps: the volume CSR transpose (the gather is
# `grid_loc2glb`) and, per boundary with faces, the face gather as an
# (n_faces, Np) matrix plus its CSR transpose. The CSR offsets are written
# as per-node starts (0-based, without the trailing total, which is the
# index count); indices are 1-based E-positions, gathers 1-based nodes.
function _export_restriction_maps!(files::Dict{String,Any}, dir::AbstractString, grid::Grid)
    Np = size(grid.loc2glb, 1)
    _write_int_array(files, dir, "node_scatter_starts", grid.restriction.offsets[1:end-1])
    _write_int_array(files, dir, "node_scatter_indices", grid.restriction.indices)
    for (bid, r) in enumerate(grid.face_restriction)
        isempty(r.gather) && continue
        _write_int_array(files, dir, "face_nodes_$bid", reshape(r.gather, :, Np))
        _write_int_array(files, dir, "node_face_scatter_starts_$bid", r.offsets[1:end-1])
        _write_int_array(files, dir, "node_face_scatter_indices_$bid", r.indices)
    end
    return nothing
end
