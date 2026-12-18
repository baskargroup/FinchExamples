#==============================================================================
output/load_finch_data.jl

Companion loader to `export_data.jl`. Reads the on-disk format described
in `docs/specs/06_data_export.md` back into Julia-native structs.

Use cases:
  - Round-trip tests of the disk format (export → load → compare).
  - Inspection of exported data without re-running the original problem.
  - Future tooling that consumes the format.

For non-Julia targets (C++, etc.) each target ships its own loader
implementation; this is the Julia reference.
==============================================================================#

using JSON

"""
    load_finch_data(dir) -> (manifest, mesh, grid, refels)

Reads the directory created by `export_mesh_data(...)`. Returns:
  - `manifest::AbstractDict{String,Any}` — exact contents of manifest.json
    (returned as a `JSON.Object{String,Any}` by JSON.jl; behaves like
    a `Dict` for indexing / `get` / `haskey`).
  - `mesh::MeshData`
  - `grid::Grid`
  - `refels::Vector{Refel}`
"""
function load_finch_data(dir::AbstractString)
    isdir(dir) || error("load_finch_data: directory $dir does not exist")
    manifest_path = joinpath(dir, "manifest.json")
    isfile(manifest_path) || error("load_finch_data: $manifest_path missing")
    manifest = JSON.parsefile(manifest_path)

    fv = manifest["finch_format_version"]
    fv == 3 || error("load_finch_data: format version $fv not supported (expected 3)")

    mesh   = _load_mesh(dir, manifest)
    refels = _load_refels(dir, manifest)
    grid   = _load_grid(dir, manifest, mesh)

    return manifest, mesh, grid, refels
end

# ---- mesh ---------------------------------------------------------------

function _load_mesh(dir::AbstractString, manifest::AbstractDict)
    files   = manifest["files"]
    dim     = Int(manifest["dim"])
    nx      = Int(manifest["nx"])
    nel     = Int(manifest["nel"])
    max_nv  = Int(manifest["max_nv_per_elem"])
    n_bids  = Int(manifest["n_bids"])

    mesh = MeshData(dim, nx, nel; nv_per_elem_max = max_nv)
    mesh.nodes        = _read_binary(dir, files["mesh_nodes"])
    mesh.elements     = _read_binary(dir, files["mesh_elements"])
    mesh.nv_per_elem  = collect(Int, _read_binary(dir, files["mesh_nv_per_elem"]))
    elem_kind_ints    = _read_binary(dir, files["mesh_elem_kind"])
    mesh.elem_kind    = MeshKind[MeshKind(Int(k)) for k in elem_kind_ints]

    mesh.bdry_faces = [BdryFace[] for _ in 1:n_bids]
    for bid in 1:n_bids
        key = "mesh_bdry_face_$bid"
        haskey(files, key) || continue
        flat = _read_binary(dir, files[key])
        _decode_bdry_faces!(mesh.bdry_faces[bid], flat)
    end
    return mesh
end

function _decode_bdry_faces!(out::Vector{BdryFace}, flat::Vector{Int32})
    n_faces = Int(flat[1])
    pos = 2
    for _ in 1:n_faces
        e   = Int(flat[pos]); pos += 1
        lf  = Int(flat[pos]); pos += 1
        nv  = Int(flat[pos]); pos += 1
        verts = Int[Int(flat[pos + i - 1]) for i in 1:nv]
        pos += nv
        push!(out, BdryFace(e, lf, verts))
    end
    return out
end

# ---- grid ---------------------------------------------------------------

function _load_grid(dir::AbstractString, manifest::AbstractDict, mesh::MeshData)
    files  = manifest["files"]
    nnodes = Int(manifest["nnodes"])
    n_bids = Int(manifest["n_bids"])
    Np     = Int(files["grid_loc2glb"]["shape"][1])

    g = Grid(mesh.dim, nnodes, mesh.nel, Np, n_bids)
    g.nodes      = _read_binary(dir, files["grid_nodes"])
    g.loc2glb    = collect(Int, _read_binary(dir, files["grid_loc2glb"]))
    g.elem_refel = collect(Int, _read_binary(dir, files["grid_elem_refel"]))
    if haskey(files, "grid_geo2dof")
        g.geo_nodes = _read_binary(dir, files["grid_geo_nodes"])
        g.loc2geo   = collect(Int, _read_binary(dir, files["grid_loc2geo"]))
        g.geo2dof   = collect(Int, _read_binary(dir, files["grid_geo2dof"]))
    end
    for bid in 1:n_bids
        nodes_key = "grid_bdry_nodes_$bid"
        if haskey(files, nodes_key)
            g.bdry_nodes[bid] = collect(Int, _read_binary(dir, files[nodes_key]))
        end
        faces_key = "grid_bdry_face_list_$bid"
        if haskey(files, faces_key)
            flat = _read_binary(dir, files[faces_key])    # Int32 (2, N)
            n = size(flat, 2)
            g.bdry_face_list[bid] = Tuple{Int,Int}[(Int(flat[1, i]), Int(flat[2, i])) for i in 1:n]
        end
    end
    # Restriction maps are cheaper to rebuild than to round-trip (the
    # exported form is D-expanded / 0-based; the Grid form is node-level).
    _build_restriction_maps!(g)
    return g
end

# ---- refels -------------------------------------------------------------

function _load_refels(dir::AbstractString, manifest::AbstractDict)
    refel_list = manifest["refel"]["list"]
    refels = Refel[]
    files  = manifest["files"]
    for entry in refel_list
        idx = Int(entry["index"])
        prefix = "refel_$idx"
        kind_str = entry["kind"]
        kind = _parse_mesh_kind(kind_str)
        dim     = Int(entry["dim"])
        N       = Int(entry["N"])
        Np      = Int(entry["Np"])
        Nq      = Int(entry["Nq"])
        Nv      = Int(entry["Nv"])
        nfaces  = Int(entry["nfaces"])
        Nq_face = Int(entry["Nq_face"])

        r = Refel(
            dim, N, Np, Nq, nfaces, kind,
            _read_binary(dir, files["$(prefix)_nodes"]),
            _read_binary(dir, files["$(prefix)_qnodes"]),
            collect(Float64, _read_binary(dir, files["$(prefix)_qweights"])),
            _read_binary(dir, files["$(prefix)_Q"]),
            _read_binary(dir, files["$(prefix)_Qr"]),
            _read_binary(dir, files["$(prefix)_Qs"]),
            _read_binary(dir, files["$(prefix)_Qt"]),
            _read_binary(dir, files["$(prefix)_Qhess"]),
            Nv,
            _read_binary(dir, files["$(prefix)_vN"]),
            _read_binary(dir, files["$(prefix)_vNgrad"]),
            Nq_face,
            collect(Float64, _read_binary(dir, files["$(prefix)_face_qweights"])),
            _read_binary(dir, files["$(prefix)_face_qnodes"]),
            _read_binary(dir, files["$(prefix)_face_Q"]),
            _read_binary(dir, files["$(prefix)_face_Qr"]),
            _read_binary(dir, files["$(prefix)_face_Qs"]),
            _read_binary(dir, files["$(prefix)_face_Qt"]),
            _read_binary(dir, files["$(prefix)_face_vN"]),
            _read_binary(dir, files["$(prefix)_face_vNgrad"]),
            _read_binary(dir, files["$(prefix)_face_normal_ref"]),
        )
        push!(refels, r)
    end
    return refels
end

function _parse_mesh_kind(s::AbstractString)
    s == "MESH_LINE" && return MESH_LINE
    s == "MESH_QUAD" && return MESH_QUAD
    s == "MESH_TRI"  && return MESH_TRI
    s == "MESH_HEX"  && return MESH_HEX
    s == "MESH_TET"  && return MESH_TET
    error("unknown MESH kind: $s")
end

# ---- file readers --------------------------------------------------------

function _read_binary(dir::AbstractString, entry::AbstractDict)
    path  = joinpath(dir, entry["path"])
    dtype = entry["dtype"]
    shape = tuple(Int.(entry["shape"])...)
    T = dtype == "f64" ? Float64 :
        dtype == "f32" ? Float32 :
        dtype == "i32" ? Int32   :
        dtype == "i64" ? Int64   :
        error("unsupported dtype: $dtype")
    n_elts = prod(shape)
    raw = open(path, "r") do io
        read!(io, Vector{T}(undef, n_elts))
    end
    return length(shape) == 1 ? raw : reshape(raw, shape)
end

