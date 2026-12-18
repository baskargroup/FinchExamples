# Module: data export (mesh / grid / refel → disk)

Files: `src/output/export_data.jl`, plus per-target loader templates
under `src/codegen/loaders/`.

## Why a disk format

Finch v2 builds the `MeshData`, `Grid`, and `Refel` structs in Julia
during `mesh(...)` / `function_space(...)`. For the Julia target those
structs are passed to the generated kernel as in-memory function
arguments. For *out-of-process* targets (C++, CUDA, MLIR, Dendrite)
the arrays have to cross the Julia ↔ target boundary somehow.

The options were inline-embedding the numbers in generated source,
target-side mesh re-builders, and disk export with thin loaders. Disk
export is the only one that scales beyond toy problems *and* handles
unstructured GMSH meshes cleanly. See `docs/specs/04_fem_ir.md` and the
codegen doc for the architectural rationale.

This document specifies **what gets exported, in what format**.

## Layout on disk

The exporter writes one directory per problem:

```
<basename>_data/
    manifest.json         — small metadata header (sizes, dtypes, file list)
    mesh_nodes.bin        — Float64 (dim × nx)
    mesh_elements.bin     — Int32   (max_nv_per_elem × nel)
    mesh_nv_per_elem.bin  — Int32   (nel)
    mesh_elem_kind.bin    — Int32   (nel)         # enum integer per element
    bdry_face_<bid>.bin   — Int32   (3 × N_bid)   # (element, local_face_id, n_verts) followed by verts (Int32)
    grid_nodes.bin        — Float64 (dim × nnodes)
    grid_loc2glb.bin      — Int32   (Np × nel)
    grid_elem_refel.bin   — Int32   (nel)
    grid_bdry_nodes_<bid>.bin       — Int32   (N_bid_nodes)
    grid_bdry_face_list_<bid>.bin   — Int32   (2 × N_bid_faces)   # (elem, local_face)
    node_scatter_starts.bin              — Int32   (nnodes)            # CSR transpose of grid_loc2glb
    node_scatter_indices.bin             — Int32   (Np·nel)            # 1-based E-positions per node
    face_nodes_<bid>.bin                 — Int32   (N_bid_faces × Np)  # face gather, 1-based nodes
    node_face_scatter_starts_<bid>.bin   — Int32   (nnodes)
    node_face_scatter_indices_<bid>.bin  — Int32   (Np · N_bid_faces)
    refel_<i>_<field>.bin           — Float64 / Int32 per refel field
```

The restriction maps are node-level, MFEM-`ElementRestriction`-style
(`ElemRestriction`, grid/types.jl): the gather (`grid_loc2glb`, or
`face_nodes_<bid>`) sends E-vector positions to global nodes; the scatter
arrays are its CSR transpose — for each node, the contiguous range of
E-positions that accumulate into it:

    scattered[n] = Σ_{p = starts[n] .. starts[n+1]-1} evec[indices[p+1]]

`starts` are the CSR offsets without the trailing total (the index count),
so a kernel can read the whole array. E-vector flat order is the Julia
column-major linearisation of the `(nel, Np)` / `(N_faces, Np)` tensors
(which coincides with the MLIR `tensor.collapse_shape` order of their
reversed shapes). The maps carry no components: each program expands them
for its own in its `:geometry` phase (`restriction_maps_ir`,
fem/dofmap.jl), so one data set serves programs of any component count.

Every binary file is a **headerless raw little-endian array**. Shape
and dtype are recorded in `manifest.json`. There is no per-file checksum;
loaders are expected to validate sizes against the manifest after read.

## Manifest schema

```json
{
  "finch_format_version": 3,
  "dim":              2,
  "nx":               1089,
  "nel":              1024,
  "nnodes":           4225,
  "max_nv_per_elem":  4,
  "components":       1,
  "refel": {
    "count": 1,
    "list": [
      {
        "index":   1,
        "kind":    "MESH_QUAD",
        "N":       2,
        "Np":      9,
        "Nq":      9,
        "Nv":      4,
        "nfaces":  4,
        "Nq_face": 3
      }
    ]
  },
  "n_bids": 4,
  "files": {
    "mesh_nodes":     {"path": "mesh_nodes.bin",     "dtype": "f64", "shape": [2, 1089]},
    "mesh_elements":  {"path": "mesh_elements.bin",  "dtype": "i32", "shape": [4, 1024]},
    "grid_nodes":     {"path": "grid_nodes.bin",     "dtype": "f64", "shape": [2, 4225]},
    "grid_loc2glb":   {"path": "grid_loc2glb.bin",   "dtype": "i32", "shape": [9, 1024]},
    "grid_bid":       {"path": "grid_bid.bin",       "dtype": "i32", "shape": [4225]},
    "refel_1_Q":      {"path": "refel_1_Q.bin",      "dtype": "f64", "shape": [9, 9]},
    "refel_1_Qr":     {"path": "refel_1_Qr.bin",     "dtype": "f64", "shape": [9, 9]},
    "refel_1_Qs":     {"path": "refel_1_Qs.bin",     "dtype": "f64", "shape": [9, 9]},
    "refel_1_Qhess":  {"path": "refel_1_Qhess.bin",  "dtype": "f64", "shape": [2, 2, 9, 9]},
    "refel_1_qweights":   {"path": "refel_1_qweights.bin", "dtype": "f64", "shape": [9]},
    "refel_1_face_Q":     {"path": "refel_1_face_Q.bin",   "dtype": "f64", "shape": [3, 9, 4]},
    "...": "more entries"
  }
}
```

### Field semantics

- **`finch_format_version`** — single integer; bump on incompatible
  format changes. Loaders refuse mismatched versions.
- **`dim`, `nx`, `nel`, `nnodes`** — sizes that drive loader allocations.
- **`max_nv_per_elem`** — width of `mesh_elements`; padded for mixed-element meshes.
- **`refel.list`** — array of refel descriptors; multi-element meshes
  will eventually use more than one. Each entry's binary arrays live
  under `refel_<index>_<field>.bin`.
- **`n_bids`** — number of declared boundary IDs. Loaders iterate
  `bid ∈ 1:n_bids` and look up `bdry_face_<bid>` etc.
- **`files`** — the authoritative table of every binary file. Each entry
  has `path` (relative to the data directory), `dtype` (`"f64"`,
  `"i32"`), and `shape`.

## Dtype map

| `dtype` in manifest | Julia type   | C++ type     | bytes / element |
|---------------------|--------------|--------------|------|
| `"f64"`             | `Float64`    | `double`     | 8 |
| `"f32"`             | `Float32`    | `float`      | 4 |
| `"i32"`             | `Int32`      | `int32_t`    | 4 |
| `"i64"`             | `Int64`      | `int64_t`    | 8 |

Today we only emit `f64` and `i32`. `f32` / `i64` are reserved for future
use (GPU half/single-precision flows, large-mesh global IDs > 2³¹).

## Coefficient / BC value handling

User-supplied functions are tricky because they need to execute in the
*target's* runtime, not Julia's. For each value (BC payload, IC, coef):

- **`Number`** — passes through as a JSON float.
- **`AbstractString`** — passes through as a JSON string. The target's
  generated source compiles this string into a target-language function
  (`coef_<name>` in C++ via `julia_expr_to_text(..., CPP_SYNTAX)`).
- **`Function`** — *not transportable across language boundaries*.
  Disk-exporting a Julia closure would only work if the target itself
  ran Julia. For non-Julia targets, the exporter rejects raw `Function`
  values for coefficients / BCs / ICs and asks the user to supply a
  string expression instead.

For the Julia target this rejection is bypassed — closures fly through
in-memory via `UserCallable`, as today.

## Endianness and portability

All `.bin` files are written in the host's native byte order, but
v2 only runs on little-endian platforms (x86_64, AArch64) so this is a
non-issue today. If we ever need to support big-endian generation /
consumption, an `"endianness"` field in the manifest declares it and
loaders byte-swap on mismatch.

## Loader contract

A loader in target language `<X>` exposes one function:

```
load_finch_data(dir) -> (Mesh, Grid, Refel[, more])
```

It reads `manifest.json`, allocates target-native structs, and `fread`s
the `.bin` files into them. The structures match the target's native
layout (column-major for C++/Eigen, struct-of-arrays for MATLAB).

Shipped loaders:

- **Julia** — `src/output/load_finch_data.jl`. Used by round-trip tests
  and by users who want to inspect exported data without re-running the
  full simulation.
- **C++** — `src/codegen/helpers/cpp/finch_loader.{hpp,cpp}`. Header
  + implementation. Depends on Eigen (for vector / matrix structs
  the assembler consumes) and `nlohmann/json` (for the manifest).
- **MATLAB** — pending; see roadmap.

Future targets (CUDA, MLIR/Reactant) implement one each. The disk format
itself is the cross-language contract; loaders are thin (~100 LoC each).

## Versioning policy

`finch_format_version` is **major-only**. Incompatible changes (renames,
shape changes, new required fields) bump the version. Adding optional
fields (e.g., per-element labels, new refel kinds) is backward-compatible
and does *not* bump the version, but loaders must tolerate unknown keys.

When the version bumps:
- Loaders refuse loads of older versions with a typed error pointing at
  the format changelog.
- The exporter writes only the current version.
- Migration scripts (if needed) ship under `tools/`.
