// Auto-shipped by Finch v2. See `docs/specs/06_data_export.md` for the
// on-disk format (manifest.json + raw binary array files).
#pragma once
#include <string>
#include <vector>
#include <cstdint>

namespace finch {

// Raw mesh: vertex coordinates + element connectivity.
struct Mesh {
    int dim;
    int nx;          // mesh vertex count
    int nel;
    int max_nv_per_elem;
    std::vector<double>  nodes;          // (dim, nx) flattened column-major
    std::vector<int32_t> elements;       // (max_nv_per_elem, nel)
    std::vector<int32_t> nv_per_elem;    // (nel)
    std::vector<int32_t> elem_kind;      // (nel)
    int n_bids = 0;
    // Per-BID flat array: header [N_faces] then per face [elem, local_face, nverts, verts...].
    std::vector<std::vector<int32_t>> bdry_faces;
};

// Assembly-ready grid: high-order LGL nodes + local-to-global map.
struct Grid {
    int dim;
    int nnodes;
    int nel;
    int Np;
    std::vector<double>  nodes;        // (dim, nnodes)
    std::vector<int32_t> loc2glb;      // (Np, nel)
    std::vector<int32_t> elem_refel;   // (nel)
    int n_bids = 0;
    std::vector<std::vector<int32_t>> bdry_nodes;      // per BID
    std::vector<std::vector<int32_t>> bdry_face_list;  // per BID; flat 2xN: (elem, local_face)

    // Node-level restriction maps (the kernels expand them per program):
    // the volume CSR transpose of loc2glb, and per BID the face gather and
    // its CSR transpose. Starts are 0-based CSR offsets without the total,
    // indices 1-based E-positions, gathers 1-based global nodes.
    std::vector<int32_t> node_scatter_starts;               // (nnodes)
    std::vector<int32_t> node_scatter_indices;              // (Np*nel)
    std::vector<std::vector<int32_t>> face_nodes;                 // per BID (n_faces, Np)
    std::vector<std::vector<int32_t>> node_face_scatter_starts;   // per BID (nnodes)
    std::vector<std::vector<int32_t>> node_face_scatter_indices;  // per BID (Np*n_faces)
};

// Reference element: shape function values + derivatives + face quadrature.
struct Refel {
    int dim, N, Np, Nq, Nv, nfaces, Nq_face;
    int kind;   // matches Julia MeshKind enum integer
    std::vector<double> Q, Qr, Qs, Qt;       // (Nq, Np)
    std::vector<double> Qhess;               // (dim, dim, Nq, Np)
    std::vector<double> qweights;            // (Nq)
    std::vector<double> qnodes;              // (dim, Nq)
    std::vector<double> nodes;               // (dim, Np)
    std::vector<double> vN;                  // (Nq, Nv)
    std::vector<double> vNgrad;              // (dim, Nq, Nv)
    std::vector<double> face_qweights;       // (Nq_face)
    std::vector<double> face_qnodes;         // (dim, Nq_face, nfaces)
    std::vector<double> face_Q;              // (Nq_face, Np, nfaces)
    std::vector<double> face_Qr, face_Qs, face_Qt;
    std::vector<double> face_vN;             // (Nq_face, Nv, nfaces)
    std::vector<double> face_vNgrad;         // (dim, Nq_face, Nv, nfaces)
    std::vector<double> face_normal_ref;     // (dim, nfaces)
};

// Single-entry loaders. Each reads manifest.json from `dir` and the
// referenced binary files.
Mesh  load_mesh (const std::string& dir);
Grid  load_grid (const std::string& dir);
Refel load_refel(const std::string& dir, int refel_index = 1);

}  // namespace finch
