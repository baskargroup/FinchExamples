// Auto-shipped by Finch v2.
//
// Loader for the on-disk mesh / grid / refel format produced by Julia's
// `export_mesh_data(...)`. JSON parsing is delegated to nlohmann/json
// (single-header, vendored next to this file as `json.hpp`).

#include "finch_loader.hpp"
#include "json.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace finch {
namespace {

using json = nlohmann::json;

template <typename T>
std::vector<T> read_bin(const std::string& path, size_t n_elts) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("finch_loader: cannot open " + path);
    std::vector<T> out(n_elts);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n_elts * sizeof(T)));
    if (!f) throw std::runtime_error("finch_loader: short read of " + path);
    return out;
}

size_t prod_shape(const json& shape) {
    size_t p = 1;
    for (auto& s : shape) p *= static_cast<size_t>(s.get<long long>());
    return p;
}

const json& file_entry(const json& manifest, const std::string& key) {
    const json& files = manifest.at("files");
    auto it = files.find(key);
    if (it == files.end()) {
        throw std::runtime_error("finch_loader: missing file entry '" + key + "'");
    }
    return *it;
}

std::vector<double> load_f64(const std::string& dir, const json& manifest, const std::string& key) {
    const json& fe = file_entry(manifest, key);
    if (fe.at("dtype").get<std::string>() != "f64") {
        throw std::runtime_error("finch_loader: expected f64 for " + key);
    }
    return read_bin<double>(dir + "/" + fe.at("path").get<std::string>(), prod_shape(fe.at("shape")));
}

std::vector<int32_t> load_i32(const std::string& dir, const json& manifest, const std::string& key) {
    const json& fe = file_entry(manifest, key);
    if (fe.at("dtype").get<std::string>() != "i32") {
        throw std::runtime_error("finch_loader: expected i32 for " + key);
    }
    return read_bin<int32_t>(dir + "/" + fe.at("path").get<std::string>(), prod_shape(fe.at("shape")));
}

json load_manifest(const std::string& dir) {
    std::ifstream f(dir + "/manifest.json");
    if (!f) throw std::runtime_error("finch_loader: cannot open " + dir + "/manifest.json");
    std::ostringstream ss; ss << f.rdbuf();
    json m = json::parse(ss.str());
    long long ver = m.at("finch_format_version").get<long long>();
    if (ver != 3) {
        throw std::runtime_error(
            "finch_loader: format version " + std::to_string(ver) + " not supported (expected 3)");
    }
    return m;
}

}  // anon

Mesh load_mesh(const std::string& dir) {
    auto m = load_manifest(dir);
    Mesh out;
    out.dim             = m.at("dim").get<int>();
    out.nx              = m.at("nx").get<int>();
    out.nel             = m.at("nel").get<int>();
    out.max_nv_per_elem = m.at("max_nv_per_elem").get<int>();
    out.n_bids          = m.at("n_bids").get<int>();
    out.nodes        = load_f64(dir, m, "mesh_nodes");
    out.elements     = load_i32(dir, m, "mesh_elements");
    out.nv_per_elem  = load_i32(dir, m, "mesh_nv_per_elem");
    out.elem_kind    = load_i32(dir, m, "mesh_elem_kind");
    out.bdry_faces.resize(out.n_bids);
    const auto& files = m.at("files");
    for (int bid = 1; bid <= out.n_bids; ++bid) {
        std::string key = "mesh_bdry_face_" + std::to_string(bid);
        if (files.contains(key)) {
            out.bdry_faces[bid - 1] = load_i32(dir, m, key);
        }
    }
    return out;
}

Grid load_grid(const std::string& dir) {
    auto m = load_manifest(dir);
    Grid out;
    out.dim    = m.at("dim").get<int>();
    out.nnodes = m.at("nnodes").get<int>();
    out.nel    = m.at("nel").get<int>();
    const json& fe_loc2glb = file_entry(m, "grid_loc2glb");
    out.Np = fe_loc2glb.at("shape").at(0).get<int>();
    out.nodes      = load_f64(dir, m, "grid_nodes");
    out.loc2glb    = load_i32(dir, m, "grid_loc2glb");
    out.elem_refel = load_i32(dir, m, "grid_elem_refel");
    out.n_bids     = m.at("n_bids").get<int>();
    out.bdry_nodes.resize(out.n_bids);
    out.bdry_face_list.resize(out.n_bids);
    out.face_nodes.resize(out.n_bids);
    out.node_face_scatter_starts.resize(out.n_bids);
    out.node_face_scatter_indices.resize(out.n_bids);
    const auto& files = m.at("files");
    out.node_scatter_starts  = load_i32(dir, m, "node_scatter_starts");
    out.node_scatter_indices = load_i32(dir, m, "node_scatter_indices");
    for (int bid = 1; bid <= out.n_bids; ++bid) {
        std::string nodes_key = "grid_bdry_nodes_" + std::to_string(bid);
        std::string faces_key = "grid_bdry_face_list_" + std::to_string(bid);
        if (files.contains(nodes_key)) {
            out.bdry_nodes[bid - 1] = load_i32(dir, m, nodes_key);
        }
        if (files.contains(faces_key)) {
            out.bdry_face_list[bid - 1] = load_i32(dir, m, faces_key);
        }
        std::string fn_key = "face_nodes_" + std::to_string(bid);
        if (files.contains(fn_key)) {
            out.face_nodes[bid - 1] = load_i32(dir, m, fn_key);
            out.node_face_scatter_starts[bid - 1] =
                load_i32(dir, m, "node_face_scatter_starts_" + std::to_string(bid));
            out.node_face_scatter_indices[bid - 1] =
                load_i32(dir, m, "node_face_scatter_indices_" + std::to_string(bid));
        }
    }
    return out;
}

Refel load_refel(const std::string& dir, int refel_index) {
    auto m = load_manifest(dir);
    const json& refel_list = m.at("refel").at("list");
    const json* entry = nullptr;
    for (const auto& e : refel_list) {
        if (e.at("index").get<int>() == refel_index) { entry = &e; break; }
    }
    if (!entry) throw std::runtime_error("finch_loader: refel index not found");
    Refel r;
    r.dim     = entry->at("dim").get<int>();
    r.N       = entry->at("N").get<int>();
    r.Np      = entry->at("Np").get<int>();
    r.Nq      = entry->at("Nq").get<int>();
    r.Nv      = entry->at("Nv").get<int>();
    r.nfaces  = entry->at("nfaces").get<int>();
    r.Nq_face = entry->at("Nq_face").get<int>();
    // The numeric "kind" enum value isn't stored; we keep the name and let
    // the caller match against known kinds if they care.
    r.kind = 0;

    const std::string p = "refel_" + std::to_string(refel_index);
    r.Q         = load_f64(dir, m, p + "_Q");
    r.Qr        = load_f64(dir, m, p + "_Qr");
    r.Qs        = load_f64(dir, m, p + "_Qs");
    r.Qt        = load_f64(dir, m, p + "_Qt");
    r.Qhess     = load_f64(dir, m, p + "_Qhess");
    r.qweights  = load_f64(dir, m, p + "_qweights");
    r.qnodes    = load_f64(dir, m, p + "_qnodes");
    r.nodes     = load_f64(dir, m, p + "_nodes");
    r.vN        = load_f64(dir, m, p + "_vN");
    r.vNgrad    = load_f64(dir, m, p + "_vNgrad");
    r.face_qweights  = load_f64(dir, m, p + "_face_qweights");
    r.face_qnodes    = load_f64(dir, m, p + "_face_qnodes");
    r.face_Q         = load_f64(dir, m, p + "_face_Q");
    r.face_Qr        = load_f64(dir, m, p + "_face_Qr");
    r.face_Qs        = load_f64(dir, m, p + "_face_Qs");
    r.face_Qt        = load_f64(dir, m, p + "_face_Qt");
    r.face_vN        = load_f64(dir, m, p + "_face_vN");
    r.face_vNgrad    = load_f64(dir, m, p + "_face_vNgrad");
    r.face_normal_ref = load_f64(dir, m, p + "_face_normal_ref");
    return r;
}

}  // namespace finch
