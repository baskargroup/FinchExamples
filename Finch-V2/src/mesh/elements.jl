#==============================================================================
mesh/elements.jl

Helpers for meshes given as element lists — imported files and the
simplex box meshes cut from quad/hex cells:

  orient_elements!   flip every element whose Jacobian is negative
  set_boundaries!    match boundary faces, given by their vertices, to the
                     element faces they are, and collect untagged ones
==============================================================================#

# The reflection r ↔ s of each reference element, as a vertex permutation:
# it turns a negatively oriented element into a positive one.
const _FLIP = Dict(MESH_LINE => [2, 1], MESH_TRI => [1, 3, 2], MESH_QUAD => [1, 4, 3, 2],
                   MESH_TET => [1, 3, 2, 4], MESH_HEX => [1, 4, 3, 2, 5, 8, 7, 6])

"""
    orient_elements!(m) -> number of elements flipped

Reorder the vertices of each element whose Jacobian at the element centre
is negative (a clockwise quad, a left-handed tet, …) by the reflection
r ↔ s of its reference element. Gmsh orients a surface mesh by the surface
normal, so a planar mesh can arrive clockwise.
"""
function orient_elements!(m::MeshData)
    centre_grad = Dict(k => vertex_shape(k, vec(sum(ref_vertices(k); dims = 2)) ./ nvertices(k))[2]
                       for k in unique(m.elem_kind))
    flipped = 0
    J = zeros(m.dim, m.dim)
    @inbounds for e in 1:m.nel
        k = m.elem_kind[e]
        dN = centre_grad[k]
        fill!(J, 0.0)
        for v in axes(dN, 2), j in 1:m.dim, d in 1:m.dim
            J[d, j] += m.nodes[d, m.elements[v, e]] * dN[j, v]
        end
        if _det(J) < 0
            m.elements[1:nvertices(k), e] = m.elements[_FLIP[k], e]
            flipped += 1
        end
    end
    return flipped
end

# Determinant of a 1×1, 2×2 or 3×3 matrix, without allocating.
@inline _det(J) = size(J, 1) == 1 ? J[1, 1] :
                  size(J, 1) == 2 ? J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1] :
                  J[1, 1] * (J[2, 2] * J[3, 3] - J[2, 3] * J[3, 2]) -
                  J[1, 2] * (J[2, 1] * J[3, 3] - J[2, 3] * J[3, 1]) +
                  J[1, 3] * (J[2, 1] * J[3, 2] - J[2, 2] * J[3, 1])

"""
    set_boundaries!(m, groups) -> number of untagged exterior faces

`groups` lists the boundaries as `(tag, name, faces)`, each face a vector
of vertex ids. Every face is matched to the element face with the same
vertex set (numbered as in `face_vertices`). Exterior faces in no group
go into one more boundary, `:untagged` (tag -1), so a bare `ds` still
covers them. A group face that is no element face, or that lies between
two elements (an interior boundary), is an error.
"""
function set_boundaries!(m::MeshData, groups)
    fv = face_vertices(m.elem_kind[1])
    owner = Dict{NTuple{4,Int},Tuple{Int,Int}}()      # face → (element, local face); (0, 0) if shared
    sizehint!(owner, m.nel * length(fv))
    for e in 1:m.nel, (lf, f) in enumerate(fv)
        key = _face_key(m.elements, f, e)
        owner[key] = haskey(owner, key) ? (0, 0) : (e, lf)
    end
    face(e, lf) = BdryFace(e, lf, m.elements[fv[lf], e])
    m.bdry_faces, m.bdry_names, m.bdry_tags = Vector{BdryFace}[], Symbol[], Int[]
    tagged = Set{NTuple{4,Int}}()
    for (tag, name, faces) in groups
        list = BdryFace[]
        for verts in faces
            key = _face_key(verts)
            e, lf = get(owner, key, (-1, 0))
            e < 0  && error("boundary :$name: the face with vertices $verts is not a face of any element")
            e == 0 && error("boundary :$name: the face with vertices $verts lies between two " *
                            "elements — interior boundaries are not supported")
            push!(list, face(e, lf))
            push!(tagged, key)
        end
        push!(m.bdry_faces, list); push!(m.bdry_names, name); push!(m.bdry_tags, tag)
    end
    untagged = sort!([face(e, lf) for (key, (e, lf)) in owner if e > 0 && !(key in tagged)];
                     by = f -> (f.element, f.local_face))
    if !isempty(untagged)
        push!(m.bdry_faces, untagged); push!(m.bdry_names, :untagged); push!(m.bdry_tags, -1)
    end
    return length(untagged)
end

# A face's vertex ids, ascending and zero-padded to four: the same key
# whichever element (or boundary element) lists the face, in any order.
_face_key(elements::AbstractMatrix, f::Vector{Int}, e::Int) =
    _sorted4(ntuple(i -> i <= length(f) ? Int(elements[f[i], e]) : typemax(Int), Val(4)))
_face_key(verts::AbstractVector) =
    _sorted4(ntuple(i -> i <= length(verts) ? Int(verts[i]) : typemax(Int), Val(4)))
function _sorted4((a, b, c, d)::NTuple{4,Int})
    a, b = minmax(a, b); c, d = minmax(c, d)
    a, c = minmax(a, c); b, d = minmax(b, d)
    b, c = minmax(b, c)
    return map(x -> x == typemax(Int) ? 0 : x, (a, b, c, d))
end
