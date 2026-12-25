#==============================================================================#
# Structured grid of rectangles for the cylinder case of the note P1_ProjectionWithSBM
# (Appendix "Problem Setup for the Flow Past a Circular Cylinder"), written as a Gmsh
# .msh file (format 2.2) that Finch reads.
#
# The note uses an octree mesh of squares with the sizes 20/2^l, l = 7 to 11. Finch has no
# hanging nodes, so the sizes are set along x and along y instead (a tensor-product grid):
#   h      |x - cx| <= 0.75 and |y - cy| <= 0.75      (level 11, 0.0098: squares at the cylinder)
#   2 h    out to 1.0 from the centre                 (level 10)
#   4 h    wake, x up to 12, y in [1, 4]              (level 9)
#   8 h    a short transition                         (level 8)
#   16 h   the rest                                   (level 7)
# The grid covers the cylinder. An element is left out when it is inside the cylinder or cut
# with more than half of its 2 x 2 Gauss points inside (the rule of the note). The faces
# between the elements kept and left out are the surrogate boundary, a staircase.
# Boundaries (physical tags): 1 Inlet, 2 Outlet, 3 Walls, 4 Cylinder (the surrogate boundary).
#
#   julia meshes/make_grid.jl <h> <out.msh>          (h: size at the cylinder, 20/2048 in the note)
#==============================================================================#

# grid lines along one axis: segments [b[k], b[k+1]] with the target sizes s[k]
function grid_lines(b, s)
    c = [float(b[1])]
    for k in 1:length(s)
        n = max(1, round(Int, (b[k+1] - b[k]) / s[k]))
        append!(c, b[k] .+ (b[k+1] - b[k]) .* (1:n) ./ n)
    end
    return c
end

function make_grid(h, out; L = 20.0, H = 5.0, cx = 3.0, cy = 2.5, R = 0.5)
    xs = grid_lines([0, cx - 1.75, cx - 1.125, cx - 1.0, cx - 0.75, cx + 0.75, cx + 1.0, 12.0, 12.25, L],
                    [16h, 8h, 4h, 2h, h, 2h, 4h, 8h, 16h])
    ys = grid_lines([0, cy - 1.75, cy - 1.5, cy - 1.0, cy - 0.75, cy + 0.75, cy + 1.0, cy + 1.5, cy + 1.75, H],
                    [16h, 8h, 4h, 2h, h, 2h, 4h, 8h, 16h])
    nx, ny = length(xs) - 1, length(ys) - 1
    g = 0.5 / sqrt(3.0)                              # 2 x 2 Gauss points: centre -+ g * side
    keep = trues(nx, ny)
    for j in 1:ny, i in 1:nx
        xm, ym, dx, dy = (xs[i] + xs[i+1]) / 2, (ys[j] + ys[j+1]) / 2, xs[i+1] - xs[i], ys[j+1] - ys[j]
        inside = count((xm + a * g * dx - cx)^2 + (ym + b * g * dy - cy)^2 < R^2 for a in (-1, 1), b in (-1, 1))
        keep[i, j] = inside <= 2
    end
    id = zeros(Int, nx + 1, ny + 1); nn = 0          # number the nodes of the elements kept
    for j in 1:ny, i in 1:nx
        keep[i, j] || continue
        for (a, b) in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
            id[a, b] == 0 && (id[a, b] = (nn += 1))
        end
    end
    lines = Tuple{Int, Int, Int}[]                   # boundary faces: tag, node, node
    for j in 1:ny, i in 1:nx
        keep[i, j] || continue
        left, right = (id[i, j], id[i, j+1]), (id[i+1, j], id[i+1, j+1])
        bottom, top = (id[i, j], id[i+1, j]), (id[i, j+1], id[i+1, j+1])
        i == 1  ? push!(lines, (1, left...))   : keep[i-1, j] || push!(lines, (4, left...))
        i == nx ? push!(lines, (2, right...))  : keep[i+1, j] || push!(lines, (4, right...))
        j == 1  ? push!(lines, (3, bottom...)) : keep[i, j-1] || push!(lines, (4, bottom...))
        j == ny ? push!(lines, (3, top...))    : keep[i, j+1] || push!(lines, (4, top...))
    end
    open(out, "w") do io
        println(io, "\$MeshFormat\n2.2 0 8\n\$EndMeshFormat\n\$PhysicalNames\n5")
        println(io, "1 1 \"Inlet\"\n1 2 \"Outlet\"\n1 3 \"Walls\"\n1 4 \"Cylinder\"\n2 10 \"Fluid\"\n\$EndPhysicalNames")
        println(io, "\$Nodes\n", nn)
        for j in 1:ny+1, i in 1:nx+1
            id[i, j] > 0 && println(io, id[i, j], " ", xs[i], " ", ys[j], " 0")
        end
        println(io, "\$EndNodes\n\$Elements\n", length(lines) + count(keep))
        e = 0
        for (tag, n1, n2) in lines
            println(io, e += 1, " 1 2 ", tag, " ", tag, " ", n1, " ", n2)
        end
        for j in 1:ny, i in 1:nx
            keep[i, j] && println(io, e += 1, " 3 2 10 10 ", id[i, j], " ", id[i+1, j], " ", id[i+1, j+1], " ", id[i, j+1])
        end
        println(io, "\$EndElements")
    end
    return (nodes = nn, elements = count(keep), nx = nx, ny = ny, faces = count(l -> l[1] == 4, lines))
end

if abspath(PROGRAM_FILE) == @__FILE__
    r = make_grid(parse(Float64, ARGS[1]), ARGS[2])
    println("written: ", ARGS[2], "  (", r.nx, " x ", r.ny, " lines of elements, ", r.nodes, " nodes, ", r.elements,
            " elements, ", r.faces, " faces on the surrogate boundary)")
end
