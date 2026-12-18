#==============================================================================
output/csv.jl

Minimal CSV writer (one variable: coordinates, then component values).
==============================================================================#

using Printf

"""
    write_csv(path, grid, var)

Write a flat CSV with columns: x, y, z, var_1, var_2, ... var_C.
"""
function write_csv(path::AbstractString, grid::Grid, var::Variable)
    open(path, "w") do io
        # header
        print(io, "x,y,z")
        for c in 1:var.components
            print(io, ",", var.name, "_", c)
        end
        println(io)
        for n in 1:grid.nnodes
            x = grid.dim >= 1 ? grid.nodes[1, n] : 0.0
            y = grid.dim >= 2 ? grid.nodes[2, n] : 0.0
            z = grid.dim >= 3 ? grid.nodes[3, n] : 0.0
            @printf(io, "%.16g,%.16g,%.16g", x, y, z)
            for c in 1:var.components
                @printf(io, ",%.16g", var.values[c, n])
            end
            println(io)
        end
    end
end
