# Build fields3d.bin (the input of tgv3d_qcriterion.py) from the raw snapshots of a tgv3d run
# on the MLIR target (finch/results/u_step*.bin, copied into RESULTS/raw/), without rerunning
# it: the node coordinates come from the same periodic mesh built here.
#   julia --project=$FINCH_V2_DIR raw_to_fields3d.jl RESULTS_DIR NEL
using Finch
dir, nel = ARGS[1], parse(Int, ARGS[2])
ctx = init_finch("mesh"; verbose = false, target = JuliaCPUTarget(out_dir = mktempdir(), func_name = "mesh"))
domain(3); mesh(MESH_HEX; elsperdim = nel, periodic = (:x, :y, :z)); function_space(order = 1)
nodes = ctx.grid.nodes; N = size(nodes, 2)
steps = sort([parse(Int, match(r"u_step(\d+)\.bin", f).captures[1]) for f in readdir(joinpath(dir, "raw")) if startswith(f, "u_step")])
mon = readlines(joinpath(dir, "raw", "monitors.csv"))[2:end]
tof = Dict(parse(Int, split(l, ',')[1]) => parse(Float64, split(l, ',')[2]) for l in mon)
open(joinpath(dir, "fields3d.bin"), "w") do io
    write(io, Int32(N), Int32(length(steps)))
    write(io, Float32.(nodes[1, :]), Float32.(nodes[2, :]), Float32.(nodes[3, :]))
    for s in steps
        u = Vector{Float64}(undef, 3N); read!(joinpath(dir, "raw", "u_step$s.bin"), u)
        write(io, Float32.(u))
    end
end
open(joinpath(dir, "snapshot_times.csv"), "w") do io
    foreach(s -> println(io, tof[s]), steps)
end
println("N = $N, snapshots at steps $steps")
