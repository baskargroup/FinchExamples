# Makes the .msh file of the case from cylinder.geo, so that a run can read it (NS_MESH) and
# does not have to mesh, e.g. on a cluster.
#
#   julia --project=<Finch-V2> meshes/make_mesh.jl <hc> <hf> <rs> <out.msh> [<hw> <db>]
#
# The numbers hc, hf and rs (radius of the surrogate circle, NS_DSUR/2) replace the ones in
# the .geo file, as main.jl does. hw (element size in the wake band, NS_HW) and db (thickness of
# the layer of size hc around the cylinder, NS_DB) are optional; 0 or left out: 4 hc and 0.5 rs.
using Gmsh: gmsh

hc, hf, rs, out = ARGS[1], ARGS[2], ARGS[3], ARGS[4]
hw, db = length(ARGS) >= 6 ? (ARGS[5], ARGS[6]) : ("0", "0")
geo = replace(read(joinpath(@__DIR__, "cylinder.geo"), String),
              r"^hc = [^;]*;"m => "hc = $hc;", r"^hf = [^;]*;"m => "hf = $hf;", r"^rs = [^;]*;"m => "rs = $rs;",
              r"^hw = [^;]*;"m => "hw = $hw;", r"^db = [^;]*;"m => "db = $db;")
tmp = tempname() * ".geo"
write(tmp, geo)
gmsh.initialize(String[], false)
gmsh.option.setNumber("General.Terminal", 0)
gmsh.open(tmp)
gmsh.model.mesh.generate(2)
gmsh.option.setNumber("Mesh.Binary", 1)
gmsh.write(out)
nodes = length(gmsh.model.mesh.getNodes()[1])
tris = sum(length, gmsh.model.mesh.getElements(2)[2])
gmsh.finalize()
println("written: $out  ($nodes nodes, $tris triangles, $(round(filesize(out)/1e6, digits = 2)) MB)")
