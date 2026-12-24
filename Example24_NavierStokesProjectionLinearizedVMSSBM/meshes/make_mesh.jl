# Makes the .msh file of the case from cylinder.geo, so that a run can read it (NS_MESH) and
# does not have to mesh, e.g. on a cluster.
#
#   julia --project=<Finch-V2> meshes/make_mesh.jl <hc> <hf> <rs> <out.msh>
#
# The numbers hc, hf and rs (radius of the surrogate circle, NS_DSUR/2) replace the ones in
# the .geo file, as main.jl does.
using Gmsh: gmsh

hc, hf, rs, out = ARGS[1], ARGS[2], ARGS[3], ARGS[4]
geo = replace(read(joinpath(@__DIR__, "cylinder.geo"), String),
              r"^hc = [^;]*;"m => "hc = $hc;", r"^hf = [^;]*;"m => "hf = $hf;", r"^rs = [^;]*;"m => "rs = $rs;")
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
