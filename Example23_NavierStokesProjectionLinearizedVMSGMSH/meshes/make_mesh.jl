# Makes the .msh file of a case from its .geo file, so that a run can read it (NS_MESH) and
# does not have to mesh, e.g. on a cluster.
#
#   julia --project=<Finch-V2> meshes/make_mesh.jl cylinder <hc> <hf> <out.msh>
#   julia --project=<Finch-V2> meshes/make_mesh.jl airfoil  <hc> <hf> <alpha in degrees> <out.msh>
#
# The numbers hc, hf, alpha replace the ones in the .geo file, as main.jl does.
using Gmsh: gmsh

case = ARGS[1]
hc, hf = ARGS[2], ARGS[3]
if case == "cylinder"
    geofile, sub, out = "cylinder.geo", Pair{Regex, String}[], ARGS[4]
elseif case == "airfoil"
    geofile, sub, out = "naca0012.geo", [r"^alpha = [^;]*;"m => "alpha = $(ARGS[4]);"], ARGS[5]
else
    error("case must be cylinder or airfoil")
end
geo = replace(read(joinpath(@__DIR__, geofile), String),
              r"^hc = [^;]*;"m => "hc = $hc;", r"^hf = [^;]*;"m => "hf = $hf;", sub...)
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
