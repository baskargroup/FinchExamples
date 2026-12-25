# Writes the snapshots of a run as VTK files for ParaView.
# Usage (from this folder):  python3 make_VTK.py <run_name>      (default: cylinder)
# Reads ../output/<run_name>/{ux,uy,p}_timeseries.csv (x, y, then one column per snapshot),
# elements.csv (the node numbers of each element: 3 for triangles, 4 for rectangles) and snapshot_times.csv.
# Writes ../output/<run_name>/vtk/fields_<k>.vtu and ../output/<run_name>/fields.pvd.
# Open fields.pvd in ParaView: it holds all snapshots with their times.
# A run that is still going (no csv files yet): the snapshots written so far are read from the
# binary files in finch/; run the script again later for the newer ones.
# Point data: velocity (vector), pressure. Plain Python, no packages needed.
import os, sys

run = sys.argv[1] if len(sys.argv) > 1 else "cylinder"
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", run)

def table(name):
    with open(os.path.join(out, name)) as f:
        return [line.split(",") for line in f if line.strip()]

if os.path.exists(os.path.join(out, "ux_timeseries.csv")):     # a finished run
    ux, uy, p = table("ux_timeseries.csv"), table("uy_timeseries.csv"), table("p_timeseries.csv")
    tri = table("elements.csv")
    times = [float(r[0]) for r in table("snapshot_times.csv")]
else:
    # a run in progress: the snapshots written so far, from the binary files of Finch
    # (finch/data: grid, finch/results: u_step<k>.bin, p_step<k>.bin; times from monitors.csv and runlog.txt)
    import struct, glob, re
    def raw(path, fmt):
        b = open(path, "rb").read()
        return struct.unpack(f"<{len(b) // struct.calcsize(fmt)}{fmt}", b)
    xy = raw(os.path.join(out, "finch", "data", "grid_nodes.bin"), "d")          # 2 x nodes
    l2g = raw(os.path.join(out, "finch", "data", "grid_loc2glb.bin"), "i")       # nodes per element x elements
    nn = len(xy) // 2
    import math
    man = open(os.path.join(out, "finch", "data", "manifest.json")).read()
    npe = len(l2g) // int(re.search(r'"nel"\s*:\s*(\d+)', man).group(1))      # 3: triangles, 4: rectangles
    def around(e):                                             # the nodes in order around the element
        cx = sum(xy[2 * (k - 1)] for k in e) / len(e); cy = sum(xy[2 * (k - 1) + 1] for k in e) / len(e)
        return sorted(e, key=lambda k: math.atan2(xy[2 * (k - 1) + 1] - cy, xy[2 * (k - 1)] - cx))
    tri = [around(l2g[npe * k: npe * k + npe]) for k in range(len(l2g) // npe)]
    res = os.path.join(out, "finch", "results")
    tstep = {}
    for r in table(os.path.join("finch", "results", "monitors.csv"))[1:]:
        try: tstep[int(r[0])] = float(r[1])
        except (ValueError, IndexError): pass          # the last line can be half written
    tstep[0] = 0.0
    # monitors.csv is written in blocks, so its last steps can be missing while the run is
    # going: the times of the snapshots are also in the lines of runlog.txt
    for line in open(os.path.join(out, "runlog.txt"), errors="ignore"):
        m = re.search(r"step (\d+)/\d+\s+t = (\S+)", line)
        if m: tstep.setdefault(int(m.group(1)), float(m.group(2)))
    steps = sorted(int(re.search(r"u_step(\d+)\.bin", f).group(1)) for f in glob.glob(os.path.join(res, "u_step*.bin")))
    steps = [k for k in steps if k in tstep and os.path.getsize(os.path.join(res, f"p_step{k}.bin")) == 8 * nn
             and os.path.getsize(os.path.join(res, f"u_step{k}.bin")) == 16 * nn]
    U = [raw(os.path.join(res, f"u_step{k}.bin"), "d") for k in steps]          # component-blocked: ux then uy
    P = [raw(os.path.join(res, f"p_step{k}.bin"), "d") for k in steps]
    times = [tstep[k] for k in steps]
    ux = [[repr(xy[2 * i]), repr(xy[2 * i + 1])] + [repr(u[i]) for u in U] for i in range(nn)]
    uy = [[repr(xy[2 * i]), repr(xy[2 * i + 1])] + [repr(u[nn + i]) for u in U] for i in range(nn)]
    p  = [[repr(xy[2 * i]), repr(xy[2 * i + 1])] + [repr(q[i]) for q in P] for i in range(nn)]
    print(f"run in progress: {len(steps)} snapshots so far, up to t = {times[-1]}")
n, ne, ns = len(ux), len(tri), len(times)
os.makedirs(os.path.join(out, "vtk"), exist_ok=True)

points = "\n".join(f"{r[0]} {r[1]} 0" for r in ux)
conn = "\n".join(" ".join(str(int(c) - 1) for c in r) for r in tri)
npe = len(tri[0])
offsets = " ".join(str(npe * (k + 1)) for k in range(ne))
types = " ".join("5" if npe == 3 else "9" for k in range(ne))  # 5: triangle, 9: quadrilateral

for k in range(ns):
    c = k + 2                                                  # columns 0, 1 are x, y
    vel = "\n".join(f"{ux[i][c].strip()} {uy[i][c].strip()} 0" for i in range(n))
    pr = "\n".join(p[i][c].strip() for i in range(n))
    with open(os.path.join(out, "vtk", f"fields_{k:04d}.vtu"), "w") as f:
        f.write(f"""<?xml version="1.0"?>
<VTKFile type="UnstructuredGrid" version="0.1" byte_order="LittleEndian">
<UnstructuredGrid>
<Piece NumberOfPoints="{n}" NumberOfCells="{ne}">
<Points>
<DataArray type="Float64" NumberOfComponents="3" format="ascii">
{points}
</DataArray>
</Points>
<Cells>
<DataArray type="Int32" Name="connectivity" format="ascii">
{conn}
</DataArray>
<DataArray type="Int32" Name="offsets" format="ascii">
{offsets}
</DataArray>
<DataArray type="UInt8" Name="types" format="ascii">
{types}
</DataArray>
</Cells>
<PointData Vectors="velocity" Scalars="pressure">
<DataArray type="Float64" Name="velocity" NumberOfComponents="3" format="ascii">
{vel}
</DataArray>
<DataArray type="Float64" Name="pressure" format="ascii">
{pr}
</DataArray>
</PointData>
</Piece>
</UnstructuredGrid>
</VTKFile>
""")

with open(os.path.join(out, "fields.pvd"), "w") as f:
    f.write('<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n<Collection>\n')
    for k, t in enumerate(times):
        f.write(f'<DataSet timestep="{t}" part="0" file="vtk/fields_{k:04d}.vtu"/>\n')
    f.write("</Collection>\n</VTKFile>\n")
print(f"written: {os.path.normpath(os.path.join(out, 'fields.pvd'))}  ({ns} snapshots, {n} nodes, {ne} elements)")
