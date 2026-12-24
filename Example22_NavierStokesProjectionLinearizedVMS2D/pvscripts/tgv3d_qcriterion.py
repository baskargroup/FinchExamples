"""Q-criterion iso-surfaces of the 3D Taylor-Green vortex, coloured by the velocity magnitude.

Reads fields3d.bin written by ../main.jl (case tgv3d) and renders one PNG per snapshot with
ParaView:

    pvpython tgv3d_qcriterion.py RESULTS_DIR [--q 0.3 0.5 0.8] [--frames 1 4 7] [--size 1400] [--bg white] [--qauto 0.6 0.65] [--prefix movie]

RESULTS_DIR holds fields3d.bin and snapshot_times.csv; the images qcriterion_tNN.png go
there too. Q is in units of (U/L)^2 with L = 1/(2 pi) (the unit cube is one period), as in
the usual Taylor-Green set-up on [-pi, pi]^3. The periodic box is closed by one wrapped layer.
"""
import argparse
import os

import numpy as np
from paraview.simple import *  # noqa: F401,F403
from paraview import numpy_support
from paraview.vtk import vtkImageData

ap = argparse.ArgumentParser()
ap.add_argument('dir')
ap.add_argument('--q', type=float, nargs='+', default=[0.3, 0.5, 0.8])
ap.add_argument('--frames', type=int, nargs='*', default=[])
ap.add_argument('--bg', choices=['black', 'white'], default='black')
ap.add_argument('--cmap', choices=['viridis', 'jet', 'rainbow'], default='viridis')
ap.add_argument('--opacity', type=float, default=1.0, help='opacity of the iso-surfaces; below 1 the inner levels show through the outer ones')
ap.add_argument('--autoscale', action='store_true', help='colour range 0 to the largest speed of each frame')
ap.add_argument('--size', type=int, default=1400)
ap.add_argument('--umax', type=float, default=1.0)
ap.add_argument('--qauto', type=float, nargs=2, metavar=('A', 'B'), default=None,
                help='one iso-level per frame, A * (max Q)^B, in place of --q (for movies: the level follows the strength of the vortices)')
ap.add_argument('--qvol', type=float, default=None,
                help='one iso-level per frame, chosen so that the iso-surface encloses this fraction of the box (for movies)')
ap.add_argument('--dolly', type=float, default=0.92, help='camera distance factor; larger fills more of the image')
ap.add_argument('--prefix', default='qcriterion', help='file name prefix of the images')
args = ap.parse_args()

with open(os.path.join(args.dir, 'fields3d.bin'), 'rb') as f:
    N, ns = np.fromfile(f, dtype=np.int32, count=2)
    xyz = np.fromfile(f, dtype=np.float32, count=3 * N).reshape(3, N)
    U = np.fromfile(f, dtype=np.float32, count=3 * N * ns).reshape(ns, 3, N)
times = np.loadtxt(os.path.join(args.dir, 'snapshot_times.csv'), ndmin=1) * 2 * np.pi   # in L/U
n = int(round(N ** (1.0 / 3.0)))
order = np.lexsort((xyz[0], xyz[1], xyz[2]))        # x fastest, then y, then z (VTK order)
frames = args.frames or list(range(ns))
k = 2 * np.pi


def wrapped(a):
    """(n, n, n) array indexed (z, y, x) -> (n+1)^3 with the periodic layer repeated."""
    return np.pad(a, ((0, 1), (0, 1), (0, 1)), mode='wrap')


for fr in frames:
    u, v, w = (U[fr, c][order].reshape(n, n, n) for c in range(3))
    # Q = -1/2 du_i/dx_j du_j/dx_i for a divergence-free field, periodic central differences
    d = lambda a, ax: (np.roll(a, -1, ax) - np.roll(a, 1, ax)) * (n / 2.0)   # axis 2 = x, 1 = y, 0 = z
    ux, uy, uz = d(u, 2), d(u, 1), d(u, 0)
    vx, vy, vz = d(v, 2), d(v, 1), d(v, 0)
    wx, wy, wz = d(w, 2), d(w, 1), d(w, 0)
    Q = -0.5 * (ux**2 + vy**2 + wz**2 + 2 * uy * vx + 2 * uz * wx + 2 * vz * wy) / k**2
    speed = np.sqrt(u**2 + v**2 + w**2)

    img = vtkImageData()
    img.SetDimensions(n + 1, n + 1, n + 1)
    img.SetSpacing(1.0 / n, 1.0 / n, 1.0 / n)
    for name, a in (('Q', Q), ('speed', speed)):
        arr = numpy_support.numpy_to_vtk(wrapped(a).ravel().astype(np.float32), deep=True)
        arr.SetName(name)
        img.GetPointData().AddArray(arr)

    src = TrivialProducer()
    src.GetClientSideObject().SetOutput(img)
    src.UpdatePipeline()
    view = GetActiveViewOrCreate('RenderView')
    view.ViewSize = [args.size, args.size]
    view.Background = [1, 1, 1] if args.bg == 'white' else [0, 0, 0]
    view.UseColorPaletteForBackground = 0
    view.OrientationAxesVisibility = 0
    iso = Contour(Input=src)
    iso.ContourBy = ['POINTS', 'Q']
    if args.qvol:
        iso.Isosurfaces = [float(np.percentile(Q, 100.0 * (1.0 - args.qvol)))]
    else:
        iso.Isosurfaces = [args.qauto[0] * float(Q.max()) ** args.qauto[1]] if args.qauto else args.q
    iso.ComputeNormals = 1
    rep = Show(iso, view)
    ColorBy(rep, ('POINTS', 'speed'))
    lut = GetColorTransferFunction('speed')
    lut.ApplyPreset({'jet': 'Jet', 'rainbow': 'Rainbow Uniform', 'viridis': 'Viridis (matplotlib)'}[args.cmap], True)
    lut.RescaleTransferFunction(0.0, float(speed.max()) if args.autoscale else args.umax)
    rep.Specular = 0.3
    rep.Opacity = args.opacity
    rep.SetScalarBarVisibility(view, False)
    box = Show(Outline(Input=src), view)
    grey = [0.35, 0.35, 0.35] if args.bg == 'white' else [0.6, 0.6, 0.6]
    box.AmbientColor = grey
    box.DiffuseColor = grey
    view.CameraPosition = [3.1, 3.1, 3.1]
    view.CameraFocalPoint = [0.5, 0.5, 0.5]
    view.CameraViewUp = [0, 0, 1]
    view.CameraViewAngle = 26
    view.ResetCamera()
    GetActiveCamera().Dolly(args.dolly)
    out = os.path.join(args.dir, '%s_t%02d.png' % (args.prefix, fr))
    SaveScreenshot(out, view, ImageResolution=[args.size, args.size])
    print('frame %d: t = %.2f, max Q = %.3f, max |u| = %.3f -> %s' % (fr, times[fr], Q.max(), speed.max(), out))
    for obj in list(GetSources().values()):     # outline, contour, source: a clean view per frame
        Hide(obj, view)
    for obj in sorted(GetSources().values(), key=lambda o: 0 if o.GetXMLName() != 'TrivialProducer' else 1):
        Delete(obj)
