// Flow past a cylinder between parallel walls: the channel of Kanaris, Grigoriadis and
// Kassinos, Phys. Fluids 23, 064106 (2011). Cylinder of diameter D = 1 at the origin, on the
// centreline of the channel [-12.5, 35.5] x [-2.5, 2.5] (blockage D/H = 0.2).
// Finch reads this file directly: mesh("cylinder.geo") lets Gmsh mesh it with triangles.
// The physical curves are the Finch boundaries: Inlet, Outlet, Walls, Cylinder.
// main.jl replaces the two numbers hc and hf (NS_HC, NS_HF) before meshing.
hc = 0.015;    // element size on the cylinder
hf = 0.25;     // element size far from the cylinder

xi = -12.5; xo = 35.5; H = 5; cx = 0; cy = 0; r = 0.5;

Point(1) = {xi, -H/2, 0, hf};
Point(2) = {xo, -H/2, 0, hf};
Point(3) = {xo, H/2, 0, hf};
Point(4) = {xi, H/2, 0, hf};
Line(1) = {1, 2};      // bottom wall
Line(2) = {2, 3};      // outlet
Line(3) = {3, 4};      // top wall
Line(4) = {4, 1};      // inlet

Point(5) = {cx, cy, 0, hc};
Point(6) = {cx + r, cy, 0, hc};     // rear point (0.5, 0)
Point(7) = {cx, cy + r, 0, hc};
Point(8) = {cx - r, cy, 0, hc};     // front point (-0.5, 0)
Point(9) = {cx, cy - r, 0, hc};
Circle(5) = {6, 5, 7};
Circle(6) = {7, 5, 8};
Circle(7) = {8, 5, 9};
Circle(8) = {9, 5, 6};

Curve Loop(1) = {1, 2, 3, 4};
Curve Loop(2) = {5, 6, 7, 8};
Plane Surface(1) = {1, 2};

// element size: hc up to 0.5 r from the cylinder, growing to hf at 4 r;
// a band of size 4 hc behind the cylinder (15 D long, 3 D high) for the wake
Field[1] = Distance; Field[1].CurvesList = {5, 6, 7, 8}; Field[1].Sampling = 100;
Field[2] = Threshold; Field[2].InField = 1;
Field[2].SizeMin = hc; Field[2].SizeMax = hf; Field[2].DistMin = 0.5*r; Field[2].DistMax = 4*r;
Field[3] = Box; Field[3].VIn = 4*hc; Field[3].VOut = hf;
Field[3].XMin = cx; Field[3].XMax = cx + 30*r; Field[3].YMin = cy - 3*r; Field[3].YMax = cy + 3*r;
Field[3].Thickness = 4*r;
Field[4] = Min; Field[4].FieldsList = {2, 3};
Background Field = 4;
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeFromCurvature = 0;
Mesh.Algorithm = 6;    // Frontal-Delaunay

Physical Curve("Inlet", 1) = {4};
Physical Curve("Outlet", 2) = {2};
Physical Curve("Walls", 3) = {1, 3};
Physical Curve("Cylinder", 4) = {5, 6, 7, 8};
Physical Surface("Fluid", 10) = {1};
