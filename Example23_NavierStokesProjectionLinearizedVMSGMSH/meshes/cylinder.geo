// Flow past a cylinder in a channel: the 2D benchmark of Schaefer and Turek (1996).
// Channel [0, 2.2] x [0, 0.41], cylinder of diameter 0.1 centred at (0.2, 0.2).
// Finch reads this file directly: mesh("cylinder.geo") lets Gmsh mesh it with triangles.
// The physical curves are the Finch boundaries: Inlet, Outlet, Walls, Cylinder.
// main.jl replaces the two numbers hc and hf (NS_HC, NS_HF) before meshing.
hc = 0.004;    // element size on the cylinder
hf = 0.03;     // element size far from the cylinder

L = 2.2; H = 0.41; cx = 0.2; cy = 0.2; r = 0.05;

Point(1) = {0, 0, 0, hf};
Point(2) = {L, 0, 0, hf};
Point(3) = {L, H, 0, hf};
Point(4) = {0, H, 0, hf};
Line(1) = {1, 2};      // bottom wall
Line(2) = {2, 3};      // outlet
Line(3) = {3, 4};      // top wall
Line(4) = {4, 1};      // inlet

Point(5) = {cx, cy, 0, hc};
Point(6) = {cx + r, cy, 0, hc};     // rear stagnation point (0.25, 0.2)
Point(7) = {cx, cy + r, 0, hc};
Point(8) = {cx - r, cy, 0, hc};     // front stagnation point (0.15, 0.2)
Point(9) = {cx, cy - r, 0, hc};
Circle(5) = {6, 5, 7};
Circle(6) = {7, 5, 8};
Circle(7) = {8, 5, 9};
Circle(8) = {9, 5, 6};

Curve Loop(1) = {1, 2, 3, 4};
Curve Loop(2) = {5, 6, 7, 8};
Plane Surface(1) = {1, 2};

// element size: hc up to 0.5 r from the cylinder, growing to hf at 4 r;
// a band of size 2 hc behind the cylinder for the wake
Field[1] = Distance; Field[1].CurvesList = {5, 6, 7, 8}; Field[1].Sampling = 100;
Field[2] = Threshold; Field[2].InField = 1;
Field[2].SizeMin = hc; Field[2].SizeMax = hf; Field[2].DistMin = 0.5*r; Field[2].DistMax = 4*r;
Field[3] = Box; Field[3].VIn = 2*hc; Field[3].VOut = hf;
Field[3].XMin = cx; Field[3].XMax = cx + 12*r; Field[3].YMin = cy - 2*r; Field[3].YMax = cy + 2*r;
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
