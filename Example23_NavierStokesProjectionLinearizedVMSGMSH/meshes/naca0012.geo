// Flow past a NACA 0012 airfoil: chord 1, leading edge at the origin, rotated nose up by
// the angle of attack alpha (degrees) so that the inflow stays along x.
// Domain [-5, 10] x [-5, 5]. Finch reads this file directly and lets Gmsh mesh it with triangles.
// The physical curves are the Finch boundaries: Inlet, Outlet, FarField (top and bottom), Airfoil.
// main.jl replaces the numbers hc, hf (NS_HC, NS_HF) and alpha (NS_ALPHA) before meshing.
hc = 0.01;     // element size on the airfoil
hf = 0.5;      // element size far from the airfoil
alpha = 10;    // angle of attack in degrees

n = 80;                    // points per side, cosine spacing
a = -alpha*Pi/180;
For k In {0:n}
  xk = 0.5*(1 - Cos(Pi*k/n));
  // half thickness, closed trailing edge (last coefficient -0.1036)
  yt = 0.6*(0.2969*Sqrt(xk) - 0.1260*xk - 0.3516*xk^2 + 0.2843*xk^3 - 0.1036*xk^4);
  Point(100 + k) = {xk*Cos(a) - yt*Sin(a), xk*Sin(a) + yt*Cos(a), 0, hc};      // upper side
  If (k > 0 && k < n)
    Point(300 + k) = {xk*Cos(a) + yt*Sin(a), xk*Sin(a) - yt*Cos(a), 0, hc};    // lower side
  EndIf
EndFor
Spline(11) = {100 : 100 + n};                          // upper side, leading to trailing edge
Spline(12) = {100 + n, 300 + n - 1 : 301 : -1, 100};   // lower side, trailing to leading edge

Point(1) = {-5, -5, 0, hf};
Point(2) = {10, -5, 0, hf};
Point(3) = {10,  5, 0, hf};
Point(4) = {-5,  5, 0, hf};
Line(1) = {1, 2};      // bottom
Line(2) = {2, 3};      // outlet
Line(3) = {3, 4};      // top
Line(4) = {4, 1};      // inlet

Curve Loop(1) = {1, 2, 3, 4};
Curve Loop(2) = {11, 12};
Plane Surface(1) = {1, 2};

// element size: hc up to 0.05 from the airfoil, growing to hf at distance 5;
// a band of size 4 hc for the wake, from the airfoil to x = 8, around the height of the
// trailing edge (y = -sin(alpha))
Field[1] = Distance; Field[1].CurvesList = {11, 12}; Field[1].Sampling = 400;
Field[2] = Threshold; Field[2].InField = 1;
Field[2].SizeMin = hc; Field[2].SizeMax = hf; Field[2].DistMin = 0.05; Field[2].DistMax = 5;
Field[3] = Box; Field[3].VIn = 4*hc; Field[3].VOut = hf;
Field[3].XMin = -0.2; Field[3].XMax = 8; Field[3].YMin = Sin(a) - 0.7; Field[3].YMax = 0.5;
Field[3].Thickness = 2;
Field[4] = Min; Field[4].FieldsList = {2, 3};
Background Field = 4;
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeFromCurvature = 0;
Mesh.Algorithm = 6;    // Frontal-Delaunay

Physical Curve("Inlet", 1) = {4};
Physical Curve("Outlet", 2) = {2};
Physical Curve("FarField", 3) = {1, 3};
Physical Curve("Airfoil", 4) = {11, 12};
Physical Surface("Fluid", 10) = {1};
