// A 2 x 1 plate with three coolant channels, for examples/gmsh_cooling_plate_2d.jl.
// Finch reads this file directly: mesh("cooling_plate.geo") lets Gmsh mesh it.
SetFactory("OpenCASCADE");
Rectangle(1) = {0, 0, 0, 2, 1};
Disk(2) = {0.5, 0.55, 0, 0.15};
Disk(3) = {1.0, 0.45, 0, 0.15};
Disk(4) = {1.5, 0.55, 0, 0.15};
BooleanDifference(10) = { Surface{1}; Delete; }{ Surface{2, 3, 4}; Delete; };

eps = 1e-6;
left()  = Curve In BoundingBox{-eps, -eps, -eps, eps, 1 + eps, eps};
right() = Curve In BoundingBox{2 - eps, -eps, -eps, 2 + eps, 1 + eps, eps};
Physical Curve("Heated Base", 1) = Curve In BoundingBox{-eps, -eps, -eps, 2 + eps, eps, eps};
Physical Curve("Top", 2)         = Curve In BoundingBox{-eps, 1 - eps, -eps, 2 + eps, 1 + eps, eps};
Physical Curve("Sides", 3)       = {left(), right()};
Physical Curve("Channels", 4)    = Curve In BoundingBox{0.3, 0.25, -eps, 1.7, 0.75, eps};
Physical Surface("Plate", 5)     = {10};

Mesh.MeshSizeMax = 0.04;
