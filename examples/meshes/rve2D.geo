DefineConstant[ r = { 1, Path "Gmsh/Parameters"}];
DefineConstant[ h = { 0.05, Path "Gmsh/Parameters"}];
DefineConstant[ ri = { -0.585786437626905*h + 0.414213562373095*r, Path "Gmsh/Parameters"}];

Point(1) = {-r-h, -h, 0, h};
Point(2) = {-h, -r-h, 0, h};
Point(3) = {h, -r-h, 0, h};
Point(4) = {r+h, -h, 0, h};
Point(5) = {r+h, h, 0, h};
Point(6) = {h, r+h, 0, h};
Point(7) = {-h, r+h, 0, h};
Point(8) = {-r-h, h, 0, h};
Point(9) = {-r-h, -r-h, 0, 1};
Point(10) = {r+h, -r-h, 0, 1};
Point(11) = {r+h, +r+h, 0, 1};
Point(12) = {-r-h, +r+h, 0, 1};

Circle(1) = {7, 12, 8};
Circle(2) = {1, 9, 2};
Circle(3) = {3, 10, 4};
Circle(4) = {5, 11, 6};
Line(5) = {6, 7};
Line(6) = {8, 1};
Line(7) = {2, 3};
Line(8) = {4, 5};

Point(13) = {0, 0, 0, 1};
Point(14) = {ri, 0, 0, h};
Point(15) = {0, ri, 0, h};
Point(16) = {-ri, 0, 0, h};
Point(17) = {0, -ri, 0, h};

Circle(9) =  {14, 13, 15};
Circle(10) = {15, 13, 16};
Circle(11) = {16, 13, 17};
Circle(12) = {17, 13, 14};

Line Loop(13) = {1, 6, 2, 7, 3, 8, 4, 5};
Line Loop(14) = {10, 11, 12, 9};
Plane Surface(15) = {13, 14};
Delete {
  Point{12, 11, 10, 9, 13};
}
Delete {
  Point{12};
}
Delete {
  Point{12};
}
Point{7, 6, 5, 4, 3, 2, 1, 8, 15, 14, 17, 16} In Surface{15};
