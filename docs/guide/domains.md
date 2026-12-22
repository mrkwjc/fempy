# Domains, elements and fields

Every analysis in fempy starts from a mesh. The mesh is held by a
*domain*, which also names its parts, e.g. the sides on which the
supports and the loads act, or the element groups of different
materials. The values of a quantity on a domain, such as a temperature,
a displacement or a stress, make a *field*. In what follows, meshes of
basic shapes are built first, and their groups and geometry are
described. Then the element types are listed, and meshes of other shapes
are made by gmsh. Finally, fields are created and calculated with. The
blocks of code, run one after another, make one script; each block is
followed by what it prints.

## Meshes of basic shapes

The module {mod}`fempy.shapes` builds structured meshes of lines,
rectangles, boxes, disks and cylinders, without any mesh generator. Let
us consider a plate of 2 × 1, divided into 4 × 2 quadratic elements:

```python
from fempy import shapes

d = shapes.rectangle(2.0, 1.0, nx=4, ny=2, etype="quad8")
print(d)
print(d.nnode, d.nelem, d.ndime)
```

```text
Domain(quad8, nelem=8, ndime=2)
37 8 2
```

The result is a {class}`~fempy.domain.Domain`: the coordinates of the
nodes, the connectivity of the elements and their named groups. Its
dimension `ndime` is that of the space, and the elements are all of one
type.

A mesh graded towards a load or a boundary is made by
{func}`~fempy.shapes.grid`, from the coordinates of its grid lines. The
grid below is fine near the top, where a load could act, and coarse at
the bottom:

```python
import numpy as np

x = np.linspace(0.0, 2.0, 9)
y = np.sin(np.linspace(0.0, np.pi / 2, 7))
g = shapes.grid(x, y, etype="quad4")
print(g)
print(np.diff(y).round(3))
```

```text
Domain(quad4, nelem=48, ndime=2)
[0.259 0.241 0.207 0.159 0.1   0.034]
```

The disks and the cylinders are *O-grids*, i.e. a square core with four
curved blocks around it. Several meshes are made into one by
{func}`~fempy.shapes.join`, and a map of the coordinates bends a grid
into a curved shape, e.g. a ring (see the examples of
{func}`~fempy.shapes.rectangle`).

## Groups

The sides of a grid are named after the axes: "left" and "right" in x,
"bottom" and "top" in y, "back" and "front" in z. Each side is a group
of nodes and a group of faces:

```python
print(list(d.ngroups), list(d.fgroups))
print(d.ngroup("bottom", sort="x"))
```

```text
['left', 'right', 'bottom', 'top'] ['left', 'right', 'bottom', 'top']
[ 0  5  8 13 16 21 24 29 32]
```

{meth}`Domain.ngroup <fempy.domain.Domain.ngroup>` gives the numbers of
the nodes of a group, here sorted along x. The constraints and the loads
are placed on the groups by their names, e.g. `Dirichlet("left")` or
`Load("right", ...)`, as shown in [Models and analyses](models.md).

Groups of elements, e.g. of two materials, are added by
{meth}`Domain.with_groups <fempy.domain.Domain.with_groups>`. A group
may be given by a mask of the elements, here those whose centroids lie
left of x = 1:

```python
d = d.with_groups(egroups={"steel": d.xe[:, 0] < 1.0,
                           "concrete": d.xe[:, 0] > 1.0})
print(d.egroups["steel"])
print(d["steel"])
```

```text
[0 1 2 3]
Domain(quad8, nelem=4, ndime=2)
```

Domains are not changed in place, so the result is a new domain.
Indexing a domain by the name of an element group gives its *subdomain*,
i.e. the elements of the group. In the same way, {attr}`Domain.boundary
<fempy.domain.Domain.boundary>` is a domain of the outer faces, whose
elements have one dimension less:

```python
right = d.boundary["right"]
print(d.boundary)
print(right, float(right.vol))
```

```text
Domain(line3, nelem=12, ndime=2)
Domain(line3, nelem=2, ndime=2) 1.0
```

All these parts share the nodes of the domain that they come from. A
node has the same number in each of them. Thus a field on the nodes of a
body is also a field on its boundary, without any transfer.

## Geometry

The geometry is computed when it is asked for, and most of it is given
as fields: the coordinates of the nodes, {attr}`~fempy.domain.Domain.x`,
of the Gauss points, {attr}`~fempy.domain.Domain.xg`, and of the
centroids of the elements, {attr}`~fempy.domain.Domain.xe`. The weights
of the integration are {attr}`~fempy.domain.Domain.dv`, the volume is
{attr}`~fempy.domain.Domain.vol`, and the outer normal of a boundary is
{attr}`~fempy.domain.Domain.normal`:

```python
print(d.x.shape, d.xg.shape, d.xe.shape)
print(round(float(d.vol), 6))
print(right.normal[0, 0])
```

```text
(37, 2) (8, 9, 2) (8, 2)
2.0
[1. 0.]
```

A plane domain stands for a body of unit thickness. Another thickness,
the cross-section of a bar or an axisymmetric body are given by the
*measure* of the domain, set by {meth}`Domain.with_measure
<fempy.domain.Domain.with_measure>`. Every integral over the domain and
its parts includes it. With `axisymmetric=True` the coordinates are $(r,
z)$, and a point stands for the circle $2 \pi r$. The rectangle then
becomes a cylinder of the radius 2 and the height 1:

```python
print(round(float(d.with_measure(thickness=0.1).vol), 6))
plug = d.with_measure(axisymmetric=True)
print(round(float(plug.vol), 6), round(4 * np.pi, 6))
```

```text
0.2
12.566371 12.566371
```

## Elements

The elements are given by the names of their types. In one dimension
these are line2, line3 and line4. In two dimensions they are tria3,
tria6 and tria10, and quad4, quad8 and quad9. In three dimensions they
are tetr4, tetr10 and tetr20, and hexa8, hexa20 and hexa27. The number
in a name is that of the nodes. Each type has a default quadrature, the
lowest one that integrates the stiffness of an undistorted element
exactly. Its reduced version, named with an "r", e.g. "quad8r", has
fewer Gauss points:

```python
from fempy import element

print(element("quad8"), element("quad8").ngauss, element("quad8r").ngauss)
print(d.with_quadrature(degree=3).ngauss)
```

```text
Quad8(degree=5) 9 4
4
```

{meth}`Domain.with_quadrature <fempy.domain.Domain.with_quadrature>`
sets another degree on a domain. The choice of the element matters in
bending. Linear elements, quad4 and tria3, are too stiff in bending, so
that a beam with few of them over its height deflects too little.
Quadratic ones (quad8, quad9, tria6) are thus the usual choice for
solids, as in [Getting started](../getting-started.md). The shape
functions and the quadratures are given on the theory page [Weak form
and discretization](../theory/methods/discretization.md).

## Meshes from gmsh

Other shapes are meshed by [gmsh](https://gmsh.info), through its Python
API (`pip install "fempy[mesh]"`). Within the context of
{func}`fempy.mesh.model` the module `gmsh` is initialized with a new,
temporary model. The geometry is built and meshed there by the calls of
gmsh, and {func}`fempy.mesh.from_gmsh` turns the mesh into a domain. Let
us consider a plate with a hole, meshed by quadratic triangles:

```python
import fempy.mesh

with fempy.mesh.model() as gmsh:
    occ = gmsh.model.occ
    plate = occ.addRectangle(0, 0, 0, 4, 2)
    hole = occ.addDisk(2, 1, 0, 0.5, 0.5)
    occ.cut([(2, plate)], [(2, hole)])
    occ.synchronize()
    left = gmsh.model.getEntitiesInBoundingBox(-0.1, -0.1, -0.1,
                                               0.1, 2.1, 0.1, dim=1)
    gmsh.model.addPhysicalGroup(1, [tag for _, tag in left], name="left")
    gmsh.model.addPhysicalGroup(2, [plate], name="plate")
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.2)
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.setOrder(2)
    h = fempy.mesh.from_gmsh()

print(h, list(h.ngroups), list(h.egroups))
print(round(float(h.vol), 4), round(8 - np.pi / 4, 4))
```

```text
Domain(tria6, nelem=..., ndime=2) ['left'] ['plate']
7.2146 7.2146
```

The physical groups of gmsh become the groups of the domain. A group of
the highest dimension, here of surfaces, is a group of elements. A group
of a lower dimension, here of curves, is a group of nodes and of faces,
so that `Dirichlet("left")` and `h.boundary["left"]` work as on the
grids above. After the block, gmsh is left as it was found, i.e. not
initialized.

Meshes in files, of gmsh (".msh", ".geo") or of other programs (".unv",
".med", ".bdf", ".vtk" and others), are read by {func}`fempy.io.read`,
also by gmsh. Any other mesh is given by its arrays, `Domain(coors,
conec, "tria3")`, with the nodes of each element in the order of gmsh.

## Fields

A field holds the values of a quantity on a domain. There are three
kinds, by the points that have the values:

- an {class}`~fempy.fields.nField` has values at the nodes, interpolated
  in the elements by their shape functions;
- an {class}`~fempy.fields.eField` has one value in each element;
- a {class}`~fempy.fields.gField` has values at the Gauss points.

The solutions of the models are nFields, while their gradients, the
strains and the stresses are gFields. Let us consider a temperature that
grows linearly from 20 on the left side to 40 on the right one:

```python
from fempy import nField

T = nField(d, 20.0 + 10.0 * d.x[:, 0])
print(T)
print(T["right"])
print(T.min(), T.max())
```

```text
nField(vshape=(), Domain(quad8, nelem=8, ndime=2))
[40. 40. 40. 40. 40.]
20.0 40.0
```

A field is indexed as its array of values, `T.data`, and by the names of
the node groups. The reductions {meth}`~fempy.fields.Field.min`,
{meth}`~fempy.fields.Field.max`, {meth}`~fempy.fields.Field.sum` and
{meth}`~fempy.fields.Field.mean` count only the nodes that the elements
of the domain use. The shape of the value at one point is `vshape`: `()`
for a scalar, `(2,)` for a vector in the plane, `(3, 3)` for a tensor.

The fields are calculated with at each point. The operators `+ - * / **`
and `@` act pointwise, and a field of another kind is brought to the
Gauss points first, which is exact. The gradient of an nField is a
gField, given by {func}`~fempy.fields.grad`. Thus the heat flux of
Fourier's law, $\mathbf{q} = -k \nabla T$, with a conductivity of 2 in
the steel and of 1 in the concrete, is written as follows:

```python
from fempy import eField, grad

k = eField(d, np.where(d.xe[:, 0] < 1.0, 2.0, 1.0))
q = -k * grad(T)
print(q)
print(round(float(q[..., 0].min()), 6), round(float(q[..., 0].max()), 6))
```

```text
gField(vshape=(2,), Domain(quad8, nelem=8, ndime=2))
-20.0 -10.0
```

A function written for one point is applied to all of them by
{meth}`~fempy.fields.Field.map`, and the functions of
{mod}`fempy.tensor` take fields as they take the values of one point.
The integral over the domain is {meth}`~fempy.fields.Field.integrate`,
and the mean by volume is {attr}`~fempy.fields.Field.average`. The
temperature is linear in x, so that its mean is the value in the
middle, 30. Below, the map gives the temperature in kelvins:

```python
print(round(float(T.integrate()), 6), round(float(T.average), 6))
print(T.map(lambda t: t + 273.15).max())
```

```text
60.0 30.0
313.15
```

The transfers that lose information are written out.
{func}`~fempy.fields.onelems` gives the means over the elements, and
{func}`~fempy.fields.onnodes` a projection to the nodes, e.g. of a
stress for a plot. Fields are not changed in place:
`T.at["left"].set(0.0)` is a copy with other values at the left side.

Fields and domains are pytrees of JAX. Their values and the coordinates
of the nodes are traced by the transformations of JAX, while the
connectivity and the groups are static. A field can thus be passed to a
function that is differentiated or compiled, as shown in
[Derivatives](derivatives.md).

## Preview

A domain and its fields are shown in the window of gmsh by
{meth}`Domain.preview <fempy.domain.Domain.preview>`, and a single field
by its own {meth}`~fempy.fields.Field.preview`. A field is given by
name, or as a list of fields, one per step, with their times:

```{code-block} python
d.preview()                          # the mesh and its groups
d.preview({"T": T, "q": q})          # with fields
T.preview("T")                       # one field
d.preview({"T": [T, 2 * T]}, {"T": [0.0, 1.0]})   # two steps
```

A gField is shown by its means over the elements. The call returns when
the window is closed. It needs gmsh with its graphical interface and a
display, so that it is not run on a cluster; the same views are written
to a file by {func}`fempy.io.write`, as described in [Results in
files](files.md).

## See also

- {mod}`fempy.domain`, {mod}`fempy.shapes`, {mod}`fempy.mesh`,
  {mod}`fempy.elements` and {mod}`fempy.fields` in the API reference.
- The examples of a [bar](../examples/bar.rst), shown in gmsh, and of
  the [floor heating](../examples/floor_heating.rst), whose mesh is read
  from a geometry file of gmsh.
- [Weak form and discretization](../theory/methods/discretization.md):
  the shape functions, the quadratures and the assembly.
