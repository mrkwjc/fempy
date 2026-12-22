# Results in files

Results are kept in files for two different purposes, and fempy keeps
the two kinds apart. The first kind is for *viewing*, in other programs
such as ParaView, VisIt, PyVista or gmsh. Such files are written by
`write` and read by `read`, and their contents are converted to the
formats of those programs, so that they do not come back exactly. The
second kind is for fempy itself. Such files are saved by `save` and
loaded by `load`, and they keep the domain and the fields exactly, so
that the work can go on from them. In what follows, the results of an
analysis are written for viewing first, and their formats are described.
Then single fields are written, and the results are saved exactly and
loaded back. Finally, the meshes of other programs are read.

## Results of an analysis

Let us consider the bar of [Derivatives](derivatives.md), here of
quadratic elements, stretched in four steps, with its displacements, its
von Mises stress and its equivalent plastic strain recorded after each
step:

```python
import os

from fempy import Analysis, Dirichlet, shapes
from fempy import materials as M

d = shapes.rectangle(1.0, 0.1, nx=10, ny=1, etype="quad8")


def ramp(t):
    return t


law = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0))
an = Analysis(d, law, constraints=[
    Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
    Dirichlet("right", 0.004, comps=0, amplitude=ramp)])
results = an.run([0.25, 0.5, 0.75, 1.0], record=["u", "mises", "kappa"])
an.write("bar.pvd")
print(sorted(os.listdir(".")))
print(sorted(os.listdir("bar")))
```

```text
['bar', 'bar.pvd']
['bar_0000.vtu', 'bar_0001.vtu', 'bar_0002.vtu', 'bar_0003.vtu']
```

{meth}`Analysis.write <fempy.analysis.Analysis.write>` writes the
recorded results that are fields, at all the recorded times. With none
recorded, it writes the current solution. The format follows from the
extension of the file:

- ".vtu": the XML format of VTK, for a single step;
- ".pvd": a series of steps, one ".vtu" file per step, in a directory
  named as the file, and listed with their times in the ".pvd" file.
  ParaView opens the ".pvd" file and steps through the times;
- ".xdmf": a series in the XDMF format, with the data in an HDF5 file of
  the same name, in which the mesh and what does not change are stored
  once. It needs h5py (`pip install "fempy[xdmf]"`), it does not take
  cubic elements, and it suits long series of large meshes;
- ".msh": a file of gmsh, which opens in its window. It needs gmsh.

The formats have no values at the Gauss points. A gField, e.g. the
stress or the plastic strain, is therefore written as its means over the
elements, and an nField as values at the nodes. Vectors are padded to
three components, so that the displacements of a plane problem warp the
mesh, by the filter *Warp By Vector* of ParaView. Tensors are written as
nine components, row by row. Except in ".msh", each group of the domain
is written as well, as a mask of 0 and 1 named "group:" and the name of
the group, so that a part of the mesh can be picked out by a threshold.

## Single fields

Any fields of a domain are written by {func}`fempy.io.write`. The means
over the elements show the jumps of the stress between them, which
reveal where the mesh is too coarse. A smooth stress is projected to the
nodes by {func}`~fempy.fields.onnodes`, e.g. for a contour plot:

```python
import fempy.io
from fempy.fields import onnodes

fempy.io.write("bar.vtu", d, {"u": an.u, "stress": onnodes(an.stress)})
```

The fields given as lists are series of steps, with their times given by
`times`, e.g. `fempy.io.write("T.pvd", d, {"T": [T1, T2]}, times={"T":
[0.5, 1.0]})`. A field that is not a list is the same in all the steps.

## Exact files

{func}`fempy.io.save` keeps a domain and fields exactly, in a NumPy
archive (".npz"). It keeps the coordinates, the connectivity, the
element with its quadrature, the groups and the measure of the domain.
The fields are kept as they are, also those at the Gauss points, and so
are numeric arrays. {func}`fempy.io.load` gives them back. The file of
{meth}`Analysis.save <fempy.analysis.Analysis.save>`, which keeps the
state of an analysis to go on from it, holds its recorded results too.
They are read without the script that made them:

```python
an.save("bar.npz")
d2, fields, times = fempy.io.load("bar.npz", fields=True, times=True)
print(d2, list(fields), times["kappa"])
print(round(float(fields["kappa"][-1].max()), 5))
```

```text
Domain(quad8, nelem=10, ndime=2) ['u', 'mises', 'kappa'] [0.25, 0.5, 0.75, 1.0]
0.00306
```

The loaded fields are on the saved domain, so that they can be
calculated with, plotted or written for viewing as above. Going on with
the analysis itself from such a file is described in [Monitoring,
checkpoints and restarts](monitoring.md).

## Files of other programs

The meshes of gmsh and of other programs are read by
{func}`fempy.io.read`, by gmsh. These are the ".msh" files of gmsh, its
geometry files, which are meshed if they hold no mesh (".geo", and CAD
files such as ".step"), and the meshes of other programs (".unv",
".med", ".bdf", ".vtk", ".mesh" and others). The physical groups of the
file become the groups of the domain, as described in [Domains, elements
and fields](domains.md#meshes-from-gmsh). The fields of a ".msh" file
written by fempy come back with `fields=True`, as nFields and eFields:

```{code-block} python
an.write("bar.msh")
d3, fields = fempy.io.read("bar.msh", fields=True)
print(d3, len(fields["kappa"]))     # Domain(quad8, nelem=10, ndime=2) 4
```

The results are also shown in the window of gmsh, without a file, by
{meth}`Analysis.preview <fempy.analysis.Analysis.preview>` and
{func}`fempy.mesh.preview`, and while they are computed by
{func}`fempy.mesh.live`. These need gmsh with its graphical interface
and a display.

## See also

- {mod}`fempy.io` in the API reference.
- The example of the [floor heating](../examples/floor_heating.rst),
  whose mesh is read from a geometry file of gmsh, and whose results are
  written for ParaView and gmsh, read back, and saved exactly.
- The examples of a [bar in gmsh](../examples/bar.rst) and of a [live
  view](../examples/live_wave.rst) in the window of gmsh.
