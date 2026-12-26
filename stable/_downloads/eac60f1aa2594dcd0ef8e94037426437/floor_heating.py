r"""
Floor heating: meshes and result files
======================================

Let us consider pipes of warm water which heat a screed floor. The floor
gives the heat to the room above it. A cell of the floor around one pipe
is sufficient, since the planes halfway between the pipes are planes of
symmetry, without a flux through them. The same holds for the insulation
under the screed. The surface of the floor gives the flux :math:`h (T -
T_\infty)` to the room, which accounts for convection and radiation
together. The walls of the pipes are at the temperature of the water,
:math:`T_w`, and the floor is at the temperature of the room at the
start. The temperature :math:`T` satisfies:

.. math::

    \rho c \, \dot T = \nabla \cdot (k \nabla T).

The example is about files. In what follows, the mesh is read from a
geometry file of gmsh. The results are written for other programs, such as
ParaView and gmsh, and read back. Finally, they are saved exactly for
fempy. The units are m, s, W and °C.
"""

import os
import shutil
import tempfile

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.tri import Triangulation

import fempy.io
from fempy import (BDF, Analysis, Convection, Dirichlet, Heat, Material,
                   nField)
from fempy import materials as M

w, H, r, y = 0.15, 0.07, 0.008, 0.025   # pipe spacing, screed, pipe, depth
k, rho, c = 1.2, 2000.0, 1000.0         # the screed
h, T_room, T_w = 10.8, 20.0, 35.0       # surface, room, water

keep = False        # True: keep the files (in floor_heating/) for ParaView
folder = "floor_heating" if keep else tempfile.mkdtemp()
os.makedirs(folder, exist_ok=True)

# %%
# The mesh
# --------
# The geometry is given in the language of gmsh. It is the rectangle of
# the screed without the disk of the pipe, with physical groups named for
# the screed, its top and the wall of the pipe. The mesh is made of
# quadratic triangles, which are finer at the pipe. In practice such a
# file is drawn in the window of gmsh or written by hand, while here the
# script writes it.

geo = f"w = {w}; H = {H}; r = {r}; y = {y};\n" + """\
SetFactory("OpenCASCADE");
Rectangle(1) = {-w / 2, 0, 0, w, H};
Disk(2) = {0, y, 0, r};
BooleanDifference(3) = {Surface{1}; Delete;}{Surface{2}; Delete;};
top() = Curve In BoundingBox{-w, H - 1e-6, -1, w, H + 1e-6, 1};
pipe() = Curve In BoundingBox{-2 * r, y - 2 * r, -1, 2 * r, y + 2 * r, 1};
Physical Surface("screed") = {3};
Physical Curve("top") = {top()};
Physical Curve("pipe") = {pipe()};
MeshSize{PointsOf{Curve{pipe()};}} = 0.002;
Mesh.MeshSizeMax = 0.006;
Mesh.ElementOrder = 2;
"""
with open(os.path.join(folder, "floor.geo"), "w") as f:
    f.write(geo)

# %%
# The function :func:`fempy.io.read` reads meshes by gmsh. These are its
# own ``.msh`` files and the files of other programs, e.g. ``.unv``,
# ``.med``, ``.bdf`` and ``.vtk``. A geometry file without a mesh, like
# this one, is meshed by gmsh first. The physical groups become groups of
# the domain. The surfaces in 2D become groups of the elements, and the
# curves become groups of the faces and of their nodes.

d = fempy.io.read(os.path.join(folder, "floor.geo"))
print(d)
print("element groups:", list(d.egroups), "face groups:", list(d.fgroups))

# %%
# The analysis
# ------------
# The face groups name the boundaries. The wall of the pipe is kept at
# :math:`T_w` by :class:`~fempy.constraints.Dirichlet`, and the flux of the
# top to the room is given by :class:`~fempy.model.Convection`. The heat
# capacity of the material, :math:`\rho c`, makes the analysis transient.
# It covers 8 hours in steps of 15 minutes, integrated by the second-order
# BDF, and the temperature and the heat flux are recorded.

model = Heat(d, Material(rho=rho, c=c, heat=M.Fourier(k)),
             constraints=[Dirichlet("pipe", T_w)],
             loads=[Convection("top", h, T_room)])
a = Analysis(model, u=nField(d, T_room), integrator=BDF(2))
a.run(3600 * np.arange(0.25, 8.01, 0.25), record=["u", "flux"])
print(f"{len(a.times)} steps to t = {a.t / 3600:g} h")

# %%
# Files for other programs
# ------------------------
# The method :meth:`Analysis.write <fempy.analysis.Analysis.write>` writes
# the recorded results at all the times. The format is given by the
# extension, as follows.
#
# * A ``.pvd`` file is a series of VTK files (``.vtu``), one per step, in a
#   folder beside it. It is read by ParaView, VisIt or PyVista.
# * A ``.xdmf`` file holds the same series in one HDF5 file (``.h5``), with
#   the mesh stored once. It needs h5py, and ParaView opens it with its
#   XDMF Reader.
# * A ``.msh`` file is the mesh of gmsh with its views of the fields.
#
# The function :func:`fempy.io.write` writes any fields to one VTK file,
# here the temperature and the flux of the last step, under the names
# ``T`` and ``q``. The groups of the
# domain are written to these files too, as 0/1 masks (``group:top``,
# ...). The fields at the Gauss points, such as the flux, are written as
# their means over the elements.

a.write(os.path.join(folder, "floor.pvd"))
a.write(os.path.join(folder, "floor.xdmf"))
a.write(os.path.join(folder, "floor.msh"))
fempy.io.write(os.path.join(folder, "final.vtu"), d,
               {"T": a.u, "q": a.field("flux")})


def listing(folder):
    for name in sorted(os.listdir(folder)):
        p = os.path.join(folder, name)
        if os.path.isdir(p):
            n = len(os.listdir(p))
            size = sum(os.path.getsize(os.path.join(p, f))
                       for f in os.listdir(p))
            print(f"{name + '/':14s} {n} files, {size / 1e3:8.0f} kB")
        else:
            print(f"{name:14s} {os.path.getsize(p) / 1e3:17.0f} kB")


listing(folder)

# %%
# Reading them back
# -----------------
# Gmsh also reads the fields of its files. With ``fields=True``, the
# function :func:`fempy.io.read` gives them on the domain read, as the steps
# of each field, and with ``times=True`` also their times. The temperatures
# at the nodes come back as they were, while the flux comes back as its
# means over the elements.

d2, fields, times = fempy.io.read(os.path.join(folder, "floor.msh"),
                                  fields=True, times=True)
for name, steps in fields.items():
    print(f"{name}: {len(steps)} steps of {type(steps[0]).__name__}, "
          f"t = {times[name][0]:g} to {times[name][-1]:g} s")
T_msh = np.array([f.data for f in fields["u"]])
T_run = np.array([f.data for f in a.results["u"]])
print(f"the largest difference of T: {np.abs(T_msh - T_run).max():.1e}")

# %%
# Saving exactly
# --------------
# The function :func:`fempy.io.save` keeps the domain and the fields in a
# NumPy file exactly as they are. The domain includes the mesh, its
# element type and quadrature, and the groups, and the fields include
# those at the Gauss points. The function :func:`fempy.io.load` gives them
# back, so that another script can go on with them. It also reads the
# domain and the recorded results from the checkpoints of a run, i.e. the
# files of :meth:`Analysis.save <fempy.analysis.Analysis.save>`.

fempy.io.save(os.path.join(folder, "floor.npz"), d,
              {"T": a.results["u"], "q": a.results["flux"]},
              times={"T": a.times, "q": a.times})
d3, fields, times = fempy.io.load(os.path.join(folder, "floor.npz"),
                                  fields=True, times=True)
same = all(np.array_equal(f.data, g.data) for f, g in
           zip(fields["T"] + fields["q"],
               a.results["u"] + a.results["flux"]))
print(f"{d3}, the same mesh: {np.array_equal(d3.coors, d.coors)}, "
      f"the same fields: {same}")

listing(folder)
if not keep:
    shutil.rmtree(folder)

# %%
# The floor warming up
# --------------------
# The temperature and the heat flux are plotted from the loaded fields,
# after the first hour and at the end. The arrows show the means of the
# flux over the elements. The heat spreads from the pipe up to the
# surface.

xy = np.asarray(d3.coors)
tri = Triangulation(xy[:, 0], xy[:, 1], np.asarray(d3.conec)[:, :3])
X, Y = np.meshgrid(np.linspace(-0.07, 0.07, 15), np.linspace(0.005, 0.065, 7))
e = tri.get_trifinder()(X, Y)           # the elements at the arrows
X, Y, e = X[e >= 0], Y[e >= 0], e[e >= 0]   # (none in the pipe)
fig, axes = plt.subplots(2, 1, figsize=(7, 6.2), sharex=True)
for ax, hours in zip(axes, [1.0, 8.0]):
    i = int(np.argmin(np.abs(np.array(times["T"]) - 3600 * hours)))
    cs = ax.tricontourf(tri, fields["T"][i].data, levels=np.arange(20, 35.1,
                                                                    1.0))
    q = np.asarray(fields["q"][i].data).mean(1)[e]     # (x, y, 0)
    ax.quiver(X, Y, q[:, 0], q[:, 1], color="w", edgecolor="k", lw=0.4,
              scale=6000, width=0.004)
    ax.set(aspect="equal", ylabel="y [m]", title=f"t = {hours:g} h")
axes[-1].set_xlabel("x [m]")
fig.colorbar(cs, ax=axes, label="T [°C]", shrink=0.8)
plt.show()

# %%
# The temperature of the surface is the highest above the crown of the
# pipe and the lowest halfway between the pipes. The heat which the
# surface gives to the room per square metre of the floor is :math:`h
# (\bar T - T_\infty)`. The floor is warm in about three hours.

top = d3.ngroup("top", sort="x")
T_top = np.array([f[top] for f in fields["T"]])
hours = np.r_[0.0, np.array(times["T"]) / 3600]
T_top = np.r_[np.full((1, len(top)), T_room), T_top]
mean = np.trapezoid(T_top, xy[top, 0], axis=1) / w
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True)
ax1.plot(hours, T_top.max(1), label="above the pipe")
ax1.plot(hours, mean, label="mean")
ax1.plot(hours, T_top.min(1), label="between the pipes")
ax1.set(ylabel="surface T [°C]")
ax1.legend()
ax2.plot(hours, h * (mean - T_room), color="C3")
ax2.set(xlabel="t [h]", ylabel="heat output [W/m²]")
for ax in (ax1, ax2):
    ax.grid(True, color="0.85", lw=0.5)
plt.tight_layout()
plt.show()
print(f"after {hours[-1]:g} h: the surface at {T_top[-1].min():.1f} to "
      f"{T_top[-1].max():.1f} °C, the heat output "
      f"{h * (mean[-1] - T_room):.0f} W/m²")
