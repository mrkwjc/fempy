r"""
A necked bar in gmsh
====================

Let us consider a bar with a neck in plane strain, made of a von Mises
material with hardening. The bar is pulled by its end, and the plastic
flow concentrates in the neck. In what follows, the results are written
to a gmsh file, read back and shown in the window of gmsh by
:func:`fempy.mesh.preview`.

This example needs gmsh (``pip install gmsh``) and a display. Therefore it
is not run when the documentation is built.
"""

import numpy as np

import fempy.io
import fempy.mesh
from fempy import Analysis, Dirichlet, shapes
from fempy import materials as M

# %%
# The bar and its run
# -------------------
# The bar is a rectangle, which is mapped so that its height narrows by
# 20 % in the middle. The left end and the bottom are supported on rollers,
# and the right end is pulled.


def neck(x):
    return x * np.c_[np.ones(len(x)), 1 - 0.2 * np.exp(-(x[:, 0] - 5) ** 2)]


d = shapes.rectangle(10, 1, nx=40, ny=6, etype="quad8", map=neck)
a = Analysis(d, M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0), H=2e3),
             constraints=[Dirichlet("left", comps=0),
                          Dirichlet("bottom", comps=1),
                          Dirichlet("right", 0.02, comps=0,
                                    amplitude=lambda t: t)])
a.run(np.linspace(0, 1, 9)[1:], record=["u", "mises", "kappa"])

# %%
# The results in gmsh
# -------------------
# The fields recorded at every step are written to ``bar.msh``. Reading
# the file gives the domain and the fields back, which are then opened by
# the preview.

a.write("bar.msh")
d, res = fempy.io.read("bar.msh", fields=True)
fempy.mesh.preview(d, res)
