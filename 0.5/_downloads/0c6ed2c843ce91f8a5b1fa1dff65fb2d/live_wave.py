r"""
A live view in gmsh
===================

A field that changes while it is computed can be shown in the window of
gmsh by :func:`fempy.mesh.live`. Let us consider a travelling wave,
:math:`u = \sin(4x - t) \cos(3y + t/2)`, on a :math:`2 \times 1` plate
meshed with gmsh. A short sleep stands in for the step of a solver. The
run stops early when the window is closed. Otherwise, the window stays
open at the end until it is closed.

This example needs gmsh (``pip install gmsh``) and a display. Therefore it
is not run when the documentation is built.
"""

import time

import jax.numpy as jnp

import fempy.mesh as fm
from fempy import nField

keep = False            # True: keep every frame (to replay them in gmsh)

# %%
# The mesh
# --------
# The mesh is built with the API of gmsh inside :func:`fempy.mesh.model`,
# and it is then read into a domain.

with fm.model() as gmsh:
    gmsh.model.occ.addRectangle(0, 0, 0, 2, 1)
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.05)
    gmsh.model.mesh.generate(2)
    d = fm.from_gmsh()

# %%
# The live view
# -------------
# The method ``view.update`` shows the new data, and it returns False once
# the window has been closed. The frames are at least ``interval`` seconds
# apart, which is 0.2 by default. The steps between them are held back at
# no cost, so that the drawing does not slow the computation down. Here
# the interval is 0.05, which gives a smooth wave.

x, y = d.coors[:, 0], d.coors[:, 1]
with fm.live(d, keep=keep, interval=0.05) as view:
    for i in range(300):
        t = 0.05 * i
        u = nField(d, jnp.sin(4 * x - t) * jnp.cos(3 * y + 0.5 * t))
        if not view.update({"u": u}, time=t):
            break
        time.sleep(0.02)                # (a solver's step)
print("done")
