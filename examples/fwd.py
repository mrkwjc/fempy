r"""
Falling weight deflectometer test
=================================

A *falling weight deflectometer* (FWD) drops a weight on a plate resting
on a pavement. It records the deflections of the surface at a row of
geophones, which form the *deflection basin*. The moduli of the layers are
then back-calculated from the basin. In what follows, the test is
simulated. A half-sine load pulse, with the peak of 40 kN and the duration
of 30 ms, acts as a uniform pressure on a circular plate of radius 0.15 m.
The pavement consists of three layers:

========  ==========  ==============================================
asphalt   0.15 m      viscoelastic: a generalized Maxwell model
base      0.30 m      elastic, with Kelvin-Voigt damping
subgrade  to 6 m      elastic, with Kelvin-Voigt damping
========  ==========  ==============================================

The problem is solved in axisymmetric dynamics, and it is integrated in
time by the generalized-alpha method. The units are m, N, Pa, kg/m³ and s.
"""

import time

import matplotlib.pyplot as plt
import numpy as np

from fempy import (Analysis, GeneralizedAlpha, Load, Material, Model,
                   absorbing, shapes)
from fempy import materials as M

# %%
# The data
# --------

P, T, a = 40e3, 0.030, 0.15             # peak force, pulse, plate radius
p = P / (np.pi * a ** 2)                # the plate's pressure
R, H = 6.0, 6.0                         # the model's radius and depth
layers = {"asphalt": 0.15, "base": 0.30}
nu = {"asphalt": 0.35, "base": 0.35, "subgrade": 0.40}
rho = {"asphalt": 2400.0, "base": 2200.0, "subgrade": 1900.0}
E = {"base": 300e6, "subgrade": 80e6}
# the asphalt: its long-term modulus and Prony terms (E_i, tau_i)
E_inf, prony = 500e6, [(6000e6, 1e-4), (4000e6, 1e-3), (2500e6, 1e-2),
                       (1000e6, 1e-1)]
zeta, f0 = 0.05, 30.0                   # Kelvin-Voigt: ~5 % at 30 Hz
geophones = [0.0, 0.2, 0.3, 0.45, 0.6, 0.9, 1.2, 1.5, 1.8]

# %%
# The mesh
# --------
# The pavement is a cylinder in :math:`(r, z)`, with :math:`z` pointing up
# and the surface at :math:`z = 0`. It is meshed as a grid graded towards
# the plate and the surface, with a node at each geophone. The layers are
# groups of elements, and the plate is a part of the top boundary.

r = np.unique(np.r_[np.linspace(0, a, 4), np.linspace(a, 2.0, 25),
                    np.geomspace(2.0, R, 10), geophones])
r = r[np.r_[True, np.diff(r) > 0.02]]   # (no slivers next to geophones)
z1, z2 = -layers["asphalt"], -layers["asphalt"] - layers["base"]
z = np.unique(np.r_[-np.geomspace(H, 1.0, 10), np.linspace(-1.0, z2, 8),
                    np.linspace(z2, z1, 5), np.linspace(z1, 0.0, 4)])
d = shapes.grid(r, z, etype="quad8")
zc = np.asarray(d.xe.data)[:, 1]                # the elements' centres
d = d.with_groups(egroups={"asphalt": zc > z1,
                           "base": (zc < z1) & (zc > z2),
                           "subgrade": zc < z2})
top = d.boundary["top"]
plate = top.subdomain(np.asarray(top.xe.data)[:, 0] < a)

# %%
# The materials
# -------------
# The asphalt is described by a long-term modulus and Prony terms. The
# Kelvin-Voigt damping of the base and the subgrade is :math:`\mathbf{D} =
# \beta \mathbf{C}`, where :math:`\beta` is chosen for the damping ratio
# :math:`\zeta` at the frequency :math:`f_0`. A
# :class:`~fempy.materials.Material` joins a law with the density, which
# gives the mass.

iso = M.isotropic
beta = zeta / (np.pi * f0)
laws = {
    "asphalt": M.Viscoelastic(iso(E_inf, nu["asphalt"]),
                              [(iso(Ei, nu["asphalt"]), ti)
                               for Ei, ti in prony], dt=1.0),
    "base": M.KelvinVoigt(M.Elastic(iso(E["base"], nu["base"])),
                          beta * iso(E["base"], nu["base"])),
    "subgrade": M.KelvinVoigt(M.Elastic(iso(E["subgrade"],
                                            nu["subgrade"])),
                              beta * iso(E["subgrade"], nu["subgrade"])),
}
materials = {k: Material(rho=rho[k], solid=law) for k, law in laws.items()}

# %%
# The model and the analysis
# --------------------------
# The :class:`~fempy.model.Model` describes what is solved. It is
# axisymmetric, so that the radial displacement of the axis is fixed
# automatically. It carries the pulse on the plate and the absorbing
# boundaries of Lysmer at the outer radius and at the bottom, which let
# the waves out. The :class:`~fempy.analysis.Analysis` describes how the
# model is driven, here with the generalized-alpha integrator.

pulse = lambda t: np.sin(np.pi * t / T) if 0 <= t <= T else 0.0
pavement = Model(
    d, materials, axisymmetric=True,
    loads=[Load(plate, [0.0, -p], amplitude=pulse)],
    dampers=[absorbing("right", E["subgrade"], nu["subgrade"],
                       rho["subgrade"]),
             absorbing("bottom", E["subgrade"], nu["subgrade"],
                       rho["subgrade"])])
fwd = Analysis(pavement, integrator=GeneralizedAlpha(0.8))
print(f"{d}, {2 * d.nnode} dofs; the plate's force "
      f"{float(-fwd.external(T / 2)[:, 1].sum()) / 1e3:.1f} kN "
      f"at the peak")

# %%
# The test
# --------
# The test takes 120 steps of 0.5 ms from the rest at :math:`t = 0`. After
# each step, a callback keeps the deflections at the geophones. The
# histories of the recorded fields could be written for the viewer of gmsh
# by ``fwd.write("fwd.msh")``.

x = np.asarray(d.coors)
surface = np.flatnonzero(np.isclose(x[:, 1], 0.0))
sensors = [surface[np.argmin(np.abs(x[surface, 0] - g))] for g in geophones]
times = np.arange(1, 121) * 0.5e-3
history = [np.zeros(len(sensors))]      # (at rest at t = 0)
t0 = time.perf_counter()
fwd.run(times, record=["u", "v"],
        callback=lambda an: history.append(-np.asarray(
            an.u[sensors, 1]) * 1e6))
history = np.array(history)             # (1 + steps, sensors), micrometres
ts = np.r_[0.0, times]                  # (their times)
print(f"{len(times)} steps in {time.perf_counter() - t0:.1f} s")

# %%
# The deflections
# ---------------
# The peak deflection at each geophone is printed together with its delay
# behind the peak of the load. The farther geophones see the wave later.

print(f"{'r [m]':>6} {'peak [um]':>10} {'at [ms]':>8} {'delay [ms]':>11}")
for k, g in enumerate(geophones):
    i = int(np.argmax(history[:, k]))
    print(f"{x[sensors[k], 0]:6.2f} {history[i, k]:10.1f} "
          f"{ts[i] * 1e3:8.1f} {(ts[i] - T / 2) * 1e3:11.1f}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8))
for k, g in enumerate(geophones):
    ax1.plot(ts * 1e3, history[:, k], label=f"{g:g} m")
ax1.plot(ts * 1e3, [pulse(t) * history.max() for t in ts], "k:",
         label="load (scaled)")
ax1.set(xlabel="t [ms]", ylabel="deflection [µm]")
ax1.legend(fontsize=8)
ax2.plot(geophones, history.max(0), "o-")
ax2.invert_yaxis()
ax2.set(xlabel="r [m]", ylabel="peak deflection [µm]",
        title="the deflection basin")
for ax in (ax1, ax2):
    ax.grid(True, color="0.85", lw=0.5)
plt.tight_layout()
plt.show()
