"""
The falling weight deflectometer (FWD) test as an Application
(fempy.application): a layered pavement under an impulse load,
axisymmetric dynamics (examples/fwd.py), its layer parameters traced
(back-calculation: derivatives of the geophone histories by AD; studies),
the geometry, the load, the boundaries and the time steps as options.

A load pulse (default: a half-sine, 40 kN peak, 30 ms; or a measured
force history) on a circular plate (radius 0.15 m, a uniform pressure)
on three layers:

    asphalt    0.15 m   viscoelastic, generalized Maxwell (Prony series)
    base       0.30 m   elastic, Kelvin-Voigt damping
    subgrade   to 6 m   elastic, Kelvin-Voigt damping

The model is a cylinder (r, z), z up, the surface at z = 0. Its outer
side and bottom are absorbing (Lysmer dashpots of the subgrade) or fixed
(the bottom, u_r = 0 on the side); a stiff layer at a given depth: the
bottom there, fixed. Fixed boundaries reflect: at 6 m the P wave from
the bottom is back after ~38 ms and changes the unloading tail by ~25 um
(docs/design/fwd-backcalculation.md): absorbing ones for fits of the histories.

Outputs: per step the deflections at the geophones (um, down positive);
per run the basin (the peak deflections) and the times of the peaks.
The fitting window (app.window, app.in_window: the steps in it) is an
option of its own: the run may go on after it.

Units: m, N, Pa, kg/m^3, s; deflections in micrometres.
"""

import jax.numpy as jnp
import numpy as np

from fempy import (Analysis, Dirichlet, GeneralizedAlpha, Load, Material,
                   Model, absorbing, shapes)
from fempy import materials as M
from fempy.application import Application, Output, Parameter

# the asphalt's Prony series (E_i, tau_i) at the test temperature; its
# moduli times the parameter 'stiffness'
PRONY = ((6000e6, 1e-4), (4000e6, 1e-3), (2500e6, 1e-2), (1000e6, 1e-1))
GEOPHONES = (0.0, 0.2, 0.3, 0.45, 0.6, 0.9, 1.2, 1.5, 1.8)
LAYERS = ("asphalt", "base", "subgrade")


class FWD(Application):
    """
    The FWD test (see the module docstring). Options:

        asphalt, base - the layer thicknesses (m)
        radius, depth - the model's radius and depth (m)
        stiff_layer   - the depth of a stiff layer (m): the model's bottom
                        there, fixed (None: 'depth', 'boundary')
        boundary      - "absorbing" (Lysmer dashpots) or "fixed": the
                        outer side and (without a stiff layer) the bottom
        plate         - the plate radius (m)
        force, pulse  - the half-sine load: peak (N), duration (s)
        load          - a measured force history (times [s], forces [N])
                        instead of the half-sine (linear in between, zero
                        after it)
        geophones     - their distances from the load axis (m)
        dt, duration  - the time step and the end of the run (s)
        window        - the end of the fitting window (s; None: duration)
        refine        - the mesh: element counts times it (1: the
                        example's mesh)
        f0            - the frequency (Hz) at which the Kelvin-Voigt
                        damping D = beta C gives the ratio zeta
        rho_inf       - the generalized-alpha spectral radius
    """

    name, version = "fwd", "1"
    parameters = [
        # asphalt
        Parameter("stiffness", 1.0, (0.3, 3.0), scale="log",
                  doc="the asphalt's Prony moduli times it"),
        Parameter("E_inf", 500e6, (100e6, 2e9), "Pa", scale="log",
                  doc="the asphalt's long-term modulus"),
        # the layers below
        Parameter("E_base", 300e6, (50e6, 1e9), "Pa", scale="log"),
        Parameter("E_subgrade", 80e6, (20e6, 400e6), "Pa", scale="log"),
        Parameter("zeta", 0.05, (0.005, 0.2), scale="log",
                  doc="the damping ratio of the base and subgrade at f0"),
        # fixed by default (known or of little influence)
        Parameter("nu_asphalt", 0.35, (0.25, 0.45)),
        Parameter("nu_base", 0.35, (0.2, 0.45)),
        Parameter("nu_subgrade", 0.40, (0.25, 0.49)),
        Parameter("rho_asphalt", 2400.0, (2200.0, 2600.0), "kg/m^3"),
        Parameter("rho_base", 2200.0, (1800.0, 2400.0), "kg/m^3"),
        Parameter("rho_subgrade", 1900.0, (1500.0, 2200.0), "kg/m^3")]
    outputs = [
        Output("deflection", per="step", unit="um",
               doc="at the geophones, down positive"),
        Output("basin", unit="um",
               doc="the peak deflections at the geophones (at the step of "
                   "the peak: its derivative is that step's)"),
        Output("peak_time", unit="s", smooth=False,
               doc="the times of the peaks")]

    def setup(self, asphalt=0.15, base=0.30, radius=6.0, depth=6.0,
              stiff_layer=None, boundary="absorbing", plate=0.15,
              force=40e3, pulse=0.030, load=None, geophones=GEOPHONES,
              dt=0.5e-3, duration=0.060, window=None, refine=1.0, f0=30.0,
              rho_inf=0.8):
        if boundary not in ("absorbing", "fixed"):
            raise ValueError(f"FWD: boundary 'absorbing' or 'fixed', got "
                             f"{boundary!r}")
        z2 = asphalt + base
        H = depth if stiff_layer is None else stiff_layer
        if H <= z2 + 0.1:
            raise ValueError(f"FWD: the bottom ({H} m) must be below the "
                             f"base ({z2} m)")
        g = np.sort(np.asarray(geophones, dtype=float))
        if g[0] < 0 or g[-1] >= radius:
            raise ValueError("FWD: the geophones between the axis and the "
                             "model's radius")
        self.boundary, self.stiff_layer = boundary, stiff_layer
        self.f0, self.rho_inf, self.geophones = f0, rho_inf, g

        # the mesh: graded towards the plate and the surface; nodes at the
        # geophones
        def n(k):
            return max(2, int(round(k * refine)))
        near = max(2.0, 1.1 * g[-1])
        r = np.unique(np.r_[np.linspace(0, plate, n(3) + 1),
                            np.linspace(plate, near, n(24) + 1),
                            np.geomspace(near, radius, n(9) + 1), g])
        r = r[np.r_[True, np.diff(r) > 0.02]]   # (no slivers)
        r[-1] = radius
        zn = max(1.0, z2 + 0.25)
        deep = (np.r_[-np.geomspace(H, zn, n(9) + 1),
                      np.linspace(-zn, -z2, n(7) + 1)] if H > zn + 0.5
                else np.linspace(-H, -z2, n(7) + 1))
        z = np.unique(np.r_[deep, np.linspace(-z2, -asphalt, n(4) + 1),
                            np.linspace(-asphalt, 0.0, n(3) + 1)])
        d = shapes.grid(r, z, etype="quad8")
        zc = np.asarray(d.xe.data)[:, 1]
        self.domain = d.with_groups(egroups={
            "asphalt": zc > -asphalt,
            "base": (zc < -asphalt) & (zc > -z2),
            "subgrade": zc < -z2})
        top = self.domain.boundary["top"]
        self.plate = top.subdomain(np.asarray(top.xe.data)[:, 0] < plate)
        self.pressure = force / (np.pi * plate ** 2)
        x = np.asarray(self.domain.coors)
        surface = np.flatnonzero(np.isclose(x[:, 1], 0.0))
        self.sensors = np.array([surface[np.argmin(np.abs(x[surface, 0] -
                                                          gi))] for gi in g])

        # the load's amplitude (the pressure's factor)
        if load is None:
            self.pulse = pulse
            self.amplitude = self._half_sine
        else:
            ts, fs = (np.asarray(a, dtype=float) for a in load)
            self.pulse = None
            self.amplitude = (np.r_[ts, ts[-1] + dt],
                              np.r_[fs, 0.0] / force)
        n_steps = int(round(duration / dt))
        self.times = np.arange(1, n_steps + 1) * dt
        self.window = duration if window is None else window
        self.in_window = self.times <= self.window + 1e-12

    def _half_sine(self, t):
        T = self.pulse
        return float(np.sin(np.pi * t / T)) if 0 <= t <= T else 0.0

    def build(self, p):
        iso = M.isotropic
        beta = p["zeta"] / (np.pi * self.f0)    # D = beta C: zeta at f0
        nu = {k: p[f"nu_{k}"] for k in LAYERS}

        def kv(E, nu):
            return M.KelvinVoigt(M.Elastic(iso(E, nu)), beta * iso(E, nu))
        materials = {
            "asphalt": M.Viscoelastic(
                iso(p["E_inf"], nu["asphalt"]),
                [(iso(p["stiffness"] * Ei, nu["asphalt"]), ti)
                 for Ei, ti in PRONY], dt=1.0),
            "base": kv(p["E_base"], nu["base"]),
            "subgrade": kv(p["E_subgrade"], nu["subgrade"])}
        materials = {k: Material(rho=p[f"rho_{k}"], solid=law)
                     for k, law in materials.items()}
        sub = (p["E_subgrade"], nu["subgrade"], p["rho_subgrade"])
        if self.stiff_layer is not None:
            fixed, dampers = ["bottom"], []
        else:
            fixed, dampers = [], []
            if self.boundary == "fixed":
                fixed.append("bottom")
            else:
                dampers.append(absorbing("bottom", *sub))
        if self.boundary == "fixed":
            constraints = [Dirichlet("right", comps=0)]
        else:
            constraints = []
            dampers.append(absorbing("right", *sub))
        constraints += [Dirichlet(w) for w in fixed]
        model = Model(
            self.domain, materials, axisymmetric=True,
            loads=[Load(self.plate, [0.0, -self.pressure],
                        amplitude=self.amplitude)],
            constraints=constraints, dampers=dampers)
        return Analysis(model, integrator=GeneralizedAlpha(self.rho_inf))

    def record(self, an):
        return {"deflection": -an.u.data[self.sensors, 1] * 1e6}

    def final(self, an, result):
        h = result.outputs["deflection"]
        i = jnp.argmax(jnp.nan_to_num(h, nan=-jnp.inf), axis=0)
        return {"basin": jnp.nanmax(h, axis=0),
                "peak_time": jnp.asarray(self.times)[i]}
