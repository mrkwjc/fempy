"""
Thermal stresses in an asphalt pavement over daily temperature cycles:
heat conduction and quasi-static viscoelasticity, coupled one way
(temperature -> strain and stiffness), fempy.Coupled; an Application
(fempy.application): its material and surface parameters traced
(studies, derivatives), the climate, the geometry and the days as
options.

Three layers, one Material each (their laws and shared parameters):

    asphalt    0.15 m   viscoelastic (Prony series at 20 C), WLF shift
    base       0.30 m   elastic
    subgrade   to 3 m   elastic

Heat: air temperature 15 +- 10 C (peak at 15 h) through convection,
solar radiation absorbed by day, long-wave radiation to the sky, a
constant 15 C at 3 m depth. Mechanics: the pavement is an infinite layer
(plane strain, no horizontal displacement at the sides), so the thermal
strain alpha (T - T0) is restrained horizontally and the asphalt carries
the stress sigma_xx; the asphalt law depends on the temperature (its
relaxation times scaled by the WLF shift factor, log10 a = -C1 (T - 20)
/ (C2 + T - 20): soft when hot, stiff when cold). Cold nights give
tension at the surface (low-temperature cracking), hot afternoons small
compression, relaxed.

Outputs: per step the horizontal stress at the asphalt surface, the
temperatures of the asphalt's surface and bottom; per run the largest tension at the surface on the
last day and the lowest surface temperature then.

Units: m, N, Pa, kg/m^3, J, W, s, degrees Celsius.
"""

import jax.numpy as jnp
import numpy as np

from fempy import (BDF, Analysis, Convection, Coupled, Dirichlet, Heat, Load,
                   Material, Mechanics, Radiation, Static, ThermalExpansion,
                   nField, of, shapes)
from fempy import materials as M
from fempy.application import Application, Output, Parameter

HOUR, DAY = 3600.0, 86400.0
DEPTH = 3.0                                 # model depth
ASPHALT, BASE = 0.15, 0.30                  # layer thicknesses
# the asphalt's Prony series at 20 C: (E_i, tau_i); E_inf a parameter
PRONY = ((10e9, 1e-2), (6e9, 1.0), (3e9, 1e2), (1.5e9, 1e4), (0.5e9, 1e6))


# ### The model's functions (defined once: one compilation for all runs)
def asphalt_law(T, E_inf, scale, nu, C1, C2):
    """The asphalt at temperature T: the Prony series (its moduli times
    'scale') with the relaxation times tau_i a(T), log10 a = -C1 (T -
    20) / (C2 + T - 20)."""
    a = 10.0 ** (-C1 * (T - 20.0) / (C2 + T - 20.0))
    iso = M.isotropic
    return M.Viscoelastic(iso(E_inf, nu), [(iso(scale * E, nu), tau * a)
                                           for E, tau in PRONY], dt=1.0)


def air(t, mean, amplitude):
    """The air temperature: the daily cycle, peak at 15 h."""
    return mean + amplitude * jnp.sin(2 * jnp.pi * (t / DAY - 9 / 24))


def sky(t, mean, amplitude):
    """The sky temperature for the long-wave radiation: 20 C below the
    air."""
    return air(t, mean, amplitude) - 20.0


def sun(t, peak):
    """The solar flux, 6 h ... 18 h."""
    return peak * jnp.maximum(jnp.sin(2 * jnp.pi * (t / DAY - 0.25)), 0.0)


# ### The application
class Pavement(Application):
    """
    The pavement (see the module docstring). Options:

        days        - the days computed (the outputs per run: the last)
        steps       - the steps per day
        mean, amplitude - the air's daily cycle (C)
        sun         - the solar flux's peak (W/m^2)
        T0          - the initial (stress-free) temperature, also at the
                      bottom
        wlf         - False: the asphalt law at 20 C (no temperature
                      dependence: for comparison)
    """

    name, version = "pavement", "1"
    parameters = [
        # asphalt
        Parameter("E_inf", 100e6, (50e6, 300e6), "Pa", scale="log",
                  doc="the asphalt's long-term modulus"),
        Parameter("stiffness", 1.0, (0.5, 2.0), scale="log",
                  doc="the asphalt's Prony moduli times it"),
        Parameter("nu", 0.35, (0.25, 0.45), doc="the asphalt's"),
        Parameter("C1", 8.9, (6.0, 12.0), doc="WLF"),
        Parameter("C2", 110.0, (80.0, 150.0), "K", doc="WLF"),
        Parameter("alpha", 2.5e-5, (1.5e-5, 3.5e-5), "1/K",
                  doc="the asphalt's thermal expansion"),
        Parameter("k", 1.2, (0.8, 2.0), "W/m/K",
                  doc="the asphalt's conductivity"),
        # the layers below
        Parameter("E_base", 300e6, (100e6, 600e6), "Pa"),
        Parameter("E_subgrade", 80e6, (30e6, 200e6), "Pa"),
        # the surface
        Parameter("absorptivity", 0.85, (0.7, 0.95), doc="solar"),
        Parameter("emissivity", 0.9, (0.8, 0.95), doc="long-wave"),
        Parameter("h", 15.0, (5.0, 30.0), "W/m^2/K", doc="convection")]
    outputs = [
        Output("stress", per="step", unit="Pa",
               doc="sigma_xx at the asphalt surface"),
        Output("T_surface", per="step", unit="C"),
        Output("T_bottom", per="step", unit="C",
               doc="at the asphalt's bottom"),
        Output("max_tension", unit="Pa",
               doc="the largest sigma_xx at the surface on the last day"),
        Output("min_T_surface", unit="C",
               doc="the lowest surface temperature on the last day")]

    def setup(self, days=3, steps=48, mean=15.0, amplitude=10.0, sun=800.0,
              T0=15.0, wlf=True):
        self.climate, self.peak, self.T0 = (mean, amplitude), sun, T0
        self.wlf, self.steps = wlf, steps
        z1, z2 = -ASPHALT, -ASPHALT - BASE
        z = np.unique(np.r_[-np.geomspace(DEPTH, 1.0, 6),
                            np.linspace(-1.0, z2, 5),
                            np.linspace(z2, z1, 5), np.linspace(z1, 0.0, 6)])
        d = shapes.grid(np.linspace(0.0, 0.2, 2), z, etype="quad8")
        zc = np.asarray(d.xe.data)[:, 1]
        self.domain = d.with_groups(egroups={
            "asphalt": zc > z1, "base": (zc < z1) & (zc > z2),
            "subgrade": zc < z2})
        x = np.asarray(d.coors)
        self.surface = np.flatnonzero(np.isclose(x[:, 1], 0.0))
        self.bottom = np.flatnonzero(np.isclose(x[:, 1], z1))
        self.top = int(np.argmax(zc))       # an element at the surface
        self.times = np.arange(1, days * steps + 1) * DAY / steps

    def build(self, p):
        d, iso = self.domain, M.isotropic
        law = (p["E_inf"], p["stiffness"], p["nu"], p["C1"], p["C2"])
        asphalt = of("T", asphalt_law, *law) if self.wlf else \
            asphalt_law(20.0, *law)
        mats = {
            "asphalt": Material(rho=2400.0, c=900.0, alpha=p["alpha"],
                                solid=asphalt, heat=M.Fourier(p["k"])),
            "base": Material(rho=2200.0, c=850.0, alpha=1.0e-5,
                             solid=M.Elastic(iso(p["E_base"], 0.35)),
                             heat=M.Fourier(1.8)),
            "subgrade": Material(rho=1900.0, c=1100.0, alpha=1.0e-5,
                                 solid=M.Elastic(iso(p["E_subgrade"], 0.40)),
                                 heat=M.Fourier(1.5))}
        heat = Heat(d, mats, constraints=[Dirichlet("bottom", self.T0)],
                    loads=[Convection("top", p["h"],
                                      of("t", air, *self.climate)),
                           Radiation("top", p["emissivity"], self._sky),
                           Load("top", p["absorptivity"],
                                amplitude=self._sun)])
        mech = Mechanics(d, mats, constraints=[
            Dirichlet("left", comps=0), Dirichlet("right", comps=0),
            Dirichlet("bottom")])
        cpl = Coupled({"T": heat, "u": mech},
                      effects=[ThermalExpansion(T0=self.T0)])
        return Analysis(cpl, u={"T": nField(d, self.T0)},
                        integrator={"T": BDF(2), "u": Static()})

    def _sun(self, t):
        return sun(t, self.peak)

    def _sky(self, t):
        return sky(t, *self.climate)

    def record(self, an):
        T = an.field("T").data
        s = an.field("stress").data[self.top].mean(0)
        return {"stress": s[0, 0], "T_surface": jnp.mean(T[self.surface]),
                "T_bottom": jnp.mean(T[self.bottom])}

    def final(self, an, result):
        n = self.steps                  # (the last day)
        return {"max_tension": jnp.nanmax(result.outputs["stress"][-n:]),
                "min_T_surface": jnp.nanmin(
                    result.outputs["T_surface"][-n:])}
