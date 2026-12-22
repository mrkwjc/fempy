"""
Freezing of water in porous media.

The module offers the following:

- :class:`Freezing` is the law of heat conduction with the latent heat of pore
  ice. It keeps the ice saturation as its state.
- :class:`FreezingStorage` is the water content of freezing pores after Coussy,
  a coupling effect of the liquid pressure.
- :func:`ice_pressure` gives the pressure of pore ice (Clapeyron), such as for
  an :class:`~fempy.coupling.EffectiveStress`.
- :func:`water_density` and :func:`water_expansion` give the properties of
  liquid water, also supercooled.

The constants are those of water and ice at 0 C and the atmospheric pressure.
They are the defaults of FreezingStorage and ice_pressure.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np

from fempy import materials as _M
from fempy.coupling import BiotStorage, _biot_of, _diffusion
from fempy.materials import Diffusive, _linear_flux

__all__ = ["Freezing", "FreezingStorage", "ice_pressure", "water_density",
           "water_expansion", "RHO_WATER", "RHO_ICE", "K_WATER", "K_ICE",
           "BETA_ICE", "MU_WATER", "L_ICE", "T_MELT", "DS_ICE"]

#: Density of water at 0 C, kg/m^3 (``water_density(0)``).
RHO_WATER = 999.84
#: Density of ice Ih, kg/m^3.
RHO_ICE = 916.7
#: Bulk modulus of water, Pa.
K_WATER = 1.97e9
#: Bulk modulus of ice Ih, Pa.
K_ICE = 8.8e9
#: Volumetric thermal expansion of ice, 1/K.
BETA_ICE = 1.6e-4
#: Dynamic viscosity of water at 0 C, Pa s.
MU_WATER = 1.79e-3
#: Latent heat of fusion of ice, J/kg.
L_ICE = 333.55e3
#: Melting point of ice, K.
T_MELT = 273.15
#: Clapeyron's ``rho_i L_i / T_m``, with the absolute melting point ``T_m =
#: T_MELT``: the rise of the pressure of pore ice per kelvin of
#: undercooling, Pa/K (about 1.12 MPa/K).
DS_ICE = RHO_ICE * L_ICE / T_MELT


def ice_pressure(p, T, Tf=0.0, ds=DS_ICE):
    """
    Return the pressure of pore ice.

    Pore ice is in equilibrium with the liquid at the pressure ``p`` and the
    temperature ``T`` below the melting point. Its pressure is then ``p_C = p +
    ds <Tf - T>`` (Clapeyron). The difference is the capillary pressure of the
    curved interfaces of ice and liquid in small pores.

    Parameters
    ----------
    p : float or array_like
        Pressure of the liquid.
    T : float or array_like
        Temperature.
    Tf : float, default 0.0
        Melting point, in the units of ``T``.
    ds : float, default DS_ICE
        Ratio ``rho_i L_i / T_m``, with the absolute melting point ``T_m =
        T_MELT``, about 1.12 MPa/K.

    Returns
    -------
    array
        Pressure of the ice.

    Examples
    --------
    The pressure of the ice of an :class:`~fempy.coupling.EffectiveStress` is
    ``of(("p", "T"), ice_pressure)``. It is evaluated one kelvin below the
    melting point:

    >>> from fempy.freezing import ice_pressure
    >>> round(float(ice_pressure(0.0, -1.0)) / 1e6, 4)
    1.1194
    """
    return p + ds * jnp.maximum(Tf - T, 0.0)


def water_density(T):
    """
    Return the density of liquid water.

    The density at the atmospheric pressure follows Kell's formula (1975), also
    for supercooled water. It is within 0.005 kg/m^3 of the tabulated values
    from -30 to 40 C, with the maximum at 4 C.

    Parameters
    ----------
    T : float or array_like
        Temperature, C.

    Returns
    -------
    jax.Array
        Density, kg/m^3.

    Examples
    --------
    The density is evaluated for supercooled water, at the melting point and at
    its maximum:

    >>> from fempy.freezing import water_density
    >>> [round(float(water_density(T)), 2) for T in (-20.0, 0.0, 4.0)]
    [993.55, 999.84, 999.97]
    """
    T = jnp.asarray(T, dtype=float)
    return (999.83952 + T * (16.945176 + T * (-7.9870401e-3 + T * (
        -46.170461e-6 + T * (105.56302e-9 - 280.54253e-12 * T))))) / (
        1.0 + 16.879850e-3 * T)


def water_expansion(T):
    """
    Return the volumetric thermal expansion of liquid water.

    The coefficient is ``-d ln(rho) / dT`` of :func:`water_density`. It is
    negative below 4 C, where water is anomalous, also supercooled.

    Parameters
    ----------
    T : float or array_like
        Temperature, C.

    Returns
    -------
    jax.Array
        Coefficient, 1/K.

    Examples
    --------
    The coefficient is negative for supercooled water and at the melting point:

    >>> from fempy.freezing import water_expansion
    >>> [float(f"{float(water_expansion(T)):.1e}") for T in (-20.0, 0.0, 20.0)]
    [-0.00066, -6.8e-05, 0.00021]
    """
    T = jnp.asarray(T, dtype=float)
    rho, drho = jax.jvp(water_density, (T,), (jnp.ones_like(T),))
    return -drho / rho


def _smoothstep(s):
    s = jnp.clip(s, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


class Freezing(Diffusive):
    """
    Heat conduction with the freezing of pore water.

    The law is that of :class:`~fempy.model.Heat` with the latent heat of pore
    ice. The heat content is the enthalpy ``H = C (T - Tf) - L S``. Here ``S``
    is the ice saturation, the fraction of the pore volume filled with ice. In
    saturated pores, the liquid saturation is ``1 - S``. The flux is ``q = -k
    grad T``. The capacity and the conductivity vary with ``S`` between the
    unfrozen values and the frozen ones.

    Parameters
    ----------
    k : float or array_like
        Conductivity of the unfrozen material, W/m/K, a number or a tensor.
    C : float
        Volumetric heat capacity ``rho c`` of the unfrozen material, J/m^3/K.
    L : float
        Latent heat per volume of pores full of ice, J/m^3. It is ``L_ICE *
        RHO_ICE * phi``, with the porosity ``phi``.
    Tf : float, default 0.0
        Melting point.
    dT : float, default 1.0
        Freezing range. ``S`` grows smoothly from 0 at ``Tf`` to 1 at ``Tf -
        dT``, as smaller pores freeze at lower temperatures.
    k_f : float or array_like, optional
        Conductivity of the frozen material. By default, that of the unfrozen
        one.
    C_f : float, optional
        Heat capacity of the frozen material. By default, that of the unfrozen
        one.
    supercool : float, default 0.0
        Undercooling of the nucleation of ice. Water freezes on the curve
        shifted to ``Tf - supercool``, and ice melts on the curve at ``Tf``.
        Between them, ``S`` keeps its value (hysteresis).

    Attributes
    ----------
    state_names : tuple of str
        Names of the state, ``("ice",)``. The state is the ice saturation,
        which other physics read as "T.ice" (see
        :class:`~fempy.coupling.Coupled`). It is zero at the start, unless an
        analysis is given another value (``state={"ice": S_init}``).

    See Also
    --------
    FreezingStorage : Water content of freezing pores.

    Notes
    -----
    A freezing curve may be measured as the frozen fraction ``f`` of the pore
    water, by mass. It gives the ice saturation ``S = rho_w f / (rho_w f +
    rho_i (1 - f))``.

    Examples
    --------
    Half the pores are ice halfway through the freezing range, and the content
    there is ``C (T - Tf) - L S``:

    >>> from fempy.freezing import Freezing
    >>> law = Freezing(2.0, 2e6, 1e8, dT=1.0)
    >>> float(law.ice(-0.5, 0.0))
    0.5
    >>> H, (S,) = law.content(-0.5, (0.0,))
    >>> float(H)
    -51000000.0

    With an undercooling of 2, water stays liquid at -1, and ice melts on the
    curve at the melting point:

    >>> law = Freezing(2.0, 2e6, 1e8, dT=1.0, supercool=2.0)
    >>> float(law.ice(-1.0, 0.0)), float(law.ice(-0.5, 1.0))
    (0.0, 0.5)
    """

    state_shapes = ((),)
    state_names = ("ice",)

    def __init__(self, k, C, L, Tf=0.0, dT=1.0, k_f=None, C_f=None,
                 supercool=0.0):
        self.k, self.C, self.L, self.Tf, self.dT = k, C, L, Tf, dT
        self.k_f, self.C_f, self.supercool = k_f, C_f, supercool

    def ice(self, T, S_old):
        """
        Return the ice saturation at a temperature.

        Parameters
        ----------
        T : float or array_like
            Temperature.
        S_old : float or array_like
            Ice saturation before. The hysteresis band between the freezing and
            the melting curves starts from it.

        Returns
        -------
        jax.Array
            Ice saturation.
        """
        melt = _smoothstep((self.Tf - T) / self.dT)
        freeze = _smoothstep((self.Tf - self.supercool - T) / self.dT)
        return jnp.minimum(jnp.maximum(S_old, freeze), melt)

    def _mix(self, a, af, S):
        return a if af is None else a + (af - a) * S

    def content(self, phi, state):
        S = self.ice(phi, state[0])
        C = self._mix(self.C, self.C_f, S)
        return C * (phi - self.Tf) - self.L * S, (S,)

    def flux(self, g, phi, state):
        k = self.k if self.k_f is None else _mix_tensor(self.k, self.k_f,
                                                        state[0])
        return _linear_flux(k, g), state


def _mix_tensor(a, b, S):
    a, b = jnp.asarray(a), jnp.asarray(b)
    if a.shape != b.shape:          # (a number and a tensor)
        a, b = jnp.broadcast_arrays(_tensor3(a), _tensor3(b))
    return a + (b - a) * S


def _tensor3(k):
    k = jnp.asarray(k)
    if k.ndim == 0:
        return k * jnp.eye(3)
    if k.shape == (2, 2):
        return jnp.zeros((3, 3), k.dtype).at[:2, :2].set(k)
    return k


@functools.lru_cache(maxsize=None)
def _freezing_content(water):
    """Coussy's water content of a freezing pore space (see
    fempy.coupling.FreezingStorage), 'water' the liquid's density as a
    function of T (None: constant)."""
    def freezing_content(p, T, S, eps, b, phi, iN, iKw, iKi, rho_w, rho_i,
                         a_phi, a_i, T0, Tf, ds):
        pi = ice_pressure(p, T, Tf, ds)
        dphi = b * jnp.trace(eps) + ((1 - S) * p + S * pi) * iN - \
            a_phi * (T - T0)
        r = rho_i / rho_w
        w = 0.0 if water is None else water(T) / rho_w - 1.0
        return phi * ((1 - S) * (p * iKw + w) - (1 - r) * S +   # (- phi)
                      r * S * (pi * iKi - a_i * (T - Tf))) + \
            (1 - S + r * S) * dphi
    return freezing_content


class FreezingStorage(BiotStorage):
    """
    Water content of saturated, freezing pores.

    The content is a coupling effect of the fluid balance of the liquid
    pressure ``p`` (a :class:`~fempy.model.Flow`). It follows Coussy's
    linearized poromechanics of freezing (Coussy 2005, Coussy and Monteiro
    2008). The pores hold the liquid ``L`` and the ice ``C``, and the mass of
    the water is conserved, since the ice does not flow. Per volume and divided
    by ``rho_L0``, the content is given by the following relations:

    - ``m = phi_L rho_L / rho_L0 + phi_C rho_C / rho_L0``, linearized.
    - ``phi_J = phi S_J + S_J (b tr eps + p* / N - a_phi (T - T0))``.
    - ``rho_L = rho_w(T) (1 + p / K_w)`` and ``rho_C = rho_i (1 + p_C / K_i -
      beta_i (T - Tf))``.
    - ``p* = S_L p + S_C p_C``, with the ice pressure ``p_C = p + ds <Tf - T>``
      (:func:`ice_pressure`).
    - ``1 / N = (b - phi) / K_s`` and ``a_phi = 3 alpha (b - phi)``.

    Here ``S_C`` is the ice saturation "T.ice" of :class:`Freezing`, and
    ``rho_L0 = rho_w(T0)``. The liquid saturation is ``S_L = 1 - S_C``.

    Parameters
    ----------
    p : str, default "p"
        Name of the liquid pressure, the field of the balance.
    T : str, default "T"
        Name of the temperature, of a :class:`Freezing` law.
    u : str, default "u"
        Name of the displacement.
    biot : float, optional
        Biot coefficient ``b``.
    porosity : float, optional
        Porosity ``phi``.
    K_s : float, optional
        Bulk modulus of the solid grains. By default, ``K / (1 - b)``, with
        ``K`` the drained bulk modulus of the material or of its elastic law.
        ``np.inf`` makes the grains incompressible.
    K_water : float, default K_WATER
        Bulk modulus of the water.
    K_ice : float, default K_ICE
        Bulk modulus of the ice.
    rho_water : float or callable, default water_density
        Density of the water, a number or a function of ``T``.
    rho_ice : float, default RHO_ICE
        Density of the ice.
    beta_ice : float, default BETA_ICE
        Volumetric thermal expansion of the ice.
    alpha : float or array_like, optional
        Linear thermal expansion of the skeleton, a number or a tensor ``(3,
        3)``.
    T0 : float, optional
        Stress-free temperature, as of
        :class:`~fempy.coupling.ThermalExpansion`.
    Tf : float, default 0.0
        Melting point of the ice pressure.
    ds : float, default DS_ICE
        Clapeyron's ``rho_i L_i / T_m`` of the ice pressure, with the absolute
        melting point ``T_m = T_MELT``.
    thermal : bool, default True
        Whether the thermal terms are included. Without them, ``alpha`` and
        ``T0`` are not needed, and the water has its density at ``Tf``.
    fixed_stress : bool, optional
        As of :class:`~fempy.coupling.BiotStorage`, for staggered schemes.

    Raises
    ------
    ValueError
        When the effect is given to a model, if a parameter is neither given
        nor in the material, or if the material has a ``storage`` of its own.

    See Also
    --------
    Freezing : Heat law with the ice saturation.
    fempy.coupling.EffectiveStress : Matching stress of the liquid and the
        ice pressures.

    Notes
    -----
    The parameters other than the names are taken from the materials of the
    element groups, and those given here are the defaults.

    The content holds the following terms:

    - The Biot term ``b tr eps``.
    - The water expelled by freezing, ``(1 - rho_i / rho_w) phi S_C``.
    - The storage ``1 / M = (b - phi) / K_s + phi / K_w`` of the unfrozen
      pores.

    It adds the following effects:

    - The compressibility of the pores under both pressures. The ice pressure
      squeezes the pores of the liquid.
    - The compressibility of the liquid and of the ice.
    - The thermal expansions of the liquid (anomalous below 4 C, also
      supercooled), of the ice and of the pores.
    - The share of the ice in the change of the pore volume.

    With ``K_water = K_ice = K_s = np.inf`` and ``thermal=False``, only the
    Biot term, the expulsion and the share of the ice, ``-(1 - rho_i / rho_w) b
    S_C tr eps``, remain.

    The effect replaces :class:`~fempy.coupling.BiotStorage`, a content of the
    expulsion and the material's ``storage``. It is an error to give it with
    the first or the last. The matching stress is an EffectiveStress with the
    weights ``S_L`` and ``S_C`` of the liquid and the ice pressures, with
    :class:`~fempy.coupling.ThermalExpansion`. Air voids and unsaturated pores,
    a capillary freezing curve ``S_C(p_C - p)`` and finite changes of the
    porosity are not in it.

    Examples
    --------
    A stiff, undrained specimen is frozen from 5 to -5 C, through half its
    freezing range. The ice expels the water, whose pressure rises:

    >>> import numpy as np
    >>> from fempy import (Analysis, Coupled, Dirichlet, EffectiveStress,
    ...                    Flow, Heat, Material, Mechanics, nField, of,
    ...                    shapes)
    >>> from fempy import materials as M
    >>> from fempy.freezing import Freezing, FreezingStorage, ice_pressure
    >>> d = shapes.rectangle(1.0, 1.0, 2, 2)
    >>> heat = Heat(d, Freezing(2.0, 2e6, 1e8, dT=10.0), constraints=[
    ...     Dirichlet(np.arange(d.nnode), 1.0,
    ...               amplitude=lambda t: 5.0 - 10.0 * t)])
    >>> m = Material(biot=0.6, flow=M.Darcy(1e-12),
    ...              solid=M.Elastic(M.isotropic(30e9, 0.2)))
    >>> mech = Mechanics(d, m, constraints=[Dirichlet("left", comps=0),
    ...                                     Dirichlet("bottom", comps=1)])
    >>> stress = EffectiveStress(p=[
    ...     ("p", of("T.ice", lambda s: 1 - s)),
    ...     (of(("p", "T"), ice_pressure), of("T.ice", lambda s: s))])
    >>> model = Coupled({"T": heat, "p": Flow(d, m), "u": mech},
    ...                 effects=[FreezingStorage(porosity=0.12,
    ...                                          thermal=False), stress],
    ...                 scheme="monolithic")
    >>> a = Analysis(model, u={"T": nField(d, 5.0)})
    >>> results = a.run([1.0])
    >>> float(a.field("T.ice")[:].mean()), bool(a.field("p")[:].min() > 0)
    (0.5, True)
    """

    holds_biot = True       # (no BiotStorage on its field: Coupled)

    def __init__(self, p="p", T="T", u="u", biot=None, porosity=None,
                 K_s=None, K_water=K_WATER, K_ice=K_ICE,
                 rho_water=water_density, rho_ice=RHO_ICE,
                 beta_ice=BETA_ICE, alpha=None, T0=None, Tf=0.0,
                 ds=DS_ICE, thermal=True, fixed_stress=None):
        super().__init__(p, u, biot, fixed_stress)
        self.T = T
        self.fields = (T, u)
        self.defaults = dict(porosity=porosity, K_s=K_s, K_water=K_water,
                             K_ice=K_ice, rho_water=rho_water,
                             rho_ice=rho_ice, beta_ice=beta_ice, alpha=alpha,
                             T0=T0)
        self.Tf, self.ds, self.thermal = Tf, ds, thermal

    def __repr__(self):
        return (f"FreezingStorage(p={self.u!r}, T={self.T!r}, "
                f"u={self.field!r})")

    def _get(self, material, key, name, hint=""):
        v = None if material is None else material.get(name)
        v = self.defaults[name] if v is None else v
        if v is None:
            grp = "" if key is None else f" of group {key!r}"
            raise ValueError(f"FreezingStorage: no {name} (the material"
                             f"{grp} or FreezingStorage({name}=...)){hint}")
        return v

    def _K_s(self, material, key, b):
        v = None if material is None else material.get("K_s")
        v = self.defaults["K_s"] if v is None else v
        if v is not None:
            return v
        K = None if material is None else material.get("K")
        if K is None:
            C = getattr(None if material is None else material.get("solid"),
                        "C", None)
            K = None if C is None else _M.bulk_modulus(C)
        if K is None:
            grp = "" if key is None else f" of group {key!r}"
            raise ValueError(
                f"FreezingStorage: no K_s (the material{grp}: K_s=..., or "
                "K=... or an Elastic solid law with biot: K_s = K / (1 - "
                "biot); np.inf: incompressible grains)")
        return np.inf if b == 1 else K / (1 - b)

    def bind(self, material, key, model):
        _diffusion(self, model)
        if material is not None and material.get("storage") is not None:
            grp = "" if key is None else f" of group {key!r}"
            raise ValueError(f"FreezingStorage gives the storage: the "
                             f"material{grp} has storage= (remove it)")
        b = _biot_of(self, material, key)
        phi = self._get(material, key, "porosity")
        K_s = self._K_s(material, key, b)
        get = functools.partial(self._get, material, key)
        rho_w, Tf = get("rho_water"), self.Tf
        water = rho_w if callable(rho_w) else None
        if self.thermal:
            hint = " (or thermal=False)"
            alpha = jnp.asarray(get("alpha", hint))
            alpha = 3 * alpha if alpha.ndim == 0 else jnp.trace(alpha)
            T0 = get("T0", hint)
            a_phi, a_i = alpha * (b - phi), get("beta_ice")
        else:
            water, T0, a_phi, a_i = None, Tf, 0.0, 0.0
        rho0 = rho_w(T0) if callable(rho_w) else rho_w
        f = _freezing_content(water)
        T, name = self.T, model.name
        content = _M.of((name, T, f"{T}.ice", f"{self.field}.strain"), f,
                        b, phi, (b - phi) / K_s, 1 / get("K_water"),
                        1 / get("K_ice"), rho0, get("rho_ice"), a_phi, a_i,
                        T0, Tf, self.ds)
        terms = [_M.ContentTerm(content, "freezing")]
        return tuple(terms + self._fixed_stress_terms(material, key, b,
                                                      model))
