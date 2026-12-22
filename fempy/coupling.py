"""
Coupled physics: effects between fields, and their solution together.

A :class:`Coupled` model joins the physics models of several fields on one
domain, such as a temperature and a displacement. The models are joined by
the names of their fields. The fields act on each other in two ways:

- The laws and coefficients of one physics depend on another field, such
  as a conductivity on the temperature. They are written as an
  :class:`~fempy.materials.of`.
- **Effects**, the objects of this module, add to one physics a term that
  depends on another field.

The following effects are available:

- :class:`ThermalExpansion` and :class:`HygroExpansion` give the strain of
  a solid by a change of the temperature or of the moisture.
- :class:`EffectiveStress` adds the pore pressure to the total stress of a
  solid.
- :class:`BiotStorage` adds the volume change of the solid to the balance
  of the pore fluid. Together with EffectiveStress, it gives Biot's
  consolidation.
- :class:`Content` adds any other term of a stored quantity, such as the
  thermal expansion of the pore water.
- :class:`InitialStress` gives the stress of a solid at the start. It
  couples no fields, but it acts in the same way.

An effect names the field that it acts on and the field that it reads. Its
parameters, such as the expansion coefficient ``alpha``, are entries of the
:class:`~fempy.materials.Material` of each element group, next to the
laws. Usually, the same material is given to all the physics. The effects
of freezing pores are in :mod:`fempy.freezing`. Effects are given to
Coupled, or to a single model by :meth:`Model.with_effects`.

``Analysis(coupled)`` steps all the fields through time and returns a
:class:`CoupledAnalysis`.

Examples
--------
A plate 1 m wide is at 20 degrees, and its sides are heated to 70 at once.
The heat spreads. The plate is free to expand, and it becomes longer by up
to ``alpha * 50 = 0.5 mm``:

>>> from fempy import (Analysis, Coupled, Dirichlet, Heat, Material,
...                    Mechanics, ThermalExpansion, nField, shapes)
>>> from fempy import materials as M
>>> d = shapes.rectangle(1.0, 0.1, nx=20, ny=2)
>>> steel = Material(solid=M.Elastic(M.isotropic(200e9, 0.3)),
...                  heat=M.Fourier(50.0), rho=7850.0, c=460.0,
...                  alpha=1e-5, T0=20.0)
>>> heat = Heat(d, steel, constraints=[Dirichlet("left", 70.0),
...                                    Dirichlet("right", 70.0)])
>>> mech = Mechanics(d, steel, plane="stress",
...                  constraints=[Dirichlet("left", comps=0),
...                               Dirichlet("bottom", comps=1)])
>>> plate = Coupled({"T": heat, "u": mech}, effects=[ThermalExpansion()])
>>> an = Analysis(plate, u={"T": nField(d, 20.0)})
>>> middle = abs(d.x[:, 0] - 0.5) < 1e-9
>>> results = an.run([3600.0 * i for i in range(1, 11)], record={
...     "T": lambda an: an["T"].u[middle].mean(),
...     "dL": lambda an: 1000 * an["u"].u["right"][:, 0].mean()})
>>> [round(float(T), 1) for T in results["T"][::3]]
[30.5, 57.2, 66.1, 68.8]
>>> [round(float(dL), 2) for dL in results["dL"][::3]]
[0.22, 0.42, 0.48, 0.49]
"""

import jax
import numpy as np

from fempy import materials as _M
from fempy.analysis import _Stepping, _default_linesearch
from fempy.fields import Field


class _Expansion:
    """An eigenstrain coef (v - ref) of a field v in a solid. An effect
    (any object with these): u, the field it acts on; fields, those it
    reads; bind(material, key, model), its term for the element group
    'key' of the model (or a tuple of terms), with the parameters of the
    group's material (Model.with_effects)."""

    coef = ref = what = None

    def __init__(self, u, field, ref=None):
        self.u, self.field, self.ref0 = u, field, ref
        self.fields = (field,)

    def __repr__(self):
        return (f"{type(self).__name__}(u={self.u!r}, "
                f"{self.what}={self.field!r})")

    def bind(self, material, key, model):
        """The eigenstrain of the group 'key' from its material."""
        name, grp = type(self).__name__, (
            "" if key is None else f" of group {key!r}")
        if model.kind != "solid":
            raise TypeError(f"{name} acts on a solid (Mechanics), not on "
                            f"{type(model).__name__}")
        if material is None:
            raise ValueError(f"{name}: the group{grp} has no Material (its "
                             f"parameter {self.coef!r})")
        coef = material.get(self.coef)
        if coef is None:
            raise ValueError(f"{name}: the material{grp} has no "
                             f"{self.coef}")
        ref = material.get(self.ref, self.ref0)
        if ref is None:
            raise ValueError(f"{name}: no {self.ref} (the material{grp} or "
                             f"{name}({self.ref}=...))")
        return _M.Eigenstrain(self.field, coef, ref, self.what)


class ThermalExpansion(_Expansion):
    """
    Thermal strain of a solid, ``alpha (T - T0)``.

    It is the strain of the free material. The stress follows from the rest
    of the strain. Thus, a body that is free to expand has no stress.

    Parameters
    ----------
    u : str, default "u"
        Name of the displacement, the field of the solid.
    T : str, default "T"
        Name of the temperature.
    T0 : float or Field, optional
        Temperature without thermal strain. It is used for the materials
        that have no ``T0`` of their own.

    Notes
    -----
    The material has the following parameters:

    - ``alpha``: the coefficient of linear expansion. It is a number for an
      isotropic material, or a tensor ``(3, 3)``. It may be a field or an
      :class:`~fempy.materials.of`, such as one of the temperature. It is
      then the mean coefficient between ``T0`` and ``T``.
    - ``T0``: the temperature without thermal strain.

    In plane strain, the strain out of the plane is held, with the stress
    ``-E alpha (T - T0)``.

    Examples
    --------
    A plate is at a given temperature, here given as a function of the time.
    It expands by ``alpha (T - T0)``:

    >>> from fempy import (Analysis, Coupled, Dirichlet, Material, Mechanics,
    ...                    ThermalExpansion, shapes)
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 1.0, nx=2, ny=2)
    >>> steel = Material(solid=M.Elastic(M.isotropic(200e3, 0.3)),
    ...                  alpha=1e-5, T0=20.0)
    >>> mech = Mechanics(d, steel, plane="stress",
    ...                  constraints=[Dirichlet("left", comps=0),
    ...                               Dirichlet("bottom", comps=1)])
    >>> an = Analysis(Coupled({"T": lambda t: 20.0 + 50.0 * t, "u": mech},
    ...                       effects=[ThermalExpansion()]))
    >>> round(float(an.step(1.0)["u"].u["right"][:, 0].mean()), 8)
    0.0005
    """

    coef, ref, what = "alpha", "T0", "T"

    def __init__(self, u="u", T="T", T0=None):
        super().__init__(u, T, T0)


class HygroExpansion(_Expansion):
    """
    Hygral strain of a solid, ``beta (w - w0)``.

    It is the swelling or the shrinkage by a change of the moisture, such as
    that of concrete, wood or clay. It acts in the same way as
    :class:`ThermalExpansion`.

    Parameters
    ----------
    u : str, default "u"
        Name of the displacement, the field of the solid.
    w : str, default "w"
        Name of the moisture.
    w0 : float or Field, optional
        Moisture without hygral strain. It is used for the materials that
        have no ``w0`` of their own.

    Notes
    -----
    The material has the parameters ``beta`` and ``w0``. ``beta`` is the
    coefficient of linear expansion by the moisture. It takes the same forms
    as ``alpha`` of ThermalExpansion.

    Examples
    --------
    A plate of concrete dries while its ends are held. The shrinkage
    ``beta (w0 - w) = 1e-4`` gives the tension ``E * 1e-4``:

    >>> from fempy import (Analysis, Coupled, Dirichlet, HygroExpansion,
    ...                    Material, Mechanics, shapes)
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 1.0, nx=2, ny=2)
    >>> concrete = Material(solid=M.Elastic(M.isotropic(30e3, 0.2)),
    ...                     beta=1e-3, w0=0.5)
    >>> mech = Mechanics(d, concrete, plane="stress",
    ...                  constraints=[Dirichlet("left", comps=0),
    ...                               Dirichlet("right", comps=0),
    ...                               Dirichlet("bottom", comps=1)])
    >>> an = Analysis(Coupled({"w": 0.4, "u": mech},
    ...                       effects=[HygroExpansion()]))
    >>> round(float(an.step(1.0).field("stress").max()[0, 0]), 6)
    3.0
    """

    coef, ref, what = "beta", "w0", "w"

    def __init__(self, u="u", w="w", w0=None):
        super().__init__(u, w, w0)


class InitialStress:
    r"""
    Stress of a solid at the start.

    The displacements and the strains are measured from the state with this
    stress, such as that of the ground before a construction. A stress in
    equilibrium with the loads at the start leaves the body at rest. Any
    other stress moves the body in the first step.

    Parameters
    ----------
    sigma0 : array_like, Field or of, optional
        Stress, a tensor ``(3, 3)``, positive in tension. It may be constant
        or varying, such as that of :func:`~fempy.geomechanics.geostatic`.
        It is used for the materials that have no ``sigma0`` of their own.
    u : str, default "u"
        Name of the displacement, the field of the solid.
    C : array_like or Field, optional
        Elastic stiffness. It is used for the materials that have no ``C``
        of their own. By default, it is that of their solid law (see Notes).

    Raises
    ------
    TypeError
        When the effect is given to a model, if the model is not a solid.
    ValueError
        When the effect is given to a model, if there is no stress or
        stiffness, or if the stress is not of the shape ``(3, 3)``.

    See Also
    --------
    fempy.geomechanics.geostatic : Stress in level ground.

    Notes
    -----
    The law gets the initial strain :math:`-\mathbb{C}^{-1} :
    \boldsymbol{\sigma}_0`. Its stress is thus

    .. math::

        \boldsymbol{\sigma} = \boldsymbol{\sigma}_0 + \mathbb{C} :
        (\boldsymbol{\varepsilon} - \boldsymbol{\varepsilon}_p).

    Therefore, a yield condition is checked for the whole stress. The
    stiffness is found in :class:`~fempy.materials.Elastic` and in the laws
    made of it, such as :class:`~fempy.materials.Plastic` and
    :class:`~fempy.materials.Damage`. The latter degrades the initial stress
    as well. A viscoelastic law relaxes it.

    With an :class:`EffectiveStress`, the initial stress is the effective
    one. There are then two ways to describe the ground below the water
    table:

    - The excess pore pressure, which is zero at the start, with the buoyant
      weight of the soil.
    - The total pore pressure, which is hydrostatic at the start, with the
      saturated weight of the soil, and with the weight of the water in
      :class:`~fempy.materials.Darcy`.

    Examples
    --------
    A block of soil is under a surcharge of 100, with half of this stress
    horizontally. It stays at rest:

    >>> import numpy as np
    >>> from fempy import (Analysis, Dirichlet, InitialStress, Load,
    ...                    Material, Mechanics, shapes)
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 1.0, nx=2, ny=2)
    >>> soil = Material(solid=M.Elastic(M.isotropic(10e3, 0.3)))
    >>> m = Mechanics(d, soil, loads=[Load("top", [0.0, -100.0])],
    ...               constraints=[Dirichlet("left", comps=0),
    ...                            Dirichlet("right", comps=0),
    ...                            Dirichlet("bottom", comps=1)])
    >>> sigma0 = np.diag([-50.0, -100.0, -50.0])
    >>> an = Analysis(m.with_effects([InitialStress(sigma0)]))
    >>> bool(abs(an.step(1.0).u[:]).max() < 1e-12)
    True
    >>> an.stress[0, 0].diagonal().round(6).tolist()
    [-50.0, -100.0, -50.0]
    """

    def __init__(self, sigma0=None, u="u", C=None):
        self.u, self.sigma0, self.C = u, sigma0, C
        self.fields = ()
        self.field = None

    def __repr__(self):
        return f"InitialStress(u={self.u!r})"

    def bind(self, material, key, model):
        name, grp = "InitialStress", ("" if key is None else
                                      f" of group {key!r}")
        if model.kind != "solid":
            raise TypeError(f"{name} acts on a solid (Mechanics), not on "
                            f"{type(model).__name__}")
        get = (lambda n: None) if material is None else material.get
        s0 = get("sigma0")
        s0 = self.sigma0 if s0 is None else s0
        if s0 is None:
            raise ValueError(f"{name}: no sigma0 (the material{grp} or "
                             f"{name}(sigma0=...))")
        if not isinstance(s0, (_M.of, Field)) and \
                np.shape(s0) != (3, 3):
            raise ValueError(f"{name}: sigma0 a 3 x 3 stress (a field, an "
                             f"`of`), got shape {np.shape(s0)}")
        C = get("C")
        C = self.C if C is None else C
        if C is None:
            C = _stiffness(get("solid"))
        if C is None:
            raise ValueError(f"{name}: no stiffness C (the material{grp}: "
                             "C=..., an Elastic or Plastic solid law; or "
                             f"{name}(C=...))")
        return _M.Prestress(s0, C)


def _stiffness(law):
    """The elastic stiffness of a solid law (through the wrappers with a
    'law'), None if it has none."""
    while law is not None and not isinstance(law, _M.of):
        C = getattr(law, "C", None)
        if C is not None:
            return C
        law = getattr(law, "law", None)
    return None


def _diffusion(effect, model):
    if model.kind != "diffusion":
        raise TypeError(f"{type(effect).__name__} acts on a diffusion "
                        f"physics (Flow, Heat, Diffusion), not on "
                        f"{type(model).__name__}")


def _biot_of(effect, material, key):
    grp = "" if key is None else f" of group {key!r}"
    b = None if material is None else material.get("biot")
    b = effect.biot if b is None else b
    if b is None:
        name = type(effect).__name__
        raise ValueError(f"{name}: no biot (the material{grp} or "
                         f"{name}(biot=...))")
    return b


class BiotStorage:
    r"""
    Volume change of the solid in the balance of the pore fluid.

    The fluid content of a :class:`~fempy.model.Flow` gets the term
    ``biot tr(eps)``. This is the pore volume that the strain of the solid
    opens. Together with an :class:`EffectiveStress`, by which the pressure
    acts on the solid, it gives Biot's theory of consolidation.

    Parameters
    ----------
    p : str, default "p"
        Name of the pressure, the field of the flow.
    u : str, default "u"
        Name of the displacement.
    biot : float, Field or of, optional
        Biot coefficient, which is 1 for a soil with stiff grains. It is used
        for the materials that have no ``biot`` of their own.
    fixed_stress : bool, float or Field, optional
        Fixed-stress split of the staggered scheme (see Notes). It is either
        True or the parameter of the split. It should be given in the
        staggered scheme. The monolithic scheme does not need it and ignores
        it.

    Raises
    ------
    TypeError
        When the effect is given to a model, if the model is not one of a
        diffusion.
    ValueError
        When the effect is given to a model, if there is no Biot coefficient,
        or if there is no bulk modulus for ``fixed_stress=True``.

    See Also
    --------
    EffectiveStress : Other half of the coupling.
    Coupled : Example of the consolidation of a column of soil.

    Notes
    -----
    The rate of the content is taken from its values at the steps
    (:class:`~fempy.analysis.BDF`). In this way, the volume of the fluid is
    conserved. The compressibility of the fluid and of the grains is the
    ``storage`` of the material, that is, the inverse of Biot's modulus.

    **The fixed-stress split.** The staggered scheme solves the pressure and
    the displacement in turn, until neither of them changes. Without a further
    measure, this fails for a stiff fluid, because each solution overshoots.
    The split adds the term :math:`L (p - p^k)` to the content, where
    :math:`p^k` is the pressure of the previous iteration. The term vanishes at
    convergence, so the solution is not changed. With ``fixed_stress=True``,
    the parameter is

    .. math::

        L = \frac{b^2}{K_d}, \qquad K_d = \lambda + \frac{2 \mu}{d},

    where :math:`b` is the Biot coefficient, :math:`K_d` is the drained bulk
    modulus and :math:`d` is the dimension of the domain. The modulus is the
    entry ``K`` of the material or that of its elastic law. The material of
    the flow must thus have one of them. It does if one material is given to
    both physics.

    The iterations converge for any parameter above about half of this
    value. The best parameter depends on the problem. For a column
    compressed in one direction, it is :math:`b^2 / (\lambda + 2 \mu)`. A
    yielding solid is softer, and the iterations become slow. A larger
    parameter or ``relax="aitken"`` of :class:`Coupled` then helps.
    """

    def __init__(self, p="p", u="u", biot=None, fixed_stress=None):
        self.u, self.field, self.biot = p, u, biot
        self.fixed_stress = fixed_stress
        self.fields = (u,)

    def __repr__(self):
        return f"BiotStorage(p={self.u!r}, u={self.field!r})"

    def replace_fixed_stress(self):
        # this effect without the fixed-stress term (monolithic)
        import copy
        e = copy.copy(self)
        e.fixed_stress = None
        return e

    def bind(self, material, key, model):
        _diffusion(self, model)
        b = _biot_of(self, material, key)
        terms = [_M.ContentTerm(_M.of(f"{self.field}.strain", _M._biot, b),
                                "biot", affine=_M._fixed(b))]
        return tuple(terms + self._fixed_stress_terms(material, key, b,
                                                      model))

    def _fixed_stress_terms(self, material, key, b, model):
        terms = []
        beta = self.fixed_stress
        if beta is True:
            beta = self._beta(material, key, b, model.domain.ndime)
        if beta is not None and beta is not False:
            name = model.name
            terms.append(_M.ContentTerm(_M.of(
                (name, f"{name}.previous"), _M._fixed_stress, beta),
                "fixed_stress", affine=_M._fixed(beta)))
        return terms

    @staticmethod
    def _beta(material, key, b, ndime):
        grp = "" if key is None else f" of group {key!r}"
        K = None if material is None else material.get("K")
        if K is None:
            law = None if material is None else material.get("solid")
            C = getattr(law, "C", None)
            if C is None:
                raise ValueError(
                    f"BiotStorage(fixed_stress=True): no drained bulk "
                    f"modulus (the material{grp}: K=..., or an Elastic "
                    "solid law; or give fixed_stress as a number)")
            K = _M.bulk_modulus(C, ndime)
        return b * b / K


class EffectiveStress:
    r"""
    Pore pressure in the stress of a solid.

    The law of the solid gives the effective stress. The total stress is
    ``sigma = sigma' - biot * p * I``, with the pressure positive in
    compression.

    Parameters
    ----------
    u : str, default "u"
        Name of the displacement, the field of the solid.
    p : str, dict or list, default "p"
        Pressure. It is either the name of its field, or several pressures
        with their weights (see Notes).
    biot : float, Field or of, optional
        Biot coefficient. It is used for the materials that have no ``biot``
        of their own.

    Raises
    ------
    TypeError
        When the effect is given to a model, if the model is not a solid.
    ValueError
        When the effect is given to a model, if there is no Biot coefficient.

    See Also
    --------
    BiotStorage : Effect of the solid on the pressure.

    Notes
    -----
    In general, the pressure is a weighted sum, :math:`\sum_k \chi_k p_k`. Such
    a sum describes pores with more than one phase. It is given as a dict
    ``{field: weight}``, or as a list of pairs ``(pressure, weight)``. A
    pressure is the name of a field or an :class:`~fempy.materials.of`. A
    weight is a number or an ``of``. Two examples follow:

    - ``p={"p": of("p.saturation", chi)}`` is Bishop's stress of an
      unsaturated soil, with the weight ``chi`` of the saturation.
    - ``p=[("p", of("T.ice", lambda s: 1 - s)), (of(("p", "T"),
      ice_pressure), of("T.ice", lambda s: s))]`` is the stress of a freezing
      soil. The pressures of the water and of the ice (:mod:`fempy.freezing`)
      are weighted by their saturations.

    The result "stress" of the solid is the total stress. A yield condition
    is checked for the effective stress.

    Examples
    --------
    A block is held on all sides. Its strain is zero, and so is its effective
    stress. The total stress is ``-biot * p``:

    >>> from fempy import (Analysis, Coupled, Dirichlet, EffectiveStress,
    ...                    Material, Mechanics, shapes)
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 1.0, nx=2, ny=2)
    >>> rock = Material(solid=M.Elastic(M.isotropic(20e3, 0.2)), biot=0.8)
    >>> mech = Mechanics(d, rock, constraints=[Dirichlet(d.boundary)])
    >>> an = Analysis(Coupled({"p": 100.0, "u": mech},
    ...                       effects=[EffectiveStress()]))
    >>> round(float(an.step(1.0).field("stress")[0, 0, 0, 0]), 6)
    -80.0
    """

    def __init__(self, u="u", p="p", biot=None):
        self.u, self.biot = u, biot
        if isinstance(p, str):
            p = [(p, 1.0)]
        elif isinstance(p, dict):
            p = list(p.items())
        self.p = [tuple(x) for x in p]
        names = []
        for q, w in self.p:
            for v in (q, w):
                names += [v] if isinstance(v, str) else [
                    n.partition(".")[0] for n in _M._sources(v)
                    if n not in ("x", "t")]
        self.fields = tuple(dict.fromkeys(names))
        self.field = self.fields[0]

    def __repr__(self):
        return (f"EffectiveStress(u={self.u!r}, "
                f"p={[q for q, _ in self.p]!r})")

    def bind(self, material, key, model):
        if model.kind != "solid":
            raise TypeError(f"EffectiveStress acts on a solid (Mechanics), "
                            f"not on {type(model).__name__}")
        return _M.PoreStress(tuple(q for q, _ in self.p),
                             tuple(w for _, w in self.p),
                             _biot_of(self, material, key))


class Content:
    """
    Term of the stored quantity of a diffusion, given by a function.

    The term is added to the content of a :class:`~fempy.model.Flow`, a
    :class:`~fempy.model.Heat` or another diffusion, that is, to the fluid or
    the heat held per volume. Its rate enters the balance in the same way as
    that of the rest of the content. In this way, one field feeds another,
    such as by the water that is pushed out of freezing pores.

    Parameters
    ----------
    on : str
        Name of the field to whose content the term is added.
    value : of
        Term, a function of other fields, of the state of their laws (such as
        "T.ice"), of the position or of the time.

    Raises
    ------
    TypeError
        When the effect is given to a model, if the model is not one of a
        diffusion.

    See Also
    --------
    BiotStorage : Term of the strain of the solid.
    fempy.freezing.FreezingStorage : Terms of freezing pores.

    Examples
    --------
    Water in closed pores is heated by 10 degrees. Its thermal expansion is a
    negative content. The pressure rises until the storage balances it, by
    ``4e-4 * 10 / 2e-3 = 2``:

    >>> from fempy import (Analysis, Content, Coupled, Flow, Material, of,
    ...                    shapes)
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 1.0, nx=2, ny=2)
    >>> flow = Flow(d, Material(flow=M.Darcy(1.0), storage=2e-3))
    >>> expansion = Content("p", of("T", lambda T: -4e-4 * T))
    >>> an = Analysis(Coupled({"T": lambda t: 20.0 + 10.0 * t, "p": flow},
    ...                       effects=[expansion]))
    >>> round(float(an.step(1.0)["p"].u.mean()), 6)
    2.0
    """

    def __init__(self, on, value):
        self.u, self.value = on, value
        self.fields = tuple(dict.fromkeys(
            n.partition(".")[0] for n in _M._sources(value)
            if n not in ("x", "t")))
        self.field = self.fields[0] if self.fields else None

    def __repr__(self):
        return f"Content({self.u!r}, {self.value!r})"

    def bind(self, material, key, model):
        _diffusion(self, model)
        return _M.ContentTerm(self.value)


# ### Coupled physics
class Coupled:
    """
    Physics models of several fields on one domain, joined by their names.

    Parameters
    ----------
    fields : dict or list of Model
        Fields by name. Each field is either solved or prescribed:

        - A solved field is given by its :class:`~fempy.model.Model`.
        - A prescribed field is given as an nField on the domain, a number,
          or a function ``f(t)`` that returns one of those, such as a
          measured temperature.

        A list of models gives them their default names, such as "u" for
        :class:`~fempy.model.Mechanics` and "T" for
        :class:`~fempy.model.Heat`.
    effects : sequence, optional
        Effects between the fields, such as :class:`ThermalExpansion`.
    tol : float, default 1e-8
        Tolerance of the staggered scheme. It is the largest change of each
        field in a sweep (see Notes), relative to the largest value of the
        field.
    maxiter : int, default 30
        Largest number of sweeps in a step.
    relax : {None, "aitken"}, optional
        Relaxation of the sweeps. Aitken's method finds the relaxation factor
        from the last changes. It saves sweeps where they converge slowly,
        such as in softening or plastic solids.
    scheme : {"staggered", "monolithic"}, default "staggered"
        Scheme by which the fields that depend on each other are solved (see
        Notes).

    Attributes
    ----------
    domain : Domain
        Domain of the fields.
    models : dict
        Models of the solved fields by name, with their effects.
    prescribed : dict
        Prescribed fields by name, as given.
    effects : tuple
        Effects.
    order : list of str
        Solved fields in the order of the solution.
    cyclic : bool
        Whether some fields depend on each other.
    units : list of tuple
        Fields that are solved together. Each tuple has either one field or
        all the fields of a cycle.
    tol, maxiter, relax, scheme
        As given.

    Raises
    ------
    ValueError
        If there is no model, if a name is not allowed or occurs twice, if
        the models do not share one domain and one measure, if an effect or a
        law reads a field that does not exist, or if an argument is not
        valid.

    See Also
    --------
    CoupledAnalysis : Solution in time, made by ``Analysis(coupled)``.
    fempy.model.Model.with_effects : Effects of a single model.

    Notes
    -----
    **The names.** A law or a coefficient reads a field by its name, as in
    ``of("T", f)``. It reads the gradient or the strain of the field as
    "T.grad" or "u.strain", and the state of its law by names such as
    "u.plastic_strain". The names of the fields have no dots.
    The names "t" and "x" stand for the time and the position. They are not
    to be used for fields, and neither are "v", "a", "reaction",
    "out_of_plane", and the results and the state entries of the models,
    such as "stress".

    **The order.** What a field reads determines the order of the solution
    in a step. If no fields depend on each other, each field is solved once,
    and the step is exact. An example is a temperature that acts on the
    displacement but not the other way. Otherwise, there is a cycle, which
    is solved by one of two schemes:

    - "staggered": the fields are solved in turn, each with the last values
      of the others. One pass through all the fields of the cycle is a
      *sweep*. The sweeps are repeated until no field changes by more than
      ``tol``, apart from changes below the accuracy of its solution. Each
      solution is small and may have its own integrator. For consolidation,
      the fixed-stress split of :class:`BiotStorage` is needed.
    - "monolithic": the fields of the cycle are solved as one system, with
      the derivatives of each physics with respect to the other fields. This
      scheme needs no sweeps and converges for strong coupling. The fields
      share one integrator, which cannot be one of dynamics.

    **Derivatives** by JAX pass through coupled steps solved in order and
    through the monolithic scheme. They are not supported through staggered
    iterations.

    The domain of a model may be the :meth:`~fempy.domain.Domain.linear` one
    of the others. An example is a pressure that is linear in elements with
    a quadratic displacement (Taylor-Hood elements).

    Examples
    --------
    The consolidation of a column of soil 1 m high is computed. The column is
    loaded and drained at its top. After the time ``0.197 H^2 / c_v``, half
    of the settlement ``q H / M`` has taken place. Here, ``M`` is the modulus
    of the compression in one direction and ``c_v = k M`` (Terzaghi):

    >>> from fempy import (Analysis, BiotStorage, Coupled, Dirichlet,
    ...                    EffectiveStress, Flow, Load, Material, Mechanics,
    ...                    shapes)
    >>> from fempy import materials as Ma
    >>> E, nu, k, q = 1000.0, 0.25, 1e-3, 10.0
    >>> M = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    >>> d = shapes.rectangle(0.1, 1.0, nx=1, ny=10, etype="quad8")
    >>> soil = Material(solid=Ma.Elastic(Ma.isotropic(E, nu)),
    ...                 flow=Ma.Darcy(k), biot=1.0)
    >>> flow = Flow(d, soil, constraints=[Dirichlet("top", 0.0)])
    >>> mech = Mechanics(d, soil, loads=[Load("top", [0.0, -q])],
    ...                  constraints=[Dirichlet("left", comps=0),
    ...                               Dirichlet("right", comps=0),
    ...                               Dirichlet("bottom", comps=1)])
    >>> column = Coupled({"p": flow, "u": mech},
    ...                  effects=[BiotStorage(fixed_stress=True),
    ...                           EffectiveStress()])
    >>> column.order, column.cyclic
    (['p', 'u'], True)
    >>> an = Analysis(column, integrator={"p": "bdf2", "u": "static"})
    >>> t50 = 0.197 / (k * M)
    >>> results = an.run([t50 * i / 20 for i in range(1, 21)])
    >>> round(float(-an["u"].u["top"][:, 1].mean() / (q / M)), 2)
    0.5
    """

    def __init__(self, fields, effects=(), tol=1e-8, maxiter=30,
                 relax=None, scheme="staggered"):
        if not isinstance(fields, dict):
            fields = list(fields)
            names = [m.name for m in fields]
            if len(set(names)) != len(names):
                raise ValueError(f"Coupled: fields of one default name "
                                 f"({', '.join(names)}); name them: "
                                 "Coupled({'name': model, ...})")
            fields = dict(zip(names, fields))
        from fempy.model import Model
        self.effects = tuple(effects)
        self.tol, self.maxiter = tol, maxiter
        if relax not in (None, "aitken"):
            raise ValueError(f"Coupled: relax None or 'aitken', got "
                             f"{relax!r}")
        self.relax = relax
        if scheme not in ("staggered", "monolithic"):
            raise ValueError(f"Coupled: scheme 'staggered' or 'monolithic', "
                             f"got {scheme!r}")
        self.scheme = scheme
        if scheme == "monolithic":      # (no previous iterate in a block)
            effects = [e.replace_fixed_stress() if isinstance(
                e, BiotStorage) else e for e in effects]
            self.effects = tuple(effects)
        self.models, self.prescribed = {}, {}
        for name, f in fields.items():
            if not isinstance(name, str) or not name or "." in name or \
                    name in ("t", "x", "v", "a", "reaction", "out_of_plane"):
                raise ValueError(f"Coupled: field name {name!r} (no dots; "
                                 "'t', 'x', 'v', 'a', 'reaction', "
                                 "'out_of_plane' are reserved)")
            if isinstance(f, Model):
                self.models[name] = f
            else:
                self.prescribed[name] = f
        if not self.models:
            raise ValueError("Coupled: no physics model to solve")
        doms = [m.domain for m in self.models.values()]
        if not all(dm.compatible(doms[0]) for dm in doms):
            raise ValueError("Coupled: the physics must share one domain "
                             "(or its linear(): Taylor-Hood fields)")
        names = list(self.models)
        for n, dm in zip(names[1:], doms[1:]):
            if not dm._same_measure(doms[0]):
                raise ValueError(
                    f"Coupled: the physics have different measures "
                    f"({names[0]}: {doms[0]._mkind or 'none'}, {n}: "
                    f"{dm._mkind or 'none'}; thickness, axisymmetric: one "
                    "body)")
        self.domain = max(doms, key=lambda dm: dm.nenod)
        for e in self.effects:
            for f in (e.u,) + tuple(e.fields):
                if f not in fields:
                    raise ValueError(f"Coupled: {e!r}: no field {f!r} "
                                     f"(fields: {', '.join(fields)})")
            if e.u not in self.models:
                raise ValueError(f"Coupled: {e!r} acts on {e.u!r}, a "
                                 "prescribed field")
            if getattr(e, "holds_biot", False) and any(
                    type(o) is BiotStorage and o.u == e.u
                    for o in self.effects):
                raise ValueError(f"Coupled: {e!r} holds the Biot term: no "
                                 f"BiotStorage on {e.u!r} with it")
        base = {}
        for name, m in self.models.items():
            m = m.named(name)
            effs = [e for e in self.effects if e.u == name]
            base[name] = m.with_effects(effs) if effs else m
        for m in list(base.values()):   # (the out-of-plane strain of plane
            for n in m.reads:           # stress read: kept in the state)
                b, _, sub = n.partition(".")
                if sub == "out_of_plane_strain" and b in base:
                    base[b] = base[b]._keeping_out_of_plane()
        self._base = base
        self._check_sources(fields)
        self.order, self.cyclic = self._order()
        self.units = self._units()
        self.models = self.bind_all(
            {n: m.zero() for n, m in base.items()}, 0.0)

    def __repr__(self):
        f = [f"{n}: {type(m).__name__}" for n, m in self._base.items()] + \
            [f"{n}: prescribed" for n in self.prescribed]
        return "Coupled({" + ", ".join(f) + "})"

    @property
    def names(self):
        """Names of the fields, the solved ones first."""
        return tuple(self._base) + tuple(self.prescribed)

    def reads(self, name):
        """
        Return what a physics reads of the other physics.

        Parameters
        ----------
        name : str
            Name of a solved field.

        Returns
        -------
        tuple of str
            Sources of its laws, coefficients and effects, such as "T" or
            "u.strain".
        """
        return self._base[name].reads

    def _check_sources(self, fields):
        for name, m in self._base.items():
            for n in m.reads:
                b, _, sub = n.partition(".")
                if b not in fields:
                    raise ValueError(
                        f"Coupled: {name!r} ({type(m).__name__}) reads {n!r}:"
                        f" no field {b!r} (fields: {', '.join(fields)})")
                src = self._base.get(b)
                if sub == "grad" and src is not None and src.vshape != ():
                    raise ValueError(f"Coupled: {name!r} reads {n!r}: 'grad'"
                                     f" of a scalar field; {b!r} is not")
                if sub == "strain" and src is not None and \
                        src.kind != "solid":
                    raise ValueError(f"Coupled: {name!r} reads {n!r}: "
                                     f"'strain' of a displacement; {b!r} is "
                                     f"{type(src).__name__}")
                if sub == "strain" and getattr(src, "plane_stress", False):
                    raise ValueError(f"Coupled: {name!r} reads {n!r}: the "
                                     f"strain of a plane stress body (its "
                                     "eps_zz is not a coupling input yet)")
                if sub == "strain" and getattr(src, "generalized", False):
                    raise ValueError(f"Coupled: {name!r} reads {n!r}: the "
                                     f"strain of a body in generalized plane "
                                     "strain (its eps_zz is not a coupling "
                                     "input yet)")
                if sub not in ("", "grad", "strain", "previous") and \
                        src is None:
                    raise ValueError(f"Coupled: {name!r} reads {n!r}: a "
                                     f"state entry of a prescribed field")

    def _order(self):
        """(the solved fields in the order of their dependencies, whether
        they form a cycle: then all are iterated in the given order)."""
        deps = {n: {s.partition(".")[0] for s in m.reads
                    if not s.endswith(".previous")} & set(self._base)
                for n, m in self._base.items()}
        order, done = [], set()
        self.once = None            # (cyclic: the fields solved once first)
        while len(order) < len(deps):
            ready = [n for n in deps if n not in done and deps[n] <= done]
            if not ready:           # (fixed-stress: its pressure first)
                rest = [n for n in self._base if n not in done]
                first = [n for n in rest
                         if f"{n}.previous" in self._base[n].reads]
                self.once = len(order)
                return order + first + [n for n in rest if n not in first], \
                    True
            order += ready
            done.update(ready)
        return order, False

    def _units(self):
        """The units solved in turn: tuples of field names in the order of
        the dependencies, a cycle (strongly connected fields) one unit
        (monolithic: one system), the others one field each."""
        names = list(self._base)
        deps = {n: {s.partition(".")[0] for s in self._base[n].reads
                    if not s.endswith(".previous")} & set(names) - {n}
                for n in names}

        def reach(n):
            seen, todo = set(), [n]
            while todo:
                for m in deps[todo.pop()]:
                    if m not in seen:
                        seen.add(m)
                        todo.append(m)
            return seen
        R = {n: reach(n) for n in names}
        comps, done = [], set()
        for n in names:
            if n not in done:
                c = tuple(m for m in names if m == n or (m in R[n]
                                                         and n in R[m]))
                comps.append(c)
                done.update(c)
        order, placed = [], set()
        while comps:
            for c in comps:
                if set().union(*(deps[m] for m in c)) - set(c) <= placed:
                    order.append(c)
                    placed.update(c)
                    comps.remove(c)
                    break
        return order

    def prescribed_at(self, name, t):
        """
        Return a prescribed field at a time.

        Parameters
        ----------
        name : str
            Name of the field.
        t : float
            Time.

        Returns
        -------
        nField
            Values of the field.
        """
        from fempy.fields import nField
        f = self.prescribed[name]
        f = f(t) if callable(f) else f
        if not isinstance(f, nField):
            f = nField(self.domain, f)
        return f

    # (bind and bind_all: of the analysis, at each solution)
    def bind(self, name, values, models):
        # the physics of 'name' with its inputs from 'values' (field
        # name -> nField) and the bound 'models' (name -> (model, its
        # state): for state entries)
        m = self._base[name]
        kw = {}
        for n in m.reads:
            b, _, sub = n.partition(".")
            if sub == "previous":       # (the last iterate, or the start)
                kw[n] = values[b]
            elif sub in ("", "grad", "strain"):
                kw[b] = values[b]
            else:
                src, st = models[b]
                have = ", ".join(sorted(src.state_names())) or "none"
                if sub not in src.state_names():
                    raise ValueError(f"Coupled: {name!r} reads {n!r}: {b!r} "
                                     f"has no state entry {sub!r} (it has: "
                                     f"{have})")
                kw[n] = src.state_field(sub, st)
        return m.with_fields(**kw) if kw else m

    def bind_all(self, values, t, states=None, initial=None):
        # all physics bound to 'values' (solved fields; prescribed ones
        # added at t): name -> bound model; states: name -> material state
        # (default: the initial, of the values initial: name -> {entry:
        # value}, see Model.initial_state)
        values = dict(values)
        for n in self.prescribed:
            values[n] = self.prescribed_at(n, t)
        bound, states = {}, dict(states or {})
        while len(bound) < len(self._base):
            progress = False
            for n in self._base:
                if n in bound:
                    continue
                need = {s.partition(".")[0] for s in self._base[n].reads
                        if s.partition(".")[2] not in ("", "grad", "strain",
                                                       "previous")}
                if not need <= set(bound):
                    continue
                m = self.bind(n, values, {b: (bound[b], states[b])
                                          for b in need})
                bound[n] = m
                if n not in states:
                    states[n] = m.initial_state((initial or {}).get(n))
                progress = True
            if not progress:
                left = ", ".join(sorted(set(self._base) - set(bound)))
                raise ValueError(f"Coupled: state entries read in a cycle "
                                 f"({left})")
        return bound


def _initial_states(state, models):
    """The initial state values of CoupledAnalysis by field: name ->
    {entry: value}, from 'state' given by "field.entry" or by the entry
    alone (one physics has it); models: the bound models by name."""
    out = {}
    for name, value in dict(state or {}).items():
        base, _, sub = name.partition(".")
        if sub and base in models:
            out.setdefault(base, {})[sub] = value
            continue
        have = [n for n, m in models.items() if name in m.state_names()]
        if len(have) != 1:
            raise KeyError(
                f"Analysis(Coupled): the initial state {name!r} " +
                (f"of several fields ({', '.join(have)}): prefix it, e.g. "
                 f"{have[0] + '.' + name!r}" if have else
                 "of no field (state entries: " + ", ".join(sorted(
                     f"{n}.{e}" for n, m in models.items()
                     for e in m.state_names())) + ")"))
        out.setdefault(have[0], {})[name] = value
    return out


def _block_integrator(unit, igs):
    """The integrator of a monolithic block from its fields' ones: the
    transient one (fields without rates: the same equations under it),
    Static if all are, None (chosen by Analysis) if not given."""
    from fempy.analysis import BDF, Newmark, Static, _integrator
    given = [_integrator(igs.get(n)) for n in unit]
    if any(isinstance(g, Newmark) for g in given):
        raise ValueError(f"Analysis(Coupled): dynamics in the monolithic "
                         f"block {unit}: not yet")
    ts = [g for g in given if isinstance(g, BDF)]
    if len({g.order for g in ts}) > 1:
        raise ValueError(f"Analysis(Coupled): the monolithic block {unit} "
                         f"has BDF of orders {sorted({g.order for g in ts})}"
                         ": one integrator per block")
    if ts:
        return ts[0]
    if given and all(isinstance(g, Static) for g in given):
        return Static()
    return None


class CoupledAnalysis(_Stepping):
    """
    Coupled model driven through steps of time.

    The analysis is made by ``Analysis(coupled)`` and used as an
    :class:`~fempy.analysis.Analysis`. It holds an analysis for each solved
    field, ``an["T"]``. It steps these analyses in the order of their
    dependencies, or iterates them where they depend on each other (see
    :class:`Coupled`). A step that does not converge is cut in half for all
    the fields.

    Parameters
    ----------
    coupled : Coupled
        Coupled model.
    integrator : Static, BDF, Newmark, GeneralizedAlpha, str or dict, optional
        Time integration, either one for all the fields or a dict by their
        names. By default, it is chosen for each field, as for an Analysis.
    u : dict, optional
        Initial values of solved fields by name, as nFields. The other fields
        start from zero.
    state : dict, optional
        Initial state of the materials. It is given as values of the internal
        variables of the laws by name, prefixed by the name of the field,
        such as ``{"T.ice": 1.0}``. A name may be given alone if only one of
        the physics has the entry (see :class:`~fempy.analysis.Analysis`).
        The fields that read the state, such as by an effect, see these
        values from the start.
    cutback : int, default 6
        Number of times a step that does not converge is cut in half.
    solver, tol, maxiter, verbose, local, fastest
        As for an Analysis, for the solution of each field or block.

    Attributes
    ----------
    coupled : Coupled
        Coupled model.
    analyses : dict
        Analysis of each solved field by name. ``an["T"]`` is
        ``an.analyses["T"]``, with its ``u``, its model and its results.
    t : float
        Current time, zero at the start.
    times : list of float
        Times of the steps taken by :meth:`run` and :meth:`advance`.
    results : dict
        Results recorded at these times. For each name, it holds the list of
        the values.
    cuts : int
        Number of halvings of the last step.
    last_dt : float
        Length of the last converged part of the last step.
    iterations : int
        Number of Newton iterations of the last step. It is the largest
        number among the solutions of the step.
    sweeps : int
        Number of sweeps of the staggered scheme in the last step (see
        :class:`Coupled`). It is 0 without them.
    ended : str
        Reason why the last :meth:`run` or :meth:`advance` ended.
    monitor : Monitor or None
        Monitor that records the steps, if there is one.

    Raises
    ------
    ValueError
        If ``integrator``, ``u`` or ``state`` name a field that is not
        solved, or if the fields of a monolithic block have different
        integrators.
    KeyError
        If no physics has an entry of ``state``, or if several physics have
        an entry that is given without the name of its field.

    See Also
    --------
    fempy.analysis.Analysis : Analysis of one model.

    Examples
    --------
    Examples are given in the overview of :mod:`fempy.coupling` and with
    :class:`Coupled`.
    """

    def __init__(self, coupled, integrator=None, u=None, cutback=6,
                 solver="auto", tol=1e-10, maxiter=20, verbose=False,
                 local=False, fastest="constant", state=None):
        from fempy.analysis import Analysis
        self.coupled = coupled
        self.cutback = cutback
        self.maxiter = maxiter          # (newton's, of each solve)
        self.verbose = verbose
        u = dict(u or {})
        bad = set(u) - set(coupled._base)
        if bad:
            raise ValueError(f"Analysis(Coupled): initial u of unknown or "
                             f"prescribed fields {sorted(bad)}")
        if isinstance(integrator, dict):
            bad = set(integrator) - set(coupled._base)
            if bad:
                raise ValueError(f"Analysis(Coupled): integrators of unknown"
                                 f" or prescribed fields {sorted(bad)}")
            igs = integrator
        else:
            igs = {n: integrator for n in coupled._base}
        values = {n: u.get(n, m.zero()) for n, m in coupled._base.items()}
        models = coupled.bind_all(values, 0.0)
        initial = _initial_states(state, models)
        if initial:                     # (bound again: the readers of the
            models = coupled.bind_all(values, 0.0, initial=initial)
        opts = dict(cutback=0, solver=solver, tol=tol, maxiter=maxiter,
                    verbose=verbose, fastest=fastest)
        self.analyses, self._runs = {}, {}
        if coupled.scheme == "monolithic":
            from fempy._monolithic import FieldView, Monolithic
            for unit in coupled.units:
                if len(unit) == 1:
                    n = unit[0]
                    a = Analysis(models[n], u=values[n],
                                 integrator=igs.get(n), local=local,
                                 state=initial.get(n), **opts)
                    self.analyses[n] = self._runs[n] = a
                    continue
                mono = Monolithic(unit, [models[n] for n in unit])
                blk = Analysis(mono, u=mono.join(values),
                               integrator=_block_integrator(unit, igs),
                               local=True, state={n: initial.get(n)
                                                  for n in unit}, **opts)
                if _default_linesearch(True, mono.constraints):
                    blk.options["linesearch"] = True
                self._runs[unit] = blk
                for n in unit:
                    self.analyses[n] = FieldView(blk, n)
        else:
            for n in coupled.order:
                a = Analysis(models[n], u=values[n], integrator=igs.get(n),
                             local=local, state=initial.get(n), **opts)
                self.analyses[n] = self._runs[n] = a
        self.t = 0.0
        self.times, self.results = [], {}
        self.monitor = None             # (fempy.Monitor)
        self._sizes = {}                # (_converged)

    def __repr__(self):
        return f"Analysis({self.coupled!r}, t={self.t:g})"

    def summary(self):
        """
        Return the analysis as text: how its fields are coupled and solved.

        Returns
        -------
        str
            Text of the summary. It lists the fields, the effects and the
            order of the solution. Then, for each field or block, it gives
            the model, the integrator and how the steps are solved, as
            :meth:`Analysis.summary` does.
        """
        c = self.coupled
        lines = [f"CoupledAnalysis at t = {self.t:g}: fields "
                 f"{', '.join(c._base)}, scheme {c.scheme}"]
        if c.effects:
            lines.append(f"  effects: {', '.join(map(repr, c.effects))}")
        if c.prescribed:
            lines.append(f"  prescribed: {', '.join(c.prescribed)}")
        if c.scheme == "monolithic":
            order = " -> ".join(u[0] if len(u) == 1 else
                                f"({', '.join(u)})" for u in c.units)
        else:
            order = " -> ".join(c.order)
            if c.cyclic:
                order += (f"; the cycle iterated to tol {c.tol:g} (maxiter "
                          f"{c.maxiter}" + (f", relax {c.relax}" if c.relax
                                            else "") + ")")
        lines.append(f"  order: {order}")
        for a in self._runs.values():
            lines += ["  " + line for line in a.model._summary() +
                      a._setup()]
        from fempy.model import _wrap
        return _wrap(lines)

    def __getitem__(self, name):
        return self.analyses[name]

    @property
    def _RECORD(self):
        return self.coupled.names

    run = _Stepping.run                 # (shown in the API reference)
    advance = _Stepping.advance

    def _maxiter(self):
        return self.maxiter

    def _models(self):
        return [m for a in self._runs.values() for m in a._models()]

    def _easy(self, easy):
        return self.iterations <= easy and \
            self.sweeps <= self.coupled.maxiter // 2

    # ### Solving
    _KEEP = ("u", "v", "a", "t", "_states", "_last", "_carry", "model",
             "integrator")

    def _snapshot(self):
        return {n: {k: getattr(a, k) for k in self._KEEP}
                for n, a in self._runs.items()}

    def _restore(self, snap, names=None):
        for n in (names or snap):
            for k, v in snap[n].items():
                setattr(self._runs[n], k, v)

    def _values(self):
        return {n: a.u for n, a in self.analyses.items()}

    def _solve(self, name, t, values, least=0):
        """Bind field 'name' to 'values' and step it to t (at least
        'least' linear solves)."""
        a = self.analyses[name]
        models = {n: (b.model, b._states) for n, b in self.analyses.items()}
        old = a.model
        a.model = self.coupled.bind(name, {**values, **{
            p: self.coupled.prescribed_at(p, t)
            for p in self.coupled.prescribed}}, models)
        if getattr(old, "out_of_plane", None) is not None:
            # (generalized plane strain: the solved z carried)
            a.model = a.model.with_out_of_plane(old.out_of_plane)
        a._least = least
        try:
            a.step(t)
        finally:
            a._least = 0
        self._its = max(self._its, a.iterations)
        values[name] = a.u

    def _solve_block(self, unit, t, values):
        """Bind the block 'unit' (its fields' physics to the other fields'
        values) and step it to t as one system."""
        from fempy._monolithic import Monolithic
        blk = self._runs[unit]
        models = {n: (b.model, b._states) for n, b in self.analyses.items()}
        vals = {**values, **{p: self.coupled.prescribed_at(p, t)
                             for p in self.coupled.prescribed}}
        blk.model = Monolithic(unit, [self.coupled.bind(n, vals, models)
                                      for n in unit])
        blk.step(t)
        self._its = max(self._its, blk.iterations)
        values.update(blk.model.split(blk.u))

    def _measure(self, names, values):
        """The largest values of the fields over the steps, for _change:
        from the start of each step (not from its sweeps: those of a step
        that diverges, then cut, are no measure)."""
        for n in names:
            if not isinstance(values[n].data, jax.core.Tracer):
                self._sizes[n] = max(self._sizes.get(n, 0.0), float(
                    np.max(np.abs(values[n].data))))

    def _change(self, names, values, old, met):
        """The largest change of the fields in a sweep, each relative to
        its largest value. Not counted: that of a field of 'met', whose
        start of the step passed newton's test (below the accuracy of its
        solution), and round-off of the field's size (a pressure that has
        decayed: its own value is round-off then)."""
        got = []
        for n in names:
            x = float(np.max(np.abs(values[n].data)))
            dx = float(np.max(np.abs(values[n].data - old[n].data)))
            if n not in met and \
                    not dx <= 100 * np.finfo(float).eps * self._sizes[n]:
                got.append(dx / max(x, 1e-300))
        return float(np.max(got, initial=0.0))      # (NaN: kept)

    def _advance(self, t):
        c = self.coupled
        values = self._values()
        self._its, self._sweeps = 0, 0
        if c.scheme == "monolithic":
            for unit in c.units:
                if len(unit) == 1:
                    self._solve(unit[0], t, values)
                else:
                    self._solve_block(unit, t, values)
            return
        if not c.cyclic:
            for n in c.order:
                self._solve(n, t, values)
            return
        for n in c.order[:c.once]:      # (ahead of the cycle: once)
            self._solve(n, t, values)
        cyc = c.order[c.once:]
        start = self._snapshot()
        self._measure(cyc, values)
        res, omega = None, 1.0
        for it in range(c.maxiter):
            old, met = dict(values), set()
            for n in cyc:
                # each solve goes from the start of the step: where that
                # passes newton's test, the later sweeps solve all the
                # same (they would go back to it, from a better value of
                # the sweep before)
                self._restore(start, [n])
                self._solve(n, t, values, least=min(it, 1))
                if self.analyses[n].info.get("met"):
                    met.add(n)
            if any(isinstance(values[n].data, jax.core.Tracer)
                   for n in cyc):
                raise NotImplementedError(
                    "Coupled: derivatives through the staggered iterations "
                    "of a cycle are not supported (their convergence test "
                    "and relaxation need values): scheme='monolithic' "
                    "(exact coupled derivatives)")
            change = self._change(cyc, values, old, met)
            self._sweeps = it + 1
            if self.verbose:
                print(f"Coupled: iteration {it + 1}, change {change:.3e}")
            if change <= c.tol:
                return
            if c.relax == "aitken":     # x = x_old + omega (x_new - x_old)
                x0 = {n: np.asarray(old[n].data, dtype=float)
                      for n in cyc}
                r = {n: np.asarray(values[n].data, dtype=float) - x0[n]
                     for n in cyc}
                # (all fields, each scaled by its size: the iteration's
                # state includes every field, e.g. 'p.previous')
                w = {n: 1.0 / max(float(np.max(np.abs(values[n].data))),
                                  1e-300) for n in cyc}
                rv = np.concatenate([(r[n] * w[n]).ravel() for n in cyc])
                if res is not None:
                    dr = rv - res
                    omega = -omega * float(res @ dr) / max(float(dr @ dr),
                                                           1e-300)
                    omega = float(np.clip(omega, -2.0, 2.0))
                res = rv
                for n in cyc:
                    values[n] = values[n]._new(x0[n] + omega * r[n])
                    self.analyses[n].u = values[n]
        from fempy.solvers import ConvergenceError
        raise ConvergenceError(f"Coupled: staggered iterations to t = {t:g} "
                               f"did not converge in {c.maxiter} (change "
                               f"{change:.3e} > tol {c.tol:g})")

    def step(self, t):
        """
        Advance all the fields to time ``t``.

        Parameters
        ----------
        t : float
            Time to be reached.

        Returns
        -------
        CoupledAnalysis
            The analysis itself.

        Raises
        ------
        ConvergenceError
            If the step does not converge, even when cut. It is also raised
            at once if the matrix of a linear step is singular. The fields
            are then those at the end of the last converged part.
        NotImplementedError
            If a derivative is taken through staggered iterations.
        """
        targets = [float(t)]
        self.cuts, self.iterations, self.sweeps = 0, 0, 0
        while targets:
            tt = targets[-1]
            snap = self._snapshot()
            try:
                self._advance(tt)
            except NotImplementedError:     # (not a convergence failure)
                raise
            except RuntimeError as e:
                self._restore(snap)
                if getattr(e, "singular", False):
                    raise               # (the halvings would not help)
                if len(targets) > self.cutback:
                    from fempy.solvers import ConvergenceError
                    raise ConvergenceError(
                        f"Analysis(Coupled): no convergence from t = "
                        f"{self.t:g} to {tt:g} after {self.cutback} step "
                        "cuts")
                targets.append(0.5 * (self.t + tt))
                self.cuts += 1
                if self.verbose:
                    print(f"Analysis(Coupled): step cut to t = "
                          f"{targets[-1]:g}")
                continue
            self.last_dt = tt - float(self.t)
            self.iterations = max(self.iterations, self._its)
            self.sweeps = max(self.sweeps, self._sweeps)
            self.t = tt
            targets.pop()
        return self

    # ### Results
    def field(self, name):
        """
        Return a field or a result at the current time, given its name.

        Parameters
        ----------
        name : str
            Name of the field or the result. The following names are
            accepted:

            - The name of a field, solved or prescribed.
            - A result of one of the physics, prefixed by the name of its
              field, such as "u.stress", "T.flux" or "p.reaction" (see
              :meth:`Analysis.field`).
            - The result alone, such as "stress", if only one of the
              physics has it.

        Returns
        -------
        nField or gField
            Values at the current time.

        Raises
        ------
        KeyError
            If there is no such result, or if several physics have it.
        """
        c = self.coupled
        if name in self.analyses:
            u = self.analyses[name].u
            return u.domain.complete(u)
        if name in c.prescribed:
            return c.prescribed_at(name, self.t)
        base, _, sub = name.partition(".")
        if sub and base in self.analyses:
            return self.analyses[base].field(sub)
        have = [n for n, a in self.analyses.items()
                if name in ("v", "a", "reaction") + a.model.result_names
                or name in a.model.state_names()]
        if len(have) == 1:
            return self.analyses[have[0]].field(name)
        if have:
            raise KeyError(f"result {name!r} of several fields: "
                           f"{', '.join(f'{n}.{name}' for n in have)}")
        known = list(c.names) + [f"{n}.{r}" for n, a in self.analyses.items()
                                 for r in a.model.result_names]
        raise KeyError(f"no result {name!r} ({', '.join(known)})")

    def evaluate(self, value, where=None):
        """
        Evaluate a function of the fields, the position and the time.

        The function is evaluated at the current time. It works as
        :meth:`fempy.analysis.Analysis.evaluate`, but with all the fields of
        the coupled model, whichever physics reads them.

        Parameters
        ----------
        value : fempy.materials.of
            Function and its sources. The sources are "x" and "t" (the
            position and the current time), the fields by their names ("T",
            "u", the prescribed ones), and the results of the solved fields
            prefixed by their names ("T.grad", "u.strain", "u.kappa": any of
            :meth:`field`).
        where : str or Domain, optional
            Domain of the evaluation. By default, it is the domain of the
            model. Otherwise, it is a boundary of it.

        Returns
        -------
        gField
            Values at the Gauss points.

        Raises
        ------
        TypeError
            If `value` is not an ``of``.
        KeyError
            If a source is neither a field nor a result of one.
        """
        from fempy.materials import of
        from fempy.model import _of_at_points, _where
        if not isinstance(value, of):
            raise TypeError("evaluate: a function of the fields, the "
                            "position and the time (fempy.materials.of), "
                            f"got {type(value).__name__}")
        c = self.coupled

        def source(n):
            if n == "t":
                return self.t
            base, _, sub = n.partition(".")
            if base in self.analyses:
                sub = {"grad": "gradient"}.get(sub, sub)
                return self.field(f"{base}.{sub}" if sub else base)
            if base in c.prescribed and not sub:
                return c.prescribed_at(base, self.t)
            raise KeyError(f"evaluate: {value!r}: no source {n!r} (the "
                           f"fields {', '.join(c.names)}, their results "
                           "prefixed, 'x', 't')")
        d = c.domain
        return _of_at_points(value, _where(d, where), d, None, source,
                             "evaluate")

    def write(self, path, binary=True):
        """
        Write the recorded fields to a file for viewing in other programs.

        It works as :meth:`Analysis.write`, with the fields of all the
        physics in one file. Recorded values that are not fields are left
        out.

        Parameters
        ----------
        path : str
            Path of the file. Its extension sets the format (see
            :func:`fempy.io.write`).
        binary : bool, default True
            Whether the data are written in binary form.
        """
        import fempy.io
        from fempy.fields import Field
        fields = {k: v for k, v in self.results.items()
                  if all(isinstance(f, Field) for f in v)}
        fempy.io.write(path, self.coupled.domain, fields,
                       times={k: self.times for k in fields}, binary=binary)

    # ### Restart
    _FORMAT, _VERSION = "fempy.coupled", 1

    def save(self, path):
        """
        Save the state of the analysis to a file, to resume from it later.

        The file holds the state of each field, the recorded times and
        results, and the history of the monitor. It does not hold the model.

        Parameters
        ----------
        path : str
            Path of the file, ".npz".

        See Also
        --------
        load : Resume from the saved state.
        fempy.io.load : Read the recorded results only.
        """
        from fempy import _archive
        from fempy.analysis import _monitor_plain, _packed
        from fempy.io import _domain_plain
        d = self.coupled.domain
        last_dt = getattr(self, "last_dt", None)
        state = {"t": float(self.t),
                 "last_dt": None if last_dt is None else float(last_dt),
                 "cuts": getattr(self, "cuts", 0),
                 "iterations": getattr(self, "iterations", 0),
                 "sweeps": getattr(self, "sweeps", 0),
                 "sizes": dict(self._sizes),
                 "runs": [[k, a._state(bound=True)]
                          for k, a in self._runs.items()]}
        arrays = {}
        meta = {"domain": _archive.encode(_domain_plain(d), arrays),
                "times": [float(t) for t in self.times],
                "results": _archive.encode(
                    _packed(self.results, d, "CoupledAnalysis.save"),
                    arrays),
                "state": _archive.encode(state, arrays),
                "monitor": _monitor_plain(self, arrays)}
        _archive.save(path, self._FORMAT, self._VERSION, meta, arrays)

    def load(self, path):
        """
        Resume from a state saved by :meth:`save`.

        The analysis must first be built again in the same way, as by the
        same script.

        Parameters
        ----------
        path : str
            Path of the file.

        Returns
        -------
        CoupledAnalysis
            The analysis itself, at the saved time.

        Raises
        ------
        ValueError
            If the file holds another analysis, such as one of another mesh
            or of other fields. The analysis is then not changed.
        """
        from fempy import _archive
        from fempy.analysis import _bad, _monitor_take, _unpacked
        from fempy.io import _domain_diff
        arrays, meta = _archive.load(path, {self._FORMAT: self._VERSION})
        bad = _bad("CoupledAnalysis.load", path)
        d = self.coupled.domain
        diff = _domain_diff(_archive.decode(meta["domain"], arrays), d)
        if diff is not None:
            raise bad(diff)
        s = _archive.decode(meta["state"], arrays)
        keys = [k for k, _ in s["runs"]]
        if keys != list(self._runs):
            raise bad(f"other fields or blocks ({keys}, here "
                      f"{list(self._runs)})")
        takes = [self._runs[k]._taking(rs, bad, bound=True)
                 for k, rs in s["runs"]]
        for take in takes:
            take()
        self.t = s["t"]
        if s["last_dt"] is not None:
            self.last_dt = s["last_dt"]
        self.cuts, self.iterations, self.sweeps = \
            s["cuts"], s["iterations"], s["sweeps"]
        self._sizes = dict(s.get("sizes", {}))     # (older files: none)
        self.times, self.results = _unpacked(meta, arrays, d)
        _monitor_take(self, meta, arrays)
        return self


__all__ = ["ThermalExpansion", "HygroExpansion", "BiotStorage", "Content",
           "EffectiveStress", "InitialStress", "Coupled", "CoupledAnalysis"]
