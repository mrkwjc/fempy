"""
Finite element models: the problems that are solved.

A :class:`Model` holds a domain and its physics. The physics consists
of the laws of the materials of its element groups (or a kernel of a
weak form), the constraints, the loads and boundary terms, the density
and the damping. A model holds no solution. Its methods are pure
functions of the unknown ``u``, the state of the materials and the time
``t``. Only :meth:`Model.solve` keeps a few results, namely the solved
:class:`OutOfPlane` and what its constraints hold, such as the
reactions.
They give the residual and the tangent of the system, the external
loads, the mass and damping matrices, and the results, such as the
stresses, fluxes and state entries. Driving a model through time, with
the time integration, step cutting, records and files, is the task of
:class:`~fempy.analysis.Analysis`.

The physics of the field is defined by the class of the model:

- :class:`Mechanics` (or :class:`Model`): the displacement of solids,
  under solid laws such as :class:`~fempy.materials.Elastic` or
  :class:`~fempy.materials.Plastic`.
- :class:`Heat`: the temperature, under Fourier's law.
- :class:`Flow`: the pore pressure, under Darcy's law.
- :class:`Diffusion`: the concentration, under Fick's law.

These are the built-in physics. Other problems of a continuous field,
such as a hyperelastic solid at large strains or the phase field of a
crack, are given to a :class:`Model` as a kernel of the energy density
or of the weak form (:func:`~fempy.assembly.energy`,
:func:`~fempy.assembly.weak`).

A :class:`~fempy.materials.Material` holds the laws and the parameters
of a substance in one place. Each physics takes its own law (for
example ``heat=``) and its coefficients (for example the heat capacity
``rho c``) from it. Models of several coupled fields are combined into
a :class:`~fempy.coupling.Coupled` model.

The loads and boundary terms are given in the ``loads`` of a model:

- :class:`Load`: a load on the domain or on its boundary, such as a
  body force, a traction, a heat source or a flux. It is scaled in time
  by an amplitude (see :func:`amplitude`).
- :class:`Gravity` and :class:`Acceleration`: body forces given by the
  density.
- :class:`Convection`, :class:`Radiation` and :class:`Reaction`: terms
  of a scalar field, that is, the transfer to the surroundings and a
  volume reaction.
- :class:`Springs` and :class:`Dashpot`: elastic supports and viscous
  dashpots on the boundary of a solid. Absorbing boundaries are given
  by :func:`absorbing`.

A solid on a two-dimensional domain is in plane strain by default.
Plane stress, generalized plane strain (:class:`OutOfPlane`) and
axisymmetry are chosen by the arguments of the model. The thickness of
a plate, the cross-section of a bar and the factor ``2 pi r`` of
axisymmetry are the measure of the domain (:meth:`Domain.with_measure
<fempy.domain.Domain.with_measure>`). Every integral includes this
measure.

A model is a pytree (:class:`~fempy.pytree.Pytree`). Its floating point
leaves are traced by the transformations of JAX. They include the
parameters of the laws, the densities, the values of the loads and
boundary terms, the coordinates of the nodes and the thickness.
Therefore, :func:`jax.grad` of a function of a solution with respect to
a model gives a gradient in the form of the model. The structure of the
model is static. It includes the element groups, the constraints, the
amplitudes and the axisymmetry. The constraints are those of
:func:`~fempy.solvers.newton` (:class:`~fempy.constraints.Dirichlet`,
ties, :class:`~fempy.constraints.Macro`,
:class:`~fempy.constraints.Lagrange`). They are not traced as a part of
the model. Instead, newton differentiates with respect to the
prescribed values given in ``u``.
"""

import functools
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from fempy.assembly import cross_tangent as _cross
from fempy.assembly import residual as _residual
from fempy.assembly import tangent as _tangent
from fempy.assembly import weak as _weak
from fempy.constraints import Dirichlet
from fempy.domain import Domain
from fempy.domain import _exact_rule as _exact
from fempy.fields import Field, nField
from fempy import materials as _M
from fempy import tensor as _T
from fempy.pytree import Pytree


def amplitude(a):
    """
    Create a function of time from its description.

    Amplitudes scale in time the loads, the prescribed values of the
    constraints and the given values of an :class:`OutOfPlane`.

    Parameters
    ----------
    a : None, callable, float or tuple
        Description of the amplitude. It is one of:

        - None: the constant 1.
        - A function ``a(t)``.
        - A number: a constant.
        - A table ``(times, values)`` with increasing times. The amplitude
          is linear between the times and constant outside them.

    Returns
    -------
    callable
        Function ``a(t)``.

    Raises
    ------
    ValueError
        If the times of a table do not increase, or the sequences of the
        table differ in length.

    Examples
    --------
    A load is applied up to the time 1 and removed by the time 2:

    >>> from fempy.model import amplitude
    >>> a = amplitude(([0, 1, 2], [0, 1, 0]))
    >>> [a(t) for t in (0.5, 1.5, 3.0)]
    [0.5, 0.5, 0.0]
    """
    if a is None:
        return lambda t: 1.0
    if callable(a):
        return a
    if np.ndim(a) == 0:
        return lambda t: float(a)
    ts, vs = (np.asarray(x, dtype=float) for x in a)
    if ts.ndim != 1 or ts.shape != vs.shape or np.any(np.diff(ts) <= 0):
        raise ValueError("amplitude table: (times, values), increasing "
                         "times, of one length")
    return lambda t: float(np.interp(t, ts, vs))


class Load:
    """
    External load, such as a force per volume or area, a source or a flux.

    The load adds ``int (f . v + F : grad v) dV`` over ``where`` to the
    external forces of a model, multiplied by its amplitude at the time.
    Its values are those of :func:`fempy.load <fempy.assembly.load>`, that
    is, constants or fields. Alternatively, they are an
    :class:`~fempy.materials.of` of the position "x", the time "t" and the
    fields of other physics, evaluated at the Gauss points.

    Parameters
    ----------
    where : str or Domain
        Region where the load acts. It is either a domain or the name of a
        face group of the domain of the model, such as a side of
        :func:`shapes.rectangle <fempy.shapes.rectangle>`. For example, the
        domain of the model gives a body force, and ``d.boundary["right"]``
        gives a traction.
    f : array_like, Field or of, optional
        Value per point, with the value shape of the unknown. Examples are
        a body force, a traction, a heat source or a flux into the body.
    F : array_like, Field or of, optional
        Value conjugate to the gradient of the unknown. For example, ``F =
        -sigma0`` for an initial stress ``sigma0``, which adds to the stress
        of the law.
    amplitude : optional
        Scaling in time (see :func:`amplitude`). By default, the load is
        constant.

    Raises
    ------
    ValueError
        If neither ``f`` nor ``F`` is given.

    See Also
    --------
    Gravity : The weight of the density.
    Convection, Radiation, Springs : Boundary terms of the unknown.

    Notes
    -----
    The volume element ``dV`` includes the measure of the domain of the
    model. On a plate, it is per unit area times the thickness. On an
    axisymmetric body, it covers the full circle.

    The term of ``f`` has no derivatives. Therefore, it is integrated on
    the rule that is exact for it, as the mass is (see the Notes of
    :class:`Model`). For example, for values given at the nodes, the load
    is the mass matrix times these values. The term of ``F`` is integrated
    on the rule of the elements. Values given at the Gauss points of the
    elements are integrated on that rule as well, since they define the
    load at those points.

    Examples
    --------
    A traction on the right side of a rectangle is raised from 0 to 2 by
    the time 1. Its total at the time 0.5 is:

    >>> from fempy import Load, shapes
    >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
    >>> load = Load("right", [1.0, 0.0], amplitude=([0, 1], [0, 2]))
    >>> [float(f) for f in load.vector(d, 0.5).sum()]
    [1.0, 0.0]

    A pressure of 5 normal to a boundary, and the weight of a density of 2
    (also given by :class:`Gravity`), are defined as follows:

    >>> right = d.boundary["right"]
    >>> pressure = Load(right, -5.0 * right.normal)
    >>> weight = Load(d, [0.0, -2.0 * 9.81])
    """

    def __init__(self, where, f=None, F=None, amplitude=None):
        if f is None and F is None:
            raise ValueError("Load needs f or F")
        self.where, self.f, self.F = where, f, F
        self.amplitude = amplitude

    def __repr__(self):
        return f"Load({self.where!r})"

    def vector(self, d, t):
        """
        Compute the load vector on a domain at a time.

        Parameters
        ----------
        d : Domain
            Domain of the model. The ``where`` of the load is a domain derived
            from it or the name of one of its face groups.
        t : float
            Time, at which the amplitude is evaluated.

        Returns
        -------
        nField
            Nodal forces on the nodes of ``d``, integrated with the measure of
            ``d``. Here, the values ``f`` and ``F`` must be constants or
            fields. An ``of`` is evaluated by the model.
        """
        fw, w = _load_where(d, self.where, self.f)
        return amplitude(self.amplitude)(t) * _loads(fw, w, self.f, self.F)


class Acceleration:
    """
    Body force of an accelerating frame.

    The frame accelerates by ``a``. The inertial force ``-rho a``
    (d'Alembert's force), times the amplitude, then acts on every element.
    Here ``rho`` is the density of the element group, that is, the ``rho``
    of its material, as for the mass. The acceleration is a load, so it is
    applied in static steps too. It is not the acceleration of the solution
    (:attr:`Analysis.a <fempy.analysis.Analysis.a>`). It is used for:

    - pseudo-static seismic loads;
    - base excitation in coordinates relative to a rigid base, with an
      accelerogram as the amplitude and one Acceleration per component;
    - centrifuges.

    Parameters
    ----------
    a : array_like, Field or of
        Acceleration of the frame. It is a vector with one component per
        dimension, a field on the domain, or an
        :class:`~fempy.materials.of` of the position "x" and the time "t".
        An example of the latter is the centripetal acceleration of a
        spinning body.
    amplitude : optional
        Scaling in time (see :func:`amplitude`), such as a table
        ``(times, ag)`` of an accelerogram.

    See Also
    --------
    Gravity : The weight, a special case.

    Notes
    -----
    In a coupled model, ``rho`` is the bulk density, for example the
    density of the mixture of a saturated soil. The weight of the pore
    fluid in the flow is given by the ``weight`` of
    :class:`~fempy.materials.Darcy`.

    Examples
    --------
    A pseudo-static seismic load of 0.15 g, and the centripetal
    acceleration of a body spinning about the y axis at 2 rad/s, are
    defined as follows:

    >>> import jax.numpy as jnp
    >>> from fempy import Acceleration, of
    >>> quake = Acceleration([0.15 * 9.81, 0.0])
    >>> def centripetal(x):
    ...     return -2.0 ** 2 * x * jnp.array([1.0, 0.0])
    >>> spin = Acceleration(of("x", centripetal))
    """

    sign = -1.0

    def __init__(self, a, amplitude=None):
        self.a, self.amplitude = a, amplitude

    def __repr__(self):
        return f"{type(self).__name__}({self.a!r})"


class Gravity(Acceleration):
    """
    Weight of the density.

    The force ``rho g``, times the amplitude, acts on every element. Here
    ``rho`` is the density of the element group (see
    :class:`Acceleration`). In fact, ``Gravity(g)`` is an acceleration
    ``-g`` of the frame.

    Parameters
    ----------
    g : float or array_like, default 9.81
        Gravitational acceleration. A number is its magnitude, directed
        downwards along the last axis: y in 2D and in axisymmetric (r, z),
        and z in 3D. Otherwise, it is a vector, such as
        ``[0.0, -9.81, 0.0]`` with the y axis pointing up in 3D. The
        default value holds in SI units, and also in m, t, kN and kPa. In
        mm, t and N, the value is 9810.0.
    amplitude : optional
        Scaling in time (see :func:`amplitude`).

    Examples
    --------
    The weight of a 1 x 2 block of density 2 under g = 10 is obtained as
    the total of the external loads:

    >>> from fempy import Gravity, Material, Mechanics, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 2.0, nx=2, ny=4)
    >>> block = Material(rho=2.0, solid=M.Elastic(M.isotropic(1.0, 0.3)))
    >>> m = Mechanics(d, block, loads=[Gravity(10.0)])
    >>> [float(f) for f in m.external().sum()]
    [0.0, -40.0]
    """

    sign = 1.0

    def __init__(self, g=9.81, amplitude=None):
        super().__init__(g, amplitude)


def _downwards(g, ndime):
    """Gravity's vector: a number g along -(the last axis)."""
    if isinstance(g, (_M.of, Field)) or np.ndim(g) != 0:
        return g
    return [0.0] * (ndime - 1) + [-g]


def _where(d, w):
    """A domain from a domain or a face group name of d (None: d), with
    d's measure (a part of the body: its thickness, 2 pi r)."""
    if w is None:
        return d
    w = w if isinstance(w, Domain) else d.boundary[w]
    return w._with_measure_of(d)


def _on(w, value):
    """A node field of w's root domain moved onto w (same numbering), an
    element field of w's elements (on another rule) too; other values as
    they are."""
    from fempy.fields import eField
    if isinstance(value, nField) and value.domain is not w and \
            value.pshape == (w.nnode,):
        return nField(w, value.data)
    if isinstance(value, eField) and value.domain is not w and \
            value.domain._topo is w._topo:
        return value.replace(domain=w)
    return value


# The terms without derivatives (the mass, the capacity, dashpots,
# springs, convection, reaction, radiation, the body forces of the
# density) integrate products of the shape functions, of the degree 2p:
# on the rule exact for them, not on that of the elements, which is for
# the stiffness (2p - 2) and two degrees short in lines and simplices and
# on the faces of quad4, quad8 and quad9 (the mass of tria3 was singular)
def _at_points(value):
    """Why a coefficient exists only at the Gauss points of the rule of
    the elements (it cannot be evaluated on the exact one): a gField, or
    an `of` of a state entry of other physics (e.g. "u.kappa") or with a
    gField among its arguments; None if it can."""
    from fempy.fields import eField

    def at(f):
        return isinstance(f, Field) and not isinstance(f, (nField, eField))
    if at(value):
        return f"a {type(value).__name__}"
    if isinstance(value, _M.of):
        for n in value.sources:
            sub = n.partition(".")[2]
            if sub and sub not in ("grad", "strain", "previous"):
                return f"{n!r}, a state entry"
        for a in value.args:
            if at(a):
                return f"a {type(a).__name__} in {value!r}"
    return None


def _rule_of(w, factors, who):
    """The domain of a term without derivatives on w (see _exact): w
    itself, with a warning, if a factor of its coefficients exists only at
    the Gauss points of w's rule."""
    ex = _exact(w)
    if ex is w:
        return w
    why = next((r for r in map(_at_points, factors) if r is not None),
               None)
    if why is not None:
        warnings.warn(f"{who}: integrated on the rule of the elements "
                      f"({w.etype._label}), not on the one exact for it "
                      f"({ex.etype._label}): it reads {why}, given at the "
                      "Gauss points of the elements", UserWarning,
                      stacklevel=4)
        return w
    return ex


def _of_at_points(value, w, d, ids, source, who):
    """An `of` at the Gauss points of w, a gField: w a domain d, a group
    of it (ids: its elements in d) or a boundary of d; 'x' w's points,
    the other sources' values by source(name): an nField (interpolated
    at w's points), a Field at d's Gauss points or a number (the same at
    every point)."""
    from fempy.fields import eField, gField
    arrays, axes = [], []
    for n in value.sources:
        per = True                      # a value per Gauss point of w
        if n == "x":
            a = w.xg.data
        else:
            v = source(n)
            if isinstance(v, nField):
                a = nField(w, v.data).ongauss.data
            elif isinstance(v, Field):
                if w is d or (w.pelem is None and w.nelem == d.nelem
                              and type(w.etype) is type(d.etype)):
                    a = v.ongauss.data      # (the domain itself)
                elif ids is not None:
                    a = v.ongauss.data[ids]
                else:
                    raise ValueError(
                        f"{who}: {value!r}: {n!r} (given at the domain's "
                        "Gauss points) on a boundary")
                if a.shape[1] != w.ngauss:      # (w of another rule)
                    if not isinstance(v, eField):
                        raise ValueError(
                            f"{who}: {value!r}: {n!r}, given at the Gauss "
                            "points of the elements, in a term without "
                            "derivatives, which is integrated on the rule "
                            f"exact for it ({w.etype._label}): give "
                            f"{n!r} at the nodes")
                    a = jnp.repeat(a[:, :1], w.ngauss, axis=1)
            else:                       # a number: the same everywhere
                a, per = jnp.asarray(v, float), False
        arrays.append(a)
        axes.append(0 if per else None)

    def f(*vals):
        return jnp.asarray(value.f(*vals, *value.args), float)
    if not any(a == 0 for a in axes):   # (no value per point)
        v = f(*arrays)
        return gField(w, jnp.broadcast_to(v, (w.nelem, w.ngauss) + v.shape))
    return gField(w, jax.vmap(jax.vmap(f, axes), axes)(*arrays))


class _Expr(Pytree):
    """A load value at a point: the product of its factors (numbers,
    fields, `of` of coupling inputs), for coupling blocks of loads."""

    _static = ("kind",)

    def __init__(self, factors, inputs, kind="f"):
        self.factors, self.inputs, self.kind = tuple(factors), inputs, kind

    def value(self, x):
        src = dict(self.inputs)
        if "x" in src:
            src["x"] = x
        out = 1.0
        for f in self.factors:
            out = out * jnp.asarray(_M._at(f, src))
        return out


@functools.cache
def _expr_kernel(treedef):
    """int f . v dV (or F : grad v) of an _Expr."""
    def f(v, gv, u, gu, x, *p):
        e = jax.tree_util.tree_unflatten(treedef, p)
        val = e.value(x)
        return jnp.sum(val * (v if e.kind == "f" else gv))
    return _weak(f, method="point")


def _add(a, b):
    """a + b of optional matrices."""
    return b if a is None else a if b is None else a + b


def _load_vector(w, f, F):
    """The load nField of f, F on w (dV with w's measure)."""
    from fempy.assembly import _load_on
    return _load_on(w, f, F)


class Dashpot:
    """
    Viscous dashpots on a boundary of a solid.

    The dashpots resist the velocity ``v`` by the traction
    ``-c_n (v . n) n - c_t (v - (v . n) n)`` per unit area, where ``n`` is
    the outward normal. They contribute to the damping matrix of the model
    (:meth:`Model.damping`). They are given in the ``loads`` or the
    ``dampers`` of the model.

    Parameters
    ----------
    where : str or Domain
        Boundary, given as a boundary domain or as the name of a face group
        of the domain of the model (see :class:`Load`).
    normal : float or Field
        Coefficient ``c_n`` of the normal velocity.
    tangential : float or Field, default 0.0
        Coefficient ``c_t`` of the tangential velocity.

    See Also
    --------
    absorbing : The dashpots of a non-reflecting boundary.
    """

    def __init__(self, where, normal, tangential=0.0):
        self.where, self.normal, self.tangential = where, normal, tangential

    def __repr__(self):
        return f"Dashpot({self.where!r})"

    def matrix(self, d, u0):
        """
        Compute the damping matrix of the dashpots.

        Parameters
        ----------
        d : Domain
            Domain of the model.
        u0 : nField
            Value of the unknown on ``d``, which gives its shape. The matrix
            does not depend on this value.

        Returns
        -------
        Matrix
            Damping matrix, in the numbering of the nodes of ``d``.
        """
        w = _rule_of(_where(d, self.where), (self.normal, self.tangential),
                     repr(self))
        return _dashpot_matrix(w, u0, _on(w, self.normal),
                               _on(w, self.tangential))


def _load_where(d, where, f):
    """The domains of a load: of its value f, a term without derivatives,
    on the rule exact for it (see _exact), unless it exists only at the
    Gauss points of the elements, which define it there (no warning); of
    its F, with the gradient, on the rule of the elements."""
    w = _where(d, where)
    if f is None or _at_points(f) is not None:
        return w, w
    return _exact(w), w


def _loads(fw, w, f, F):
    """The load vector of f on fw and of F on w (one call if they are one
    domain)."""
    if fw is w or F is None:
        return _load_vector(fw, f, F)
    return nField(w, _load_vector(w, None, F).data
                  + _load_vector(fw, f, None).data)


def _dashpot_matrix(w, u0, cn, ct):
    return _jtangent(w, _dashpot_kernel(), nField(w, u0.data),
                     w.normal, cn, ct)


def _points(e):
    """The rule of an element as text: its degree and points."""
    n = e.ngauss
    return f"degree {e.degree} ({n} point{'' if n == 1 else 's'})"


def _short(obj, width=40):
    """repr of obj, or its class name if longer than width (arrays)."""
    r = repr(obj)
    return r if len(r) <= width and "\n" not in r else type(obj).__name__


def _wrap(lines, width=79):
    """The lines as text, each wrapped to width (continued 4 deeper)."""
    import textwrap
    out = []
    for line in lines:
        ind = " " * (len(line) - len(line.lstrip()) + 4)
        out += textwrap.wrap(line, width, subsequent_indent=ind,
                             break_on_hyphens=False) or [""]
    return "\n".join(out)


def _counted(names):
    """'a, b x 2' of the names, in their first order."""
    names = list(names)
    seen = list(dict.fromkeys(names))
    return ", ".join(n if names.count(n) == 1 else f"{n} x {names.count(n)}"
                     for n in seen)


def _nonzero(c):
    """Whether a coefficient is there: a traced one is."""
    return isinstance(c, jax.core.Tracer) or bool(np.any(np.asarray(c)))


def absorbing(where, E, nu, rho):
    """
    Create an absorbing boundary of an isotropic elastic medium.

    This is the boundary of Lysmer and Kuhlemeyer [1]_. It consists of
    dashpots with the coefficient ``rho v_p`` normal to the boundary and
    ``rho v_s`` along it. Here ``v_p`` and ``v_s`` are the velocities of
    the pressure and shear waves. Plane waves at normal incidence pass
    through the boundary without reflection. Therefore, it truncates a
    domain of an unbounded medium, such as the ground under a dynamic load.

    Parameters
    ----------
    where : str or Domain
        Boundary (see :class:`Dashpot`).
    E, nu : float
        Young's modulus and Poisson's ratio of the medium.
    rho : float
        Density of the medium.

    Returns
    -------
    Dashpot
        Dashpots of the boundary. Their coefficients are differentiable
        with respect to ``E``, ``nu`` and ``rho``.

    References
    ----------
    .. [1] J. Lysmer, R. L. Kuhlemeyer, "Finite dynamic model for
       infinite media", Journal of the Engineering Mechanics Division,
       ASCE, 95(4), 859-877, 1969.

    Examples
    --------
    The coefficients of the dashpots for a soil with E = 200e6, nu = 0.25
    and rho = 2000 are:

    >>> from fempy import absorbing
    >>> dp = absorbing("right", E=200e6, nu=0.25, rho=2000.0)
    >>> round(float(dp.normal)), round(float(dp.tangential))
    (692820, 400000)
    """
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    return Dashpot(where, (rho * (lam + 2 * mu)) ** 0.5, (rho * mu) ** 0.5)


class Convection:
    """
    Convective transfer through a boundary of a scalar field.

    The flux ``h (u - T_inf a(t))`` leaves through the boundary, which is a
    Robin condition. Here ``h`` is the film coefficient, ``T_inf`` is the
    ambient value and ``a(t)`` is its amplitude. The term ``h u`` enters
    the residual and the tangent. The term ``h T_inf a(t)`` enters the
    external loads. Convection is a boundary term of the scalar fields of
    :class:`Heat`, :class:`Flow` and :class:`Diffusion`.

    Parameters
    ----------
    where : str or Domain
        Boundary, given as a boundary domain or as the name of a face group
        of the domain of the model (see :class:`Load`).
    h : float, Field or of
        Film coefficient, such as the heat transfer coefficient.
    T_inf : float, Field or of, default 0.0
        Ambient value, such as the temperature of the air.
    amplitude : optional
        Scaling of ``T_inf`` in time (see :func:`amplitude`).

    See Also
    --------
    Heat : An example.
    Radiation : The radiation of a surface.

    Notes
    -----
    An :class:`~fempy.materials.of` among the values may read the position
    "x", the time "t" and the fields of other physics. It may not read the
    own field of the model.
    """

    kind = "convection"

    def __init__(self, where, h, T_inf=0.0, amplitude=None):
        self.where, self.h, self.T_inf = where, h, T_inf
        self.amplitude = amplitude

    def __repr__(self):
        return f"Convection({self.where!r})"

    def coefs(self):
        return ((self.h,),)

    def load(self):
        return (self.h, self.T_inf), amplitude(self.amplitude)


class Radiation:
    """
    Thermal radiation of a surface to its surroundings.

    The flux ``emissivity sigma ((T + offset)^4 - (T_sky + offset)^4)``
    leaves through the boundary of a :class:`Heat` model. Here ``T`` is the
    temperature in the units of the model, and ``offset`` is the shift of
    its scale from the absolute one. The term of ``T`` is nonlinear, and
    its tangent is obtained by automatic differentiation. The term of
    ``T_sky`` is an external load.

    Parameters
    ----------
    where : str or Domain
        Boundary (see :class:`Load`).
    emissivity : float, Field or of
        Emissivity of the surface, between 0 and 1.
    T_sky : float, callable or tuple
        Temperature of the surroundings. It is given as an amplitude (see
        :func:`amplitude`), that is, as a number, a function of time or a
        table ``(times, values)``.
    offset : float, default 273.15
        Absolute temperature of the zero of ``T``. It is 273.15 for degrees
        Celsius and 0 for kelvins.
    sigma : float, default 5.670374419e-8
        Stefan-Boltzmann constant, in W/(m^2 K^4).
    """

    kind = "radiation"

    def __init__(self, where, emissivity, T_sky, offset=273.15,
                 sigma=5.670374419e-8):
        self.where, self.emissivity, self.T_sky = where, emissivity, T_sky
        self.offset, self.sigma = offset, sigma

    def __repr__(self):
        return f"Radiation({self.where!r})"

    def coefs(self):
        return ((self.emissivity, self.sigma), (self.offset,))

    def load(self):
        sky, off = amplitude(self.T_sky), self.offset
        return ((self.emissivity, self.sigma),
                lambda t: (sky(t) + off) ** 4)


class Springs:
    """
    Elastic supports on a boundary of a solid.

    The supports, such as a Winkler foundation, resist the displacement
    ``u`` by the traction ``-k_n (u . n) n - k_t (u - (u . n) n)`` per unit
    area, where ``n`` is the outward normal.

    Parameters
    ----------
    where : str or Domain
        Boundary (see :class:`Load`).
    normal : float, Field or of
        Stiffness ``k_n`` of the normal displacement, per unit area.
    tangential : float, Field or of, default 0.0
        Stiffness ``k_t`` of the tangential displacement, per unit area.
    """

    kind = "springs"

    def __init__(self, where, normal, tangential=0.0):
        self.where, self.normal, self.tangential = where, normal, tangential

    def __repr__(self):
        return f"Springs({self.where!r})"

    def coefs(self):
        return ((self.normal,), (self.tangential,))

    def load(self):
        return None


class Reaction(Convection):
    """
    Volume reaction term of a scalar field.

    The term ``int coef (u - value) v dV`` over ``where`` enters the
    residual. It is a sink of the field, proportional to the excess of the
    field over ``value``. For example, the nonlocal equivalent strain ``e``
    of gradient damage solves ``e - l^2 lap e = eps_eq``. This is a
    :class:`Diffusion` model with ``Fick(l**2)`` and
    ``Reaction(1.0, of("u.strain", equivalent_strain))``.

    Parameters
    ----------
    coef : float, Field or of
        Coefficient of the reaction.
    value : float, Field or of, default 0.0
        Value towards which the reaction drives the field.
    where : str or Domain, optional
        Domain of the reaction. Default is the domain of the model.
    amplitude : optional
        Scaling of ``value`` in time (see :func:`amplitude`).
    """

    def __init__(self, coef, value=0.0, where=None, amplitude=None):
        super().__init__(where, coef, value, amplitude)

    def __repr__(self):
        return "Reaction()"


_BOUNDARY = (Convection, Radiation, Springs)


@functools.cache
def _robin_kernel():
    """h u v (scalar; dV with the domain's measure, as all below)."""
    def f(v, gv, u, gu, x, h):
        return h * u * v
    return _weak(f, method="point")


@functools.cache
def _radiation_kernel():
    """es (u + offset)^4 v."""
    def f(v, gv, u, gu, x, es, off):
        return es * (u + off) ** 4 * v
    return _weak(f, method="point")


def _boundary_args(kind, w, coefs):
    """(kernel, parameters) of a boundary term on w."""
    if kind == "convection":
        return _robin_kernel(), coefs
    if kind == "radiation":
        return _radiation_kernel(), coefs
    return _dashpot_kernel(), (w.normal,) + tuple(coefs)


@functools.cache
def _dashpot_kernel():
    def f(v, gv, u, gu, x, n, cn, ct):
        un, vn = jnp.dot(u, n), jnp.dot(v, n)
        return cn * un * vn + ct * (jnp.dot(u, v) - un * vn)
    return _weak(f, method="point")


@functools.cache
def _mass_kernel():
    """rho u . v."""
    def f(v, gv, u, gu, x, rho):
        return rho * jnp.sum(u * v)
    return _weak(f, method="point")


# compiled assembly of constant matrices (mass, dashpots, damping)
_jtangent = jax.jit(_tangent, static_argnums=1)


@functools.partial(jax.jit, static_argnums=3)
def _jkv(dg, D, u, axisym):
    """The damping matrix of a Kelvin-Voigt dashpot D."""
    return _M.tangent(dg, _M.Elastic(D), u, axisym=axisym)


def _dashpot(m):
    """The viscosity tensor of a material's Kelvin-Voigt wrappers (nested
    ones add; None: no dashpot; a bound law: that of its law)."""
    D = None
    if isinstance(m, _M._Bound):
        m = m.base
    while isinstance(m, _M.KelvinVoigt):
        D = m.D if D is None else D + m.D
        m = m.material
    return D


def _restrict(material, d, dg, ids):
    """The material with its element and Gauss point fields on domain d
    cut to the elements 'ids' (the subdomain dg); node fields moved."""
    from fempy.fields import eField, gField

    def cut(a):
        if not isinstance(a, Field) or a.domain._topo is not d._topo \
                or dg is d:             # (d or its with_measure copies)
            return a
        if isinstance(a, (eField, gField)):
            return a.replace(domain=dg, data=a.data[ids])
        return a.replace(domain=dg)
    return jax.tree_util.tree_map(cut, material,
                                  is_leaf=lambda a: isinstance(a, Field))


class OutOfPlane(Pytree):
    """
    Generalized plane strain of a solid on a two-dimensional domain.

    The out-of-plane strain is linear over the section,

    .. math::

        \\varepsilon_{zz} = e_0 + k_x (x - x_0) + k_y (y - y_0),

    and the other out-of-plane strains are zero. Thus, plane sections stay
    plane. This assumption models a long body, or the section of a beam
    under an axial force and bending. The strain ``e0`` and the curvatures
    ``kx`` and ``ky`` are global unknowns of :func:`~fempy.solvers.newton`.
    Their conjugates are the resultants of the stress over the section.
    These are the axial force and the first moments of ``sigma_zz`` in x
    and in y,

    .. math::

        N = \\int \\sigma_{zz} \\, dA, \\quad
        M_x = \\int \\sigma_{zz} (x - x_0) \\, dA, \\quad
        M_y = \\int \\sigma_{zz} (y - y_0) \\, dA,

    where ``Mx`` is conjugate to ``kx``. Each pair is given by one side
    only, either the strain (curvature) or its resultant. A model is given
    an OutOfPlane by ``plane=``. The value ``plane="generalized"`` stands
    for ``OutOfPlane()``.

    Parameters
    ----------
    strain : float, optional
        Strain ``e0``. If it is not given, it is an unknown, and the force
        is given instead.
    force : float, optional
        Axial force ``N``. If the strain is not given, the default is
        zero.
    curvature : tuple, optional
        Curvatures ``(kx, ky)``. An entry that is not given is None.
    moment : tuple, optional
        Moments ``(Mx, My)``. An entry that is not given is None.
    origin : tuple, optional
        Point ``(x0, y0)`` at which the force acts and about which the
        moments are taken. The solution does not depend on it, but the
        moments do. Default is the centroid of the domain
        (:attr:`Domain.centroid <fempy.domain.Domain.centroid>`).
    amplitude : optional
        Scaling of the given values in time, in an analysis (see
        :func:`amplitude`). By default, the values are constant.

    Attributes
    ----------
    origin : array
        Point ``(x0, y0)``. It is None until the model sets it.
    fixed : tuple of bool
        For each of ``(e0, kx, ky)``, whether it is given, that is, not an
        unknown.

    Raises
    ------
    ValueError
        If both sides of a pair are given, or a pair has a wrong number of
        values.

    See Also
    --------
    fempy.analysis.Analysis.out_of_plane : The solved values.

    Notes
    -----
    A curvature given neither way is fixed at 0. That is, the bending is
    restrained, as in a long body. A strain given neither way is free, with
    ``N = 0``. That is, the expansion is free.

    The resultants are taken over the whole section, not over a slice. A
    domain with a thickness (:meth:`Domain.with_measure
    <fempy.domain.Domain.with_measure>`) is allowed if the thickness is
    constant.

    After a solution, the OutOfPlane of the model, or
    :attr:`Analysis.out_of_plane <fempy.analysis.Analysis.out_of_plane>`,
    holds the solved strain, curvatures, force and moments.

    Examples
    --------
    A square section with E = 200e3 is loaded by the axial force 1000. It
    is free to contract in its plane. Therefore, it stretches by
    ``N / (E A) = 0.005``:

    >>> from fempy import Dirichlet, Mechanics, OutOfPlane, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 1.0, nx=2, ny=2)
    >>> m = Mechanics(d, M.Elastic(M.isotropic(200e3, 0.3)),
    ...               plane=OutOfPlane(force=1000.0),
    ...               constraints=[Dirichlet("left", comps=0),
    ...                            Dirichlet("bottom", comps=1)])
    >>> u = m.solve()
    >>> round(float(m.out_of_plane.strain), 9)
    0.005

    The default unknowns, and an OutOfPlane with a given moment ``My``,
    are:

    >>> OutOfPlane().free
    (True, False, False)
    >>> OutOfPlane(moment=(None, 2.0))
    OutOfPlane(force=0, My=2)
    """

    _static = ("fixed", "amplitude")

    def __init__(self, strain=None, force=None, curvature=None,
                 moment=None, origin=None, amplitude=None):
        def pair(a, n):
            if a is None:
                a = (None,) * n
            elif isinstance(a, (tuple, list)) or jnp.ndim(a) > 0:
                a = tuple(a)
            else:
                a = (a,)
            if len(a) != n:
                raise ValueError(f"OutOfPlane: {n} values expected, got "
                                 f"{len(a)}")
            return a
        kin = pair(strain, 1) + pair(curvature, 2)
        res = pair(force, 1) + pair(moment, 2)
        names = ("strain / force", "curvature / moment (x)",
                 "curvature / moment (y)")
        for n, k, r in zip(names, kin, res):
            if k is not None and r is not None:
                raise ValueError(f"OutOfPlane: {n}: one side of the pair, "
                                 "not both")
        # given: e0 free unless given; the curvatures fixed unless their
        # moment is given
        self.fixed = (kin[0] is not None, res[1] is None, res[2] is None)
        given = [k if f else r for f, k, r in zip(self.fixed, kin, res)]
        self.given = jnp.stack([jnp.asarray(0.0 if g is None else g,
                                            dtype=float) for g in given])
        self.z = jnp.where(jnp.asarray(self.fixed), self.given, 0.0)
        self.resultant = jnp.where(jnp.asarray(self.fixed), 0.0, self.given)
        self.origin = None if origin is None else \
            jnp.asarray(origin, dtype=float)
        self.factor = jnp.asarray(1.0)
        if amplitude is not None and not callable(amplitude) and \
                np.ndim(amplitude) != 0:        # (a table: hashable)
            amplitude = tuple(tuple(float(v) for v in np.ravel(x))
                              for x in amplitude)
        self.amplitude = amplitude

    def __repr__(self):
        lab = ("strain", "kx", "ky")
        con = ("force", "Mx", "My")
        parts = [f"{(lab if f else con)[i]}={float(self.given[i]):g}"
                 for i, f in enumerate(self.fixed)
                 if not (i and f and float(self.given[i]) == 0.0)]
        return f"OutOfPlane({', '.join(parts)})"

    @property
    def free(self):
        """Whether each of ``(e0, kx, ky)`` is an unknown."""
        return tuple(not f for f in self.fixed)

    @property
    def strain(self):
        """Strain ``e0``, given or solved."""
        return self.z[0]

    @property
    def curvature(self):
        """Curvatures ``(kx, ky)``, given or solved."""
        return self.z[1:]

    @property
    def force(self):
        """Axial force ``N``, given or solved."""
        return self.resultant[0]

    @property
    def moment(self):
        """Moments ``(Mx, My)``, given or solved."""
        return self.resultant[1:]

    def _at(self, factor):
        """At the amplitude factor: the given values times it."""
        fx = jnp.asarray(self.fixed)
        return self.replace(factor=jnp.asarray(factor, dtype=float),
                            z=jnp.where(fx, self.given * factor, self.z))

    def _load(self):
        """The given resultants (0 where the strain side is given)."""
        return jnp.where(jnp.asarray(self.fixed), 0.0,
                         self.given * self.factor)

    def _weights(self, x):
        """(1, x - x0, y - y0) at points x (..., 2)."""
        dx = x - self.origin
        return jnp.stack([jnp.ones_like(dx[..., 0]), dx[..., 0],
                          dx[..., 1]], -1)

    def _ezz(self, x):
        """eps_zz at the point x (2,)."""
        return self._weights(x) @ self.z


class _Static:
    """
    The static structure of a Model (pytree auxiliary data), shared by
    the copies of a model. Hashed and compared by what the traced
    functions (system, mass, damping) depend on - materials or kernel,
    axisymmetry, value shape, the Rayleigh terms present (their
    coefficients are data), group keys - so that
    jax's caches hit for a model built again with the same structure
    (e.g. inside a function differentiated by jax.grad); constraints,
    amplitudes and the descriptions of loads and dampers are only used
    outside traced code.
    """

    def __init__(self, **kw):
        self.__dict__.update(kw)
        self._key = (kw["material"], kw["kernel"], kw["axisym"],
                     kw["vshape"], kw["rayleigh"], kw["keys"], kw["kind"],
                     kw["bkinds"], kw["plane"], kw.get("keep_oop", False))

    def __hash__(self):
        return hash(self._key)

    def __eq__(self, other):
        return isinstance(other, _Static) and self._key == other._key


def _system(u, model, state, f):
    """model._scaled_system(u, state, f): what newton calls."""
    return model._scaled_system(u, state, f)


@functools.cache
def _solve_globals():
    """(get, set, rows) of the Global of generalized plane strain over
    Model.solve's args (model, state, f)."""
    def get(args):
        return args[0].out_of_plane.z

    def put(args, z):
        m = args[0]
        return (m.with_out_of_plane(m.out_of_plane.replace(z=z)),) + \
            tuple(args[1:])

    def rows(u, m, state, *rest):
        return m._out_of_plane_rows(u, state)
    return get, put, rows


@jax.jit
def _model_resultants(u, model, state):
    """The resultants (N, Mx, My) of a model in generalized plane
    strain at u."""
    return model._out_of_plane_rows(u, state)[2]


class Model(Pytree):
    """
    Domain and its physics: the problem that is solved.

    A Model is a model of solids, as :class:`Mechanics` is, or a model
    given by a kernel of a weak form. The physics of other fields are
    :class:`Heat`, :class:`Flow` and :class:`Diffusion`. They take the same
    arguments, except a kernel. See :mod:`fempy.model` for an overview.

    Parameters
    ----------
    d : Domain
        Domain of the model.
    physics : Law, Material, of, dict or kernel
        Laws of the materials. They are given as one of:

        - A law (see :mod:`fempy.materials`).
        - A :class:`~fempy.materials.Material`. The physics takes its law
          and its coefficients from it.
        - An :class:`~fempy.materials.of`, which gives a law at each point.
        - A dict that maps the element groups of ``d`` (see
          :meth:`Domain.egroup <fempy.domain.Domain.egroup>`) to the
          above. The groups must cover all the elements once.

        A Model also accepts a kernel of the unknown
        (:func:`~fempy.assembly.energy`, :func:`~fempy.assembly.weak`).
    constraints : sequence, optional
        Constraints of :func:`~fempy.solvers.newton`, that is,
        :class:`~fempy.constraints.Dirichlet`, ties,
        :class:`~fempy.constraints.Macro` and
        :class:`~fempy.constraints.Lagrange`. More constraints may be added
        later by :meth:`with_constraints`.
    loads : sequence, optional
        Loads and boundary terms. They include:

        - loads (:class:`Load`);
        - boundary terms of scalar fields (:class:`Convection`, and
          :class:`Radiation` for heat);
        - volume reaction terms of scalar fields (:class:`Reaction`);
        - boundary terms of solids (:class:`Springs` and
          :class:`Dashpot`);
        - body forces given by the density (:class:`Acceleration`,
          :class:`Gravity`).
    fixed : array_like of int, optional
        Degrees of freedom kept at their values in ``u``, as in newton.
    params : tuple, optional
        Parameters of a kernel.
    vshape : tuple, optional
        Value shape of the unknown. By default, it is the shape of the
        displacement, ``(ndime,)``, for solid laws, and ``()`` for
        diffusion laws. A kernel requires it.
    axisymmetric : bool, optional
        Whether the body is axisymmetric (see Notes). By default, it is
        axisymmetric if its domain is (:meth:`Domain.with_measure
        <fempy.domain.Domain.with_measure>`). True is a shortcut, with
        which the domain of the model is
        ``d.with_measure(axisymmetric=True)``.
    rayleigh : tuple, optional
        Coefficients ``(alpha, beta)`` of Rayleigh damping,
        ``alpha M + beta K0``. Here ``M`` is the mass matrix and ``K0`` is
        the initial tangent. Kelvin-Voigt materials add their own dashpots.
    dampers : sequence, optional
        Dashpots on the boundary (:class:`Dashpot`, :func:`absorbing`).
    axis : None, False or node selection, optional
        Nodes on the axis of an axisymmetric solid, where ``u_r = 0`` is
        added. It is one of:

        - None: the nodes at ``x = 0``, found from the coordinates. Traced
          coordinates (a parameter of the geometry) are allowed under
          :func:`jax.grad`, :func:`jax.jvp` and :func:`jax.jacfwd`, but not
          under :func:`jax.jit` or :func:`jax.vmap`. This is the default.
        - A node selection, as for Dirichlet: the name of a group (for
          example the side "left" of :func:`shapes.grid
          <fempy.shapes.grid>`), ids, a mask or a domain. The nodes are
          checked to lie at ``x = 0``.
        - False: no condition is added. The constraints then hold the axis.
    plane : str or OutOfPlane, default "strain"
        Assumption about the third direction of a solid on a
        two-dimensional domain that is not axisymmetric (see Notes). It is
        one of:

        - "strain": plane strain, ``eps_zz = 0``.
        - "stress": plane stress, ``sigma_zz = sigma_yz = sigma_xz = 0`` at
          each point.
        - An :class:`OutOfPlane`: generalized plane strain. The value
          "generalized" stands for ``OutOfPlane()``, with no axial force
          and no bending.

    Attributes
    ----------
    domain : Domain
        Domain, with its measure.
    materials : tuple or None
        Laws of the element groups in the form used by the kernels. They
        are bound to the fields of other physics where they read them. For
        a kernel, it is None.
    inputs : dict
        Fields of other physics given to the model, by name (see
        :meth:`with_fields`).
    out_of_plane : OutOfPlane or None
        Out-of-plane values of generalized plane strain.

    See Also
    --------
    fempy.analysis.Analysis : A model driven through steps of time.
    fempy.coupling.Coupled : Models of several coupled fields.

    Notes
    -----
    An axisymmetric body has the coordinates ``(r, z)``, with ``r = x >= 0``
    and the axis at ``x = 0``. In a solid, ``u_r = 0`` is added on the axis
    (see ``axis``), and any other value prescribed there is an error. The hoop
    strain is ``u_r / r``, and the third diagonal component of the stress,
    ``[2, 2]``, is the hoop stress. The loads, fluxes and reactions are taken
    over the full circle (``dV = 2 pi r dr dz``).

    In plane stress, the condition is solved in the law of each group,
    around its coupling effects. Thus, it is a condition on the total
    stress. The out-of-plane strain is the result "out_of_plane_strain". It
    is kept in the state where a law or another physics reads it. In plane
    stress and in generalized plane strain, the result "strain" includes
    ``eps_zz``. A plane model is per unit thickness, unless its domain has
    a thickness (:meth:`Domain.with_measure
    <fempy.domain.Domain.with_measure>`).

    Element and Gauss point fields among the parameters of the law of a
    group may be given on ``d``. They are cut to the group. The material
    state is a tuple with one entry per element group, and each entry is a
    tuple of gFields (:meth:`initial_state`, :meth:`update`). The methods
    that take a state also accept the form of :attr:`Analysis.state
    <fempy.analysis.Analysis.state>`. That is, they accept the entries of
    the law, or a dict of them by element group.

    The terms without derivatives have integrands that are products of the
    shape functions. They are integrated on a rule of their own, which is
    exact for them (see :mod:`fempy.elements`). These terms are the mass
    and the body forces given by the density, the capacity, the values
    ``f`` of the loads, the dashpots, springs, convection, reactions and
    radiation. For elements of order :math:`p`, the degree of the rule is
    :math:`2 p`. It is increased by one for the radius of an axisymmetric
    body, and by :math:`p` for a measure given at the nodes, if the rule of
    the elements is lower.

    A term whose coefficient is given at the Gauss points of the elements,
    such as a gField or a state entry of another physics, stays on their
    rule, with a warning. A load given in this way raises no warning,
    because such values define the load at those points. The summary shows
    the rules.

    Examples
    --------
    A plate in plane stress is held by rollers on its left and bottom sides
    and pulled by a traction of 100 on its right side. It stretches by
    ``2 * 100 / 200e3`` and contracts by ``0.3 * 100 / 200e3``, and its
    stress is uniform:

    >>> from fempy import Dirichlet, Load, Model, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
    >>> m = Model(d, M.Elastic(M.isotropic(200e3, 0.3)), plane="stress",
    ...           constraints=[Dirichlet("left", comps=0),
    ...                        Dirichlet("bottom", comps=1)],
    ...           loads=[Load("right", [100.0, 0.0])])
    >>> u = m.solve()
    >>> ux, uy = u[:, 0].max(), u[:, 1].min()
    >>> round(float(ux), 9), round(float(uy), 9)
    (0.001, -0.00015)
    >>> s = m.field("mises", u, m.initial_state())
    >>> s.shape, round(float(s.min()), 6), round(float(s.max()), 6)
    ((8, 4), 100.0, 100.0)
    """

    _static = ("_s",)
    # the physics: the kind of law, its slot in a Material, the material
    # parameters whose product is the density and the capacity
    _kind = "solid"
    _slot = "solid"
    _inertia = ("rho",)
    _capacity = None
    _kernels = True                     # a kernel allowed as the physics
    _name = "u"                         # the default name of the field

    def __init__(self, d, physics, constraints=(), loads=(), fixed=(),
                 params=(), vshape=None, axisymmetric=None,
                 rayleigh=None, dampers=(), axis=None, plane="strain"):
        name = type(self).__name__
        if axisymmetric and not d.axisymmetric:
            if d.ndime != 2:
                raise ValueError(f"{name}: axisymmetric needs a 2D domain "
                                 "(r, z)")
            if d._mkind is not None:
                raise ValueError(f"{name}: axisymmetric on a domain with a "
                                 f"{d._mkind} (the measure is 2 pi r)")
            d = d.with_measure(axisymmetric=True)
        elif axisymmetric is not None and not axisymmetric and \
                d.axisymmetric:
            raise ValueError(f"{name}: axisymmetric=False on an "
                             "axisymmetric domain")
        axisym = d.axisymmetric
        solid = self._kind == "solid"
        oop = None
        if isinstance(plane, OutOfPlane) or (isinstance(plane, str) and
                                             plane == "generalized"):
            oop = plane if isinstance(plane, OutOfPlane) else OutOfPlane()
            plane = "generalized"
        elif not isinstance(plane, str) or plane not in ("strain",
                                                         "stress"):
            raise ValueError(f"{name}: plane {plane!r}, not 'strain', "
                             "'stress', 'generalized' or an OutOfPlane")
        if axis is not None and not (axisym and solid):
            raise ValueError(f"{name}: axis= is for axisymmetric solids "
                             "(u_r = 0 on the axis)")
        if isinstance(physics, dict):
            if not physics:
                raise TypeError(f"{name}: an empty dict of element groups")
            items = list(physics.items())
        elif isinstance(physics, (_M.Law, _M.Material, _M.of)):
            items = [(None, physics)]
        elif self._kernels:
            items = None                        # a kernel
        else:
            raise TypeError(f"{name}: a law, a Material or a dict element "
                            f"group -> those, got {type(physics).__name__}")
        if plane != "strain" and not (solid and d.ndime == 2 and
                                      not axisym and items is not None):
            raise ValueError(f"{name}: plane={plane!r} is for solid laws "
                             "on a 2D domain, not axisymmetric")
        if oop is not None:
            if d._mkind not in (None, "thickness") or \
                    np.ndim(d.thickness) != 0:
                form = "values per element" if d._mform == "element" \
                    else "node values"
                raise ValueError(f"{name}: generalized plane strain needs "
                                 "a constant thickness (or none), not "
                                 f"{d._mkind} {form}")
            if oop.origin is None:
                oop = oop.replace(origin=d.centroid)
        if items is not None:
            laws = {key: self._law_of(key, m) for key, m in items}
            groups = _make_groups(d, laws) if items[0][0] is not None \
                else [(None, d, np.arange(d.nelem), laws[None])]
            subs = [m if isinstance(m, _M.Material) else None
                    for _, m in items]
            subs = [None if m is None else _restrict(m, d, dg, ids)
                    for m, (_, dg, ids, _) in zip(subs, groups)]
        else:
            groups, subs = None, None
        material = groups is not None
        if vshape is None:
            if not material:
                raise ValueError(f"{name} with a kernel needs vshape (the "
                                 "value shape of the unknown)")
            vshape = (d.ndime,) if solid else ()
        vshape = tuple(vshape)
        gl = groups or [(None, d, np.arange(d.nelem), None)]
        densities = self._coefficient(self._inertia, "density", gl, subs)
        maybe = [None if not material else
                 isinstance(m, _M.of) or getattr(m, "stores", False)
                 for *_, m in gl]
        capacities = self._coefficient(self._capacity, "capacity", gl,
                                       subs, maybe)
        if rayleigh is not None:
            if not solid:
                raise ValueError(f"{name}: Rayleigh damping is for solids")
            rayleigh = tuple(rayleigh)
            if _nonzero(rayleigh[0]) and densities is None:
                raise ValueError(f"{name}: Rayleigh damping alpha M needs "
                                 "the density")
        plain, bterms, dampers, accels = [], [], list(dampers), []
        for ld in loads:
            if isinstance(ld, Load):
                plain.append(ld)
            elif isinstance(ld, _BOUNDARY):
                bterms.append(ld)
            elif isinstance(ld, Dashpot):
                dampers.append(ld)
            elif isinstance(ld, Acceleration):
                accels.append(ld)
            else:
                raise TypeError(f"{name}: loads are Load, Convection, "
                                f"Radiation, Springs, Dashpot, Acceleration "
                                f"or Gravity objects, got "
                                f"{type(ld).__name__}")
        for ac in accels:
            kind = type(ac).__name__
            if not solid or vshape != (d.ndime,):
                raise ValueError(f"{name}: {kind} is a body force of a "
                                 "solid (a vector field)")
            if densities is None:
                raise ValueError(f"{name}: {kind} needs the density (the "
                                 "materials' rho)")
            if not isinstance(ac.a, (_M.of, Field)) and \
                    np.shape(ac.a) != (d.ndime,) and \
                    not (isinstance(ac, Gravity) and np.ndim(ac.a) == 0):
                raise ValueError(f"{name}: {kind}: a vector of "
                                 f"{d.ndime} components, a Field or an "
                                 f"`of`, got shape {np.shape(ac.a)}")
            srcs = set(_M._sources(ac.a)).union(
                *(_M._sources(f) for fs in densities for f in fs or ()))
            if srcs - {"x", "t"}:
                raise ValueError(f"{name}: {kind}: the density and the "
                                 "acceleration of the position and the time "
                                 f"only (not yet of fields: {sorted(srcs)})")
        scalar = vshape == ()
        for b in bterms + dampers:
            vector = isinstance(b, (Springs, Dashpot))
            if vector and vshape != (d.ndime,) or not vector and not scalar:
                raise ValueError(f"{name}: {type(b).__name__} needs a "
                                 f"{'vector' if vector else 'scalar'} field "
                                 f"(the unknown has value shape {vshape})")
        constraints = list(constraints)
        axis = _axis_constraint(d, axis) if axisym and solid else None
        if axis is not None:            # last: checked against the others
            constraints.append(axis)
        self.domain = d
        self.gdomains = tuple(dg for _, dg, _, _ in gl)
        # the laws as given per group (laws or `of`), the substances, the
        # coupling effects per group, the coupling inputs (source name ->
        # value on d); 'materials': the laws the kernels use (bound to the
        # inputs where needed: _bind)
        self.specs = tuple(m for *_, m in groups) if material else None
        self.substances = tuple(subs) if material else None
        self.effects = tuple(() for _ in gl)
        self.inputs = {}
        self.densities = densities
        self.capacities = capacities
        n = len(gl)
        for (key, dg, _, _), rho, cap in zip(gl, densities or (None,) * n,
                                             capacities or (None,) * n):
            grp = "" if key is None else f" of group {key!r}"
            if rho is not None:         # (warnings: the fallbacks)
                _rule_of(dg, list(rho) + [ac.a for ac in accels],
                         f"{name}: the mass and the body forces{grp}")
            if cap is not None:
                _rule_of(dg, cap, f"{name}: the capacity{grp}")
        self.params = tuple(params)
        lw = tuple(_load_where(d, ld.where, ld.f) for ld in plain)
        self.load_where = tuple(w for _, w in lw)       # (of F)
        self.load_fwhere = tuple(fw for fw, _ in lw)    # (of f)
        self.load_f = tuple(ld.f for ld in plain)
        self.load_F = tuple(ld.F for ld in plain)
        self.accel_a = tuple(_downwards(ac.a, d.ndime) if
                             isinstance(ac, Gravity) else ac.a
                             for ac in accels)
        # the terms without derivatives on the rules exact for them
        self.damp_where = tuple(
            _rule_of(_where(d, dp.where), (dp.normal, dp.tangential),
                     f"{name}: {dp!r}") for dp in dampers)
        self.damp_n = tuple(_on(w, dp.normal)
                            for w, dp in zip(self.damp_where, dampers))
        self.damp_t = tuple(_on(w, dp.tangential)
                            for w, dp in zip(self.damp_where, dampers))
        bw = tuple(_rule_of(_where(d, b.where), [
            f for fs in b.coefs() + ((b.load() or ((),))[0],) for f in fs],
            f"{name}: {b!r}") for b in bterms)
        self.bterm_where = bw
        # coefficients and load values: tuples of factors (numbers,
        # fields, `of`), multiplied when evaluated (_product)
        self.bterm_coefs = tuple(
            tuple(tuple(_on(w, f) for f in fs) for fs in b.coefs())
            for w, b in zip(bw, bterms))
        bl = [(i, b.load()) for i, b in enumerate(bterms)]
        bl = [(i, lv) for i, lv in bl if lv is not None]
        self.bterm_f = tuple(tuple(_on(bw[i], f) for f in lv[0])
                             for i, lv in bl)
        self._s = _Static(
            physics=physics, material=material, kernel=None if material
            else physics, keys=tuple(k for k, *_ in gl),
            ids=tuple(ids for _, _, ids, _ in gl), axisym=axisym,
            constraints=tuple(constraints), axis=axis,
            fixed=np.asarray(fixed, dtype=np.intp), vshape=vshape,
            amplitudes=tuple(amplitude(ld.amplitude) for ld in plain)
            + tuple(lv[1] for _, lv in bl)
            + tuple(amplitude(ac.amplitude) for ac in accels),
            bload=tuple(i for i, _ in bl), accels=tuple(accels),
            loads=tuple(plain), bterms=tuple(bterms),
            bkinds=tuple(b.kind for b in bterms), dampers=tuple(dampers),
            kind=self._kind, name=self._name, plane=plane,
            rayleigh=None if rayleigh is None else
            tuple(_nonzero(c) for c in rayleigh))
        # the coefficients are data (traced: differentiable, a new value
        # does not recompile); the structure keeps which terms there are
        self.rayleigh_coefs = rayleigh
        # generalized plane strain: the out-of-plane strain (data: newton's
        # global unknowns, the given values), also in each bound law
        self.out_of_plane = oop
        self._post_init()

    def _post_init(self):
        """The kernels' laws (bound where coupling inputs are needed)."""
        self.materials = self._bind() if self.material else None
        if (self.plane_stress or self.generalized) and any(
                _dashpot(m) is not None for m in self.materials or ()):
            what = "plane stress" if self.plane_stress else \
                "generalized plane strain"
            raise ValueError(f"{type(self).__name__}: Kelvin-Voigt "
                             f"dashpots in {what} (their stress has a zz "
                             "part): not yet")
        caps = self.capacities
        if self.materials is not None and caps is not None:
            for key, m, c in zip(self._s.keys, self.materials, caps):
                if c is None and not _M._kind(m) == "solid" and \
                        not m.replaces:
                    raise ValueError(
                        f"{type(self).__name__}: "
                        f"{' * '.join(self._capacity)} (capacity) missing "
                        f"in group {key!r} (given in the others; or a "
                        "storage law)")

    @property
    def _storing(self):
        """For each element group, whether its law is a storage law.

        The content of a storage law replaces the capacity in its group
        (see :class:`~fempy.materials.Diffusive`). Empty for solids and
        kernels.
        """
        if not self.material or self._s.kind == "solid":
            return ()
        self._check_bound("_storing")
        return tuple(bool(m.stores) for m in self.materials)

    def storage(self, u, state):
        """
        Compute the stored quantity of the storage laws and its tangent.

        Parameters
        ----------
        u : nField
            Unknown.
        state : tuple or dict
            Material state before the step.

        Returns
        -------
        tuple or None
            Pair ``(m, K)``. Here ``m`` is the vector of ``int m v dV`` over
            the groups of storage laws, in the numbering of the nodes of the
            domain, and ``K`` is its tangent. If no group has a storage law,
            None is returned.
        """
        if not any(self._storing):
            return None
        state = self._groups(state)
        r = K = None
        for dg, m, st, s in zip(self.gdomains, self.materials, state,
                                self._storing):
            if s:
                rg, Kg = _M.storage(dg, m, nField(dg, u.data), st,
                                    axisym=self._s.axisym)
                r = rg.data if r is None else r + rg.data
                K = Kg if K is None else K + Kg
        return r, K

    def _law_of(self, key, m):
        """The law of this physics in m (a law or a Material), checked."""
        name = type(self).__name__
        grp = "" if key is None else f" of group {key!r}"
        law = m.get(self._slot) if isinstance(m, _M.Material) else m
        if isinstance(m, _M.Material) and law is None:
            raise ValueError(f"{name}: the material{grp} has no "
                             f"{self._slot}= law")
        if not isinstance(law, (_M.Law, _M.of)):
            raise TypeError(f"{name}: a dict of element group -> law or "
                            f"Material (fempy.materials), got "
                            f"{type(m).__name__}{grp}")
        if isinstance(law, _M.of):
            return law                  # (its kind: checked when bound)
        if _M._kind(law) != self._kind:
            want = ("a solid law (Elastic, Plastic, ...)" if
                    self._kind == "solid" else
                    "a diffusion law (Fourier, Darcy, Fick)")
            hint = ("; diffusion laws: Heat, Flow, Diffusion"
                    if self._kind == "solid" else "; solid laws: Mechanics")
            raise TypeError(f"{name}: {want} expected{grp}, got "
                            f"{type(law).__name__}{hint}")
        return law

    def _coefficient(self, names, what, gl, subs, optional=None):
        """Per group coefficients as tuples of factors (multiplied when
        evaluated: _product): the materials' parameters 'names' (None:
        none). 'optional': per group, it may lack them (None there; a
        storage law, checked when bound)."""
        name = type(self).__name__
        mats = None
        if names and subs and any(m is not None for m in subs):
            vals = []
            for m in subs:
                got = None if m is None else [m.get(n) for n in names]
                vals.append(None if got is None or any(g is None for g in got)
                            else tuple(got))
            if any(v is not None for v in vals):
                for (key, *_), v, opt in zip(gl, vals,
                                             optional or [None] * len(gl)):
                    if v is None and not opt:
                        raise ValueError(
                            f"{name}: {' * '.join(names)} ({what}) missing "
                            f"in group {key!r} (given in the others)")
                mats = tuple(vals)
        return mats

    # ### Structure
    @property
    def material(self):
        """Whether the physics are laws of materials, not a kernel."""
        return self._s.material

    @property
    def physics(self):
        """Physics as given.

        It is a law, a Material, an ``of``, a dict of them by element group,
        or a kernel.
        """
        return self._s.physics

    @property
    def axisymmetric(self):
        """Whether the body is axisymmetric."""
        return self._s.axisym

    @property
    def plane_stress(self):
        """Whether a solid is in plane stress (``plane="stress"``)."""
        return getattr(self._s, "plane", "strain") == "stress"

    @property
    def generalized(self):
        """Whether a solid is in generalized plane strain.

        This is the case if its ``plane`` is an :class:`OutOfPlane` or
        "generalized".
        """
        return getattr(self, "out_of_plane", None) is not None

    def with_out_of_plane(self, oop):
        """
        Return the model with another OutOfPlane.

        Parameters
        ----------
        oop : OutOfPlane
            Out-of-plane values of generalized plane strain, for example with
            other given values. They replace those of the model, also in its
            bound laws.

        Returns
        -------
        Model
            Model with the new out-of-plane values.

        Raises
        ------
        ValueError
            If the model is not in generalized plane strain.
        """
        if not self.generalized:
            raise ValueError(f"{type(self).__name__}: not in generalized "
                             "plane strain")
        return jax.tree_util.tree_map(
            lambda n: oop if isinstance(n, OutOfPlane) else n, self,
            is_leaf=lambda n: isinstance(n, OutOfPlane))

    def _out_of_plane_rows(self, u, state):
        """
        Generalized plane strain: (R, scale, resultant) of the global
        unknowns z = (e0, kx, ky). The resultants of sigma_zz over the
        section, (N, Mx, My) = int sigma_zz (1, x - x0, y - y0) dA; R =
        t (resultants - the given ones) (t the thickness: the virtual work
        of the slice, a symmetric bordered system), its force scale.
        """
        o = self.out_of_plane
        res = sc = jnp.zeros(3)
        for dg, m, st in zip(self.gdomains, self.materials, state):
            sig = _M.stress(dg, m, nField(dg, u.data), st).data[..., 2, 2]
            w = o._weights(dg.xg.data)
            dv = dg._gvol
            res = res + jnp.einsum("eg,egi->i", sig * dv, w)
            sc = sc + jnp.einsum("eg,egi->i", jnp.abs(sig) * dv,
                                 jnp.abs(w))
        t = self.domain.thickness
        t = 1.0 if t is None else t
        load = t * o._load()
        return res - load, sc + jnp.abs(load), res / t

    def with_constraints(self, constraints):
        """
        Return the model with constraints added to its own.

        This method serves for conditions that are built from the model
        itself, such as ``Generalized(d.boundary, E, C=model, ell=ell)`` (see
        :class:`~fempy.constraints.Generalized`).

        Parameters
        ----------
        constraints : sequence
            Constraints, of the same kinds as the ``constraints`` of the model.

        Returns
        -------
        Model
            Model with all the constraints.
        """
        kw = {k: v for k, v in self._s.__dict__.items() if k != "_key"}
        cons = list(self._s.constraints)
        axis = [cons.pop()] if self._s.axis is not None else []
        kw["constraints"] = tuple(cons + list(constraints) + axis)
        return self.replace(_s=_Static(**kw))

    @property
    def constraints(self):
        """Constraints, including the condition on the axis of an
        axisymmetric solid."""
        return list(self._s.constraints)

    @property
    def fixed(self):
        """Degrees of freedom kept at their values in ``u``."""
        return self._s.fixed

    @property
    def axis(self):
        """Condition ``u_r = 0`` on the axis of an axisymmetric solid.

        It is a :class:`~fempy.constraints.Dirichlet` added by the model. It
        is None if the model adds none, as for other models or with
        ``axis=False``.
        """
        return self._s.axis

    @property
    def loads(self):
        """Loads, boundary terms and body forces.

        Dashpots given among the loads are included in :attr:`dampers`.
        """
        return list(self._s.loads) + list(self._s.bterms) + \
            list(self._s.accels)

    @property
    def kind(self):
        """Kind of the laws, either "solid" or "diffusion"."""
        return self._s.kind

    @property
    def result_names(self):
        """Names of the results of the physics.

        For solids, they are "stress", "viscous_stress", "strain",
        "strain_rate", "mises" and "moduli". For diffusion, they are "flux",
        "gradient", "content" and "moduli" (see :meth:`field`).
        """
        if self._s.kind == "solid":
            return ("stress", "viscous_stress", "strain", "strain_rate",
                    "mises", "moduli")
        return ("flux", "gradient", "content", "moduli")

    @property
    def dampers(self):
        """Dashpots, given among the dampers or the loads."""
        return list(self._s.dampers)

    @property
    def rayleigh(self):
        """Coefficients ``(alpha, beta)`` of Rayleigh damping, or None."""
        return self.rayleigh_coefs

    @property
    def vshape(self):
        """Value shape of the unknown at a node."""
        return self._s.vshape

    @property
    def groups(self):
        """Element groups.

        It is a list of tuples ``(key, domain, element ids, law)``. The key is
        None for one law on the whole domain. The law is None for a kernel.
        """
        mats = self.materials or (None,) * len(self.gdomains)
        return [(k, dg, ids, m) for k, dg, ids, m in zip(
            self._s.keys, self.gdomains, self._s.ids, mats)]

    def __repr__(self):
        p = self._s.physics
        what = (type(p).__name__ if not isinstance(p, dict) else "{" +
                ", ".join(f"{k}: {type(m).__name__}" for k, m in p.items())
                + "}")
        return f"{type(self).__name__}({what}, {self.domain})"

    def summary(self):
        """
        Describe the model as text.

        The text shows:

        - the physics, the name of the field, the domain and the number of
          degrees of freedom;
        - the laws of the element groups, such as
          ``Implex(Plastic(MohrCoulomb, ...))``, and the coupling terms bound
          to them;
        - the quadrature, that is, the rules of the elements and of their
          faces, and the rule of the terms without derivatives where it
          differs;
        - what the model reads of other fields;
        - the loads and constraints.

        Returns
        -------
        str
            Description of the model.

        See Also
        --------
        fempy.analysis.Analysis.summary : How the steps are solved.

        Examples
        --------
        The summary of the plate from the example of :class:`Model` is:

        >>> from fempy import Dirichlet, Load, Model, shapes
        >>> from fempy import materials as M
        >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
        >>> m = Model(d, M.Elastic(M.isotropic(200e3, 0.3)), plane="stress",
        ...           constraints=[Dirichlet("left", comps=0),
        ...                        Dirichlet("bottom", comps=1)],
        ...           loads=[Load("right", [100.0, 0.0])])
        >>> print(m.summary())
        Model 'u': Domain(quad4, nelem=8, ndime=2), 30 dofs, plane stress
          law: Elastic
          quadrature: degree 3 (4 points), faces degree 1 (1 point); Load('right'):
              degree 2 (2 points)
          loads: Load('right')
          constraints: Dirichlet('left', comps=0), Dirichlet('bottom', comps=1)
        """
        return _wrap(self._summary())

    def _summary(self):
        """The lines of summary (not wrapped)."""
        d = self.domain
        ndof = len(d.nodes) * int(np.prod(self.vshape, dtype=int))
        head = f"{type(self).__name__} {self.name!r}: {d}, {ndof} dofs"
        lines = [head + (", axisymmetric" if self.axisymmetric else "")
                 + (", plane stress" if self.plane_stress else "")
                 + (f", generalized plane strain {self.out_of_plane!r}"
                    if self.generalized else "")]
        if self.material:
            for key, dg, _, m in self.groups:
                where = "law" if key is None else \
                    f"group {key!r} ({dg.nelem} elements)"
                lines.append(f"  {where}: {_M._describe(m)}")
            terms = _counted(_M._describe(e) for g in self.effects or ()
                             for e in g)
            if terms:
                lines.append(f"  coupling terms: {terms}")
        else:
            p = self.physics
            name = getattr(p, "__name__", type(p).__name__)
            lines.append(f"  kernel: {name}")
        lines.append(f"  quadrature: {self._quadrature()}")
        if self.reads:
            lines.append(f"  reads: {', '.join(self.reads)}")
        for what, items in (("loads", self.loads),
                            ("constraints", self.constraints)):
            if items:
                lines.append(f"  {what}: {_counted(map(_short, items))}")
        return lines

    def _quadrature(self):
        """The rules of the summary: of the elements and of their faces,
        and of the terms without derivatives on another one (the exact
        one, see _exact), or on the elements' with the reason."""
        e = self.domain.etype
        text = _points(e)
        if e.btype is not None:
            text += f", faces {_points(e.btype)}"
        terms = {}

        def note(label, w, w0, factors):
            if w.etype is not w0.etype:
                rule = _points(w.etype)
            elif _exact(w0) is not w0:
                why = next(r for r in map(_at_points, factors) if r)
                rule = f"{_points(w.etype)}, of the elements (it reads " \
                       f"{why})"
            else:
                return
            terms.setdefault(rule, []).append(label)
        n = len(self.gdomains)
        if self.material:
            for key, dg, rho, cap, m in zip(
                    self._s.keys, self.gdomains, self.densities or (None,) * n,
                    self.capacities or (None,) * n, self.materials):
                grp = "" if key is None else f" of {key!r}"
                if rho is not None:
                    note(f"mass{grp}", self._mass_domain(dg, rho), dg, rho)
                if cap is not None and not m.replaces:
                    note(f"capacity{grp}", self._mass_domain(dg, cap), dg,
                         cap)
        d = self.domain
        for ld, fw, w in zip(self._s.loads, self.load_fwhere,
                             self.load_where):
            if ld.f is not None:
                note(repr(ld), fw, w, (ld.f,))
        for b, w in zip(self._s.dampers, self.damp_where):
            note(repr(b), w, _where(d, b.where), (b.normal, b.tangential))
        for b, w in zip(self._s.bterms, self.bterm_where):
            note(repr(b), w, _where(d, b.where), [
                f for fs in b.coefs() + ((b.load() or ((),))[0],)
                for f in fs])
        return "; ".join([text] + [f"{', '.join(dict.fromkeys(labels))}: "
                                   f"{rule}" for rule, labels in
                                   terms.items()])

    # ### Pure functions
    def zero(self):
        """Zero unknown, an nField of the value shape :attr:`vshape`."""
        return nField(self.domain, jnp.zeros(self.vshape))

    def initial_state(self, values=None):
        """
        Create the initial state of the materials.

        Parameters
        ----------
        values : dict, optional
            Values of state entries by name (see :meth:`state_names`), such as
            ``{"ice": 1.0}``. A value is a number, an array of the shape of the
            entry, or a field on the domain, which is taken at the Gauss
            points. It is given to every element group whose law has the
            entry. The other entries are zero. Some entries are computed by a
            law from the others at each step, such as the damage of
            :class:`~fempy.materials.Damage`. They are set through those
            others (here ``kappa``).

        Returns
        -------
        tuple
            One entry per element group. Each entry is a tuple of gFields,
            which are the internal variables of the law. It is empty for laws
            without them. For a kernel, the tuple is empty.

        Raises
        ------
        TypeError
            If ``values`` is not a dict.
        KeyError
            If no law has an entry of ``values``.
        ValueError
            If a value does not fit the shape of its entry, or a field is not
            on the domain of the model.
        """
        if values is not None and not isinstance(values, dict):
            raise TypeError(f"{type(self).__name__}.initial_state: a dict "
                            f"of values by entry name, got "
                            f"{type(values).__name__}")
        values = dict(values or {})
        if not self.material:
            if values:
                raise KeyError(f"{type(self).__name__}: no material "
                               f"state; got {sorted(values)}")
            return ()
        self._check_bound("initial_state")
        states = [_M.initial_state(dg, m)
                  for dg, m in zip(self.gdomains, self.materials)]
        known = {n for m in self.materials for n in m.state_names}
        bad = sorted(set(values) - known)
        if bad:
            raise KeyError(f"{type(self).__name__}: no state entries "
                           f"{bad} (the laws have {sorted(known)})")
        for name, value in values.items():
            for g, (dg, ids, m) in enumerate(zip(
                    self.gdomains, self._s.ids, self.materials)):
                if name not in m.state_names:
                    continue
                i = list(m.state_names).index(name)
                zero = states[g][i]
                states[g] = states[g][:i] + (zero.replace(
                    data=self._state_value(name, value, zero.data.shape,
                                           ids)),) + states[g][i + 1:]
        return tuple(states)

    def _state_value(self, name, value, shape, ids):
        """An initial state entry of one group as an array of 'shape'
        (elements, Gauss points, the entry's shape) from a number, an
        array of the entry's shape or a field on the domain."""
        if isinstance(value, Field):
            d = self.domain
            if value.domain._topo is not d._topo:
                raise ValueError(f"initial state {name!r}: a field on "
                                 "another domain than the model's")
            value = value.ongauss.data
            if len(self.gdomains) > 1:
                value = value[ids]
        value = jnp.asarray(value, dtype=jnp.result_type(float))
        try:
            return jnp.broadcast_to(value, shape)
        except ValueError:
            raise ValueError(
                f"initial state {name!r}: a value of the shape "
                f"{value.shape}; the entry has the shape {shape[2:]} at "
                f"each of the {shape[0]} x {shape[1]} Gauss points") \
                from None

    def _groups(self, state):
        """The material state per element group (the form of
        initial_state and update) from that form or from the one of
        Analysis.state: the entries of the law (one group) or a dict
        group -> entries."""
        if not self.material or state is None:
            return state
        keys = self._s.keys
        if isinstance(state, dict):
            if set(state) != set(keys):
                raise ValueError(
                    f"{type(self).__name__}: the state of the groups "
                    f"{sorted(map(str, state))}, not of "
                    f"{sorted(map(str, keys))}")
            return tuple(tuple(state[k]) for k in keys)
        state = tuple(state)
        if keys[0] is None and all(isinstance(s, Field) for s in state):
            return (state,)             # (the entries of the one law)
        return state

    def at_dt(self, dt):
        """
        Return the model for a time step.

        The laws that depend on the length of the step, such as
        :class:`~fempy.materials.Viscoelastic`, are set to it.

        Parameters
        ----------
        dt : float
            Length of the step. For ``dt <= 0``, the model itself is returned.

        Returns
        -------
        Model
            Model for the step.
        """
        if not self.material or not dt > 0:
            return self

        self._check_bound("at_dt")

        def at(m):
            if isinstance(m, _M._Bound):
                base = _M._at_dt(m.base, dt) if isinstance(m.base, _M.Law) \
                    else m.base
                return m.replace(base=base, dt=dt)
            return _M._at_dt(m, dt)
        return self.replace(materials=tuple(at(m) for m in self.materials))

    def system(self, u, state, f):
        """
        Compute the residual and the tangent of the system.

        Parameters
        ----------
        u : nField
            Unknown.
        state : tuple or dict
            Material state before the step.
        f : nField or array
            External forces.

        Returns
        -------
        tuple
            Pair ``(r, K)``. Here ``r`` is the residual ``f_int(u) - f``, an
            nField, and ``K`` is the tangent matrix.
        """
        return self._assemble(u, state, f, False)

    def _scaled_system(self, u, state, f):
        """
        The residual and the tangent of the system, with the force scale.

        Parameters
        ----------
        u, state, f
            As for :meth:`system`.

        Returns
        -------
        tuple
            ``(r, K, a)``: those of :meth:`system` and the force scale of
            ``r`` at each degree of freedom, the sum of the absolute
            contributions of all the terms (the element vectors of the
            laws or the kernel and of the boundary terms, the loads).
            The convergence test of newton is relative to it.
        """
        return self._assemble(u, state, f, True)

    def _assemble(self, u, state, f, scale):
        f = f.data if isinstance(f, Field) else f
        ax = self._s.axisym
        a = None

        def add(out):
            nonlocal a
            if not scale:
                return out.data
            a = out[1] if a is None else a + out[1]
            return out[0].data
        if not self.material:
            d = self.domain             # (its measure)
            ud = nField(d, u.data)
            r = add(_residual(d, self._s.kernel, ud, *self.params,
                              magnitude=scale))
            K = _tangent(d, self._s.kernel, ud, *self.params)
        else:
            self._check_bound("system")
            state = self._groups(state)
            r = K = None
            for dg, mat, st in zip(self.gdomains, self.materials, state):
                ug = nField(dg, u.data)
                rg = add(_M.residual(dg, mat, ug, st, axisym=ax,
                                     magnitude=scale))
                Kg = _M.tangent(dg, mat, ug, st, axisym=ax)
                r = rg if r is None else r + rg
                K = Kg if K is None else K + Kg
        for kind, w, c in zip(self._s.bkinds, self.bterm_where,
                              self.bterm_coefs):
            c = tuple(self._product(fs, w) for fs in c)
            kern, prm = _boundary_args(kind, w, c)
            uw = nField(w, u.data)
            r = r + add(_residual(w, kern, uw, *prm, magnitude=scale))
            K = K + _tangent(w, kern, uw, *prm)
        if not scale:
            return u._new(r - f), K
        return u._new(r - f), K, a + jnp.abs(f)

    def residual(self, u, state, t=0.0):
        """
        Compute the residual at a time.

        Parameters
        ----------
        u : nField
            Unknown.
        state : tuple or dict
            Material state before the step.
        t : float, default 0.0
            Time of the external loads.

        Returns
        -------
        nField
            Residual ``f_int(u) - f_ext(t)``. At a solution, it is zero at the
            free degrees of freedom. At the fixed ones, it equals the support
            forces.
        """
        return self.system(u, state, self.external(t))[0]

    def _cross_tangent(self, u, state, name, t=0.0):
        """
        The coupling block of the residual with another field.

        The block is the derivative ``d r / d w`` of the residual with
        respect to the field ``w`` of another physics: through the laws
        that read it (its values, gradients or strains, see
        :class:`~fempy.materials.Input`; the state entries of other
        physics are not differentiated) and through the loads whose
        ``of`` reads it (minus ``d f / d w``). Monolithic coupling
        (``Coupled(..., scheme="monolithic")``) assembles it.

        Parameters
        ----------
        u : nField
            The unknown.
        state : tuple or dict
            The material state before the step.
        name : str
            The name of the other field, e.g. "T".
        t : float, default 0.0
            The time of the loads.

        Returns
        -------
        Matrix or None
            The block, of the size of ``u`` by that of ``w``; None if
            nothing reads the field.
        """
        self._check_bound("_cross_tangent")
        ax, K = self._s.axisym, None
        state = self._groups(state)
        if self.material:
            for dg, mat, st in zip(self.gdomains, self.materials, state):
                Kg = _M.cross_tangent(dg, mat, nField(dg, u.data), name,
                                      st, ax)
                K = _add(K, Kg)
        return _add(K, self._cross_loads(u, name, t))

    def _cross_content(self, u, state, name):
        """
        The coupling block of the content with another field.

        The block is the derivative ``d m / d w`` of the stored quantity
        ``m`` of a diffusion physics with respect to the field ``w`` of
        another physics, through the content terms that read it (e.g.
        :class:`~fempy.coupling.BiotStorage`,
        :class:`~fempy.coupling.Content`). The rate coefficient of the
        integrator multiplies it.

        Parameters
        ----------
        u : nField
            The unknown.
        state : tuple or dict
            The material state before the step.
        name : str
            The name of the other field.

        Returns
        -------
        Matrix or None
            The block; None if no content reads the field.
        """
        self._check_bound("_cross_content")
        K, state = None, self._groups(state)
        if self.material:
            for dg, mat, st in zip(self.gdomains, self.materials, state):
                K = _add(K, _M.cross_content(dg, mat, nField(dg, u.data),
                                             name, st, self._s.axisym))
        return K

    def _cross_loads(self, u, name, t):
        """- d f_ext / d field of the loads whose `of` read it."""
        terms = [(w, (f,), "f", i) for i, (w, f) in enumerate(
            zip(self.load_fwhere, self.load_f))]
        terms += [(w, (F,), "F", i) for i, (w, F) in enumerate(
            zip(self.load_where, self.load_F))]
        n = len(self.load_where)
        terms += [(self.bterm_where[b], fs, "f", n + j) for j, (b, fs) in
                  enumerate(zip(self._s.bload, self.bterm_f))]
        K = None
        for w, factors, kind, i in terms:
            srcs = {s for f in factors for s in _M._sources(f)}
            if not any(s.partition(".")[0] == name or s == name
                       for s in srcs):
                continue
            inputs = {s: 0.0 if s == "x" else self.inputs.get("t", 0.0)
                      if s == "t" else self._input(s, self.domain, w)
                      for s in srcs}
            expr = _Expr(factors, inputs, kind)
            leaves, treedef = _M._leaves(expr)
            wrt = tuple(k for k, a in enumerate(leaves)
                        if isinstance(a, _M.Input) and a.source == name)
            if not wrt:
                continue
            Kl = _cross(w, _expr_kernel(treedef),
                        nField(w, u.data), *leaves, wrt=wrt)
            K = _add(K, Kl * (-self._s.amplitudes[i](t)))
        return K

    def load_vectors(self):
        """
        Compute the vectors of the loads, without their amplitudes.

        Returns
        -------
        tuple of array
            One vector for each load with an amplitude, in the numbering of the
            nodes of the domain. The loads include the load parts of the
            boundary terms (such as ``h T_inf`` of :class:`Convection`) and the
            body forces. The external load at a time is the sum of these
            vectors, each multiplied by its amplitude at that time (see
            :meth:`external`).
        """
        self._check_bound("load_vectors")
        return tuple(_loads(fw, w, self._eval(f, fw), self._eval(F, w)).data
                     for fw, w, f, F in zip(self.load_fwhere, self.load_where,
                                            self.load_f, self.load_F)) + tuple(
            _load_vector(self.bterm_where[i],
                         self._product(fs, self.bterm_where[i]), None).data
            for i, fs in zip(self._s.bload, self.bterm_f)) + tuple(
            self._body_force(ac.sign, a)
            for ac, a in zip(self._s.accels, self.accel_a))

    def _body_force(self, sign, a):
        """The load vector of the body force sign rho a (array, root
        numbering), summed over the element groups."""
        from fempy.fields import gField
        out = None
        for dg, ids, rho in zip(self.gdomains, self._s.ids,
                                self.densities):
            g0, dg = dg, self._mass_domain(dg, list(rho) + [a])
            shape = (dg.nelem, dg.ngauss)
            r = self._product(rho, dg, ids)
            r = r.ongauss.data if isinstance(r, Field) else \
                jnp.broadcast_to(jnp.asarray(r, float), shape)
            if isinstance(a, nField):
                av = nField(dg, a.data).ongauss.data
            elif isinstance(a, Field):
                av = _on(dg, _restrict(a, self.domain, g0, ids)).ongauss.data
            elif isinstance(a, _M.of):
                av = self._eval(a, dg, ids).data
            else:
                av = jnp.broadcast_to(jnp.asarray(a, float),
                                      shape + (dg.ndime,))
            f = gField(dg, sign * r[..., None] * av)
            v = _load_vector(dg, f, None).data
            out = v if out is None else out + v
        return out

    def external(self, t=0.0, vectors=None):
        """
        Compute the external load vector at a time.

        Parameters
        ----------
        t : float, default 0.0
            Time.
        vectors : tuple, optional
            Vectors of :meth:`load_vectors`, if they are kept. By default, they
            are computed.

        Returns
        -------
        nField
            Nodal forces of the loads.
        """
        vectors = self.load_vectors() if vectors is None else vectors
        shape = (self.domain.nnode,) + self.vshape
        if any(isinstance(v, jax.core.Tracer) for v in vectors):
            f = jnp.zeros(shape)
            for a, v in zip(self._s.amplitudes, vectors):
                f = f + a(t) * v
        else:                           # (on the host: no eager jax ops)
            f = np.zeros(shape)
            for a, v in zip(self._s.amplitudes, vectors):
                f += a(t) * np.asarray(v)
        return nField(self.domain, f)

    def load_table(self, times, vectors=None):
        """
        Compute the amplitudes of the loads at several times, and their
        vectors.

        Parameters
        ----------
        times : sequence of float
            Times.
        vectors : tuple, optional
            Vectors of :meth:`load_vectors`, if they are kept.

        Returns
        -------
        tuple
            Pair ``(A, W)``. Here ``A`` holds the amplitudes of the ``k`` loads
            at the ``n`` times, with the shape ``(n, k)``. ``W`` holds their
            vectors stacked, with the shape ``(k, nnode, *vshape)``. The
            external load at ``times[j]`` is the sum of ``A[j, i] W[i]`` over
            the loads, as in :meth:`externals`. Both are NumPy arrays, unless
            they are traced.

        Raises
        ------
        ValueError
            If the number of vectors differs from the number of amplitudes.
        """
        vectors = self.load_vectors() if vectors is None else vectors
        amps = [[a(t) for t in times] for a in self._s.amplitudes]
        if len(amps) != len(vectors):
            raise ValueError(f"load_table: {len(amps)} amplitudes, "
                             f"{len(vectors)} load vectors")
        n, shape = len(times), (self.domain.nnode,) + self.vshape
        if any(isinstance(x, jax.core.Tracer)
               for x in list(vectors) + [y for a in amps for y in a]):
            A = jnp.stack([jnp.stack([jnp.asarray(x, dtype=float)
                                      for x in a]) for a in amps],
                          axis=1) if amps else jnp.zeros((n, 0))
            W = jnp.stack([jnp.asarray(v, dtype=float) for v in vectors]) \
                if vectors else jnp.zeros((0,) + shape)
        else:
            A = np.asarray(amps, dtype=float).reshape(len(amps), n).T
            W = np.stack([np.asarray(v, dtype=float) for v in vectors]) \
                if vectors else np.zeros((0,) + shape)
        return A, W

    def externals(self, times, vectors=None):
        """
        Compute the external load vectors at several times.

        Parameters
        ----------
        times : sequence of float
            Times.
        vectors : tuple, optional
            Vectors of :meth:`load_vectors`, if they are kept.

        Returns
        -------
        array
            Data of :meth:`external` at each time, stacked, with the shape
            ``(n, nnode, *vshape)``. The amplitudes are evaluated on the host.
            The result is a NumPy array, unless it is traced.
        """
        vectors = self.load_vectors() if vectors is None else vectors
        shape = (len(times), self.domain.nnode) + self.vshape
        amps = [[a(t) for t in times] for a in self._s.amplitudes]
        if any(isinstance(x, jax.core.Tracer)
               for x in list(vectors) + [y for a in amps for y in a]):
            f = jnp.zeros(shape)
            for a, v in zip(amps, vectors):
                a = jnp.stack([jnp.asarray(x, dtype=float) for x in a])
                f = f + a.reshape((-1,) + (1,) * (len(shape) - 1)) * v
        else:
            f = np.zeros(shape)
            for a, v in zip(amps, vectors):
                a = np.asarray(a, dtype=float)
                f += a.reshape((-1,) + (1,) * (len(shape) - 1)) * \
                    np.asarray(v)
        return f

    def mass(self):
        """
        Compute the consistent mass matrix.

        Returns
        -------
        Matrix or None
            Mass matrix of the density ``rho`` of the materials. If the model
            has no density, None is returned.

        Notes
        -----
        The matrix is integrated on the rule that is exact for it. For
        elements of order :math:`p`, the rule is of degree :math:`2 p`, more
        for an axisymmetric body or a measure given at the nodes (see the Notes
        of :class:`Model`). Thus, the matrix is the consistent one also
        for lines, triangles and tetrahedra, whose own rules are lower.
        """
        if self.densities is None:
            return None
        z = self.zero()
        self._check_bound("mass")
        Mm = None
        for dg, ids, rho in zip(self.gdomains, self._s.ids, self.densities):
            dg = self._mass_domain(dg, rho)
            Mg = _jtangent(dg, _mass_kernel(), nField(dg, z.data),
                           self._product(rho, dg, ids))
            Mm = Mg if Mm is None else Mm + Mg
        return Mm

    def damping(self, state=None, mass=None):
        """
        Compute the damping matrix, the coefficient of ``du/dt``.

        The matrix is the sum of:

        - the capacity, such as the heat capacity or the storage coefficient,
          except in groups of storage laws, whose content replaces it;
        - the Rayleigh damping ``alpha M + beta K0``;
        - the Kelvin-Voigt dashpots of the materials;
        - the dashpots on the boundary.

        Parameters
        ----------
        state : tuple or dict, optional
            Material state of the initial tangent ``K0``, which is taken at
            ``u = 0``. Default is the initial state.
        mass : Matrix, optional
            Mass matrix ``M``, if it is already computed.

        Returns
        -------
        Matrix or None
            Damping matrix. If the model has no damping, None is returned.
        """
        ax, z = self._s.axisym, self.zero()
        terms = []
        self._check_bound("damping")
        for dg, ids, cap, m in zip(self.gdomains, self._s.ids,
                                   self.capacities or (),
                                   self.materials or (None,) * 99):
            if cap is None or m is not None and getattr(m, "replaces",
                                                        False):
                continue                # (a storage law: its content)
            dg = self._mass_domain(dg, cap)
            terms.append(_jtangent(dg, _mass_kernel(), nField(dg, z.data),
                                   self._product(cap, dg, ids)))
        if self.rayleigh is not None:
            alpha, beta = self.rayleigh
            has_alpha, has_beta = self._s.rayleigh
            if has_alpha:
                terms.append(alpha * (self.mass() if mass is None
                                      else mass))
            if has_beta:
                st = self.initial_state() if state is None else \
                    self._groups(state)
                terms.append(beta * jax.jit(_system)(z, self, st, z)[1])
        for dg, m in zip(self.gdomains, self.materials or ()):
            D = _dashpot(m)
            if D is not None:
                terms.append(_jkv(dg, D, nField(dg, z.data), ax))
        for w, cn, ct in zip(self.damp_where, self.damp_n, self.damp_t):
            terms.append(_dashpot_matrix(w, z, cn, ct))
        C = None
        for c in terms:
            C = c if C is None else C + c
        return C

    @property
    def _damped(self):
        """damping() is not None, from the structure (nothing
        assembled): a capacity (not of a storage law), a Rayleigh term,
        a Kelvin-Voigt dashpot or a boundary damper."""
        for cap, m in zip(self.capacities or (),
                          self.materials or (None,) * 99):
            if cap is not None and not (m is not None and getattr(
                    m, "replaces", False)):
                return True
        if self.rayleigh is not None and any(self._s.rayleigh):
            return True
        if any(_dashpot(m) is not None for m in self.materials or ()):
            return True
        return len(self.damp_where) > 0

    def _set_time(self, t):
        """
        Set the amplitudes of the Dirichlet constraints to a time.

        The constraints are those of newton, which reads their values;
        :meth:`solve` and an analysis set them.

        Parameters
        ----------
        t : float
            The time.
        """
        for c in self._s.constraints:
            if isinstance(c, Dirichlet):
                c.factor = amplitude(c.amplitude)(t)

    def _check(self, u):
        """
        Check the prescribed values at a value of the unknown.

        In an axisymmetric solid no value other than ``u_r = 0`` may be
        prescribed on the axis.

        Parameters
        ----------
        u : nField
            The unknown, with the values of the fixed degrees of freedom.

        Raises
        ------
        ValueError
            If a constraint or a fixed degree of freedom prescribes
            ``u_r`` other than 0 on the axis.
        """
        axis = self._s.axis
        if axis is None:
            return
        k = int(np.prod(u.vshape))
        ax = np.asarray(axis.nodes) * k             # the u_r dofs
        for c in self._s.constraints:
            if isinstance(c, Dirichlet) and c is not axis:
                _, dofs, vals = c.resolve(u)
                if isinstance(vals, jax.core.Tracer):
                    vals = jax.lax.stop_gradient(vals)  # (eager: values)
                    if isinstance(vals, jax.core.Tracer):
                        continue        # (unknown: under jax.jit)
                bad = np.isin(dofs.ravel(), ax) & (np.asarray(vals).ravel()
                                                   != 0)
                if bad.any():
                    raise ValueError(
                        f"Model: axisymmetric: u_r = 0 on the axis (x = "
                        f"0); {c} prescribes u_r = {vals.ravel()[bad][0]:g} "
                        f"at node {dofs.ravel()[bad][0] // k}")
        if isinstance(u.data, jax.core.Tracer):
            return                  # values unknown while traced (jax.jvp)
        fixed = self._s.fixed
        fx = fixed[np.isin(fixed, ax)]
        ur = np.asarray(u.data, dtype=float).reshape(-1)[fx]
        if np.any(ur != 0):
            raise ValueError(f"Model: axisymmetric: u_r = 0 on the axis "
                             f"(x = 0); fixed dof {fx[ur != 0][0]} has "
                             f"u = {ur[ur != 0][0]:g}")

    def solve(self, u=None, state=None, t=0.0, **options):
        """
        Compute the static solution at a time by Newton's method.

        The prescribed values and the loads are taken with their amplitudes at
        the time ``t``. The laws and coefficients that depend on "t" are taken
        at that time as well.

        Parameters
        ----------
        u : nField, optional
            Starting point, with the values of the ``fixed`` degrees of
            freedom. Default is zero (:meth:`zero`).
        state : tuple or dict, optional
            Material state before the step. Default is the initial state
            (:meth:`initial_state`), as for a first step. The model keeps no
            state. Therefore, a later step of materials with internal variables
            needs the state after the previous step (:meth:`update`).
        t : float, default 0.0
            Time.
        **options
            Options of :func:`~fempy.solvers.newton`, such as ``solver``,
            ``tol``, ``maxiter`` or ``verbose``.

        Returns
        -------
        nField or tuple
            Solution. With ``return_macro=True``, the results of the
            :class:`~fempy.constraints.Macro` constraints are returned as well,
            as ``(u, {Macro: (grad, flux)})``, in the same way as newton
            returns them.

        See Also
        --------
        update : The state after the step.
        fempy.analysis.Analysis : Steps through time.

        Notes
        -----
        A model whose residual is affine in the unknown (see
        :mod:`fempy.linearity`), such as one of elastic laws, is solved by
        one evaluation and one solve, as in a step of an
        :class:`~fempy.analysis.Analysis`. This is newton's option
        ``linear``, which may also be given.

        In generalized plane strain, the model keeps the solved
        :class:`OutOfPlane`, with its strain, curvatures and resultants. It is
        used for the results and as the starting point of the next solution.

        The solution is differentiable. For example, :func:`jax.grad` of a
        function of the solution may be taken with respect to the parameters
        of the model.

        Examples
        --------
        A plastic bar is stretched beyond its yield stress by the time 1. By
        the time 2, it is brought back to its length, where it is in
        compression. The second step starts from the solution and the state of
        the first step:

        >>> from fempy import Dirichlet, Mechanics, shapes
        >>> from fempy import materials as M
        >>> d = shapes.rectangle(1.0, 0.1, nx=10, ny=1)
        >>> law = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0))
        >>> pull = Dirichlet("right", 0.002, comps=0,
        ...                  amplitude=([0, 1, 2], [0, 1, 0]))
        >>> m = Mechanics(d, law, constraints=[
        ...     Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        ...     pull])
        >>> u1 = m.solve(t=1.0)
        >>> round(float(pull.reaction.sum()), 2)
        28.58
        >>> state = m.update(u1, m.initial_state())
        >>> u2 = m.solve(u1, state, t=2.0)
        >>> round(float(pull.reaction.sum()), 2)
        -15.37
        """
        from fempy.solvers import newton
        u = self.zero() if u is None else u
        state = self.initial_state() if state is None else state
        self._set_time(t)
        self._check(u)
        m, state = self.at_time(t), self._groups(state)
        cons = self._s.constraints
        G = None
        if self.generalized and any(m.out_of_plane.free):
            from fempy.constraints import Global
            G = Global(*_solve_globals(), m.out_of_plane.free)
            cons = tuple(cons) + (G,)
        if "linear" not in options:
            # an affine residual (fempy.linearity): one evaluation and one
            # solve, as in a step of an Analysis
            from fempy.linearity import tier
            options = dict(options, linear=tier(m)[0] != "nonlinear")
        u = newton(_system, u, self._s.fixed,
                   args=(m, state, self.external(t)), constraints=cons,
                   **options)
        if options.get("return_macro"):
            u, macro = u
        if self.generalized:            # (kept: results, the next start)
            o = m.out_of_plane
            if G is None:
                z, res = o.z, _model_resultants(u, m, state)
            else:
                z, res = jnp.asarray(G.z), jnp.asarray(G.resultant)
            new = self.with_out_of_plane(o.replace(z=z, resultant=res))
            self.out_of_plane, self.materials = new.out_of_plane, \
                new.materials
        return (u, macro) if options.get("return_macro") else u

    def update(self, u, state):
        """
        Compute the material state after a step.

        Parameters
        ----------
        u : nField
            Solution at the end of the step.
        state : tuple or dict
            Material state before the step.

        Returns
        -------
        tuple
            State after the step, with one entry per element group. For a
            kernel, it is empty.
        """
        if not self.material:
            return ()
        self._check_bound("update")
        state = self._groups(state)
        return tuple(_M.update(dg, m, nField(dg, u.data), st,
                               axisym=self._s.axisym)
                     for dg, m, st in zip(self.gdomains, self.materials,
                                          state))

    # ### Coupling
    @property
    def name(self):
        """Name of the field.

        By default, it is the name given by the physics: "u" for Mechanics,
        "T" for Heat, "p" for Flow and "c" for Diffusion.
        :class:`~fempy.coupling.Coupled` names its fields. The sources of an
        ``of`` and :meth:`Analysis.field <fempy.analysis.Analysis.field>` read
        the field by this name. The results of the field are prefixed by it,
        as in "T.flux" (see :meth:`named`).
        """
        return self._s.name

    def named(self, name):
        """
        Return the model with its field named.

        The sources of an ``of`` that name the field read the own field of
        the model. Moreover, :meth:`Analysis.field
        <fempy.analysis.Analysis.field>` reads the field by that name.

        Parameters
        ----------
        name : str
            Name of the field. It must not contain dots. It must differ from
            "x" and "t", which are the sources of the position and the time. It
            must also differ from the names of the results, that is, "v", "a",
            "reaction", "out_of_plane", :attr:`result_names` and
            :meth:`state_names`.

        Returns
        -------
        Model
            Model with the named field.

        Raises
        ------
        ValueError
            If the name is not allowed.
        """
        taken = ("x", "t", "v", "a", "reaction", "out_of_plane") + \
            self.result_names + tuple(sorted(self.state_names()))
        if not isinstance(name, str) or not name or "." in name or \
                name in taken:
            raise ValueError(f"{type(self).__name__}.named: {name!r}: a "
                             "name without dots, not of a source or a "
                             f"result ({', '.join(taken)})")
        kw = {k: v for k, v in self._s.__dict__.items() if k != "_key"}
        kw["name"] = name
        m = self.replace(_s=_Static(**kw))
        m._post_init()
        return m

    def _needs(self, gi):
        """The source names group gi's law and effects read."""
        names = list(_M._sources(self.specs[gi]))
        for e in self.effects[gi]:
            names += e.sources
        return list(dict.fromkeys(names))

    def _own(self, n):
        """How a source naming the own field is read ('value', 'grad',
        'strain'), None for other sources."""
        base, _, sub = n.partition(".")
        if base != self._s.name or sub == "previous":
            return None                 # ('previous': an input, Coupled)
        solid = self._s.kind == "solid"
        if not sub and not solid:
            return "value"
        if sub == "grad" and not solid:
            return "grad"
        if sub == "strain" and solid:
            return "strain"
        if sub in ("", "grad", "strain"):
            what = (f"its strain ('{base}.strain')" if solid else
                    f"its value and gradient ('{base}', '{base}.grad')")
            raise ValueError(f"{type(self).__name__}: source {n!r}: a law "
                             f"reads its own field only as {what}")
        return "state:" + sub           # (its own state: effects, _bind)

    def _values(self):
        """The coefficient, load and boundary term values (`of` among
        them are evaluated on their domains: _eval)."""
        out = []
        for coefs in (self.densities, self.capacities):
            for fs in coefs or ():
                out += list(fs or ())
        out += list(self.load_f) + list(self.load_F) + list(self.accel_a)
        for cs in self.bterm_coefs:
            for fs in cs:
                out += list(fs)
        for fs in self.bterm_f:
            out += list(fs)
        return out

    def _all_needs(self):
        names = []
        if self.material:
            for gi in range(len(self.gdomains)):
                names += self._needs(gi)
        for v in self._values():
            names += list(_M._sources(v))
        return list(dict.fromkeys(names))

    def _varying(self, values):
        """Whether `of` among values read fields or the time (not only
        the position)."""
        return any(set(_M._sources(v)) - {"x"} for v in values)

    @property
    def _varying_matrices(self):
        """Whether the mass or the capacity depends on fields or the time.

        An analysis then assembles them again at each step.
        """
        return self._varying([f for c in (self.densities, self.capacities)
                              for fs in c or () for f in fs or ()])

    @property
    def _varying_loads(self):
        """Whether the load vectors depend on fields or the time.

        An analysis then builds them again at each step.
        """
        weight = list(self.accel_a) + [
            f for fs in self.densities or () for f in fs or ()] \
            if self.accel_a else []
        return self._varying(list(self.load_f) + list(self.load_F) +
                             [f for fs in self.bterm_f for f in fs] + weight)

    def _eval(self, value, w, ids=None):
        """value on domain w (ids: its elements in the model's domain, a
        group): an `of` evaluated at w's Gauss points (a gField) from the
        coupling inputs, 'x', 't'; other values as they are."""
        if not isinstance(value, _M.of):
            return value
        name = type(self).__name__
        for n in value.sources:
            if self._own(n) is not None:
                raise ValueError(
                    f"{name}: {value!r} reads the own field ({n!r}): not in "
                    "a density, capacity, load or boundary term (a capacity "
                    "of the own field: a storage law, see fempy.materials."
                    "Diffusive.content; nonlinear boundary terms: not yet)")

        def source(n):
            if n == "t":
                return self.inputs.get("t", 0.0)
            v = self.inputs[n]
            return v.lagged() if isinstance(v, _StateSource) else v
        return _of_at_points(value, w, self.domain, ids, source, name)

    @staticmethod
    def _mass_domain(dg, factors):
        """The domain of the mass, the capacity or the body forces of an
        element group dg: on the rule exact for them (see _exact), unless
        a factor exists only at the Gauss points of dg (warned when the
        model is made)."""
        if any(_at_points(f) is not None for f in factors):
            return dg
        return _exact(dg)

    def _product(self, factors, w, ids=None):
        """The product of evaluated factors on w (see _eval)."""
        out = None
        for f in factors:
            v = _on(w, self._eval(f, w, ids))
            out = v if out is None else out * v
        return out

    @property
    def reads(self):
        """Sources of other physics that the model reads.

        Their names are those of the sources of an ``of``, such as "T",
        "T.grad", "u.strain" or "u.kappa". The own field of the model, "x" and
        "t" are not included. The sources are given by
        :class:`~fempy.coupling.Coupled` or :meth:`with_fields`.
        """
        return tuple(n for n in self._all_needs()
                     if n not in ("x", "t") and self._own(n) is None)

    def _missing(self):
        return [n for n in self.reads if n not in self.inputs]

    def _check_bound(self, what):
        if self._missing():
            raise ValueError(
                f"{type(self).__name__}.{what}: the model reads "
                f"{', '.join(map(repr, self._missing()))} of other physics; "
                "supply them (fempy.Coupled, or with_fields)")

    def _bind(self):
        """The kernels' laws: the given ones, or bound laws with their
        inputs and effects (None while inputs are missing)."""
        if self._missing():
            return None
        d, out = self.domain, []
        for gi, (dg, ids, spec) in enumerate(zip(self.gdomains, self._s.ids,
                                                  self.specs)):
            effs = self.effects[gi]
            plane = self.plane_stress
            oop = self.out_of_plane
            if not isinstance(spec, _M.of) and not effs and not plane and \
                    oop is None:
                out.append(spec)
                continue
            own, inputs = [], {}
            for n in self._needs(gi):
                what = self._own(n)
                if what is not None:
                    own.append((n, what))
                elif n == "x":
                    inputs[n] = _cut(nField(d, d.coors), d, dg, ids)
                elif n == "t":
                    inputs[n] = self.inputs.get("t", 0.0)
                else:
                    inputs[n] = self._input(n, d, dg, ids)
            if oop is not None and "x" not in inputs:   # (eps_zz of x)
                inputs["x"] = _cut(nField(d, d.coors), d, dg, ids)
            shapes, names, stores = self._state_of(spec, inputs, own, gi)
            self._check_own_state(spec, effs, own, names, gi)
            if self._s.kind != "solid":
                kinds = {type(e).__name__ for e in effs
                         if not isinstance(e, _M.ContentTerm)}
                if kinds:
                    raise TypeError(f"{type(self).__name__}: effects "
                                    f"{', '.join(sorted(kinds))} act on "
                                    "solids")
            if self._s.kind == "solid":
                b = _M.BoundSolid(spec, effs, inputs, tuple(own), None,
                                  shapes, names, plane, oop, stored=False)
                if plane and (self._s.__dict__.get("keep_oop", False) or
                              not b._stateless):
                    b = _M.BoundSolid(
                        spec, effs, inputs, tuple(own), None,
                        tuple(shapes) + ((3,),),
                        tuple(names) + ("out_of_plane_strain",), plane, oop)
                out.append(b)
            else:
                out.append(_M.BoundDiffusive(spec, effs, inputs, tuple(own),
                                             None, shapes, names, stores))
        return tuple(out)

    def _check_own_state(self, spec, effs, own, names, gi):
        """Own state entries ('u.crack' read by u): the law's, read only
        by the effects after its update (pore stresses of a solid,
        content terms of a diffusive law: they see the new state)."""
        mine = {n: w[6:] for n, w in own if w.startswith("state:")}
        if not mine:
            return
        name, key = type(self).__name__, self._s.keys[gi]
        grp = "" if key is None else f" (group {key!r})"
        for n, entry in mine.items():
            if entry not in names:
                raise ValueError(f"{name}: {n!r}: the law{grp} has no state "
                                 f"entry {entry!r} (it has: "
                                 f"{', '.join(names) or 'none'})")
        after = (_M.PoreStress,) if self._s.kind == "solid" else \
            (_M.ContentTerm,)
        early = set(_M._sources(spec))
        for e in effs:
            if not isinstance(e, after):
                early.update(e.sources)
        bad = sorted(early & set(mine))
        if bad:
            raise ValueError(
                f"{name}: {bad[0]!r} (its own state){grp} is read by the "
                "law or an effect before the law's update (only pore "
                "stresses of solids and content terms of diffusive laws "
                "read it, after the update)")

    def _input(self, n, d, w, ids=None):
        """The coupling input 'n' for a kernel on w (a group of d, or d,
        or a boundary of d): a recipe computed at the Gauss points from the
        field's nodal values (fempy.materials.Input: its value, gradient,
        strain), so the coupling block d r / d field differentiates
        through it; state entries of other physics and values given
        otherwise as they are (cut to the group)."""
        if isinstance(self.inputs.get(n), _StateSource):
            return self.inputs[n].recipe(d, w, ids)
        base, _, sub = n.partition(".")
        if sub == "previous":
            f, kind, source = self.inputs.get(n), "value", n
        elif sub in ("", "grad", "strain"):
            f, kind, source = self.inputs.get(base), sub or "value", base
        else:
            f = None
        if isinstance(f, nField) and _same_domain(f.domain, d):
            fw = f if w is d else nField(w, f.data)
            return _M.Input(fw, kind, self._s.axisym, source)
        if isinstance(f, nField) and f.domain.compatible(d):
            src = f.domain              # (another interpolation: on its
            if w is not d:              # own domain, the same elements)
                if w.pelem is not None:
                    raise ValueError(
                        f"{type(self).__name__}: {n!r} of another "
                        "interpolation on a boundary: not supported")
                src = src.subdomain(ids)
            return _M.Input(nField(src, f.data), kind, self._s.axisym,
                            source)
        return _cut(self.inputs[n], d, w, ids)

    def _state_of(self, spec, inputs, own, gi):
        """(state_shapes, state_names) of a law or of the law an `of`
        returns (its kind checked), by abstract evaluation."""
        kind = _M.Solid if self._s.kind == "solid" else _M.Diffusive
        law = spec
        if isinstance(spec, _M.of):
            early = [n for n, w in own if w.startswith("state:")
                     and n in spec.sources]
            if early:
                raise ValueError(
                    f"{type(self).__name__}: {early[0]!r} (its own state) "
                    "is read by the law before its update (only pore "
                    "stresses of solids and content terms of diffusive "
                    "laws read it, after the update)")
            law = _abstract_law(spec, inputs, own)
        if not isinstance(law, kind):
            key = self._s.keys[gi]
            grp = "" if key is None else f" (group {key!r})"
            raise TypeError(f"{type(self).__name__}: {spec!r}{grp} gives "
                            f"{type(law).__name__}, a {kind.__name__} law "
                            "is needed")
        return (tuple(tuple(s) for s in law.state_shapes),
                tuple(law.state_names), bool(getattr(law, "stores", False)))

    def with_fields(self, **fields):
        """
        Return the model with fields of other physics given.

        The fields are the sources of the ``of`` of the laws, loads and
        coefficients (see :attr:`reads`). They are usually given by
        :class:`~fempy.coupling.Coupled`, at each step.

        Parameters
        ----------
        **fields
            Fields by name. Each is one of:

            - The field of another physics, an nField on the domain. Its
              gradient ("T.grad") or strain ("u.strain") is computed as
              needed.
            - A derived quantity or a state entry, as a gField, such as
              ``with_fields(**{"u.kappa": g})``.
            - The time "t".

        Returns
        -------
        Model
            Model with the fields.

        Raises
        ------
        ValueError
            If the model reads a state entry of another physics that is not
            given itself.

        Examples
        --------
        A conductivity depends on the pore pressure, which is given as a field
        growing with y:

        >>> import numpy as np
        >>> from fempy import Heat, nField, of, shapes
        >>> from fempy import materials as M
        >>> d = shapes.rectangle(1.0, 1.0, nx=2, ny=2)
        >>> def conductivity(T, p):
        ...     return M.Fourier(1.0 + p)
        >>> heat = Heat(d, of(("T", "p"), conductivity))
        >>> heat.reads
        ('p',)
        >>> p = nField(d, d.x[:, 1])
        >>> k = heat.with_fields(p=p).moduli()
        >>> bool(np.allclose(k[..., 0, 0], 1.0 + d.xg[..., 1]))
        True
        """
        inputs = dict(self.inputs)
        inputs.update(fields)
        ax = self._s.axisym
        for n in self.reads:
            base, _, sub = n.partition(".")
            if not sub or n in fields or base not in fields:
                continue
            f = fields[base]
            if sub == "grad":
                inputs[n] = _M.gradient(f)
            elif sub == "strain":
                inputs[n] = _M.strain(f, ax)
            elif sub == "previous":
                inputs[n] = f
            else:
                raise ValueError(f"{type(self).__name__}.with_fields: {n!r} "
                                 "(a state entry of another physics) must "
                                 "be given itself")
        m = self.replace(inputs=inputs)
        m._post_init()
        return m

    def with_effects(self, effects):
        """
        Return the model with coupling effects on its element groups.

        The effects, such as :class:`~fempy.coupling.ThermalExpansion`,
        :class:`~fempy.coupling.HygroExpansion` or
        :class:`~fempy.coupling.InitialStress`, take their parameters from the
        materials of the groups. They are added to the effects that the model
        already has. :class:`~fempy.coupling.Coupled` adds its own effects.

        Parameters
        ----------
        effects : sequence
            Coupling effects.

        Returns
        -------
        Model
            Model with the effects.

        Raises
        ------
        ValueError
            If the physics are a kernel.
        """
        name = type(self).__name__
        if not self.material:
            raise ValueError(f"{name}: coupling effects need laws")
        per = []
        for key, sub, had in zip(self._s.keys, self.substances,
                                 self.effects):
            terms = list(had)
            for e in effects:
                b = e.bind(sub, key, self)
                terms += list(b) if isinstance(b, tuple) else [b]
            per.append(tuple(terms))
        m = self.replace(effects=tuple(per))
        m._post_init()
        return m

    def at_time(self, t):
        """
        Return the model at a time.

        The laws and coefficients that depend on the time (an ``of`` of "t")
        take the time. The given values of the :class:`OutOfPlane` take their
        amplitude at that time.

        Parameters
        ----------
        t : float
            Time.

        Returns
        -------
        Model
            Model at the time. If nothing in it depends on the time, the model
            itself is returned.
        """
        m = self if "t" not in self._all_needs() else \
            self.with_fields(t=float(t))
        o = getattr(m, "out_of_plane", None)
        if o is not None and o.amplitude is not None:
            m = m.with_out_of_plane(o._at(amplitude(o.amplitude)(t)))
        return m

    # ### Results
    def _gather(self, parts, what):
        """One gField on the domain from per-group gFields (None: a
        group without it, zero there)."""
        from fempy.fields import gField
        d = self.domain
        if len(self.gdomains) == 1:
            return parts[0]
        like = next(p for p in parts if p is not None)
        data = jnp.zeros((d.nelem,) + like.data.shape[1:], like.data.dtype)
        for ids, p in zip(self._s.ids, parts):
            if p is not None:
                if p.data.shape[1:] != like.data.shape[1:]:
                    raise ValueError(f"{what}: of different shapes in the "
                                     "element groups")
                data = data.at[ids].set(p.data)
        return gField(d, data)

    def _need_material(self, what, kind="solid"):
        if not self.material:
            raise ValueError(f"{what}: the model has no material")
        self._need_kind(what, kind)

    def _need_kind(self, what, kind="solid"):
        if self._s.kind != kind:
            raise TypeError(f"{what}: a result of {kind} laws; "
                            f"{type(self).__name__} has {self._s.kind} laws "
                            f"(results: {', '.join(self.result_names)})")

    def _viscous_parts(self, v):
        """The dashpot stresses D : d eps/dt per group (None: none)."""
        parts = []
        for dg, m in zip(self.gdomains, self.materials):
            D = _dashpot(m)
            if D is None:
                parts.append(None)
                continue
            rate = _M.strain(nField(dg, v.data), self._s.axisym)
            Dg = D.ongauss.data if isinstance(D, Field) else D
            parts.append(rate._new(jnp.einsum("...ijkl,...kl->...ij", Dg,
                                              rate.data)))
        return parts

    def stress(self, u, state, v=None):
        """
        Compute the stress at the Gauss points.

        Parameters
        ----------
        u : nField
            Unknown.
        state : tuple or dict
            Material state before the step.
        v : nField, optional
            Velocity. If it is given, the stress of the Kelvin-Voigt dashpots
            is included.

        Returns
        -------
        gField
            Stress tensors, 3 x 3.
        """
        self._need_material("stress")
        state = self._groups(state)
        vis = self._viscous_parts(v) if v is not None else \
            [None] * len(self.gdomains)
        parts = []
        for dg, m, st, sv in zip(self.gdomains, self.materials, state, vis):
            s = _M.stress(dg, m, nField(dg, u.data), st,
                          axisym=self._s.axisym)
            parts.append(s if sv is None else s._new(s.data + sv.data))
        return self._gather(parts, "stress")

    def viscous_stress(self, v):
        """
        Compute the stress of the Kelvin-Voigt dashpots at the Gauss points.

        Parameters
        ----------
        v : nField
            Velocity.

        Returns
        -------
        gField
            Stress ``D : d eps/dt``, 3 x 3, where ``D`` is the viscosity of the
            dashpot. It is zero in groups without a dashpot.
        """
        self._need_material("viscous_stress")
        parts = self._viscous_parts(v)
        if all(p is None for p in parts):
            return self.strain(v) * 0.0
        return self._gather(parts, "viscous_stress")

    def strain(self, u, state=None):
        """
        Compute the small strain at the Gauss points.

        Parameters
        ----------
        u : nField
            Displacement.
        state : tuple or dict, optional
            Material state before the step. It is used for the out-of-plane
            strain of plane stress.

        Returns
        -------
        gField
            Strain tensors, 3 x 3. In two dimensions, the zz component is:

            - zero in plane strain;
            - the hoop strain in an axisymmetric model;
            - ``e0 + kx x + ky y`` in generalized plane strain;
            - in plane stress, the out-of-plane strains given by the laws at
              ``u`` from ``state``, or zero if the state is not given.
        """
        self._need_kind("strain")
        e = _M.strain(u, self._s.axisym)
        if self.generalized:            # eps_zz = e0 + kx x + ky y
            o = self.out_of_plane
            ezz = o._weights(self.domain.xg.data) @ o.z
            return e._new(e.data.at[..., 2, 2].set(ezz))
        if not self.plane_stress or state is None:
            return e
        self._need_material("strain")
        oop = self._out_of_plane_strain(u, self._groups(state)).data
        return e._new(jax.vmap(jax.vmap(_M._out_of_plane))(e.data, oop))

    def _out_of_plane_strain(self, u, state, after=False):
        """Plane stress: the out-of-plane strains at u from 'state' (that
        before the step; after: that after it, its stored entries read),
        a gField."""
        parts = []
        for dg, m, st in zip(self.gdomains, self.materials, state):
            if after and m.stored:
                parts.append(st[-1])
            else:
                parts.append(_M.out_of_plane_strain(dg, m, nField(dg, u.data),
                                                    st))
        return self._gather(parts, "out_of_plane_strain")

    def _keeping_out_of_plane(self):
        """The model with the out-of-plane strain of plane stress in the
        state of every group (read by other physics: Coupled)."""
        if not self.plane_stress:
            return self
        kw = {k: v for k, v in self._s.__dict__.items() if k != "_key"}
        kw["keep_oop"] = True
        m = self.replace(_s=_Static(**kw))
        m._post_init()
        return m

    def flux(self, u, state):
        """
        Compute the flux of the diffusion laws at the Gauss points.

        Parameters
        ----------
        u : nField
            Unknown.
        state : tuple or dict
            Material state before the step.

        Returns
        -------
        gField
            Flux vectors ``q``, with 3 components. In an axisymmetric model,
            the components are r, z and theta.
        """
        self._need_material("flux", "diffusion")
        state = self._groups(state)
        return self._gather([_M.flux(dg, m, nField(dg, u.data), st,
                                     axisym=self._s.axisym)
                             for dg, m, st in zip(self.gdomains,
                                                  self.materials, state)],
                            "flux")

    def content(self, u, state):
        """
        Compute the stored quantity per volume at the Gauss points.

        Parameters
        ----------
        u : nField
            Unknown.
        state : tuple or dict
            Material state before the step.

        Returns
        -------
        gField
            Content of the storage laws, and ``capacity * u`` in the other
            groups. It is zero in groups without a capacity.
        """
        self._need_material("content", "diffusion")
        parts, state = [], self._groups(state)
        caps = self.capacities or (None,) * len(self.gdomains)
        for dg, ids, m, st, s, cap in zip(self.gdomains, self._s.ids,
                                          self.materials, state,
                                          self._storing, caps):
            ug = nField(dg, u.data)
            part = None
            if s:
                part = _M.content(dg, m, ug, st, axisym=self._s.axisym)
            if not m.replaces:          # capacity * u (and content terms)
                c = 0.0 if cap is None else self._product(cap, dg, ids)
                cu = ug.ongauss * c
                part = cu if part is None else part + cu
            parts.append(part)
        return self._gather(parts, "content")

    def preview(self, fields=None):
        """
        Show the model in the window of gmsh.

        The domain is shown with the following fields (see
        :func:`fempy.mesh.preview`, which requires gmsh):

        - "group": the index of the group of each element. It is shown if
          there is more than one element group. The keys of the groups are
          given in the name of the view.
        - "C_1111" and "C_1212" for solids, or "k_11" for diffusion: the
          moduli at the initial state (:meth:`moduli`), averaged over the
          elements. They also show the materials given as fields.
        - "fixed": the number of fixed components at each node, given by the
          fixed degrees of freedom and the Dirichlet constraints.

        Parameters
        ----------
        fields : dict, optional
            Additional fields to show, by name.
        """
        from fempy.mesh import preview
        preview(self.domain, self._preview_fields(fields))

    def write(self, path, fields=None, binary=True):
        """
        Write the model to a file for viewing in other programs.

        The domain is written with the fields of :meth:`preview`.

        Parameters
        ----------
        path : str
            Path of the file. Its extension defines the format (see
            :func:`fempy.io.write`), such as ".vtu" or ".msh".
        fields : dict, optional
            Additional fields to write, by name.
        binary : bool, default True
            Whether the data are written in binary form, where the format
            allows it.
        """
        import fempy.io
        fempy.io.write(path, self.domain, self._preview_fields(fields),
                       binary=binary)

    def _preview_fields(self, fields=None):
        """The fields of preview: name -> Field."""
        from fempy.fields import eField
        d, out = self.domain, {}
        groups = self.groups
        if len(groups) > 1:
            g = np.full(d.nelem, -1.0)
            for i, (_, _, ids, _) in enumerate(groups):
                g[np.asarray(ids)] = i
            names = ", ".join(f"{i} {k}" for i, (k, *_) in enumerate(groups))
            out[f"group ({names})"] = eField(d, g)
        try:
            C = np.asarray(self.moduli().onelems.data)
        except Exception:                   # (no moduli: a kernel, ...)
            C = None
        if C is not None and C.ndim == 5:
            out["C_1111"] = eField(d, C[:, 0, 0, 0, 0])
            out["C_1212"] = eField(d, C[:, 0, 1, 0, 1])
        elif C is not None and C.ndim == 3:
            out["k_11"] = eField(d, C[:, 0, 0])
        u = self.zero()
        fx = np.zeros(u.data.size)
        fx[np.asarray(self._s.fixed, dtype=np.intp)] = 1.0
        for c in self.constraints:
            if isinstance(c, Dirichlet):
                fx[np.ravel(np.asarray(c.resolve(u)[1]))] = 1.0
        if fx.any():
            out["fixed"] = nField(d, fx.reshape(d.nnode, -1).sum(1))
        out.update(fields or {})
        return out

    def moduli(self, u=None, state=None):
        """
        Compute the tangent moduli of the laws at the Gauss points.

        Parameters
        ----------
        u : nField, optional
            Unknown. Default is zero.
        state : tuple or dict, optional
            Material state before the step. Default is the initial state.

        Returns
        -------
        gField
            Moduli ``C = d sigma / d eps`` (3 x 3 x 3 x 3) of solid laws, or
            conductivity ``-d q / d grad u`` (3 x 3) of diffusion laws (see
            :func:`fempy.materials.moduli`).

        Examples
        --------
        For an isotropic elastic law, ``C_1111 = lambda + 2 mu``:

        >>> from fempy import Model, shapes
        >>> from fempy import materials as M
        >>> d = shapes.rectangle(1.0, 1.0, nx=2, ny=2)
        >>> C = Model(d, M.Elastic(M.isotropic(200e3, 0.3))).moduli()
        >>> C.shape, round(float(C[0, 0, 0, 0, 0, 0]), 2)
        ((4, 4, 3, 3, 3, 3), 269230.77)
        """
        self._need_material("moduli", self._s.kind)
        self._check_bound("moduli")
        u = self.zero() if u is None else u
        state = self.initial_state() if state is None else \
            self._groups(state)
        return self._gather([_M.moduli(dg, m, nField(dg, u.data), st,
                                       axisym=self._s.axisym)
                             for dg, m, st in zip(self.gdomains,
                                                  self.materials, state)],
                            "moduli")

    def gradient(self, u):
        """Compute the gradient of a scalar field at the Gauss points, as a
        gField of 3-vectors."""
        self._need_material("gradient", "diffusion")
        return _M.gradient(u)

    def state_names(self):
        """Return the names of the state entries of the laws of all groups.

        Returns
        -------
        set of str
            Names of the state entries.
        """
        names = set()
        for m in self.materials or ():
            names.update(getattr(m, "state_names", ()))
        if self.plane_stress and self.materials:
            names.add("out_of_plane_strain")    # (stored or not)
        return names

    def state_field(self, name, state, u=None):
        """
        Return a state entry of the laws by its name.

        Parameters
        ----------
        name : str
            Name of the entry (see :meth:`state_names`).
        state : tuple or dict
            Material state.
        u : nField, optional
            Solution. In plane stress, "out_of_plane_strain" is computed from
            it where the laws do not store it.

        Returns
        -------
        gField
            Entry over all the groups. It is zero in the groups without it.

        Raises
        ------
        KeyError
            If no law has the entry.
        ValueError
            If "out_of_plane_strain" requires ``u`` and it is not given.
        """
        if name == "out_of_plane_strain" and self.plane_stress and \
                self.materials:
            if u is None and not all(m.stored for m in self.materials):
                raise ValueError(
                    f"{type(self).__name__}: 'out_of_plane_strain' is "
                    "computed from u (not stored in the state of all "
                    "groups): pass u")
            return self._out_of_plane_strain(u, self._groups(state),
                                             after=True)
        parts, known, state = [], set(), self._groups(state)
        for m, st in zip(self.materials or (), state):
            names = list(getattr(m, "state_names", ()))
            known.update(names)
            parts.append(st[names.index(name)] if name in names else None)
        if name not in known:
            raise KeyError(name)
        return self._gather(parts, name)

    def field(self, name, u, state, v=None, t=0.0):
        """
        Compute a result by its name.

        Parameters
        ----------
        name : str
            Name of the result, optionally prefixed by the name of the field,
            as in "T.flux" (see :attr:`name`). It is one of:

            - "u" or the name of the field: the unknown.
            - "v": the rate of the unknown.
            - "reaction": the residual at ``t`` (see :meth:`residual`).
            - For solids: "stress" (including the Kelvin-Voigt dashpots at
              ``v``), "viscous_stress", "strain", "strain_rate" and "mises"
              (the von Mises stress).
            - For diffusion: "flux", "gradient" and "content".
            - "moduli": the tangent moduli of the laws (see :meth:`moduli`).
            - A state entry of the laws (see :meth:`state_names`).
        u : nField
            Unknown.
        state : tuple or dict
            Material state. For the stresses and fluxes, it is the state before
            the step. For the state entries, it is the state after the step.
        v : nField, optional
            Rate of the unknown.
        t : float, default 0.0
            Time of the external loads, used for "reaction".

        Returns
        -------
        nField or gField
            Result on the nodes or at the Gauss points.

        Raises
        ------
        KeyError
            If the model has no result of this name.

        See Also
        --------
        fempy.analysis.Analysis.field : The results of an analysis.
        """
        base, _, sub = name.partition(".")
        if sub and base == self.name:
            name = sub
        state = self._groups(state)
        if name in ("u", self.name):
            return u
        if name == "v":
            return v
        if name == "flux":
            return self.flux(u, state)
        if name == "gradient":
            return self.gradient(u)
        if name == "content":
            return self.content(u, state)
        if name == "stress":
            return self.stress(u, state, v)
        if name == "viscous_stress":
            return self.viscous_stress(v)
        if name == "strain":
            return self.strain(u, state)
        if name == "strain_rate":           # (in-plane: no rate of the
            self._need_kind("strain_rate")  # out-of-plane strains)
            return _M.strain(v, self._s.axisym)
        if name == "mises":
            self._need_material("mises")
            return _T.mises(self.stress(u, state, v))
        if name == "moduli":
            return self.moduli(u, state)
        if name == "reaction":
            return self.residual(u, state, t)
        return self.state_field(name, state, u)


class Mechanics(Model):
    """
    Small strain mechanics of solids.

    The unknown is the displacement ``u``, a vector. It is governed by the
    solid laws of the materials (``Material(solid=...)``), or by a
    :class:`~fempy.materials.Solid` law per element group. The density
    ``rho`` of the materials gives the mass and the body forces. The
    arguments are those of :class:`Model`, except a kernel.

    See Also
    --------
    Model : The arguments and an example.
    Gravity : The weight of the density.
    """

    _kernels = False


class Heat(Model):
    """
    Heat conduction.

    The unknown is the temperature ``T``, a scalar. It is governed by the
    ``heat=`` laws of the materials (Fourier's law,
    :class:`~fempy.materials.Fourier`), or by a
    :class:`~fempy.materials.Diffusive` law per element group. If the
    materials have a heat capacity ``rho c``, the conduction is transient,
    and an analysis integrates it by :class:`~fempy.analysis.BDF`.
    Otherwise, the conduction is steady. The boundary terms are the loads
    (a heat source or a flux), :class:`Convection` and :class:`Radiation`.
    The arguments are those of :class:`Model`, except a kernel.

    Examples
    --------
    A bar is held at 100 at its left end and cooled by convection to the
    air of 20 at its right end. In the steady state, the flux through the
    bar, ``k (100 - T1) / L``, equals the flux to the air,
    ``h (T1 - 20)``. Therefore, for ``k = 1``, ``L = 1`` and ``h = 10``,
    the temperature of the end is ``T1 = 300 / 11``:

    >>> from fempy import Convection, Dirichlet, Heat, Material, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 0.1, nx=10, ny=1)
    >>> heat = Heat(d, Material(heat=M.Fourier(1.0)),
    ...             constraints=[Dirichlet("left", 100.0)],
    ...             loads=[Convection("right", h=10.0, T_inf=20.0)])
    >>> T = heat.solve()
    >>> round(float(T.min()), 9), round(300 / 11, 9)
    (27.272727273, 27.272727273)
    """

    _kind, _slot, _inertia, _capacity = "diffusion", "heat", None, \
        ("rho", "c")
    _kernels = False
    _name = "T"


class Flow(Model):
    """
    Flow of a fluid in a porous medium.

    The unknown is the pore pressure ``p``, a scalar. It is governed by the
    ``flow=`` laws of the materials (Darcy's law,
    :class:`~fempy.materials.Darcy`). If the materials have a storage
    coefficient ``storage``, the flow is transient, as in the consolidation
    of a soil. Otherwise, the flow is steady. The arguments are those of
    :class:`Model`, except a kernel.
    """

    _kind, _slot, _inertia, _capacity = "diffusion", "flow", None, \
        ("storage",)
    _kernels = False
    _name = "p"


class Diffusion(Model):
    """
    Diffusion of a species or of moisture.

    The unknown is the concentration ``c``, a scalar. It is governed by the
    ``diffusion=`` laws of the materials (Fick's law,
    :class:`~fempy.materials.Fick`). If the materials have the coefficient
    ``capacity``, the diffusion is transient. Otherwise, it is steady. The
    arguments are those of :class:`Model`, except a kernel.
    """

    _kind, _slot, _inertia, _capacity = "diffusion", "diffusion", None, \
        ("capacity",)
    _kernels = False
    _name = "c"


class _StateSource(Pytree):
    """A state entry of another physics as a coupling input (a monolithic
    block, fempy._monolithic): its bound model, its state before the step
    and its field; per element group the recipe of its update at the
    point (materials.StateOf: exact coupling blocks), or its value
    without the derivative where the groups differ (lagged)."""

    _static = ("entry",)

    def __init__(self, model, state, field, entry):
        self.model, self.state, self.field = model, state, field
        self.entry = entry

    def lagged(self):
        """The entry after the update at the field, no derivative."""
        from fempy.fields import gField
        mb = self.model
        new = mb.update(self.field, self.state)
        g = jax.lax.stop_gradient(mb.state_field(self.entry, new).data)
        return gField(mb.domain, g)

    def recipe(self, d, w, ids):
        """The input of a kernel on w (elements ids of d)."""
        from fempy.fields import gField
        mb = self.model
        ids = np.arange(d.nelem) if ids is None else np.asarray(ids)
        hit = None
        for law, st, gids in zip(mb.materials, self.state, mb._s.ids):
            if np.array_equal(np.asarray(gids), ids):
                hit = (law, st)
        names = list(getattr(hit[0], "state_names", ())) if hit else []
        if hit is None or self.entry not in names or w.pelem is not None:
            return _cut(self.lagged(), d, w, ids)
        law, st = hit
        f = self.field
        if type(f.domain.etype) is type(w.etype):
            fw = nField(w, f.data)
        else:                           # (another interpolation)
            fw = nField(f.domain if w is d else f.domain.subdomain(ids),
                        f.data)
        kinds = ("strain",) if mb.kind == "solid" else ("value", "grad")
        inputs = [_M.Input(fw, k, mb.axisymmetric, mb.name) for k in kinds]
        old = [gField(w, s.data) for s in st]
        i = names.index(self.entry)
        return _M.StateOf(inputs, law, old, i,
                          "solid" if mb.kind == "solid" else "diffusion",
                          law.state_shapes[i])


def _abstract_law(spec, inputs, own=()):
    """The law an `of` spec gives at its inputs (the bound inputs and
    the own sources), by abstract evaluation: its type and structure,
    the leaves shapes (nothing computed)."""
    sizes = {"value": (), "grad": (3,), "strain": (3, 3)}
    specs = {n: jax.ShapeDtypeStruct(
        v.vshape if isinstance(v, (Field, _M.Input, _M.StateOf))
        else jnp.shape(v), jnp.float64) for n, v in inputs.items()}
    specs.update({n: jax.ShapeDtypeStruct(sizes[w], jnp.float64)
                  for n, w in own if w in sizes})
    return jax.eval_shape(spec, specs)


def _same_domain(a, b):
    """a is b, or the same domain rebuilt (compiled code unflattens the
    domains of a model's parts apart)."""
    return a is b or (a.pelem is None and b.pelem is None
                      and a.nnode == b.nnode and a.nelem == b.nelem
                      and type(a.etype) is type(b.etype))


def _cut(value, d, dg, ids):
    """A coupling input on d for the group dg (elements ids)."""
    from fempy.fields import eField, gField
    if not isinstance(value, Field):
        return value
    if not _same_domain(value.domain, d) and not (
            isinstance(value, (eField, gField))
            and value.domain.compatible(d)):    # (the same Gauss points)
        raise ValueError("Model: a coupling field must be on the model's "
                         "domain")
    if dg is d:
        return value if value.domain is d else value.replace(domain=d)
    if isinstance(value, (eField, gField)):
        return value.replace(domain=dg, data=value.data[ids])
    return value.replace(domain=dg)


def _make_groups(d, physics):
    count = np.zeros(d.nelem, np.intp)
    groups = []
    for key, mat in physics.items():
        ids = np.asarray(d.egroup(key))
        count[ids] += 1
        dg = d.subdomain(key)
        groups.append((key, dg, ids, _restrict(mat, d, dg, ids)))
    if np.any(count != 1):
        bad = np.flatnonzero(count != 1)
        raise ValueError(f"Model: the element groups must cover each "
                         f"element once; element {bad[0]} is in "
                         f"{count[bad[0]]}")
    return groups


def _axis_constraint(d, axis=None):
    """
    Dirichlet u_r = 0 on the axis of an axisymmetric solid (None: none):
    axis None - on the nodes at x = 0 (found from the coordinates, their
    value if traced by jax.grad, jax.jvp or jax.jacfwd; not under
    jax.jit or jax.vmap); a node selection (see Model) - on those; False
    - none. With known coordinates: an error for nodes at x < 0 and for
    given axis nodes off x = 0.
    """
    if axis is False:
        return None
    # traced coordinates (a geometry parameter): their value where it is
    # known (jax.grad, jax.jvp, jax.jacfwd: eager), not under jax.jit or
    # jax.vmap
    x = jax.lax.stop_gradient(d.coors)
    traced = isinstance(x, jax.core.Tracer)
    if axis is None and traced:
        raise ValueError(
            "Model: axisymmetric with node coordinates traced under "
            "jax.jit or jax.vmap: the axis nodes cannot be found from "
            "them; give them, axis= (e.g. 'left', a side of shapes.grid), "
            "or axis=False and a Dirichlet u_r = 0 on the axis")
    used = np.unique(np.asarray(d.conec))
    if axis is not None:
        on = np.asarray(axis.nodes if isinstance(axis, Domain)
                        else d.ngroup(axis), dtype=np.intp)
        if not on.size:
            raise ValueError(f"Model: axis={axis!r} selects no nodes")
    if traced:
        return Dirichlet(on, 0.0, comps=0)
    x = np.asarray(x, dtype=float)
    r = x[used, 0]
    tol = 1e-12 * max(float(np.abs(x[used]).max()), 1e-300)
    if np.any(r < -tol):
        i = used[np.argmin(r)]
        raise ValueError(f"Model: axisymmetric: the axis is x = 0 and r = x "
                         f">= 0; node {i} has x = {x[i, 0]:g}")
    if axis is None:
        on = used[np.abs(r) <= tol]
    else:
        off = on[np.abs(x[on, 0]) > tol]
        if off.size:
            raise ValueError(f"Model: axis={axis!r}: the axis is x = 0; "
                             f"axis node {off[0]} has x = "
                             f"{x[off[0], 0]:g}")
    return Dirichlet(on, 0.0, comps=0) if on.size else None


__all__ = ["Model", "Mechanics", "Heat", "Flow", "Diffusion", "Load",
           "Acceleration", "Gravity", "Dashpot", "Convection", "Radiation",
           "Springs", "absorbing", "amplitude", "Reaction", "OutOfPlane"]
