"""
Constraints: prescribed values, ties, multipliers and cell conditions.

Constraints are given to :func:`~fempy.solvers.newton` by its
``constraints`` argument, or to a :class:`~fempy.model.Model` or an
:class:`~fempy.analysis.Analysis`. They are given at once, or later by
:meth:`Model.with_constraints`. Each kind acts on the solved system in its
own way:

- :class:`Dirichlet` prescribes values of the unknown at nodes.
- :class:`Tie` links the nodes of two groups by linear relations, ``u_s
  = R u_m + b``. These relations are eliminated from the system.
  :class:`Periodic` is a tie by a translation, and a :class:`Rotation`
  makes a tie of cyclic symmetry.
- :class:`Lagrange` enforces equations ``g(u) = 0`` by multipliers, such
  as a prescribed mean value.
- :class:`Macro` is the macroscopic gradient of a cell, such as its
  average strain, given or unknown. The constraints that act on it take
  it as their ``macro``.
- :class:`MacroEnergy` adds an energy that depends on the unknown and on a
  macroscopic gradient.
- :class:`Global` adds unknowns of the system itself, with equations of
  their own. An example is the out-of-plane strain of generalized plane
  strain.

After the solve, the constraints hold their results as attributes. A
Dirichlet holds its ``reaction``, the ties and the Lagrange constraints
hold their multipliers ``lam``, a Macro holds its gradient and flux, and a
Global holds its values. Inside a function that is differentiated, for
example by :func:`jax.grad`, these attributes carry derivatives.
Afterwards, they are plain arrays, from which the next solve starts.

The cells of homogenization (representative or statistical volume
elements) are solved under boundary conditions driven by a Macro. The
affine conditions give the stiffest apparent tensor and the minimal ones the
softest. The periodic and the generalized conditions lie in between, in an
order that depends on the springs and on the cell. These conditions are:

- :class:`Affine`, the kinematic uniform conditions (KUBC). The
  displacement is linear on the boundary, ``u = H x``.
- :class:`Periodic`, the periodic conditions (PBC), one per pair of
  opposite sides. The fluctuation of the displacement about ``H x`` is
  periodic, and the tractions are antiperiodic. The mesh must be
  periodic.
- :class:`Generalized`, the generalized conditions. The average of the
  gradient is ``H``, and springs hold the boundary to ``H x``. These
  conditions tend to the affine ones for stiff springs, and to the
  minimal ones for soft springs.
- :class:`Minimal`, the minimal kinematic conditions (MKBC). Only the
  average of the gradient is prescribed, and the traction is uniform.
  Therefore, under a given stress they are the static uniform conditions
  (SUBC).

For each of these conditions, the Macro gives the gradient, the flux or a
mix of their components. The apparent tensor of a cell is computed by
:func:`~fempy.homogenization.apparent`. The solutions of one cell under
different conditions also differ by rigid motions, which :func:`recenter`
removes.
"""

import jax
import jax.numpy as jnp
import numpy as np

from fempy.domain import _exact_rule

__all__ = ["Dirichlet", "Tie", "Periodic", "Affine", "Rotation",
           "Lagrange", "Macro", "MacroEnergy", "Generalized", "Minimal",
           "Global",
           "recenter"]


# ### The results that the constraints hold
class _Live:
    """
    The results of a solve inside a transformation of JAX (jax.grad,
    jax.jvp, ..., or the compiled steps of a run) as its traced values:
    'compute()' gives them, per constraint a dict by name, called when the
    first is read. They count inside the transformation only (None after
    it): the attributes of the constraints are the plain values then, from
    which the next solve starts.
    """

    def __init__(self, compute):
        from fempy._jax import traces
        self.trace = (traces() or [None])[-1]
        self.compute, self.got = compute, None

    def value(self, i, name):
        from fempy._jax import traces
        now = traces()
        if not any(t is self.trace for t in now):
            return None
        if self.got is not None:
            return self.got[i][name]
        got = self.compute()
        if now[-1] is self.trace:       # (not those of an inner one)
            self.got = got
        return got[i][name]


def _result(name):
    """An attribute of a constraint for a result of a solve (_hold): the
    plain value, kept as '_name', or the traced one where it is live."""
    def get(self):
        live = self.__dict__.get("_live", {}).get(name)
        if live is not None:
            v = live[0].value(live[1], name)
            if v is not None:
                return v
        return self.__dict__["_" + name]

    def put(self, value):
        self.__dict__["_" + name] = value
        self.__dict__.setdefault("_live", {}).pop(name, None)
        self.__dict__.get("_given", {}).pop(name, None)
    return property(get, put)


def _hold(results, live=None):
    """Set the results of a solve, [(constraint, {name: value})], as
    attributes of the constraints; live: the same traced (a _Live)."""
    for i, (c, attrs) in enumerate(results):
        given = c._given_traced() if isinstance(c, Macro) else {}
        for name, value in attrs.items():
            setattr(c, name, value)
            if live is not None and isinstance(
                    getattr(type(c), name, None), property):
                c._live[name] = (live, i)
        if isinstance(c, Macro):
            c._given = given


class Rotation:
    r"""
    Rotation about a point or an axis.

    As the ``transform`` of a :class:`Tie`, the rotation maps the master
    points onto their slaves, :math:`\mathbf{x}' = \mathbf{Q} (\mathbf{x} -
    \mathbf{x}_0) + \mathbf{x}_0`. It also rotates the components of a vector
    unknown, as needed for cyclic symmetry.

    Parameters
    ----------
    angle : float
        Angle in radians. It is counterclockwise in two dimensions, and by the
        right-hand rule about the axis in three.
    axis : array_like, default (0, 0, 1)
        Direction of the axis in three dimensions, of any length. It is not
        used in two dimensions.
    center : array_like, default 0.0
        Centre :math:`\mathbf{x}_0`, a point of the axis.

    See Also
    --------
    Tie : Links of nodes by a rotation.

    Examples
    --------
    A ring with the radii 1 and 2 is solved on a sector of 60 degrees. The two
    sides of the sector are tied by the rotation. The inner circle is
    displaced outwards by 0.01. By the solution of Lamé for ``nu = 0.3``, the
    outer circle is then displaced by ``0.07 / 11``:

    >>> import numpy as np
    >>> from fempy import Dirichlet, Mechanics, Rotation, Tie, shapes
    >>> from fempy import materials as M
    >>> def polar(x):
    ...     r, t = x[:, 0], x[:, 1]
    ...     return np.stack([r * np.cos(t), r * np.sin(t)], axis=1)
    >>> d = shapes.rectangle(1.0, np.pi / 3, nx=6, ny=4, etype="quad8",
    ...                      origin=(1.0, 0.0), map=polar)
    >>> m = Mechanics(d, M.Elastic(M.isotropic(1.0, 0.3)), constraints=[
    ...     Tie("bottom", "top", transform=Rotation(np.pi / 3)),
    ...     Dirichlet("left", lambda x: 0.01 * x)])
    >>> u = m.solve()
    >>> outer = np.linalg.norm(u["right"], axis=1)
    >>> bool(np.allclose(outer, 0.07 / 11, rtol=1e-5))
    True
    """

    def __init__(self, angle, axis=(0.0, 0.0, 1.0), center=0.0):
        self.angle = float(angle)
        self.axis = np.asarray(axis, dtype=float)
        self.center = np.asarray(center, dtype=float)

    def matrix(self, ndime):
        """
        Return the rotation matrix.

        Parameters
        ----------
        ndime : int
            Number of dimensions, 2 or 3.

        Returns
        -------
        ndarray
            Matrix ``Q``, ``(ndime, ndime)``.

        Raises
        ------
        ValueError
            In one dimension.

        Examples
        --------
        The matrix of a rotation by 60 degrees in two dimensions is:

        >>> import numpy as np
        >>> from fempy import Rotation
        >>> print(Rotation(np.pi / 3).matrix(2).round(4))
        [[ 0.5   -0.866]
         [ 0.866  0.5  ]]
        """
        c, s = np.cos(self.angle), np.sin(self.angle)
        if ndime == 2:
            return np.array([[c, -s], [s, c]])
        if ndime != 3:
            raise ValueError(f"Rotation in {ndime}D")
        n = self.axis / np.linalg.norm(self.axis)
        W = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
        return c * np.eye(3) + s * W + (1 - c) * np.outer(n, n)

    def __call__(self, x):
        Q = self.matrix(x.shape[1])
        return (x - self.center) @ Q.T + self.center

    def __repr__(self):
        return f"Rotation({self.angle}, axis={self.axis}, " \
               f"center={self.center})"


class Dirichlet:
    """
    Prescribed values of the unknown at nodes.

    The chosen components of the unknown take the values ``value * factor``
    at the nodes. Their degrees of freedom are added to the fixed ones of
    :func:`~fempy.solvers.newton`. After the solve, the constraint holds the
    reactions.

    Parameters
    ----------
    nodes : str, array_like or Domain
        Nodes where the values are prescribed. They are given as one of:

        - The name of a node group, such as a side of
          :func:`shapes.rectangle <fempy.shapes.rectangle>`, or of an element
          group.
        - Node numbers.
        - A boolean mask over the nodes.
        - A domain, such as ``d.boundary["left"]``, for its nodes.
    value : float, array_like or callable, default 0.0
        Prescribed values. They are given as one of:

        - A constant.
        - An array that broadcasts to ``(nnodes, ncomps)``, with the nodes in
          the order of their numbers.
        - A function ``f(x)`` of the coordinates ``(nnodes, ndime)`` of the
          nodes that returns one of those.

        An array of one value per node is accepted as well.
    comps : int or sequence of int, optional
        Components that are prescribed. Default is all of them.
    amplitude : optional
        Scaling of the values in time (see :func:`~fempy.model.amplitude`).
        By default, the values are constant.

    Attributes
    ----------
    factor : float
        Factor of the values, at first 1. A model sets it to the amplitude at
        the time of each solve.
    reaction : array
        Reactions ``(nnodes, ncomps)`` after a solve, None before it. These
        are the forces that the support applies to the body, that is, the
        residual of the internal and external forces and of the multipliers
        of the :class:`Lagrange` constraints.

    Raises
    ------
    ValueError
        When the constraint is solved, if a component is out of range, or if
        two constraints prescribe different values of one degree of freedom.

    Notes
    -----
    The values may be changed between the solves, for load steps. The
    solution then starts from the given unknown, such as that of the last
    step. The change of the values is brought in by a linear step, which is
    the response of the current state to that change. Therefore, the system
    is never evaluated at a state with a jump next to the boundary. As a
    result, large steps converge, also those of plastic flow, where such a
    jump would make the elements at the boundary yield far beyond the
    solution. The same holds for ties, and for the given gradient of a
    :class:`Macro`. The degrees of freedom ``fixed`` of newton keep the
    values of the start as they are.

    The values may be traced by JAX. Examples are a value that is a parameter
    of a function differentiated by :func:`jax.grad`, and a function of the
    coordinates of a moving mesh. The derivatives of the solution include
    them. In the latter case, the function of the coordinates is written with
    :mod:`jax.numpy` or with operators.

    Examples
    --------
    A bar with ``E A = 20000`` and the length 1 is stretched by 0.001, and
    then by 0.002:

    >>> from fempy import Dirichlet, Mechanics, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 0.1, nx=10, ny=1)
    >>> pull = Dirichlet("right", 0.001, comps=0)
    >>> m = Mechanics(d, M.Elastic(M.isotropic(200e3, 0.0)), constraints=[
    ...     Dirichlet("left", comps=0), Dirichlet("bottom", comps=1), pull])
    >>> u = m.solve()
    >>> round(float(pull.reaction.sum()), 6)
    20.0
    >>> pull.value = 0.002
    >>> u = m.solve(u)
    >>> round(float(pull.reaction.sum()), 6)
    40.0

    A temperature is given on the whole boundary by a function. Here it is a
    solution of the equation of steady conduction, ``x^2 - y^2``:

    >>> from fempy import Heat
    >>> d = shapes.rectangle(1.0, 1.0, nx=4, ny=4)
    >>> heat = Heat(d, M.Fourier(1.0), constraints=[
    ...     Dirichlet(d.boundary, lambda x: x[:, 0] ** 2 - x[:, 1] ** 2)])
    >>> T = heat.solve()
    >>> exact = d.x[:, 0] ** 2 - d.x[:, 1] ** 2
    >>> bool(abs(T[:] - exact).max() < 1e-12)
    True
    """

    reaction = _result("reaction")

    def __init__(self, nodes, value=0.0, comps=None, amplitude=None):
        self.nodes = nodes
        self.value = value
        self.comps = comps
        self.amplitude = amplitude
        self.factor = 1.0
        self.reaction = None
        self._override = None           # concrete values (newton AD)
        self._ids = None                # (the resolved ids, kept)

    def __repr__(self):
        return f"Dirichlet({self.nodes!r}, comps={self.comps!r})"

    def resolve(self, u):
        """
        Resolve the nodes, degrees of freedom and values for an unknown.

        Parameters
        ----------
        u : nField
            Unknown.

        Returns
        -------
        nodes : ndarray
            Node numbers ``(nnodes,)``.
        dofs : ndarray
            Degrees of freedom ``(nnodes, ncomps)``.
        values : array
            Values ``(nnodes, ncomps)``, with the factor applied. It is a JAX
            array if the values are traced.

        Raises
        ------
        ValueError
            If a component is out of range.

        Examples
        --------
        The second component is prescribed on the right side of a square:

        >>> from fempy import Dirichlet, nField, shapes
        >>> d = shapes.rectangle(1.0, 1.0, nx=1, ny=1)
        >>> u = nField(d, [0.0, 0.0])
        >>> nodes, dofs, values = Dirichlet("right", 0.1, comps=1).resolve(u)
        >>> nodes.tolist(), dofs.tolist(), values.tolist()
        ([2, 3], [[5], [7]], [[0.1], [0.1]])
        """
        if self._override is not None:
            nodes, dofs, _ = self._resolve(u, values=False)
            return nodes, dofs, self._override
        return self._resolve(u)

    def _ids_on(self, d, k):
        """(node ids, dofs (nnodes, ncomps), comps) on domain d with k
        components a node; kept while the nodes, comps and d's topology
        are the same objects (static: a step resolves its constraints
        several times)."""
        from fempy.domain import Domain
        hit = getattr(self, "_ids", None)
        if hit is not None and hit[0] is d._topo and hit[1] == k and \
                hit[2] is self.nodes and hit[3] is self.comps:
            return hit[4:]
        key = self.nodes
        nodes = np.asarray(key.nodes if isinstance(key, Domain)
                           else d.ngroup(key), dtype=np.intp)
        comps = np.arange(k) if self.comps is None else \
            np.atleast_1d(np.asarray(self.comps, dtype=np.intp))
        if comps.size and (comps.min() < 0 or comps.max() >= k):
            raise ValueError(f"{self}: components {comps} out of range for "
                             f"k={k}")
        dofs = nodes[:, None] * k + comps
        for a in (nodes, dofs, comps):
            a.setflags(write=False)
        self._ids = (d._topo, k, self.nodes, self.comps, nodes, dofs, comps)
        return nodes, dofs, comps

    def _resolve(self, u, values=True, factor=None):
        # (factor: in place of self.factor)
        factor = self.factor if factor is None else factor
        d = u.domain
        k = int(np.prod(u.vshape))
        nodes, dofs, comps = self._ids_on(d, k)
        if not values:
            return nodes, dofs, None
        v = self.value
        if callable(v):
            x = d.coors
            x = x[nodes] if _tracer(x) else \
                np.asarray(x, dtype=float)[nodes]
            v = v(x)
        xp = jnp if _tracer(v, factor) else np
        v = xp.asarray(v, dtype=float)
        if v.ndim > 1 and v.shape[0] == nodes.size:
            v = v.reshape(nodes.size, -1)
        elif v.ndim == 1 and v.size == nodes.size != comps.size:
            v = v[:, None]                      # one value per node
        v = xp.broadcast_to(v * factor, (nodes.size, comps.size))
        return nodes, dofs, v


def _tracer(*xs):
    """Any JAX tracer among the leaves of xs."""
    return any(isinstance(x, jax.core.Tracer)
               for x in jax.tree_util.tree_leaves(xs))


def _apply_dirichlet(cs, u, fixed):
    """u with the values of Dirichlet 'cs' set, fixed + their dofs."""
    if not cs:
        return u, fixed
    parts = [c.resolve(u)[1:] for c in cs]
    traced = _tracer([p[1] for p in parts])
    xp = jnp if traced else np
    idx = np.concatenate([p[0].ravel() for p in parts])
    val = xp.concatenate([xp.ravel(p[1]) for p in parts])
    order = np.argsort(idx, kind="stable")
    idx, val = idx[order], val[order]
    same = idx[1:] == idx[:-1]
    if not traced:                      # (traced: values unknown)
        clash = same & ~np.isclose(val[1:], val[:-1], rtol=1e-12,
                                   atol=0.0)
        if clash.any():
            raise ValueError(f"Dirichlet values differ at dof "
                             f"{idx[1:][clash][0]}")
    keep = np.r_[True, ~same]
    idx, val = idx[keep], val[keep]
    if traced or isinstance(u.data, jax.core.Tracer):
        data = u.data.reshape(-1).at[idx].set(val).reshape(u.shape)
    else:                               # (no eager scatter)
        x = np.array(u.data).reshape(-1)
        x[idx] = val
        data = jnp.asarray(x.reshape(u.shape))
    fixed = np.union1d(np.asarray(fixed, dtype=np.intp), idx)
    return u._new(data), fixed


class Macro:
    r"""
    Macroscopic gradient of a cell, given or unknown.

    The gradient :math:`\mathbf{H}` of the unknown over a cell (a
    representative volume element) drives the constraints that take it as
    their ``macro``. These are :class:`Tie` and :class:`Periodic`,
    :class:`Affine`, :class:`Lagrange`, :class:`MacroEnergy`,
    :class:`Generalized` and :class:`Minimal`. The conjugate of the gradient
    is the flux. It is the average, over the volume of the cell, of the
    derivative of the energy by the gradient of the unknown,

    .. math::

        \boldsymbol{\Sigma} = \frac{1}{V} \int
        \frac{\partial \psi}{\partial \nabla \mathbf{u}} \, dV.

    Each independent component is controlled by one side. Either its gradient
    or its flux is given, and the other is found by the solve.

    Parameters
    ----------
    grad : array_like, optional
        Gradient, ``(k, ndime)`` for an unknown of ``k`` components or
        ``(ndime,)`` for a scalar. It holds NaN for the components whose flux
        is given. It may be left out if all the fluxes are given.
    flux : array_like, optional
        Flux, of the same shape. It holds NaN for the components whose
        gradient is given. It may be left out if the whole gradient is given.
    sym : bool, default True
        Whether the gradient is symmetric, as the strain is. A symmetric pair
        of entries is then one component. With False, all the components are
        independent, as in finite strain and for a scalar.
    volume : float, optional
        Volume of the cell. By default, it is the volume of the domain of the
        unknown. The conditions on the boundary of the cell (:class:`Affine`,
        :class:`Generalized`, :class:`Minimal`) set it to the volume of the
        whole cell with its holes.
    strain, stress : array_like, optional
        Alternative names of ``grad`` and ``flux``.

    Attributes
    ----------
    grad : array
        Gradient, complete after a solve.
    flux : array
        Flux, complete after a solve.
    shape : tuple of int
        Shape of the gradient.
    sym : bool
        Whether the gradient is symmetric.
    volume : float
        Volume, None for that of the domain.

    Raises
    ------
    ValueError
        If a component has neither or both of its sides given, if the two
        shapes differ, or if a symmetric gradient is not square or its given
        values are not symmetric. At a solve, if a given component is NaN.

    See Also
    --------
    fempy.homogenization.apparent : The derivative of the flux by the
        gradient of a cell.
    fempy.assembly.average_stress : The flux of a cell from its residual.

    Notes
    -----
    The gradients and fluxes of the usual problems are:

    ===========================  =======================  ====================
    unknown                      gradient                 flux
    ===========================  =======================  ====================
    displacement, small strain   strain                   stress
    displacement, finite strain  ``F - I`` (sym=False)    first Piola-Kirchhoff
    temperature                  ``grad T`` (sym=False)   ``k grad T``
    ===========================  =======================  ====================

    The flux has the sign of the energy. Therefore, in conduction and in
    diffusion it is minus the physical flux.

    The unknown components are found such that the reactions on them,
    divided by the volume, equal the given fluxes. If all the components are
    given by fluxes, the rigid motion (the constant) of the unknown must be
    fixed. It is fixed by a fixed node or by the conditions (:class:`Minimal`,
    :class:`Generalized`). With ``sym=False`` in mechanics, the rotation must
    be fixed as well, by one component of the gradient off the diagonal.

    A solve reads the given values from ``grad`` and ``flux``. Therefore,
    they may be set between the solves for load steps, such as ``H.strain =
    2 * eps``. The solve starts from the gradient of the last solve. The
    change of the given gradient is brought in by a linear first step, as for
    the values of a :class:`Dirichlet`, so that large steps of plastic cells
    converge.

    The given values may be traced by JAX. Inside the function that is
    differentiated, ``grad`` and ``flux`` then have derivatives after the
    solve. These are the derivatives of the flux by the gradient, that is,
    the effective stiffness, and by the parameters of the materials.
    Afterwards, the attributes hold plain arrays again. With
    ``return_macro=True``, :func:`~fempy.solvers.newton` (and
    :meth:`Model.solve`) also returns them, as ``{Macro: (grad, flux)}``.

    Examples
    --------
    A periodic cell of two layers with the moduli 1 and 3 is stretched along
    the layers under a uniaxial stress:

    >>> import jax
    >>> import numpy as np
    >>> from fempy import Dirichlet, Macro, Mechanics, Periodic, eField
    >>> from fempy import materials as M, shapes
    >>> d = shapes.rectangle(1.0, 1.0, nx=4, ny=4)
    >>> E = eField(d, np.where(d.xe[:, 1] < 0.5, 1.0, 3.0))
    >>> law = M.Elastic(M.isotropic(E, 0.25))
    >>> def cell(H):
    ...     return Mechanics(d, law, constraints=[
    ...         Periodic("left", "right", macro=H),
    ...         Periodic("bottom", "top", macro=H), Dirichlet([0])])
    >>> nan = np.nan
    >>> H = Macro(strain=[[0.01, nan], [nan, nan]],
    ...           stress=[[nan, 0.0], [0.0, 0.0]])
    >>> m = cell(H)
    >>> u = m.solve()
    >>> round(float(H.stress[0, 0]), 6), round(float(H.strain[1, 1]), 6)
    (0.021333, -0.003333)

    The stress is ``2 / (1 - 0.25^2) 0.01``, with the mean of the moduli.
    The effective stiffness is the derivative of the stress by the strain.
    Its shear modulus is the harmonic mean of those of the layers, 0.4 and
    1.2:

    >>> H = Macro(strain=np.zeros((2, 2)))
    >>> m = cell(H)
    >>> def stress(eps):
    ...     H.strain = eps
    ...     u, macro = m.solve(return_macro=True)
    ...     return macro[H][1]
    >>> C = jax.jacfwd(stress)(np.zeros((2, 2)))
    >>> round(float(C[0, 1, 0, 1]), 6)
    0.6
    """

    def __init__(self, grad=None, flux=None, sym=True, volume=None,
                 strain=None, stress=None):
        for a, b, name in ((grad, strain, "grad/strain"),
                           (flux, stress, "flux/stress")):
            if a is not None and b is not None:
                raise ValueError(f"Macro: give {name} once")
        grad = strain if grad is None else grad
        flux = stress if flux is None else flux
        given = [np.asarray(a, dtype=float) for a in (grad, flux)
                 if a is not None]
        if not given:
            raise ValueError("Macro needs grad (strain) or flux (stress)")
        shape = given[0].shape
        if any(a.shape != shape for a in given) or len(shape) not in (1, 2):
            raise ValueError(f"Macro: grad and flux of one shape (ndime,) "
                             f"or (k, ndime); got {[a.shape for a in given]}")
        full = np.full(shape, np.nan)
        e = full.copy() if grad is None else np.asarray(grad, float)
        t = full.copy() if flux is None else np.asarray(flux, float)
        if sym and (len(shape) != 2 or shape[0] != shape[1]):
            raise ValueError(f"Macro: sym=True needs a square shape, got "
                             f"{shape} (use sym=False)")
        if sym:
            n = shape[0]
            comps = [(i, j) for i in range(n) for j in range(i, n)]
        else:
            comps = list(np.ndindex(shape))
        basis = np.zeros((len(comps),) + shape)
        fixed = []
        for c, ij in enumerate(comps):
            idx = [ij, ij[::-1]] if sym and ij[0] != ij[1] else [ij]
            for i in idx:
                basis[(c,) + i] = 1.0
            ev = {e[i] for i in idx if not np.isnan(e[i])}
            tv = {t[i] for i in idx if not np.isnan(t[i])}
            if len(ev) > 1 or len(tv) > 1:
                raise ValueError(f"Macro: component {ij} not symmetric")
            if len(ev) == len(tv):
                raise ValueError(f"Macro: component {ij} needs either its "
                                 "grad (strain) or its flux (stress), not "
                                 "both, not neither")
            fixed.append(bool(ev))
        self.sym = sym
        self.shape = shape
        self.volume = volume
        self._given = {}                    # traced controls (see _given_of)
        self.grad, self.flux = e, t
        self._basis = basis
        self._mult = basis.reshape(len(comps), -1).sum(1)
        self._fixed = np.array(fixed)
        self._override = None               # concrete controls (newton AD)
        self._z = None                      # solution, for a warm start

    grad = _result("grad")
    flux = _result("flux")

    def _given_of(self, name):
        """The 'grad' or 'flux' that gives the controlled components: as
        set, also after a solve has put its results there: the plain ones
        hold the same values of these components, but not the derivatives
        of traced ones, kept in _given for the steps that follow inside
        the same transformation."""
        from fempy._jax import traces
        v = self._given.get(name)
        if v is not None and any(t is v._trace for t in traces()):
            return v
        return self.__dict__["_" + name]

    def _given_traced(self):
        """{name: value} of the traced 'grad' and 'flux' given."""
        got = {n: self._given_of(n) for n in ("grad", "flux")}
        return {n: v for n, v in got.items()
                if isinstance(v, jax.core.Tracer)}

    _STATE = ("_grad", "_flux", "_fixed", "_z", "_override", "_live",
              "_given")

    def _saved(self):
        """The controls and results, for _restore."""
        got = {n: self.__dict__.get(n) for n in self._STATE}
        return {n: dict(v) if isinstance(v, dict) else v
                for n, v in got.items()}

    def _restore(self, saved):
        self.__dict__.update(saved)

    @property
    def strain(self):
        """Gradient, as ``grad``."""
        return self.grad

    @strain.setter
    def strain(self, value):
        self.grad = value

    @property
    def stress(self):
        """Flux, as ``flux``."""
        return self.flux

    @stress.setter
    def stress(self, value):
        self.flux = value

    def __repr__(self):
        return f"Macro(shape={self.shape}, sym={self.sym})"

    @property
    def ncomp(self):
        """Number of the independent components."""
        return len(self._mult)

    def _components(self, H, xp=np):
        """The independent components (ncomp,) of an array H of this
        shape: the mean of the symmetric pairs (sym; derivatives with
        respect to H then minor-symmetric); NaN entries count as 0."""
        H = xp.asarray(H, dtype=float).reshape(-1)
        H = xp.where(xp.isnan(H), 0.0, H)
        return xp.asarray(self._basis.reshape(self.ncomp, -1)) @ H / \
            self._mult

    def _controls(self, xp=np):
        """The controlled components (ncomp,): grad where
        gradient-controlled, flux where flux-controlled, read from the
        attributes at each solve (load steps: set them between solves)."""
        if self._override is not None:
            return self._override
        g = self._components(self._given_of("grad"), xp)
        f = self._components(self._given_of("flux"), xp)
        return xp.where(xp.asarray(self._fixed), g, f)

    def _check_controls(self):
        """The controlled entries of grad / flux given (not NaN)."""
        import jax
        size = int(np.prod(self.shape))
        for name, a, on in (
                ("grad (strain)", self._given_of("grad"), self._fixed),
                ("flux (stress)", self._given_of("flux"), ~self._fixed)):
            if isinstance(a, jax.core.Tracer):
                continue
            v = np.asarray(a, dtype=float).reshape(-1)
            if v.size != size:
                raise ValueError(f"{self}: {name} of {v.size} entries, "
                                 f"shape {self.shape} expected")
            used = (self._basis[on].reshape(int(on.sum()), size) != 0
                    ).any(0)
            if np.isnan(v[used]).any():
                raise ValueError(f"{self}: {name} has NaN in a component "
                                 "it controls")


def _find_macros(constraints):
    """The Macro objects among 'constraints' (and their 'macro'), once."""
    found = []

    def add(m):
        if isinstance(m, Macro) and all(m is not f for f in found):
            found.append(m)
    for c in constraints:
        add(c)
        add(getattr(c, "macro", None))
    return found


class _Macros:
    """The Macro objects of a newton call: z = all their components."""

    def __init__(self, constraints, u):
        found = _find_macros(constraints)
        self.macros = found
        self.offset = {}
        z, free, load, old = [], [], [], []
        vol = None
        for m in found:
            self.offset[id(m)] = sum(len(a) for a in z)
            if m.volume is None and vol is None:
                from fempy.fields import eField
                vol = float(eField(u.domain, 1.0).ongauss.integrate())
            V = vol if m.volume is None else float(m.volume)
            if m._override is None:
                m._check_controls()
            ctl = np.asarray(m._controls(), dtype=float)
            zi = np.where(m._fixed, ctl, 0.0) if m._z is None \
                else m._z.copy()
            old.append(np.zeros_like(zi) if m._z is None else m._z.copy())
            zi[m._fixed] = ctl[m._fixed]
            z.append(zi)
            free.append(~m._fixed)
            load.append(np.where(m._fixed, 0.0, m._mult * V * ctl))
            m._V = V
        cat = (lambda a: np.concatenate(a)) if found else (
            lambda a: np.zeros(0))
        self.z = cat(z)
        self.z_old = cat(old)      # of the previous solve (0: none)
        self.free = cat(free).astype(bool)
        self.load = cat(load)
        self.nz = self.z.size

    def columns(self, m, dx, k):
        """d(H dx)/dz of Macro m at offsets dx (n, ndime): (n, k, nz)."""
        if m.shape[-1] != dx.shape[1] or int(np.prod(m.shape)) // \
                m.shape[-1] != k:
            raise ValueError(f"{m} for a field with {k} components in "
                             f"{dx.shape[1]}D")
        cols = np.zeros((dx.shape[0], k, self.nz))
        o = self.offset[id(m)]
        basis = m._basis.reshape(m.ncomp, k, -1)
        cols[:, :, o:o + m.ncomp] = np.einsum("cab,nb->nac", basis, dx)
        return cols

    def results(self, fz):
        """(macro, grad, flux, z) per Macro from the reactions fz."""
        out = []
        for m in self.macros:
            o = self.offset[id(m)]
            z = self.z[o:o + m.ncomp]
            s = fz[o:o + m.ncomp] / (m._mult * m._V)
            out.append((m, np.tensordot(z, m._basis, 1),
                        np.tensordot(s, m._basis, 1), z.copy()))
        return out


class Tie:
    r"""
    Linear relations between the nodes of two groups.

    Each slave node is linked to a master node by

    .. math::

        \mathbf{u}_s = \mathbf{R} \, \mathbf{u}_m + \mathbf{b},

    and the slaves are eliminated from the system. The nodes are paired by
    their positions. Ties model periodicity (:class:`Periodic`),
    antiperiodicity (``R=-1``) and cyclic symmetry (``transform=``
    :class:`Rotation`). They also join parts of a mesh whose nodes match in
    position but are not shared.

    Parameters
    ----------
    master, slave : str, array_like or Domain
        Nodes of the two groups. They are given as names of node groups, node
        numbers, boolean masks over the nodes, or domains for their nodes,
        such as ``d.boundary["left"]``.
    transform : array_like, Rotation or callable, optional
        Map of the master points onto their slaves, by which the nodes are
        paired. It is one of:

        - A shift vector.
        - A :class:`Rotation`.
        - A function of points ``(n, ndime)`` that returns points.

        By default, it is the translation between the centroids of the
        groups.
    R : float or array_like, optional
        Matrix ``R`` for an unknown of ``k`` components. It is a number, one
        number per component ``(k,)``, or a matrix ``(k, k)``. By default, it
        is the identity, or the matrix of a Rotation for a vector unknown.
    b : array_like or callable, optional
        Offset ``b``. It is a constant with the value shape of the unknown,
        or a function ``f(xs, xm)`` of the slave and master points that
        returns one offset per pair. By default, it is zero.
    macro : Macro or array_like, optional
        Macroscopic gradient ``H``, which adds ``H (x_s - x_m)`` to the
        offset. An array is a given gradient.
    match : bool, default True
        Whether the nodes are paired by their positions. With False, the
        first master is paired with the first slave and so on, in the order
        in which the node numbers are given.
    tol : float, default 1e-6
        Tolerance of the pairing, relative to the size of the domain.

    Attributes
    ----------
    lam : array
        Multipliers ``(npairs, k)`` after a solve, in the order of
        :meth:`pairs`, None before a solve. The tie applies the force ``R^T
        lam`` to the master node and ``-lam`` to the slave.

    Raises
    ------
    TypeError
        If ``b`` is a Macro.
    ValueError
        When the tie is solved, if the nodes do not pair, if ``R`` is
        singular or of a wrong shape, or if the ties contradict each other or
        the prescribed values (see Notes).

    See Also
    --------
    Periodic : Ties by a translation.
    Affine : Nodes that follow a linear field.

    Notes ----- The ties of a system are resolved together when the solve
    starts. A node may be tied more than once, as the corner of a periodic cell
    is. The nodes linked to each other form a class, with one node as its
    representative, which the others follow. A fixed component of any node of a
    class gives an equation for the representative, and the components that it
    determines are fixed in the whole class. A closed loop of ties determines
    the components on which it acts. For example, an antiperiodic corner is
    zero, and so are the components of a vector normal to the axis of a
    rotation, at a node on the axis. Loops and prescribed values that
    contradict each other are errors.

    The start of the solve is projected onto the ties. The solved system is
    :math:`\mathbf{T}^T \mathbf{K} \mathbf{T}`, with :math:`\mathbf{u} =
    \mathbf{T} \tilde{\mathbf{u}} + \mathbf{c}` in terms of the values
    :math:`\tilde{\mathbf{u}}` of the representatives.
    It is symmetric if ``K`` is, so that every solver accepts it.

    Where the ties close a loop, only the sum of the forces at a node is
    unique. Their split among the ties follows from the order in which the
    ties are resolved.

    The pairing and the offsets of a Macro are not differentiated with
    respect to the coordinates of the nodes.

    Examples
    --------
    A source acts over half a wave in a periodic medium. The next half is its
    negative, so that the temperature is antiperiodic. The solution of
    ``-T'' = pi^2 sin(pi x + 0.3)`` is ``sin(pi x + 0.3)``:

    >>> import jax.numpy as jnp
    >>> from fempy import Heat, Load, Tie, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 0.05, nx=20, ny=1, etype="quad8")
    >>> def exact(x):
    ...     return jnp.sin(jnp.pi * x[..., 0] + 0.3)
    >>> source = d.xg.map(lambda x: jnp.pi ** 2 * exact(x))
    >>> tie = Tie("left", "right", R=-1.0)
    >>> heat = Heat(d, M.Fourier(1.0), constraints=[tie],
    ...             loads=[Load(d, source)])
    >>> T = heat.solve()
    >>> bool(abs(T[:] - exact(d.x[:])).max() < 1e-6)
    True
    """

    lam = _result("lam")

    def __init__(self, master, slave, transform=None, R=None, b=None,
                 macro=None, match=True, tol=1e-6):
        if isinstance(b, Macro):
            raise TypeError("pass a Macro as macro=, not as the offset")
        self.master = master
        self.slave = slave
        self.transform = transform
        self.R = R
        self.b = b
        self.macro = _as_macro(macro)
        self.match = match
        self.tol = tol
        self.lam = None

    def __repr__(self):
        return (f"{type(self).__name__}({self.master!r}, {self.slave!r}, "
                f"transform={self.transform!r})")

    def _nodes(self, d, key):
        from fempy.domain import Domain
        if isinstance(key, Domain):         # e.g. d.boundary: its nodes
            return np.asarray(key.nodes, dtype=np.intp)
        if not self.match and not isinstance(key, str):
            key = np.asarray(key)
            if key.dtype != bool:           # keep the given order
                return key.astype(np.intp).reshape(-1)
        return np.asarray(d.ngroup(key), dtype=np.intp)

    def pairs(self, d):
        """
        Return the paired nodes on a domain.

        Parameters
        ----------
        d : Domain
            Domain on which the nodes are paired.

        Returns
        -------
        master, slave : ndarray
            Node numbers of the pairs, ``(npairs,)`` each.

        Raises
        ------
        ValueError
            If the numbers of the nodes differ, or if a master has no slave
            within the tolerance.

        Examples
        --------
        The nodes of the left and the right sides of a square are paired:

        >>> from fempy import Tie, shapes
        >>> d = shapes.rectangle(1.0, 1.0, nx=2, ny=2)
        >>> master, slave = Tie("left", "right").pairs(d)
        >>> master.tolist(), slave.tolist()
        ([0, 1, 2], [6, 7, 8])
        """
        m, s = self._nodes(d, self.master), self._nodes(d, self.slave)
        if m.size != s.size:
            raise ValueError(f"{self}: {m.size} master and {s.size} slave "
                             "nodes")
        if not self.match:
            return m, s
        from scipy.spatial import cKDTree
        x = np.asarray(d.coors, dtype=float)
        xm, xs = x[m], x[s]
        t = self.transform
        if t is None:
            xm = xm + (xs.mean(0) - xm.mean(0))
        elif callable(t):
            xm = np.asarray(t(xm), dtype=float)
        else:
            xm = xm + np.asarray(t, dtype=float)
        h = np.ptp(x, axis=0).max() if len(x) else 1.0
        dist, j = cKDTree(xs).query(xm)
        bad = dist > self.tol * h
        if bad.any() or np.unique(j).size != j.size:
            n = int(bad.sum()) or j.size - np.unique(j).size
            raise ValueError(f"{self}: {n} master nodes without a matching "
                             f"slave node (tol={self.tol})")
        return m, s[j]

    def _R(self, d, k):
        R, t = self.R, self.transform
        if R is None:
            if isinstance(t, Rotation):
                if k == 1:
                    return np.eye(1)
                if k == d.ndime:
                    return t.matrix(d.ndime)
                raise ValueError(f"{self}: give R for a rotation of a field "
                                 f"with {k} components")
            return np.eye(k)
        R = np.asarray(R, dtype=float)
        if R.ndim == 0:
            return R * np.eye(k)
        if R.shape == (k,):
            return np.diag(R)
        if R.shape == (k, k):
            return R
        raise ValueError(f"{self}: R of shape {R.shape}, expected (), "
                         f"({k},) or ({k}, {k})")

    def _offsets(self, d, s, m):
        """Point differences the offset b acts on, (n, ndime)."""
        x = np.asarray(d.coors, dtype=float)
        return x[s] - x[m]

    def _edges(self, d, k, Z):
        """
        Slave and master ids, R (n, k, k) and b (n, k, 1 + nz) of the
        pairs: b[..., 0] constant, b[..., 1:] its derivative by the macro
        components z (_Macros 'Z').
        """
        m, s = self.pairs(d)
        R = self._R(d, k)
        if np.linalg.matrix_rank(R) < k:
            raise ValueError(f"{self}: R must be invertible")
        n = m.size
        b = np.zeros((n, k, 1 + Z.nz))
        if self.macro is not None:
            b[:, :, 1:] = Z.columns(self.macro, self._offsets(d, s, m), k)
        if callable(self.b):
            x = np.asarray(d.coors, dtype=float)
            b[:, :, 0] = np.asarray(self.b(x[s], x[m]),
                                    dtype=float).reshape(n, k)
        elif self.b is not None:
            b[:, :, 0] += np.asarray(self.b, dtype=float).reshape(-1)
        return s, m, np.broadcast_to(R, (n, k, k)), b


class Periodic(Tie):
    r"""
    Periodicity between two sides.

    The slave nodes are translated from the master nodes. Their values differ
    by a jump, :math:`\mathbf{u}_s = \mathbf{u}_m +
    [\![ \mathbf{u} ]\!]`, which is zero by default. A cell is periodic in
    each direction with one Periodic per pair of its opposite sides.

    Parameters
    ----------
    master, slave : str, array_like or Domain
        Nodes of the two sides, as in :class:`Tie`. The mesh must be
        periodic, with the same nodes on both sides.
    shift : array_like, optional
        Translation from the masters to the slaves. Default is the
        translation between their centroids.
    jump : array_like or callable, optional
        Jump. It is a constant, or a function ``f(xs, xm)`` of the slave and
        master points that returns one jump per pair.
    macro : Macro or array_like, optional
        Macroscopic gradient ``H`` of the cell, which adds the jump
        ``H (x_s - x_m)``, such as the jump of an average strain. An array is
        a given gradient.
    match, tol : optional
        Options of the pairing, as in :class:`Tie`.

    Attributes
    ----------
    lam : array
        Multipliers of the pairs after a solve, as in :class:`Tie`.

    See Also
    --------
    Macro : An example of a periodic cell.

    Notes
    -----
    Periodicity leaves the constant (the translation) of the unknown free.
    It is fixed by a node, for example by ``Dirichlet([0])`` at a corner.

    Examples
    --------
    A periodic wall consists of two layers with the conductivities 1 and 3.
    The temperature falls by 1 over the period. The flux through the wall is
    that of the layers in series, 1.5, here times the height 0.1:

    >>> import numpy as np
    >>> from fempy import Dirichlet, Heat, Periodic, eField, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 0.1, nx=10, ny=1)
    >>> k = eField(d, np.where(d.xe[:, 0] < 0.5, 1.0, 3.0))
    >>> sides = Periodic("left", "right", jump=-1.0)
    >>> heat = Heat(d, M.Fourier(k), constraints=[sides,
    ...                                           Dirichlet([0], 5.0)])
    >>> T = heat.solve()
    >>> T["right"].round(6).tolist()
    [4.0, 4.0]
    >>> round(float(sides.lam.sum()), 6)
    0.15
    """

    def __init__(self, master, slave, shift=None, jump=None, macro=None,
                 match=True, tol=1e-6):
        super().__init__(master, slave, transform=shift, b=jump,
                         macro=macro, match=match, tol=tol)


class Affine(Tie):
    r"""
    Nodes that follow a linear field: the kinematic uniform conditions.

    The nodes take the values

    .. math::

        \mathbf{u} = \mathbf{H} (\mathbf{x} - \mathbf{x}_c)

    of the macroscopic gradient ``H``, given or unknown. On the boundary of a
    cell, these are the kinematic uniform conditions, the stiffest ones (see
    :mod:`fempy.constraints`). The values are eliminated from the system, as
    those of tied nodes are.

    Parameters
    ----------
    nodes : str, array_like or Domain
        Nodes that follow the field. They are given as the name of a node
        group, node numbers, a boolean mask, or a domain. For a cell, they
        are its outer boundary, such as ``d.boundary``.
    macro : Macro or array_like
        Gradient ``H``. It is a :class:`Macro`, or an array ``(k, ndime)``,
        or ``(ndime,)`` for a scalar unknown, as a given gradient.
    center : array_like, default 0.0
        Point ``x_c``, where the field is zero.
    volume : float, optional
        Volume of the whole cell, with its holes, to which the flux of the
        Macro refers. If ``nodes`` is a boundary, the volume is found as in
        :class:`Generalized`, and it must be given if holes cut that
        boundary. For other nodes, it is the volume of the Macro.

    Attributes
    ----------
    lam : array
        Multipliers after a solve, one row per node. They are minus the
        forces applied to the nodes.
    volume : float
        Volume, None if it is that of the Macro.

    Raises
    ------
    ValueError
        If the volume differs from that of the Macro, or if it is needed and
        not given.

    See Also
    --------
    Generalized, Minimal : Softer conditions of a cell.

    Notes
    -----
    With ``d.boundary`` of a cell with holes, the walls of the holes follow
    the field as well, and the volume is that of the solid. For free holes,
    ``nodes`` is the outer boundary only, and the volume is that of the
    whole cell.

    Examples
    --------
    A cell has an inclusion with the conductivity 10 in the middle. Its
    effective conductivity is below the mean of the conductivities, 3.25:

    >>> import numpy as np
    >>> from fempy import Affine, Heat, Macro, eField, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 1.0, nx=4, ny=4)
    >>> inside = (abs(d.xe[:] - 0.5) < 0.25).all(axis=1)
    >>> k = eField(d, np.where(inside, 10.0, 1.0))
    >>> H = Macro(grad=[1.0, 0.0], sym=False)
    >>> cell = Heat(d, M.Fourier(k), constraints=[Affine(d.boundary, H)])
    >>> T = cell.solve()
    >>> round(float(H.flux[0]), 4)
    1.596
    """

    def __init__(self, nodes, macro, center=0.0, volume=None):
        from fempy.domain import Domain
        super().__init__(None, nodes, macro=macro)
        self.center = np.asarray(center, dtype=float)
        m = self.macro if isinstance(macro, Macro) else None
        self.volume = None
        if isinstance(nodes, Domain) and nodes.pelem is not None and \
                m is not None:
            closed = _closed(nodes)
            self.volume = _cell_volume(nodes, volume, m, "Affine", closed,
                                       required=not closed)
        elif volume is not None and m is not None:
            if m.volume is not None and not np.isclose(float(volume),
                                                       float(m.volume)):
                raise ValueError(f"Affine: volume {float(volume)} and the "
                                 f"Macro's {float(m.volume)} differ")
            self.volume = m.volume = float(volume)

    def __repr__(self):
        return f"Affine({self.slave!r}, {self.macro!r})"

    def pairs(self, d):
        """
        Return the nodes on a domain.

        Parameters
        ----------
        d : Domain
            Domain of the nodes.

        Returns
        -------
        master, slave : ndarray
            Node numbers. The slaves are the nodes, and their master is the
            ground, numbered ``d.nnode``.
        """
        s = self._nodes(d, self.slave)
        return np.full(s.size, d.nnode), s      # master: the ground

    def _offsets(self, d, s, m):
        return np.asarray(d.coors, dtype=float)[s] - self.center


def _as_macro(H):
    """None, a Macro, or an array as a fixed Macro(grad=H)."""
    if H is None or isinstance(H, Macro):
        return H
    H = np.asarray(H, dtype=float)
    return Macro(grad=H, sym=H.ndim == 2 and H.shape[0] == H.shape[1])


_LAGRANGE_FNS = {}     # value_key(g) -> {jit: fn} (see Lagrange._fn)


def _macro_key(m):
    """The structure of a Macro that compiled code depends on (its
    shape, symmetry and controls), not the object: a cell built again
    with a Macro of its own reuses the compiled parts."""
    if m is None:
        return None
    return (tuple(m.shape), bool(m.sym), np.asarray(m._fixed).tobytes())


def _cached_key(obj, names):
    """value_key of obj's attributes 'names', kept on obj while they are
    the same objects."""
    from fempy.pytree import value_key
    objs = tuple(getattr(obj, n) for n in names)
    got = obj.__dict__.get("_vkey")
    if got is None or any(a is not b for a, b in zip(got[0], objs)):
        got = obj._vkey = (objs, tuple(value_key(o) for o in objs))
    return got[1]


def _lagrange_fn(g, jit):
    import jax
    import jax.numpy as jnp

    def fn(u):
        def flat(x):
            v = jnp.ravel(jnp.asarray(g(u._new(x))))
            return v, v
        B, val = jax.jacrev(flat, has_aux=True)(u.data)
        return val, B.reshape(val.size, -1)
    return jax.jit(fn) if jit else fn


class Lagrange:
    r"""
    Equations enforced by Lagrange multipliers.

    A stationary point of the energy is found under the equations
    :math:`\mathbf{g}(\mathbf{u}) = 0`,

    .. math::

        \mathbf{r}(\mathbf{u}) + \mathbf{B}^T \boldsymbol{\lambda} = 0,
        \quad \mathbf{g}(\mathbf{u}) = 0, \quad
        \mathbf{B} = \frac{\partial \mathbf{g}}{\partial \mathbf{u}},

    where ``B`` is found by automatic differentiation.

    Parameters
    ----------
    g : callable
        Function ``g(u)`` of the unknown, an :class:`~fempy.fields.nField`,
        written with JAX. It returns a number or an array of independent
        equations. For example, a symmetric tensor in two dimensions gives 3
        equations, not 4.
    macro : Macro or array_like, optional
        Macroscopic gradient ``H``. The equations are then ``g(u) = H``, for
        its independent components. If ``H`` is symmetric, the values of
        ``g`` must be symmetric as well.
    hessian : callable, optional
        Function ``hessian(u, W)`` that returns the matrix of the second
        derivatives of ``sum(W * g(u))`` by ``u``. Here ``W`` are multipliers
        with the shape of ``g``. It is needed only if ``g`` is nonlinear (see
        Notes). :meth:`integral` gives it.
    macro_map : callable, optional
        Linear function of ``H``, used in place of ``H``. The equations are
        then ``g(u) = macro_map(H)``. It takes and returns an array with the
        shape of ``H``.

    Attributes
    ----------
    lam : array
        Multipliers after a solve, with the shape of ``g(u)`` or of ``H``.
        They are minus the generalized reactions, such as ``-V`` times the
        average stress for equations of the average strain. The next solve
        starts from them, unless they are set to None.
    affine : bool
        Whether ``g`` is known to be affine in ``u``. Default is False. If it
        is set to True, the cells with linear laws may be solved in one batch
        by :func:`~fempy.homogenization.apparent`.

    Raises
    ------
    ValueError
        If ``macro_map`` is given without ``macro``. At a solve, if ``g`` is
        not symmetric for a symmetric ``H``, or if an equation has no
        gradient at the start, such as the integral of ``u^2`` at ``u = 0``.

    See Also
    --------
    Minimal : The average gradient of a cell prescribed by multipliers.

    Notes
    -----
    A direct solver solves the bordered system

    .. math::

        \begin{bmatrix} \mathbf{K} & \mathbf{B}^T \\
        \mathbf{B} & 0 \end{bmatrix},

    which may be regular where ``K`` alone is not, for example if the
    equation fixes the constant of the unknown. The iterative solvers ("cg",
    "amg") use the Schur complement. They take one solve with ``K`` for each
    equation and one more, for which ``K`` must be regular.

    The second derivatives of ``g`` enter the tangent only through
    ``hessian``. Without it, the convergence is quadratic for a linear ``g``
    and linear for a nonlinear one. Moreover, the derivatives of the solution
    then miss that term.

    Examples
    --------
    A plate is heated by the flux 1 at its left side and cooled by it at the
    right one. The temperature is found up to a constant, which is set by its
    mean, 20:

    >>> from fempy import Heat, Lagrange, Load, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 1.0, nx=4, ny=4)
    >>> mean = Lagrange(lambda T: T.integrate() - 20.0)
    >>> heat = Heat(d, M.Fourier(2.0), constraints=[mean],
    ...             loads=[Load("left", 1.0), Load("right", -1.0)])
    >>> T = heat.solve()
    >>> round(float(T["left"][0]), 6), round(float(T["right"][0]), 6)
    (20.25, 19.75)

    The multiplier is the heat taken out per area to balance the fluxes. Here
    it is zero:

    >>> bool(abs(mean.lam) < 1e-9)
    True
    """

    affine = False
    lam = _result("lam")

    def __init__(self, g, macro=None, hessian=None, macro_map=None):
        self.g = g
        self.macro = _as_macro(macro)
        self.hessian = hessian
        if macro_map is not None and self.macro is None:
            raise ValueError("Lagrange: macro_map needs a macro")
        self.macro_map = macro_map
        self.lam = None
        self._fns = {}
        self._checked = False

    # (hashed by value: g, hessian, macro_map and the structure of the
    # macro; a constraint made again, e.g. at each build of a cell,
    # reuses newton's compiled parts)
    def _key(self):
        return _cached_key(self, ("g", "hessian", "macro_map")) + \
            (_macro_key(self.macro),)

    def __hash__(self):
        return hash(self._key())

    def __eq__(self, other):
        return self is other or (isinstance(other, Lagrange)
                                 and self._key() == other._key())

    @classmethod
    def integral(cls, d, phi, *params, value=0.0, macro=None,
                 macro_map=None):
        r"""
        Create an equation of an integral over a domain.

        .. math::

            \mathbf{g}(\mathbf{u}) = \int \boldsymbol{\varphi}(\mathbf{u},
            \nabla \mathbf{u}, \mathbf{x}) \, dV - \bar{\mathbf{g}}

        The second derivatives enter the tangent. Therefore, the convergence
        is quadratic also for a nonlinear function.

        Parameters
        ----------
        d : Domain
            Domain of the integral, possibly a boundary.
        phi : callable
            Function ``phi(u, gu, x, *params)`` at a point, as in
            :func:`~fempy.assembly.energy`. Its values may have any shape.
        *params : optional
            Parameters of ``phi``, such as fields.
        value : float or array_like, default 0.0
            Value :math:`\bar{\mathbf{g}}` of the integral.
        macro, macro_map : optional
            Macroscopic gradient and its map, as in :class:`Lagrange`.

        Returns
        -------
        Lagrange
            Constraint of the equation.

        Examples
        --------
        The first mode of a string with fixed ends makes the energy
        ``int u'^2 / 2`` stationary under ``int u^2 = 1``. Its multiplier is
        ``-omega^2 / 2``, with ``omega^2 = pi^2``, which is about 9.8696:

        >>> from fempy import Dirichlet, Lagrange, energy, nField, newton
        >>> from fempy import residual, shapes, tangent
        >>> d = shapes.line(1.0, nx=10, etype="line3")
        >>> string = energy(lambda u, gu, x: 0.5 * gu @ gu)
        >>> unit = Lagrange.integral(d, lambda u, gu, x: u ** 2, value=1.0)
        >>> start = nField(d, d.x[:, 0] * (1.0 - d.x[:, 0]))
        >>> def system(u):
        ...     return residual(d, string, u), tangent(d, string, u)
        >>> u = newton(system, start, constraints=[
        ...     unit, Dirichlet("left"), Dirichlet("right")])
        >>> round(-2.0 * float(unit.lam), 3)
        9.87
        """
        import jax.numpy as jnp
        from fempy.assembly import energy, functional, tangent
        shift = np.asarray(value, dtype=float)

        def g(u):
            return functional(d, phi, u, *params) - shift

        def hessian(u, W):
            def psi(u, gu, x, W, *p):
                return jnp.sum(W * phi(u, gu, x, *p))
            return tangent(d, energy(psi), u, W, *params)

        c = cls(g, macro=macro, hessian=hessian, macro_map=macro_map)
        c.phi, c.domain = phi, d
        return c

    def __repr__(self):
        return f"Lagrange({getattr(self.g, '__name__', self.g)!r})"

    def _rows(self):
        """Flat indices of the constrained components of h (None: all)."""
        t = self.macro
        if t is None:
            return None
        return t._basis.reshape(t.ncomp, -1).argmax(1)

    def _fn(self, jit):
        """(u) -> (h flat, B (len(h), ndof)), JAX arrays, all of h; one per
        function g (shared by the constraints of it: a constraint made
        again, e.g. at each build of a model, compiles once)."""
        if jit not in self._fns:
            from fempy.pytree import value_key
            try:
                fns = _LAGRANGE_FNS.setdefault(value_key(self.g), {})
            except TypeError:           # (an unhashable g: its own)
                fns = {}
            if jit not in fns:
                fns[jit] = _lagrange_fn(self.g, jit)
            self._fns[jit] = fns[jit]
        return self._fns[jit]

    def _eval(self, fn, u):
        """(h, B) of the constrained components at u."""
        h, B = fn(u)
        rows = self._rows()
        if rows is None:
            return h, B
        t = self.macro
        if h.size != int(np.prod(t.shape)):
            raise ValueError(f"{self}: h of size {h.size} for a macro "
                             f"gradient of shape {t.shape}")
        if t.sym and not self._checked:
            n = t.shape[0]
            i, j = np.triu_indices(n, 1)
            a, b = i * n + j, j * n + i
            Bn, hn = np.asarray(B), np.asarray(h)
            scale = max(np.abs(Bn).max(initial=0), 1e-300)
            if (np.abs(Bn[a] - Bn[b]).max(initial=0) > 1e-10 * scale
                    or not np.allclose(hn[a], hn[b])):
                raise ValueError(f"{self}: h is not symmetric; use its "
                                 "symmetric part, or Macro(sym=False)")
            self._checked = True
        return h[rows], B[rows]

    def _shape(self, u):
        import jax
        return jax.eval_shape(lambda x: self.g(u._new(x)), u.data).shape

    def _bz(self, m, Z):
        """dg/dz (m, nz): -1 on the macro components (-macro_map of
        each component's basis tensor)."""
        Bz = np.zeros((m, Z.nz))
        t = self.macro
        if t is None:
            return Bz
        o = Z.offset[id(t)]
        if self.macro_map is None:
            Bz[np.arange(m), o + np.arange(m)] = -1.0
            return Bz
        A = np.stack([np.asarray(self.macro_map(b), dtype=float).reshape(-1)
                      for b in t._basis], 1)
        if A.shape[0] != int(np.prod(t.shape)):
            raise ValueError(f"{self}: macro_map of H {t.shape} returns "
                             f"{A.shape[0]} entries, not {t.shape}")
        Bz[:, o:o + t.ncomp] = -A[self._rows()]
        return Bz

    def _weights(self, lam, u):
        """lam (m,) as weights W in the shape of g: lam . g = sum W g."""
        W = np.zeros(int(np.prod(self._shape(u))))
        rows = self._rows()
        W[slice(None) if rows is None else rows] = lam
        return W.reshape(self._shape(u))

    def _shaped(self, lam, u):
        """Multipliers lam (m,) in the shape of g."""
        t = self.macro
        if isinstance(t, Macro):
            xp = jnp if isinstance(lam, jax.Array) else np
            return xp.tensordot(lam / t._mult, t._basis, 1)
        return lam.reshape(self._shape(u))


class MacroEnergy:
    r"""
    Energy of the unknown and of a macroscopic gradient.

    The energy

    .. math::

        U(\mathbf{u}, \mathbf{H}) = \int \psi(\mathbf{u}, \nabla
        \mathbf{u}, \mathbf{x}, \mathbf{H}) \, dV

    is added to the energy of the system. An example is the energy of springs
    that hold the boundary of a cell to the macroscopic field.

    Parameters
    ----------
    d : Domain
        Domain of the integral. It is a domain of the mesh of the unknown,
        such as ``d.boundary``.
    psi : callable
        Energy ``psi(u, gu, x, H, *params)`` at a point, as in
        :func:`~fempy.assembly.energy`. The whole gradient ``H``, with the
        shape of the Macro, follows the position.
    *params : optional
        Parameters of ``psi``: arrays, fields on ``d`` or pytrees of them.
    macro : Macro or array_like
        Macroscopic gradient ``H``. It is a keyword-only argument.

    Attributes
    ----------
    domain : Domain
        Domain of the integral.
    params : tuple
        Parameters. They may be changed between the solves without a new
        compilation.
    affine : bool
        Whether the energy is known to be quadratic in ``u`` and ``H``.
        Default is False (see :class:`Lagrange`).

    Raises
    ------
    ValueError
        If ``macro`` is None.

    See Also
    --------
    Generalized : The springs of the generalized conditions of a cell.

    Notes
    -----
    The derivatives of the energy by the unknown enter the residual and the
    tangent. Its derivative by ``H`` enters the reactions on the gradient, so
    that the flux of the Macro includes ``(1 / V) dU/dH``. The mixed
    derivatives couple the two. Therefore, the gradient may be given, unknown
    or mixed.

    The parameters are differentiated if they are traced by JAX. A traced
    value must be one of them, since ``psi`` must not close over it.

    The quadrature is that of ``d``, which must be accurate enough for the
    energy. For example, with the single point on the sides of linear
    elements, springs do not resist a displacement that alternates from node
    to node.

    Examples
    --------
    The conditions of :class:`Generalized` are built here of their two
    parts. These are the average strain prescribed by multipliers, and
    springs of the stiffness 2 on the boundary:

    >>> import jax.numpy as jnp
    >>> from fempy import (Generalized, Macro, MacroEnergy, Mechanics,
    ...                    Minimal, eField, shapes)
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 1.0, nx=4, ny=4)
    >>> E = eField(d, 1.0 + d.xe[:, 0])
    >>> cell = Mechanics(d, M.Elastic(M.isotropic(E, 0.25)))
    >>> def springs(u, gu, x, H, D):
    ...     return 0.5 * D * jnp.sum((u - H @ x) ** 2)
    >>> def stress(H, *constraints):
    ...     m = cell.with_constraints(constraints)
    ...     m.solve()
    ...     return round(float(H.stress[0, 0]), 6)
    >>> strain = [[0.01, 0.0], [0.0, 0.0]]
    >>> H = Macro(strain=strain)
    >>> mean = Minimal(d.boundary, H, rigid=False)
    >>> stress(H, mean, MacroEnergy(mean.where, springs, 2.0, macro=H))
    0.017421
    >>> H = Macro(strain=strain)
    >>> stress(H, Generalized(d.boundary, H, D=2.0))
    0.017421

    The domain ``mean.where`` is the boundary with a quadrature that is exact
    for the springs.
    """

    affine = False

    def __init__(self, d, psi, *params, macro):
        if macro is None:
            raise ValueError("MacroEnergy needs a macro gradient (macro=)")
        self.domain = d
        self.psi = psi
        self.params = tuple(params)
        self.macro = _as_macro(macro)
        self._override = None           # concrete params (newton AD)

    def __repr__(self):
        return f"MacroEnergy({getattr(self.psi, '__name__', self.psi)!r})"

    # (hashed by value: psi, the domain and the structure of the macro;
    # the params are newton's arguments)
    def _key(self):
        return _cached_key(self, ("psi", "domain")) + \
            (_macro_key(self.macro),)

    def __hash__(self):
        return hash(self._key())

    def __eq__(self, other):
        return self is other or (isinstance(other, MacroEnergy)
                                 and self._key() == other._key())

    def _params(self):
        """The params of this solve (concrete values inside newton's
        derivative rule)."""
        return self.params if self._override is None else self._override


def _on_points(f, d):
    """A field of the boundary (on the given one or on d, its copy with
    another quadrature) at the Gauss points of d, a gField; nodes
    interpolated, elements broadcast, Gauss points of another
    quadrature by their element means. A field of the cell (an eField
    or gField of the parent domain): the element means of the faces'
    parent elements. Others (numbers, arrays) as they are."""
    from fempy.fields import eField, gField, nField
    if isinstance(f, (eField, gField)) and f.domain.pelem is None and \
            d.pelem is not None:
        if f.domain.nelem <= int(np.max(d.pelem)) or \
                f.domain.ndime != d.ndime:
            raise ValueError("Generalized: a field of the cell whose "
                             "boundary 'where' is (its elements)")
        return eField._make(d, f.onelems.data[np.asarray(d.pelem)]).ongauss
    if isinstance(f, nField):
        return nField._make(d, f.data).ongauss
    if isinstance(f, gField):
        if f.data.shape[:2] == (d.nelem, d.ngauss):
            return gField._make(d, f.data)
        f = f.onelems
    if isinstance(f, eField):
        return eField._make(d, f.data).ongauss
    return f


def _in_plane(C, nd):
    """Moduli of 3D (3 x 3 x 3 x 3, a conductivity 3 x 3: those of
    fempy.materials.moduli) cut to the in-plane ones of a 2D cell."""
    from fempy.fields import Field
    a = C.data if isinstance(C, Field) else jnp.asarray(C)  # (traced)
    vs = C.vshape if isinstance(C, Field) else jnp.shape(a)
    if nd == 3 or not vs or set(vs) != {3}:
        return C
    cut = (Ellipsis,) + (slice(0, nd),) * len(vs)
    return C._new(a[cut]) if isinstance(C, Field) else a[cut]


def _springs_psi(u, gu, x, H, D, xc, value):
    """1/2 w . D . w, w = u - H (x - xc) - value (D a matrix or a
    number; a scalar field: H (ndime,))."""
    w = u - H @ (x - xc) - value
    if jnp.ndim(D) == 0:
        return 0.5 * D * jnp.sum(w * w)
    return 0.5 * w @ D @ w


_CORNERS = {"line2": 2, "line3": 2, "tria3": 3, "tria6": 3, "quad4": 4,
            "quad8": 4, "quad9": 4}


def _closed(where):
    """A boundary domain without a rim: each corner node (line faces) or
    face edge (surface faces) shared by an even number of faces (from the
    topology: also with a measure, e.g. axisymmetric, where int n dS of
    a closed boundary is not 0). Others: int n dS = 0."""
    k = _CORNERS.get(where.etype.name)
    c = np.asarray(where.conec)
    if k is None:
        from fempy.fields import eField
        N = np.asarray(where.normal.integrate())
        size = float(eField(where, 1.0).ongauss.integrate())
        return bool(np.linalg.norm(N) <= 1e-10 * size)
    if k == 2:
        keys = c[:, :2].ravel()
    else:
        a = c[:, :k]
        e = np.sort(np.stack([a, np.roll(a, -1, axis=1)], -1).reshape(-1, 2),
                    axis=1)
        keys = np.unique(e, axis=0, return_inverse=True)[1]
    return bool(np.all(np.bincount(np.ravel(keys)) % 2 == 0))


def _cell_volume(where, volume, m, name, closed, required=True):
    """The gross volume V of a cell's conditions on the boundary 'where':
    'volume', else the Macro's, else int x . n dS / ndime (closed, a
    constant thickness or none); given to a Macro without one (its flux
    per V). None where it cannot be found and not 'required'."""
    if volume is None and m is not None:
        volume = m.volume
    if volume is None:
        plain = where._mkind is None or (where._mkind == "thickness" and
                                         np.ndim(where.thickness) == 0)
        if closed and plain:
            from fempy.tensor import dot
            volume = float(dot(where.xg, where.normal).integrate()) / \
                where.ndime
        elif not required:
            return None
        elif not closed:
            raise ValueError(
                f"{name}: 'where' is not closed (holes cut by the cell's "
                "boundary?): give the gross cell's volume (volume=, or the "
                "Macro's)")
        else:
            raise ValueError(f"{name}: a boundary of {where._mkind} measure "
                             "(not a constant thickness): give the cell's "
                             "volume (volume=, or the Macro's)")
    elif m is not None and m.volume is not None and \
            not np.isclose(float(volume), float(m.volume)):
        raise ValueError(f"{name}: volume {float(volume)} and the Macro's "
                         f"{float(m.volume)} differ")
    volume = float(volume)
    if m is not None and m.volume is None:
        m.volume = volume
    return volume


def _shift(value, where):
    """The level 'value' as a param of the boundary's point functions
    (None: zero)."""
    from fempy.fields import Field
    v = _on_points(value, where)
    if not isinstance(v, Field) and not np.any(np.asarray(v)):
        return None
    return v


def _average(where, m, V, center, value, closed):
    """(the Lagrange of the average gradient over 'where', G). G = (1/V)
    int x~ (x) n dS: I on a closed boundary, where the average is int
    sym(u (x) n) dS / V = H; on an open one that of the fluctuation, int
    sym(w (x) n) dS = 0: int sym((u - value) (x) n) dS / V = sym(H G)."""
    from fempy.tensor import outer
    n = where.normal
    scalar = len(m.shape) == 1
    sym = m.sym
    xt = where.xg.map(lambda x: x - center)
    G = np.asarray(outer(xt, n).integrate()) / V

    def sym_HG(H):
        a = np.asarray(H) @ G
        return 0.5 * (a + a.T) if sym and not scalar else a
    macro_map = shift = None
    if not closed:
        macro_map = sym_HG
        shift = _shift(value, where)

    def avg(u):
        from fempy.assembly import functional

        def phi(u, gu, x, n, *s):
            if s:
                u = u - s[0]
            a = u * n if scalar else jnp.outer(u, n)
            return (0.5 * (a + a.T) if sym else a) / V
        if shift is None:
            return functional(where, phi, u, n)
        return functional(where, phi, u, n, shift)
    c = Lagrange(avg, macro=m, macro_map=macro_map)
    c.affine = True                     # (an average: linear in u)
    return c, G


def _pairs(nd):
    return [(a, b) for a in range(nd) for b in range(a + 1, nd)]


def _pins(where, m, V, G, center, value):
    """A Lagrange fixing the rigid motions (translations, and rotations
    for sym=True; a scalar field: its level) that the average over
    'where' leaves free, by int (u - value) dS and int skew((u - value)
    (x) n) dS; None if none. On a closed boundary the average sees none
    of them, on an open one some or all. Equilibrium makes the
    multipliers zero: the solution is that of the average alone, its
    rigid motion fixed."""
    from fempy.assembly import functional
    from fempy.fields import nField
    nd = where.ndime
    scalar = len(m.shape) == 1
    n = where.normal
    N = np.asarray(n.integrate()) / V
    rows = m._basis.reshape(m.ncomp, -1).argmax(1)
    L = V ** (1.0 / nd)
    x = np.asarray(where.coors, dtype=float) - center
    pairs = _pairs(nd) if m.sym and not scalar else []
    modes, cols, scale = [], [], []
    if scalar:
        modes.append(np.ones(len(x)))
        cols.append(N)
        scale.append(1.0)
    else:
        for i in range(nd):
            e = np.zeros(nd)
            e[i] = 1.0
            a = np.outer(e, N)
            modes.append(np.broadcast_to(e, x.shape))
            cols.append(0.5 * (a + a.T) if m.sym else a)
            scale.append(L)
        for a, b in pairs:
            W = np.zeros((nd, nd))
            W[a, b], W[b, a] = -1.0, 1.0
            h = W @ G
            modes.append(x @ W.T)
            cols.append(0.5 * (h + h.T))
            scale.append(1.0)
    A = np.stack([np.ravel(c)[rows] * s for c, s in zip(cols, scale)], 1)
    _, sv, vt = np.linalg.svd(A)
    rank = int(np.sum(sv > 1e-8))
    if rank == len(modes):
        return None
    U = np.asarray(scale)[:, None] * vt[rank:].T      # free modes

    def phi(u, gu, x, n, *s):
        w = u - s[0] if s else u
        if scalar:
            return jnp.atleast_1d(w)
        rot = [w[a] * n[b] - w[b] * n[a] for a, b in pairs]
        return jnp.concatenate([w, jnp.asarray(rot).reshape(-1)])
    Phi = np.stack([np.asarray(functional(where, phi, nField._make(
        where, jnp.asarray(md)), n)) for md in modes], 1)
    Q = jnp.asarray((Phi @ U).T)
    shift = _shift(value, where)

    def rigid(u):
        if shift is None:
            return Q @ functional(where, phi, u, n)
        return Q @ functional(where, phi, u, n, shift)
    c = Lagrange(rigid)
    c.affine = True                     # (linear in u)
    return c


class Generalized:
    r"""
    Generalized boundary conditions of a cell.

    The average gradient of the cell is prescribed by Lagrange multipliers.
    Its boundary is held by springs to the macroscopic field
    [Wojciechowski2022]_. The solution is the stationary point of

    .. math::

        \Pi = \int \psi \, dV + \frac{1}{2} \int_{\Gamma} \mathbf{w} \cdot
        \mathbf{D} \, \mathbf{w} \, dS + \boldsymbol{\Lambda} : \left(
        \frac{1}{V} \int_{\Gamma} (\mathbf{u} \otimes \mathbf{n})^s \, dS
        - \mathbf{H} \right), \quad
        \mathbf{w} = \mathbf{u} - \mathbf{H} (\mathbf{x} - \mathbf{x}_c).

    The springs stand for the material outside of the cell. Their stiffness
    :math:`\mathbf{D} = \mathbf{n} \cdot \mathbb{C} \cdot \mathbf{n} / \ell`
    follows from the stiffness tensor of that material, by its acoustic
    tensor, :math:`D_{ik} = C_{ijkl} n_j n_l / \ell`, and from a length
    :math:`\ell`. The conditions tend to
    those of :class:`Affine` for :math:`\ell \to 0`, and to those of
    :class:`Minimal` for :math:`\ell \to \infty`. The apparent stiffness lies
    between the two. The mesh does not need to be periodic. The springs fix
    the rigid motion, also under a given stress.

    Parameters
    ----------
    where : Domain
        Outer boundary of the cell, such as ``d.boundary``. If the cell has
        holes, it is the outer boundary only, without their walls, which are
        free.
    macro : Macro or array_like
        Macroscopic gradient ``H``. It is a :class:`Macro`, or an array as a
        given gradient.
    D : float, array_like or Field, optional
        Stiffness of the springs per area. It is a matrix ``(k, k)``, a
        number for an isotropic stiffness, or a field of them on ``where``.
    C : array_like, Field or Model, optional
        Stiffness tensor of the material outside, given instead of ``D``. It
        is one of:

        - A tensor of the fourth order, or a conductivity for a scalar
          unknown.
        - A field of them on ``where`` or on the cell. For a field on the
          cell, the value in the element next to each side is taken.
        - The model of the cell, for the moduli of its materials at the
          initial state.

        The moduli of three dimensions are cut to the plane of a
        two-dimensional cell.
    ell : float or Field, optional
        Length ``ell`` of the springs of ``C``. It may also be a field on
        ``where``.
    center : array_like, default 0.0
        Point ``x_c``, where the macroscopic field is zero. The stress and the
        strain do not depend on it.
    volume : float, optional
        Volume ``V`` of the whole cell, with its holes. By default, it is the
        volume of the Macro, or the volume enclosed by the boundary. It must
        be given if holes cut the boundary, or if the domain has a measure
        other than a constant thickness. A Macro without a volume takes this
        one.
    value : float, array_like or Field, default 0.0
        Level added to the macroscopic field, ``w = u - H (x - x_c) -
        value``, such as the mean temperature.

    Attributes
    ----------
    where : Domain
        Boundary, with a quadrature that is exact for the springs.
    volume : float
        Volume ``V``.
    closed : bool
        Whether the boundary is closed, that is, not cut by holes.
    D : array or Field
        Stiffness of the springs.
    ell : float or Field
        Length, None if ``D`` was given.
    avg : Lagrange
        Constraint of the average.
    springs : MacroEnergy
        Energy of the springs.

    Raises
    ------
    ValueError
        If not exactly one of ``D`` and ``C`` is given, if ``C`` is given
        without ``ell`` or ``D`` with it, or if the volume is needed and not
        given, or differs from that of the Macro.

    See Also
    --------
    fempy.homogenization.self_consistent : Springs of the apparent
        stiffness of the cell itself.
    fempy.tensor.acoustic : The acoustic tensor.

    Notes
    -----
    The flux of the Macro is the average of the stress over the whole cell,
    with zero stress in the holes,

    .. math::

        \boldsymbol{\Sigma} = -\frac{1}{V} \left( \boldsymbol{\Lambda} +
        \int_{\Gamma} \mathbf{D} \, \mathbf{w} \otimes (\mathbf{x} -
        \mathbf{x}_c) \, dS \right)^s.

    Holes that cut the boundary leave it open. The average is then that of
    the fluctuation, :math:`\int_{\Gamma} (\mathbf{w} \otimes
    \mathbf{n})^s \, dS = 0`, that is,

    .. math::

        \frac{1}{V} \int_{\Gamma} (\mathbf{u} \otimes \mathbf{n})^s \, dS
        = (\mathbf{H} \mathbf{G})^s, \quad
        \mathbf{G} = \frac{1}{V} \int_{\Gamma} (\mathbf{x} - \mathbf{x}_c)
        \otimes \mathbf{n} \, dS,

    where ``G`` is the unit tensor for a closed boundary. In the flux,
    :math:`\boldsymbol{\Lambda} \mathbf{G}^T` takes the place of
    :math:`\boldsymbol{\Lambda}`.

    The quadrature of the sides is raised where it is needed. With one point
    on the sides of linear elements, the springs would not resist a
    displacement that alternates from node to node. A field given at the
    Gauss points of the boundary is then taken by its means on the sides.

    ``D`` and ``value`` are data of the springs, so that a change of them
    does not compile the solution again. They are differentiated if they are
    traced by JAX. The ``value`` is differentiated for a closed boundary
    only. The operator of the average, the normals of the springs and the
    default volume are computed when the conditions are made. Therefore,
    they are not differentiated with respect to the coordinates of the
    nodes.

    References
    ----------
    .. [Wojciechowski2022] M. Wojciechowski, On generalized boundary
       conditions for mesoscopic volumes in computational homogenization,
       Composite Structures 294 (2022) 115718.
       https://doi.org/10.1016/j.compstruct.2022.115718

    Examples
    --------
    The average stress of a cell with a stiff inclusion under a given strain
    is computed for the conditions from the softest to the stiffest:

    >>> import numpy as np
    >>> from fempy import (Affine, Dirichlet, Generalized, Macro, Mechanics,
    ...                    Minimal, Periodic, eField, shapes)
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 1.0, nx=4, ny=4)
    >>> inside = (abs(d.xe[:] - 0.5) < 0.25).all(axis=1)
    >>> E = eField(d, np.where(inside, 10.0, 1.0))
    >>> cell = Mechanics(d, M.Elastic(M.isotropic(E, 0.25)))
    >>> def stress(conditions):
    ...     H = Macro(strain=[[0.01, 0.0], [0.0, 0.0]])
    ...     m = cell.with_constraints(conditions(H))
    ...     m.solve()
    ...     return round(float(H.stress[0, 0]), 6)
    >>> stress(lambda H: [Minimal(d.boundary, H)])
    0.017449
    >>> for ell in (10.0, 0.3, 0.01):
    ...     print(stress(lambda H: [Generalized(d.boundary, H, C=cell,
    ...                                         ell=ell)]))
    0.017485
    0.017944
    0.018272
    >>> stress(lambda H: [Affine(d.boundary, H)])
    0.018294

    The periodic conditions lie between the minimal and the affine ones as
    well:

    >>> stress(lambda H: [Periodic("left", "right", macro=H),
    ...                   Periodic("bottom", "top", macro=H),
    ...                   Dirichlet([0])])
    0.018204
    """

    def __init__(self, where, macro, D=None, C=None, ell=None, center=0.0,
                 volume=None, value=0.0):
        if (D is None) == (C is None):
            raise ValueError("Generalized: give D, or C and ell")
        if C is not None and ell is None:
            raise ValueError("Generalized: C needs the length ell")
        if D is not None and ell is not None:
            raise ValueError("Generalized: ell goes with C, not with D")
        self.where = where = _exact_rule(where)
        self.macro = m = _as_macro(macro)
        self.closed = _closed(where)
        self.volume = V = _cell_volume(where, volume, m, "Generalized",
                                       self.closed)
        self.center = np.asarray(center, dtype=float)
        self.ell = None if ell is None else _on_points(ell, where)
        if D is None:
            if hasattr(C, "moduli") and hasattr(C, "initial_state"):
                C = C.moduli()          # a Model: at its initial state
            D = self._springs_D(C)
        D = _on_points(D, where)
        self.D, self.value = D, value
        self.avg, self.G = _average(where, m, V, self.center, value,
                                    self.closed)
        self.springs = MacroEnergy(where, _springs_psi, D,
                                   jnp.asarray(center, dtype=float),
                                   value, macro=m)
        self.springs.affine = True      # (quadratic springs)

    def __repr__(self):
        return f"Generalized({self.where!r}, {self.macro!r})"

    def _springs_D(self, C, ell=None):
        """D = acoustic(C, n) / ell on the points of 'where' (ell: the
        kept one by default), C as in the constructor (not a Model)."""
        from fempy.fields import Field
        from fempy.tensor import acoustic
        ell = self.ell if ell is None else _on_points(ell, self.where)
        if ell is None:
            raise ValueError("Generalized: D was given, no ell to make D "
                             "from C")
        C = _in_plane(_on_points(C, self.where), self.where.ndime)
        D = acoustic(C, self.where.normal)
        return D.map(lambda a, b: a / b, ell) if isinstance(ell, Field) \
            else D / ell

    def _set_D(self, D):
        """The springs' stiffness D (on the points of 'where'): data of
        the springs, no recompilation."""
        D = _on_points(D, self.where)
        self.D = D
        self.springs.params = (D,) + tuple(self.springs.params[1:])

    def parts(self):
        """
        Return the constraints of which the conditions are made.

        Returns
        -------
        list
            Constraint of the average and the springs, which
            :func:`~fempy.solvers.newton` takes in place of the conditions.
        """
        return [self.avg, self.springs]

    @property
    def lam(self):
        """
        Multipliers of the average, with the shape of ``H``.

        For a closed boundary, they are ``-V`` times their part of the flux.
        The next solve starts from them.
        """
        return self.avg.lam

    @lam.setter
    def lam(self, value):
        self.avg.lam = value


class Minimal:
    r"""
    Minimal kinematic conditions of a cell.

    Only the average gradient of the cell is prescribed, by Lagrange
    multipliers :math:`\boldsymbol{\Lambda}`,

    .. math::

        \frac{1}{V} \int_{\Gamma} (\mathbf{u} \otimes \mathbf{n})^s \, dS
        = \mathbf{H}.

    The boundary is otherwise free, and its traction is uniform,
    :math:`\mathbf{t} = -\boldsymbol{\Lambda} \mathbf{n} / V`. Therefore,
    under a given stress these are the static uniform conditions,
    :math:`\mathbf{t} = \boldsymbol{\Sigma} \mathbf{n}`. They are the
    softest conditions of a cell (see :mod:`fempy.constraints`). They are
    also the limit of :class:`Generalized` for :math:`\ell \to \infty`.

    Parameters
    ----------
    where : Domain
        Outer boundary of the cell, as in :class:`Generalized`.
    macro : Macro or array_like
        Macroscopic gradient ``H``. It is a :class:`Macro`, or an array as a
        given gradient.
    center, volume, value : optional
        Centre, volume of the whole cell and level, as in
        :class:`Generalized`.
    rigid : bool, default True
        Whether the rigid motions are fixed (see Notes). With False, they are
        left to other constraints, such as fixed nodes.

    Attributes
    ----------
    where : Domain
        Boundary, with a quadrature of a raised degree (see
        :class:`Generalized`).
    volume : float
        Volume of the cell.
    closed : bool
        Whether the boundary is closed, that is, not cut by holes.
    avg : Lagrange
        Constraint of the average.
    rigid : Lagrange
        Constraint of the rigid motions, None if there is none.

    Raises
    ------
    ValueError
        If the volume is needed and not given, or if it differs from that of
        the Macro.

    See Also
    --------
    Generalized : The example of the conditions compared.

    Notes
    -----
    The average leaves the rigid motions free. These are the translations,
    the rotations for a symmetric gradient, and the constant of a scalar
    unknown. They are fixed by further equations for the means of ``u -
    value`` and of its rotation over the boundary. Therefore, no nodes need to
    be fixed. The multipliers of these equations are zero by equilibrium. The
    matrix of the system is singular without the multipliers, so that a
    direct solver is needed, not an iterative one. The operators of the
    average and of the rigid motions, and the default volume, are computed
    when the conditions are made. Therefore, they are not differentiated with
    respect to the coordinates of the nodes.

    If holes cut the boundary, the average is that of the fluctuation, as in
    :class:`Generalized`. It then leaves fewer rigid motions free. The
    uniform traction must balance on the remaining boundary,
    :math:`\boldsymbol{\Lambda} \int_{\Gamma} \mathbf{n} \, dS = 0`.
    Therefore, the stress across a cut side is zero, and it cannot be given.
    The springs of :class:`Generalized` carry such a stress.

    Examples
    --------
    A cell with a stiff inclusion is loaded by the uniform traction of a
    uniaxial stress:

    >>> import numpy as np
    >>> from fempy import Macro, Mechanics, Minimal, eField, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 1.0, nx=4, ny=4)
    >>> inside = (abs(d.xe[:] - 0.5) < 0.25).all(axis=1)
    >>> E = eField(d, np.where(inside, 10.0, 1.0))
    >>> H = Macro(stress=[[0.01, 0.0], [0.0, 0.0]])
    >>> cell = Mechanics(d, M.Elastic(M.isotropic(E, 0.25)),
    ...                  constraints=[Minimal(d.boundary, H)])
    >>> u = cell.solve()
    >>> round(float(H.strain[0, 0]), 6), round(float(H.strain[1, 1]), 6)
    (0.006433, -0.002125)
    """

    def __init__(self, where, macro, center=0.0, volume=None, value=0.0,
                 rigid=True):
        self.where = where = _exact_rule(where)
        self.macro = m = _as_macro(macro)
        self.closed = _closed(where)
        self.volume = V = _cell_volume(where, volume, m, "Minimal",
                                       self.closed)
        self.center = np.asarray(center, dtype=float)
        self.value = value
        self.avg, self.G = _average(where, m, V, self.center, value,
                                    self.closed)
        self.rigid = _pins(where, m, V, self.G, self.center, value) \
            if rigid else None

    def __repr__(self):
        return f"Minimal({self.where!r}, {self.macro!r})"

    def parts(self):
        """
        Return the constraints of which the conditions are made.

        Returns
        -------
        list
            Constraint of the average, and that of the rigid motions if there
            is one. :func:`~fempy.solvers.newton` takes them in place of the
            conditions.
        """
        return [self.avg] + ([] if self.rigid is None else [self.rigid])

    @property
    def lam(self):
        """
        Multipliers of the average, with the shape of ``H``.

        For a closed boundary, they are ``-V`` times the flux. The next solve
        starts from them.
        """
        return self.avg.lam

    @lam.setter
    def lam(self, value):
        self.avg.lam = value


def _expand(constraints):
    """The constraints with composites (objects with 'parts()') replaced
    by their parts, recursively."""
    out = []
    for c in constraints:
        parts = getattr(c, "parts", None)
        if callable(parts) and not isinstance(c, type):
            out.extend(_expand(parts()))
        else:
            out.append(c)
    return out


class Global:
    r"""
    Unknowns of the system itself, with equations of their own.

    The system depends on a few unknowns ``z`` besides the field. Then
    :func:`~fempy.solvers.newton` solves

    .. math::

        \mathbf{r}(\mathbf{u}, \mathbf{z}) = 0, \quad
        \mathbf{R}(\mathbf{u}, \mathbf{z}) = 0

    for both. The unknowns are read from the arguments ``args`` of the
    system. Examples are the out-of-plane strain and the curvatures of
    generalized plane strain (:class:`~fempy.model.OutOfPlane`, which makes
    its own Global), or the temperature of a tank in contact with a body.

    Parameters
    ----------
    get : callable
        Function ``get(args)`` that returns the values ``(n,)`` of the
        unknowns in the arguments ``args`` of newton.
    set : callable
        Function ``set(args, z)`` that returns the arguments with the values
        ``z``.
    rows : callable
        Equations, as a function ``rows(u, *args)`` that returns ``(R,
        scale, resultant)``. These are three arrays ``(n,)``:

        - ``R``: the left-hand sides.
        - ``scale``: the sizes of their terms, against which the convergence
          is tested.
        - ``resultant``: the values to report, such as the forces of a
          section.
    free : sequence of bool
        Whether each of the unknowns is free. The others keep their values in
        ``args``, and their equations are ignored.

    Attributes
    ----------
    z : array
        Values of the unknowns after a solve, None before.
    resultant : array
        Value ``resultant`` of ``rows`` at the solution, None before a solve.

    Notes
    -----
    The unknowns differ from those of a :class:`Macro`, which act through the
    constraints and not in the system. The system is solved with the
    bordered matrix of the blocks ``dr/dz``, ``dR/du`` and ``dR/dz``. These
    blocks are found by automatic differentiation.

    The solution is differentiable with respect to the arguments, including
    the given values among them. Therefore, the function ``rows`` must take
    its parameters from the arguments, and not close over traced values.

    Examples
    --------
    A plate with the heat source ``q = 3`` exchanges heat with a stirred tank
    at the unknown temperature ``z``. The exchange is ``h (T - z)`` per area,
    with ``h = 2``. The tank loses the heat ``c z``, with ``c = 0.5``. In the
    steady state, all the heat goes through the tank, so that ``z = q / c``
    and ``T = z + q / h``:

    >>> import jax.numpy as jnp
    >>> from fempy import (Global, energy, nField, newton, residual, shapes,
    ...                    tangent)
    >>> d = shapes.rectangle(1.0, 1.0, nx=2, ny=2)
    >>> plate = energy(lambda T, gT, x, z, h, q:
    ...                0.5 * gT @ gT + 0.5 * h * (T - z) ** 2 - q * T)
    >>> def system(T, z, h, q, c):
    ...     return (residual(d, plate, T, z[0], h, q),
    ...             tangent(d, plate, T, z[0], h, q))
    >>> def balance(T, z, h, q, c):
    ...     gain, loss = h * (T - z[0]).integrate(), c * z[0]
    ...     return (jnp.array([loss - gain]),
    ...             jnp.array([abs(loss) + abs(gain)]), jnp.array([loss]))
    >>> tank = Global(get=lambda args: args[0],
    ...               set=lambda args, z: (z,) + args[1:],
    ...               rows=balance, free=[True])
    >>> T = newton(system, nField(d, 0.0), constraints=[tank],
    ...            args=(jnp.zeros(1), 2.0, 3.0, 0.5))
    >>> round(float(tank.z[0]), 6), round(float(T[0]), 6)
    (6.0, 7.5)
    """

    def __init__(self, get, set, rows, free):
        self.get, self.set, self.rows = get, set, rows
        self.free = tuple(bool(f) for f in np.ravel(free))
        self.z = self.resultant = None

    def __repr__(self):
        return f"Global(free={self.free})"

    @property
    def ncomp(self):
        """Number of the unknowns, including the given ones."""
        return len(self.free)

    def _key(self):
        return (self.get, self.set, self.rows, self.free)

    # (hashed by structure: newton's compiled parts reused for the
    # Globals of each step)
    def __hash__(self):
        return hash(self._key())

    def __eq__(self, other):
        return isinstance(other, Global) and self._key() == other._key()


def _globals_get(gl, args):
    """The values of the Global unknowns of 'gl' in args, concatenated."""
    return jnp.concatenate([jnp.ravel(jnp.asarray(g.get(args), float))
                            for g in gl])


def _globals_set(gl, args, z):
    """args with the Global unknowns of 'gl' set to z (concatenated)."""
    o = 0
    for g in gl:
        args = g.set(args, z[o:o + g.ncomp])
        o += g.ncomp
    return args


def _globals_rows(gl, u, args):
    """(R, scale, resultant) of the Globals 'gl', concatenated."""
    out = [g.rows(u, *args) for g in gl]
    return tuple(jnp.concatenate([jnp.ravel(o[i]) for o in out])
                 for i in range(3))


def recenter(u, macro=None, rotation=True):
    r"""
    Remove the rigid motion from a solution of a cell.

    The field is moved rigidly, such that its fluctuation about the
    macroscopic gradient has a zero mean and a zero mean rotation. The
    fluctuation is :math:`\mathbf{w} = \mathbf{u} - \mathbf{H} (\mathbf{x} -
    \mathbf{x}_c)`, with the centroid :math:`\mathbf{x}_c` of the domain.
    Then the solutions of a cell under different conditions, or with
    different fixed nodes, can be compared. The gradients change by the
    rotation only, so that the strains and stresses stay the same.

    Parameters
    ----------
    u : nField
        Solution.
    macro : Macro or array_like, optional
        Macroscopic gradient ``H``. Default is zero.
    rotation : bool, default True
        Whether the rotation of a vector field is removed as well. The
        rotation is that of small strains. In finite strain, the rotation is
        fixed in the solve by the gradient of the Macro, and False is given
        here.

    Returns
    -------
    nField
        Field moved rigidly.

    Examples
    --------
    The displacement of a uniform strain is given with a translation and a
    small rotation, which are removed:

    >>> import numpy as np
    >>> from fempy import nField, shapes
    >>> from fempy.constraints import recenter
    >>> d = shapes.rectangle(1.0, 1.0, nx=2, ny=2)
    >>> H = np.array([[0.01, 0.0], [0.0, -0.005]])
    >>> W = np.array([[0.0, -0.02], [0.02, 0.0]])
    >>> u = nField(d, d.x[:] @ (H + W).T + np.array([0.3, 0.1]))
    >>> moved = recenter(u, H)
    >>> bool(np.allclose(moved[:], (d.x[:] - 0.5) @ H.T))
    True
    """
    import jax.numpy as jnp
    from fempy.fields import eField, grad
    d = u.domain
    V = eField(d, 1.0).ongauss.integrate()
    xc = d.xg.integrate() / V
    x = d.coors - xc
    k = int(np.prod(u.vshape))
    data = u.data.reshape(x.shape[0], k)
    m = _as_macro(macro)
    H = 0.0 if m is None else jnp.asarray(m.grad).reshape(k, -1)
    w = u._new((data - x @ jnp.transpose(H) if m is not None else data)
               .reshape(u.shape))
    shift = w.integrate().reshape(k) / V
    data = data - shift
    if rotation and k == d.ndime:
        G = grad(w).integrate().reshape(k, k) / V
        W = 0.5 * (G - G.T)
        data = data - x @ W.T
    return u._new(data.reshape(u.shape))


class _Reduction:
    """
    Resolved ties of an nField with macro unknowns z (_Macros 'Z'):
    u[n] = A[n] u[rep[n]] + c[n] + D[n] z per node (identity for untied
    nodes, A = 0 for nodes tied to the ground, i.e. Affine); 'fixed' are
    the dofs not solved for (slaves, fixed dofs of untied nodes and fixed
    representative dofs).
    """

    def __init__(self, ties, u, fixed, Z=None):
        if Z is None:
            Z = _Macros(ties, u)
        self._z0 = Z.z
        d = u.domain
        nnode = u.shape[0]
        N = nnode + 1                       # + the ground (Affine)
        k = int(np.prod(u.vshape))
        q = 1 + Z.nz
        u0 = np.array(u.data, dtype=float).reshape(nnode, k)
        u0 = np.vstack([u0, np.zeros((1, k))])
        fixed = np.unique(np.asarray(fixed, dtype=np.intp))
        isfix = np.zeros(N * k, bool)
        isfix[fixed] = True
        isfix = isfix.reshape(N, k)

        edges = [t._edges(d, k, Z) for t in ties]
        self._sizes = [e[0].size for e in edges]
        S, M, R, B = (np.concatenate(a) for a in zip(*edges))
        Ri = np.linalg.inv(R)

        # classes: connected components of the tie graph
        import scipy.sparse as sp
        from scipy.sparse.csgraph import connected_components
        g = sp.coo_matrix((np.ones(S.size), (S, M)), shape=(N, N))
        _, label = connected_components(g, directed=False)
        tied = np.zeros(N, bool)
        tied[S] = tied[M] = True
        nodes = np.flatnonzero(tied)
        # representative: the ground, else most fixed dofs, the lowest id
        nfix = isfix.sum(1)
        nfix[nnode] = k + 1
        order = np.lexsort((nodes, -nfix[nodes], label[nodes]))
        first = np.r_[True, np.diff(label[nodes][order]) != 0]
        roots = nodes[order][first]
        rep = np.arange(N)
        rootof = np.empty(label.max() + 1, np.intp)
        rootof[label[roots]] = roots
        rep[nodes] = rootof[label[nodes]]

        # breadth-first from the roots, all classes at once
        A = np.broadcast_to(np.eye(k), (N, k, k)).copy()
        A[nnode] = 0.0
        c = np.zeros((N, k, q))
        done = ~tied
        done[roots] = True
        tree = np.zeros(S.size, bool)
        parent = np.full(N, -1)             # tree edge reaching each node
        level = np.zeros(N, np.intp)
        depth = 0
        while True:
            fwd = np.flatnonzero(done[M] & ~done[S])    # new slave
            bwd = np.flatnonzero(done[S] & ~done[M])    # new master
            new = np.r_[S[fwd], M[bwd]]
            if new.size == 0:
                break
            edge = np.r_[fwd, bwd]
            isf = np.r_[np.ones(fwd.size, bool), np.zeros(bwd.size, bool)]
            new, i = np.unique(new, return_index=True)
            edge, isf = edge[i], isf[i]
            e, n = edge[isf], new[isf]
            A[n] = R[e] @ A[M[e]]
            c[n] = np.einsum("nij,njq->niq", R[e], c[M[e]]) + B[e]
            e, n = edge[~isf], new[~isf]
            A[n] = Ri[e] @ A[S[e]]
            c[n] = np.einsum("nij,njq->niq", Ri[e], c[S[e]] - B[e])
            tree[edge] = True
            done[new] = True
            depth += 1
            parent[new], level[new] = edge, depth
        if not done.all():      # cannot happen: components are connected
            raise RuntimeError("tie resolution failed")

        # rows C u_rep = g (columns: constant, d/dz): closed loops and
        # fixed dofs of tied nodes
        e = np.flatnonzero(~tree)
        C = [(A[S[e]] - R[e] @ A[M[e]]).reshape(-1, k)]
        g = [(np.einsum("nij,njq->niq", R[e], c[M[e]]) + B[e]
              - c[S[e]]).reshape(-1, q)]
        who = [np.repeat(rep[S[e]], k)]
        src = [np.full(e.size * k, -1)]     # (the fixed dof of a row)
        n, i = np.nonzero(isfix & tied[:, None])
        gf = -c[n, i]
        gf[:, 0] += u0[n, i]
        C.append(A[n, i])
        g.append(gf)
        who.append(rep[n])
        src.append(n * k + i)
        C, g, who = np.concatenate(C), np.concatenate(g), np.concatenate(who)
        src = np.concatenate(src)
        # strain-controlled macro components are known: fold them in
        zfix = ~Z.free
        gq = g[:, 0] + g[:, 1:][:, zfix] @ Z.z[zfix]
        gz = g[:, 1:][:, Z.free]

        # rows that vanish (loops of translations, Q^n = I, ground) only
        # check g
        ref = np.abs(A[tied]).max(initial=0) or 1.0
        size = max(np.abs(c).max(initial=0), np.abs(B).max(initial=0),
                   np.abs(u0[tied]).max(initial=0), 1e-300)
        zero = np.abs(C).max(1, initial=0) <= 1e-12 * ref
        bad = zero & (np.abs(gq) > 1e-8 * size)
        if bad.any():
            raise ValueError(f"inconsistent ties: a closed loop through "
                             f"node {who[bad][0]} mismatches by "
                             f"{np.abs(gq[bad]).max():.3e}")
        if (zero[:, None] & (np.abs(gz) > 1e-8 * size)).any():
            raise ValueError("a fixed dof or a closed loop depends on a "
                             "stress-controlled Macro component")
        C, gq, gz, who = C[~zero], gq[~zero], gz[~zero], who[~zero]
        src = src[~zero]

        rfix, rval, rmap = [], [], []
        order = np.argsort(who, kind="stable")
        C, gq, gz, who = C[order], gq[order], gz[order], who[order]
        src = src[order]
        bounds = np.flatnonzero(np.r_[True, np.diff(who) != 0, True]) \
            if who.size else np.zeros(1, np.intp)
        for a, z in zip(bounds[:-1], bounds[1:]):
            r, Cr, gr = who[a], C[a:z], gq[a:z]
            J = np.flatnonzero(np.abs(Cr).max(0) > 1e-10 * ref)
            CJ = Cr[:, J]
            if np.linalg.matrix_rank(CJ, tol=1e-10 * ref) < J.size:
                raise ValueError(
                    f"ties and fixed dofs at node {r} constrain a "
                    "combination of components; fix all components of "
                    "these nodes or tie them without rotation")
            x = np.linalg.lstsq(CJ, gr, rcond=None)[0]
            err = np.abs(CJ @ x - gr).max()
            if err > 1e-8 * max(np.abs(gr).max(), np.abs(x).max(), 1e-300):
                raise ValueError(f"inconsistent ties and prescribed values at "
                                 f"node {r} (mismatch {err:.3e})")
            if gz.size and np.abs(gz[a:z]).max() > 1e-8 * size:
                raise ValueError(
                    f"the prescribed value at node {r} depends on a "
                    "stress-controlled Macro component: fix only the "
                    "representative node of a tied class (e.g. one corner)")
            rfix.append(r * k + J)
            rval.append(x)
            # the values' map from the fixed values (derivatives)
            P, rows = np.linalg.pinv(CJ, rcond=1e-10), src[a:z]
            rmap += [(r * k + j, rows[rows >= 0], P[m, rows >= 0])
                     for m, j in enumerate(J)]      # (in rfix's order)

        grounded = tied & (rep == nnode)
        rep[grounded] = np.flatnonzero(grounded)    # A = 0 there
        slave = tied.copy()
        slave[roots] = False
        out = isfix & ~tied[:, None]                    # untied fixed
        out[slave] = True
        out = out[:nnode].reshape(-1)
        rfix = np.concatenate(rfix) if rfix else np.zeros(0, np.intp)
        out[rfix] = True

        self.k, self.nnode = k, nnode
        self._edges = (S, M, R, Ri)
        self._parent, self._level, self._depth = parent, level, depth
        self.rep, self.A = rep[:nnode], A[:nnode]
        self.c = c[:nnode, :, 0]
        self.D = c[:nnode, :, 1:].reshape(nnode * k, Z.nz)
        self.slave = slave[:nnode]
        self.fixed = np.flatnonzero(out)
        self._rfix = rfix
        # the derivative of the values at rfix: d x[rfix[m]] = sum of
        # w du0[f] over the entries (m, f, w), the fixed dofs f of the
        # tied nodes (flat arrays)
        fs = [f for _, f, _ in rmap]
        self._rmap = (
            np.repeat(np.arange(len(fs)), [f.size for f in fs]),
            np.concatenate(fs) if fs else np.zeros(0, np.intp),
            np.concatenate([w for _, _, w in rmap]) if fs else np.zeros(0))
        self._rval = np.concatenate(rval) if rval else np.zeros(0)
        self._T = None
        self._jax = None

    def project(self, u, z=None, keep=False):
        """u with the ties applied (from the representative values);
        keep: the fixed representative values of u (not those of the
        fixed dofs given at construction)."""
        z = self._z0 if z is None else z
        x = np.array(u.data, dtype=float).reshape(-1)
        if not keep:
            x[self._rfix] = self._rval
        x = x.reshape(self.nnode, self.k)
        x = np.einsum("nij,nj->ni", self.A, x[self.rep]) + self.c
        x = x.reshape(-1) + self.D @ z
        import jax.numpy as jnp
        return u._new(jnp.asarray(x.reshape(u.shape), dtype=u.data.dtype))

    def forces(self, r):
        """
        Tie forces per pair, a list (one per tie) of (npairs, k): lam with
        r_s + lam = 0 at the slave and r_m - R^T lam = 0 at the master
        (r: residual at the solution, nField or (nnode, k)), i.e. the tie
        applies R^T lam to the master node and -lam to the slave. Pairs
        closing a loop (corners) get zero: there only the node totals are
        unique.
        """
        S, M, R, Ri = self._edges
        r = getattr(r, "data", r)
        xp = jnp if isinstance(r, jax.core.Tracer) else np
        acc = xp.concatenate([xp.asarray(r, dtype=float).reshape(
            self.nnode, self.k), np.zeros((1, self.k))])
        lam = xp.zeros((S.size, self.k))
        for L in range(self._depth, 0, -1):         # leaves first
            n = np.flatnonzero(self._level == L)
            e = self._parent[n]
            slave = S[e] == n
            tot = acc[n]
            le = xp.where(slave[:, None], -tot,
                          xp.einsum("nji,nj->ni", Ri[e], tot))
            if xp is np:
                lam[e] = le
            else:
                lam = lam.at[e].set(le)
            other = np.where(slave, M[e], S[e])
            back = xp.where(slave[:, None],
                            -xp.einsum("nji,nj->ni", R[e], le), le)
            if xp is np:
                np.add.at(acc, other, back)
            else:
                acc = acc.at[other].add(back)
        return xp.split(lam, np.cumsum(self._sizes)[:-1])

    @property
    def T(self):
        """u_full = T u_red (+ c + D z), scipy CSR (ndof, ndof)."""
        if self._T is None:
            import scipy.sparse as sp
            k, n = self.k, self.nnode
            rows = (np.arange(n)[:, None, None] * k
                    + np.arange(k)[:, None]).repeat(k, 2)
            cols = (self.rep[:, None, None] * k
                    + np.arange(k)[None, :]).repeat(k, 1)
            T = sp.csr_matrix((self.A.ravel(), (rows.ravel(), cols.ravel())),
                              shape=(n * k, n * k))
            T.eliminate_zeros()
            self._T = T
        return self._T

    @property
    def jax(self):
        """(rep, A) as JAX arrays, for the Krylov solver."""
        if self._jax is None:
            import jax
            import jax.numpy as jnp
            with jax.ensure_compile_time_eval():    # concrete (cached)
                self._jax = (jnp.asarray(self.rep), jnp.asarray(self.A))
        return self._jax
