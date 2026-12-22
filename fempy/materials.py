"""
Constitutive laws and materials.

A constitutive law gives the response of a material at a point. A
solid law gives the stress as a function of the strain. A diffusion
law gives the flux as a function of the gradient of a potential. Both
also depend on the internal variables of the material at the point,
that is, its state. A :class:`~fempy.model.Model` evaluates the laws at
the Gauss points of its element groups and assembles the residual and
the tangent. The consistent tangent is derived by automatic
differentiation. Therefore, a law gives only the stress (or the flux).

There are two kinds of laws so far, which are kept apart by type:

- Solid laws (:class:`Solid`), of small strain mechanics. The method
  ``stress(eps, state)`` returns the stress and the new state at the
  strain. Both the stress and the strain are ``3 x 3`` tensors. A
  solid law is always three-dimensional. On a two-dimensional domain,
  the strain is that of plane strain (``eps_zz = 0``). Plane stress and
  generalized plane strain are set by the model (its ``plane``).
- Diffusion laws (:class:`Diffusive`), of heat conduction, porous flow
  and the diffusion of species. The method ``flux(g, phi, state)``
  returns the flux and the new state at the gradient ``g`` of the
  potential ``phi``. Both the flux and the gradient are 3-vectors. A
  storage law also gives the stored quantity, ``content(phi, state)``,
  whose rate is the transient term.

The built-in laws are:

- Elasticity: :class:`Elastic`.
- Viscoelasticity: :class:`Viscoelastic` (a Prony series),
  :class:`Burgers` and :class:`Maxwell`, and the viscous damping of
  :class:`KelvinVoigt`.
- Plasticity: :class:`Plastic`, with the yield surfaces :class:`Mises`,
  :class:`Hill48`, :class:`DruckerPrager` and :class:`MohrCoulomb`.
- Damage: :class:`Damage` and :class:`AnisotropicDamage`, with the
  fatigue laws :class:`SemiLog` and :class:`Power`.
- Regularizations in time of the laws with internal variables:
  :class:`Delayed` (viscoplasticity, delayed damage) and
  :class:`Implex`.
- Diffusion: :class:`Fourier`, :class:`Darcy`, :class:`Fick` and
  :class:`VanGenuchten` (unsaturated flow, a storage law). The freezing
  of a porous medium is given by :class:`~fempy.freezing.Freezing`.

The stiffness tensors are ``3 x 3 x 3 x 3`` arrays with the minor and
major symmetries. They are built by :func:`isotropic`, :func:`bulk`
and :func:`shear`, :func:`transversely_isotropic` and
:func:`orthotropic`. They are rotated by :func:`rotate` (with
:func:`rotation`), and converted to and from Voigt matrices by
:func:`voigt` and :func:`from_voigt`.

A :class:`Material` holds the laws and the parameters of a substance in
one place. It holds a law for each physics (for example ``solid=`` and
``heat=``) and the parameters shared by the physics and their
couplings, such as the density.

The parameters of a law are its attributes. They are numbers, arrays,
or fields (:class:`~fempy.fields.eField`,
:class:`~fempy.fields.gField`, :class:`~fempy.fields.nField`) of the
properties that vary in space. Examples are the phases of a composite,
the orientations of its fibres, or the stiffnesses at the Gauss points
of a multiscale model. A law that depends on other fields, on the
position or on the time is given by an :class:`of`. The laws are
pytrees (:class:`~fempy.pytree.Pytree`), so their parameters may be
traced by JAX. The derivatives of a solution with respect to them go
through :func:`~fempy.solvers.newton`. Several materials in one body
are given as the element groups of a model, or as one law with fields
among its parameters.

Other laws are written as subclasses of :class:`Solid` or
:class:`Diffusive`, which include an example. A law gives the stress
(or the flux) and the new state. Its class attributes give the shapes
and names of the state entries, and the linearity (see :class:`Law`).

The functions :func:`initial_state`, :func:`residual`,
:func:`tangent`, :func:`storage`, :func:`content`, :func:`update`,
:func:`stress`, :func:`flux`, :func:`moduli`, :func:`strain` and
:func:`gradient` evaluate a law on a domain without a model. They are
used, for example, in a system solved directly by
:func:`~fempy.solvers.newton` (see :func:`residual`, and
:func:`storage` for a time step).
"""

import functools
import math
import weakref

import jax
import jax.numpy as jnp
import numpy as np

from fempy import _linalg
from fempy import tensor as T
from fempy.assembly import (PointInput, cross_tangent as _cross_tangent,
                            residual as _residual, tangent as _tangent, weak)
from fempy.fields import Field, gField, grad
from fempy.pytree import Pytree

__all__ = [
    # stiffness tensors
    "isotropic", "orthotropic", "transversely_isotropic", "bulk", "shear",
    "bulk_modulus", "rotation", "rotate", "from_voigt", "voigt",
    # laws and materials
    "Law", "Solid", "Diffusive", "Fourier", "Darcy", "Fick",
    "VanGenuchten", "of", "Material", "Elastic", "Mises", "Hill48", "Cone",
    "DruckerPrager", "MohrCoulomb", "Plastic", "equivalent_strain",
    "tensile_strain", "Fatigue", "SemiLog", "Power", "Damage",
    "AnisotropicDamage", "Viscoelastic", "Burgers", "Maxwell",
    "KelvinVoigt", "Delayed", "Implex",
    # evaluation on a domain, without a model
    "initial_state", "residual", "tangent", "storage", "content", "update",
    "stress", "flux", "moduli", "strain", "gradient"]

# Voigt order of the symmetric index pairs
_VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


# ### Stiffness tensors
def isotropic(E, nu):
    r"""
    Compute the stiffness tensor of an isotropic material.

    .. math::

        \mathbb{C} = \lambda \, \mathbf{I} \otimes \mathbf{I}
        + 2 \mu \, \mathbb{I}, \quad
        \lambda = \frac{E \nu}{(1 + \nu) (1 - 2 \nu)}, \quad
        \mu = \frac{E}{2 (1 + \nu)},

    where :math:`\mathbb{I}` is the symmetric fourth-order identity.

    Parameters
    ----------
    E : float or Field
        Young's modulus.
    nu : float or Field
        Poisson's ratio.

    Returns
    -------
    array or Field
        The ``3 x 3 x 3 x 3`` tensor. If ``E`` or ``nu`` is a field, it is
        a field of tensors, such as an :class:`~fempy.fields.eField` of the
        moduli of the elements.

    Notes
    -----
    A law given this tensor as it is returned knows that the tensor is
    isotropic. This holds even when ``E`` or ``nu`` is traced by JAX, for
    example under a derivative with respect to ``E``. Thus,
    :class:`Plastic` keeps its closed-form returns in that case. A tensor
    computed from the returned one, for example a scaled tensor, is
    checked by its values instead. A traced tensor has no values to
    check.

    Examples
    --------
    The tensor is shown as its Voigt matrix:

    >>> from fempy import materials as M
    >>> C = M.isotropic(E=1.0, nu=0.25)
    >>> C.shape
    (3, 3, 3, 3)
    >>> print(M.voigt(C).round(3))          # shown as its Voigt matrix
    [[1.2 0.4 0.4 0.  0.  0. ]
     [0.4 1.2 0.4 0.  0.  0. ]
     [0.4 0.4 1.2 0.  0.  0. ]
     [0.  0.  0.  0.4 0.  0. ]
     [0.  0.  0.  0.  0.4 0. ]
     [0.  0.  0.  0.  0.  0.4]]
    """
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    return _made_isotropic(T.isotropic(lam, mu, 3))


def orthotropic(E1, E2, E3, nu12, nu13, nu23, G12, G13, G23):
    r"""
    Compute the stiffness tensor of an orthotropic material.

    The stiffness is given in the material axes 1, 2, 3 by its Voigt
    matrix (see :func:`voigt`). This matrix is the inverse of the
    compliance matrix,

    .. math::

        \mathbf{C}_v = \mathbf{S}^{-1}, \quad
        \mathbf{S} = \begin{bmatrix}
        1 / E_1 & -\nu_{12} / E_1 & -\nu_{13} / E_1 & 0 & 0 & 0 \\
        -\nu_{12} / E_1 & 1 / E_2 & -\nu_{23} / E_2 & 0 & 0 & 0 \\
        -\nu_{13} / E_1 & -\nu_{23} / E_2 & 1 / E_3 & 0 & 0 & 0 \\
        0 & 0 & 0 & 1 / G_{23} & 0 & 0 \\
        0 & 0 & 0 & 0 & 1 / G_{13} & 0 \\
        0 & 0 & 0 & 0 & 0 & 1 / G_{12}
        \end{bmatrix}.

    Parameters
    ----------
    E1, E2, E3 : float
        Young's moduli along the axes.
    nu12, nu13, nu23 : float
        Poisson's ratios. Here ``nu_ij`` is the contraction along the axis
        ``j`` under a stress along the axis ``i``, and
        ``nu_ij / E_i = nu_ji / E_j``.
    G12, G13, G23 : float
        Shear moduli of the planes of the axes.

    Returns
    -------
    array
        The ``3 x 3 x 3 x 3`` tensor of ``S^-1`` (see
        :func:`from_voigt`), in the material axes.

    See Also
    --------
    rotate : The tensor in other axes.

    Examples
    --------
    With equal moduli, the material is isotropic:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> C = M.orthotropic(1.0, 1.0, 1.0, 0.25, 0.25, 0.25, 0.4, 0.4, 0.4)
    >>> bool(jnp.allclose(C, M.isotropic(1.0, 0.25)))
    True
    """
    z = jnp.zeros_like(jnp.asarray(E1, dtype=float))
    S = jnp.array([
        [1 / E1, -nu12 / E1, -nu13 / E1, z, z, z],
        [-nu12 / E1, 1 / E2, -nu23 / E2, z, z, z],
        [-nu13 / E1, -nu23 / E2, 1 / E3, z, z, z],
        [z, z, z, 1 / G23, z, z],
        [z, z, z, z, 1 / G13, z],
        [z, z, z, z, z, 1 / G12]])
    return from_voigt(jnp.linalg.inv(S))


def transversely_isotropic(E1, E2, nu12, nu23, G12):
    """
    Compute the stiffness tensor of a transversely isotropic material.

    The axis 1 is the axis of symmetry, such as the direction of the
    fibres of a composite. The material is orthotropic (see
    :func:`orthotropic`), with ``E3 = E2``, ``nu13 = nu12`` and
    ``G13 = G12``. The shear modulus of the plane of isotropy is
    ``G23 = E2 / (2 (1 + nu23))``.

    Parameters
    ----------
    E1 : float
        Young's modulus along the axis.
    E2 : float
        Young's modulus across the axis.
    nu12 : float
        Poisson's ratio of the contraction across the axis under a stress
        along it.
    nu23 : float
        Poisson's ratio of the plane of isotropy.
    G12 : float
        Shear modulus of the planes through the axis.

    Returns
    -------
    array
        The ``3 x 3 x 3 x 3`` tensor.

    Examples
    --------
    The shear modulus ``G23`` follows from ``E2`` and ``nu23``:

    >>> from fempy import materials as M
    >>> C = M.transversely_isotropic(E1=100.0, E2=10.0, nu12=0.3,
    ...                              nu23=0.4, G12=5.0)
    >>> round(float(M.voigt(C)[3, 3]), 4)          # G23
    3.5714
    """
    return orthotropic(E1, E2, E2, nu12, nu12, nu23, G12, G12,
                       E2 / (2 * (1 + nu23)))


def bulk(K):
    """
    Compute the volumetric stiffness tensor of a bulk modulus.

    The tensor is ``3 K P_vol``, where ``P_vol`` is the volumetric
    projection. It gives the stress ``K tr(eps) I``. Together with
    :func:`shear`, it splits an isotropic stiffness into its volumetric
    and deviatoric parts. This is used, for example, to give the parts
    different relaxations in :class:`Viscoelastic`.

    Parameters
    ----------
    K : float or Field
        Bulk modulus.

    Returns
    -------
    array or Field
        The ``3 x 3 x 3 x 3`` tensor.

    Examples
    --------
    The volumetric and deviatoric parts add up to the isotropic tensor:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> E, nu = 1.0, 0.25
    >>> K, G = E / (3 * (1 - 2 * nu)), E / (2 * (1 + nu))
    >>> bool(jnp.allclose(M.bulk(K) + M.shear(G), M.isotropic(E, nu)))
    True
    """
    return 3.0 * K * T.P_vol(3)


def shear(G):
    """
    Compute the deviatoric stiffness tensor of a shear modulus.

    The tensor is ``2 G P_dev``, where ``P_dev`` is the deviatoric
    projection. It gives the stress ``2 G dev(eps)``.

    Parameters
    ----------
    G : float or Field
        Shear modulus.

    Returns
    -------
    array or Field
        The ``3 x 3 x 3 x 3`` tensor.

    See Also
    --------
    bulk : An example.
    """
    return 2.0 * G * T.P_dev(3)


def bulk_modulus(C, d=3):
    """
    Compute the bulk modulus of a stiffness tensor.

    The bulk modulus is the mean of ``C[i, i, j, j]`` over ``i, j < d``. That is,
    it is the mean stress per unit volumetric strain in ``d`` dimensions.
    For an isotropic tensor, it is ``lambda + 2 mu / d``. This gives
    ``E / (3 (1 - 2 nu))`` in three dimensions and ``lambda + mu`` in
    plane strain.

    Parameters
    ----------
    C : array_like
        The ``3 x 3 x 3 x 3`` tensor.
    d : int, default 3
        Dimension, either 3, or 2 for plane strain.

    Returns
    -------
    array
        Bulk modulus.

    Examples
    --------
    The bulk moduli of an isotropic tensor in three dimensions and in
    plane strain are:

    >>> from fempy import materials as M
    >>> C = M.isotropic(1.0, 0.25)
    >>> K3, K2 = M.bulk_modulus(C), M.bulk_modulus(C, d=2)
    >>> round(float(K3), 4), round(float(K2), 4)
    (0.6667, 0.8)
    """
    C = jnp.asarray(C)[:d, :d, :d, :d]
    return jnp.einsum("iijj->", C) / d ** 2


def rotation(angle, axis=(0.0, 0.0, 1.0)):
    r"""
    Compute the matrix of a rotation about an axis.

    The rotation by the angle :math:`a` about the unit vector
    :math:`\mathbf{n}`, by the right-hand rule, is given by Rodrigues'
    formula

    .. math::

        \mathbf{Q} = \cos a \, \mathbf{I} + \sin a \, [\mathbf{n}]_\times
        + (1 - \cos a) \, \mathbf{n} \otimes \mathbf{n}.

    Parameters
    ----------
    angle : float or array
        Angle in radians, or an array of angles (leading axes).
    axis : array_like, default (0, 0, 1)
        Axis of the rotation, which is normalized here. The default is the
        z axis, about which the orientations in the plane of a
        two-dimensional domain turn.

    Returns
    -------
    array
        The ``3 x 3`` matrix, with the leading axes of ``angle``.

    Examples
    --------
    A rotation by a right angle about z turns the x axis into the y axis:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> Q = M.rotation(jnp.pi / 2)
    >>> print((Q @ jnp.array([1.0, 0.0, 0.0])).round(12))
    [0. 1. 0.]
    """
    a = jnp.asarray(angle, dtype=float)[..., None, None]
    n = jnp.asarray(axis, dtype=float)
    n = n / jnp.linalg.norm(n)
    W = jnp.array([[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]],
                   [-n[1], n[0], 0.0]])
    return jnp.cos(a) * jnp.eye(3) + jnp.sin(a) * W + \
        (1 - jnp.cos(a)) * jnp.outer(n, n)


def rotate(C, Q):
    """
    Rotate a stiffness tensor to other axes.

    The material axis ``i`` is along the column ``i`` of the rotation
    ``Q``. Therefore, ``C'_ijkl = Q_ia Q_jb Q_kc Q_ld C_abcd``. This function
    takes fourth-order tensors only. A second-order tensor, such as a
    conductivity ``k``, is rotated as ``Q @ k @ Q.T``.

    Parameters
    ----------
    C : array_like
        The ``3 x 3 x 3 x 3`` tensor in the material axes.
    Q : array_like
        Rotation, for example given by :func:`rotation`. The leading axes
        of ``C`` and ``Q`` broadcast, such as the axes of the orientations
        of the elements.

    Returns
    -------
    array
        Tensor in the global axes.

    Examples
    --------
    The fibres of a composite are turned to the y axis:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> C = M.transversely_isotropic(100.0, 10.0, 0.3, 0.4, 5.0)
    >>> Cy = M.rotate(C, M.rotation(jnp.pi / 2))
    >>> bool(jnp.isclose(M.voigt(Cy)[1, 1], M.voigt(C)[0, 0]))
    True
    """
    return jnp.einsum("...ia,...jb,...kc,...ld,...abcd->...ijkl", Q, Q, Q,
                      Q, C)


def from_voigt(Cv):
    """
    Convert a Voigt matrix to a stiffness tensor.

    Parameters
    ----------
    Cv : array_like
        The ``6 x 6`` matrix in the order 11, 22, 33, 23, 13, 12, with the
        engineering shear strains (see :func:`voigt`), or an array of such
        matrices (leading axes).

    Returns
    -------
    array
        The ``3 x 3 x 3 x 3`` tensor, with the leading axes.

    Examples
    --------
    The conversion is the inverse of :func:`voigt`:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> C = M.transversely_isotropic(100.0, 10.0, 0.3, 0.4, 5.0)
    >>> bool(jnp.allclose(M.from_voigt(M.voigt(C)), C))
    True
    """
    Cv = jnp.asarray(Cv, dtype=float)
    C = jnp.zeros(Cv.shape[:-2] + (3, 3, 3, 3), Cv.dtype)
    for a, (i, j) in enumerate(_VOIGT):
        for b, (k, m) in enumerate(_VOIGT):
            for p, q in {(i, j), (j, i)}:
                for r, s in {(k, m), (m, k)}:
                    C = C.at[..., p, q, r, s].set(Cv[..., a, b])
    return C


def voigt(C):
    """
    Convert a stiffness tensor to its Voigt matrix.

    The ``6 x 6`` matrix relates the stress
    ``(s11, s22, s33, s23, s13, s12)`` to the strain
    ``(e11, e22, e33, 2 e23, 2 e13, 2 e12)``, which uses the engineering
    shear strains.

    Parameters
    ----------
    C : array_like
        The ``3 x 3 x 3 x 3`` tensor, or an array of such tensors (leading
        axes).

    Returns
    -------
    array
        Voigt matrix, with the leading axes.

    See Also
    --------
    from_voigt : The inverse.
    isotropic : An example.
    """
    C = jnp.asarray(C)
    rows = [jnp.stack([C[..., i, j, k, m] for k, m in _VOIGT], -1)
            for i, j in _VOIGT]
    return jnp.stack(rows, -2)


# ### Laws
class Law(Pytree):
    """
    Base class of the constitutive laws.

    The kinds of laws so far are :class:`Solid` and :class:`Diffusive`.
    The parameters of a law are its attributes, that is, numbers, arrays
    or fields. Its class attributes describe its state and its linearity.
    The state consists of the internal variables of the law at a point.

    Attributes
    ----------
    state_shapes : tuple
        Shapes of the state entries at a point, such as ``((3, 3), ())``
        for a plastic strain and a hardening variable. It is empty for a
        law without a state.
    state_names : tuple of str
        Names of the state entries. An analysis gives the entries as
        results under these names (for example
        ``Analysis.field("kappa")``). Other physics read them by these
        names as well (for example "u.kappa" in an :class:`of`).
    linearity : str
        How the stress (or the flux) depends on the strain (or on the
        gradient and the potential). It tells an analysis how a step may
        be solved. It is one of "nonlinear" (the default, always correct),
        "affine" or "constant" (see :mod:`fempy.linearity`, and
        :func:`fempy.linearity.check` to test a law). Any other value
        raises a TypeError when the subclass is defined.
    """

    state_shapes = ()
    state_names = ()
    linearity = "nonlinear"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        level = cls.__dict__.get("linearity")
        if isinstance(level, str) and level not in (
                "nonlinear", "affine", "constant"):
            raise TypeError(f"{cls.__name__}.linearity: {level!r}, not "
                            "'nonlinear', 'affine' or 'constant'")


class Solid(Law):
    """
    Base class of the solid laws.

    A solid law gives the stress at a point, ``stress(eps, state)``, as a
    function of the small strain ``eps`` and of the state before the step
    (the internal variables). It returns ``(sigma, new_state)``. The
    stress and the strain are ``3 x 3`` tensors, and the state is a tuple
    of arrays. The consistent tangent ``d sigma / d eps`` is derived from
    the stress by automatic differentiation.

    Laws with a rate-independent state, such as those of plasticity and
    damage, also give ``internal`` and ``stress_at(eps, state)``. The
    latter is the stress at the given internal variables, none of which
    evolves. The records, that is, the other entries, are recomputed. The
    regularizations in time (:class:`Delayed`, :class:`Implex`) wrap such
    laws only through these two.

    Attributes
    ----------
    internal : tuple of str or None
        Names of the state entries that are internal variables. The other
        entries are records that the law recomputes. It is None for a law
        without a rate-independent state.

    Notes
    -----
    For the laws with internal variables, the "affine" linearity (see
    :class:`Law`) refers to ``stress_at``. Therefore, an :class:`Implex` of
    such a law is "affine" too. For the other laws, it refers to
    ``stress``.

    Examples
    --------
    In a nonlinear elastic law, the shear modulus decreases with the shear
    strain:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> class Softening(M.Solid):
    ...     def __init__(self, K, G0, gr):
    ...         self.K, self.G0, self.gr = K, G0, gr
    ...
    ...     def stress(self, eps, state):
    ...         tr = jnp.trace(eps)
    ...         dev = eps - tr / 3 * jnp.eye(3)
    ...         G = self.G0 / (1 + 2 * jnp.sum(dev * dev) / self.gr ** 2)
    ...         return self.K * tr * jnp.eye(3) + 2 * G * dev, state
    >>> law = Softening(K=100.0, G0=50.0, gr=1e-3)
    >>> sig, _ = law.stress(jnp.diag(jnp.array([1e-3, -1e-3, 0.0])), ())
    >>> round(float(sig[0, 0]), 6)
    0.02
    """

    def stress(self, eps, state):
        raise NotImplementedError

    internal = None


class Diffusive(Law):
    r"""
    Base class of the diffusion laws.

    A diffusion law gives the flux ``q`` of a scalar potential ``phi`` at
    a point. The potential is, for example, the temperature, the pore
    pressure or a concentration. The method ``flux(g, phi, state)``, with
    the gradient ``g`` of the potential, returns ``(q, new_state)``. The
    gradient and the flux are 3-vectors. On a two-dimensional domain,
    ``g_z = 0``. In axisymmetry, they are in the order ``(r, z, theta)``,
    with ``g_theta = 0``. The weak form is

    .. math::

        \int_\Omega -\mathbf{q} \cdot \nabla v \, dV.

    A storage law also gives ``content(phi, state)``. It returns the
    stored quantity per volume ``m``, such as the enthalpy or the water
    content, and the new state. The state holds internal variables of the
    law, such as the ice content or the saturation, possibly with
    hysteresis. The transient term is then the rate ``dm/dt``. It is
    integrated by BDF on ``m``, so that the content is conserved exactly.
    It replaces the capacity term of the material (``C dphi/dt``). The
    flux uses the state that the content returns, for example in a
    conductivity that depends on the ice content.

    Attributes
    ----------
    content : callable or None
        Method ``content(phi, state)`` of a storage law, or None for other
        laws.

    Notes
    -----
    The linearity (see :class:`Law`) is that of the flux in ``g`` and
    ``phi``. A storage law is solved as nonlinear, whatever its flux.

    Examples
    --------
    A conductivity is linear in the temperature:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> class Linear(M.Diffusive):
    ...     def __init__(self, k0, b):
    ...         self.k0, self.b = k0, b
    ...
    ...     def flux(self, g, phi, state):
    ...         return -(self.k0 + self.b * phi) * g, state
    >>> q, _ = Linear(1.0, 0.01).flux(jnp.array([2.0, 0.0, 0.0]), 50.0, ())
    >>> float(q[0])
    -3.0

    The same law is given by ``of("T", lambda T: Fourier(1.0 + 0.01 * T))``
    (see :class:`of`).
    """

    def flux(self, g, phi, state):
        raise NotImplementedError

    content = None

    @property
    def stores(self):
        """Whether the law has a content (whether it is a storage law)."""
        return self.content is not None

    @property
    def replaces(self):
        """Whether its content replaces the capacity of the material."""
        return self.content is not None

    def _store(self, g, phi, state):
        return self.content(phi, state)


def _diffuse(law, g, phi, state):
    """The flux of a diffusion law after its content's state update (a
    storage law): (q, new_state)."""
    if law.stores:
        state = law._store(g, phi, state)[1]
    return law.flux(g, phi, state)


def _linear_flux(k, g):
    """-k g, k a number or a 3 x 3 (or 2 x 2, in plane) tensor."""
    k = jnp.asarray(k)
    if k.ndim == 0:
        return -k * g
    if k.shape == (2, 2):
        k = jnp.zeros((3, 3), k.dtype).at[:2, :2].set(k)
    return -k @ g


class Fourier(Diffusive):
    r"""
    Fourier's law of heat conduction.

    .. math::

        \mathbf{q} = -\mathbf{k} \, \nabla T

    It is the law of :class:`~fempy.model.Heat`.

    Parameters
    ----------
    k : float, array or Field
        Conductivity. It is a number, a ``3 x 3`` (or ``2 x 2``) tensor of
        an anisotropic material, or a field of them. In other axes, the
        tensor is ``Q @ k @ Q.T``, with ``Q`` given, for example, by
        :func:`rotation`.

    Examples
    --------
    An anisotropic conductivity gives a flux that is not parallel to the
    gradient:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> law = M.Fourier(jnp.diag(jnp.array([2.0, 0.5])))
    >>> q, _ = law.flux(jnp.array([1.0, 1.0, 0.0]), 20.0, ())
    >>> [float(v) for v in q[:2]]
    [-2.0, -0.5]
    """

    linearity = "constant"

    def __init__(self, k):
        self.k = k

    def flux(self, g, phi, state):
        return _linear_flux(self.k, g), state


class Darcy(Diffusive):
    r"""
    Darcy's law of the flow in a porous medium.

    .. math::

        \mathbf{q} = -\frac{\mathbf{K}}{\mu}
        (\nabla p - \rho_f \mathbf{g})

    It is the law of :class:`~fempy.model.Flow`.

    Parameters
    ----------
    K : float, array or Field
        Permeability. It is a number, a ``3 x 3`` or ``2 x 2`` tensor, or a
        field of them.
    mu : float, default 1.0
        Viscosity of the fluid. With ``mu = 1``, ``K`` is the conductivity
        of the pressure, ``K / mu``.
    weight : array_like, optional
        Weight of the fluid per volume as a vector, ``rho_f g``, such as
        ``[0.0, -9.81 * rho_w]`` with the y axis pointing up. By default,
        there is no gravity.

    Examples
    --------
    There is no flow under a hydrostatic pressure:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> law = M.Darcy(1e-12, mu=1e-3, weight=[0.0, -9810.0])
    >>> q, _ = law.flux(jnp.array([0.0, -9810.0, 0.0]), 0.0, ())
    >>> bool(jnp.all(q == 0))
    True
    """

    linearity = "constant"

    def __init__(self, K, mu=1.0, weight=None):
        self.K, self.mu, self.weight = K, mu, weight

    def flux(self, g, phi, state):
        if self.weight is not None:
            w = jnp.asarray(self.weight, g.dtype)
            g = g - jnp.zeros(3, g.dtype).at[:w.shape[-1]].set(w)
        return _linear_flux(self.K, g) / self.mu, state


class Fick(Diffusive):
    r"""
    Fick's law of the diffusion of a species, or of moisture.

    .. math::

        \mathbf{q} = -\mathbf{D} \, \nabla c

    It is the law of :class:`~fempy.model.Diffusion`.

    Parameters
    ----------
    D : float, array or Field
        Diffusivity. It is a number, a ``3 x 3`` or ``2 x 2`` tensor, or a
        field of them.

    Examples
    --------
    The flux runs down the gradient of the concentration:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> q, _ = M.Fick(1e-9).flux(jnp.array([-100.0, 0.0, 0.0]), 1.0, ())
    >>> round(float(q[0]), 12)
    1e-07
    """

    linearity = "constant"

    def __init__(self, D):
        self.D = D

    def flux(self, g, phi, state):
        return _linear_flux(self.D, g), state


class VanGenuchten(Diffusive):
    r"""
    Unsaturated flow in a porous medium (the Richards equation).

    The retention curve of van Genuchten [vanGenuchten1980]_ gives the
    water content (per volume) as a function of the pore pressure
    :math:`p`,

    .. math::

        \theta(p) = \theta_r + (\theta_s - \theta_r) \, S_e + S p, \quad
        S_e = \left[1 + (\alpha s)^n\right]^{-m}, \quad
        m = 1 - 1 / n.

    Here :math:`S_e` is the effective saturation at the suction
    :math:`s = \max(-p, 0)`, and :math:`S` is the specific storage. The
    medium is saturated for :math:`p \ge 0`. The flux is that of Darcy's
    law with the relative permeability of Mualem [Mualem1976]_,

    .. math::

        \mathbf{q} = -k_r(S_e) \, \frac{\mathbf{K}}{\mu}
        (\nabla p - \rho_f \mathbf{g}), \quad
        k_r = \sqrt{S_e} \left[1 - \left(1 - S_e^{1/m}\right)^m\right]^2.

    The law is a storage law (see :class:`Diffusive`), with the content
    :math:`\theta`.

    Parameters
    ----------
    K : float, array or Field
        Permeability of the saturated medium (see :class:`Darcy`).
    alpha : float
        Parameter of the retention curve, in the inverse units of ``p``,
        that is, 1/m for pressure heads and 1/Pa for pressures.
    n : float
        Exponent of the retention curve, ``n > 1``.
    theta_r : float, default 0.0
        Residual water content.
    theta_s : float, default 1.0
        Saturated water content.
    storage : float, default 0.0
        Specific storage ``S``, given by the compressibility.
    mu, weight
        As in :class:`Darcy`.

    Attributes
    ----------
    state_names : tuple of str
        Names ``("saturation",)`` of the state. The entry is the effective
        saturation, which other physics read, for example as
        "p.saturation".

    References
    ----------
    .. [vanGenuchten1980] M. Th. van Genuchten, A closed-form equation
       for predicting the hydraulic conductivity of unsaturated soils,
       Soil Science Society of America Journal 44 (1980) 892-898.
       https://doi.org/10.2136/sssaj1980.03615995004400050002x
    .. [Mualem1976] Y. Mualem, A new model for predicting the hydraulic
       conductivity of unsaturated porous media, Water Resources
       Research 12 (1976) 513-522.
       https://doi.org/10.1029/WR012i003p00513

    Examples
    --------
    The effective saturation at three pressures, and the water content at
    a suction of 1, are:

    >>> from fempy import materials as M
    >>> law = M.VanGenuchten(K=1e-5, alpha=1.0, n=2.0, theta_r=0.05,
    ...                      theta_s=0.4)
    >>> [round(float(law.saturation(p)), 4) for p in (0.0, -1.0, -10.0)]
    [1.0, 0.7071, 0.0995]
    >>> theta, state = law.content(-1.0, ())
    >>> round(float(theta), 4)
    0.2975
    """

    state_shapes = ((),)
    state_names = ("saturation",)

    def __init__(self, K, alpha, n, theta_r=0.0, theta_s=1.0, storage=0.0,
                 mu=1.0, weight=None):
        self.K, self.alpha, self.n = K, alpha, n
        self.theta_r, self.theta_s = theta_r, theta_s
        self.storage, self.mu, self.weight = storage, mu, weight

    def saturation(self, p):
        """
        Compute the effective saturation at a pore pressure.

        Parameters
        ----------
        p : float or array
            Pore pressure.

        Returns
        -------
        array
            Effective saturation ``S_e``. It is 1 for ``p >= 0``.
        """
        m = 1.0 - 1.0 / self.n
        s = jnp.maximum(-p, 0.0)
        return (1.0 + (self.alpha * s) ** self.n) ** (-m)

    def content(self, phi, state):
        Se = self.saturation(phi)
        theta = self.theta_r + (self.theta_s - self.theta_r) * Se
        return theta + self.storage * phi, (Se,)

    def flux(self, g, phi, state):
        m = 1.0 - 1.0 / self.n
        Se = state[0]
        # (Se < 1: the derivative of kr is unbounded at Se = 1 for n < 2)
        Sc = jnp.minimum(Se, 1.0 - 1e-12)
        kr = jnp.sqrt(Se) * (1.0 - (1.0 - Sc ** (1.0 / m)) ** m) ** 2
        kr = jnp.where(Se >= 1.0, 1.0, kr)
        if self.weight is not None:
            w = jnp.asarray(self.weight, g.dtype)
            g = g - jnp.zeros(3, g.dtype).at[:w.shape[-1]].set(w)
        return kr * _linear_flux(self.K, g) / self.mu, state


# ### Dependencies on fields, position, time
class of(Pytree):
    """
    Law or parameter that depends on fields, the position or the time.

    An ``of`` is evaluated at each Gauss point. There, ``f(*values,
    *args)`` returns the law (or the value) at the point from the values
    of its sources. A source is one of:

    - The name of a field, such as "T", or of a quantity derived from it.
      The derived quantities are "T.grad", the gradient of a scalar, and
      "u.strain", the strain of a displacement.
    - A state entry of the law of another physics, such as "u.kappa".
    - The position "x", a vector, or the time "t".

    A source that names the own field of the model (for example "T" in
    :class:`~fempy.model.Heat`) reads its current value, and the tangent
    includes it. The fields of other physics are supplied by
    :class:`~fempy.coupling.Coupled` (or by :meth:`Model.with_fields
    <fempy.model.Model.with_fields>`). The time "t" is the end time of each
    step, also of each cut step. A law of "t" keeps its state. Therefore,
    its state shapes must be the same at every time.

    Besides the laws, which are given in a :class:`Material` or as the law
    of a model, an ``of`` may give:

    - a parameter of a material used as a coefficient, such as the density
      ``rho``, the specific heat ``c``, the storage, the capacity, the
      expansion ``alpha`` or the reference ``T0``;
    - the values of a :class:`~fempy.model.Load`;
    - the coefficients of the boundary terms, such as ``h`` and ``T_inf``
      of :class:`~fempy.model.Convection`.

    These read the other fields, "x" and "t", but not the own field of the
    model.

    Parameters
    ----------
    sources : str or tuple of str
        Names of the sources.
    f : callable
        Function of the values of the sources and of ``args``. It is
        static, so another function is compiled again. Therefore, it should
        be defined once. The parameters to be traced, for example to take
        derivatives with respect to them, are given in ``args``, not in its
        closure.
    *args
        Traced arguments of ``f``.

    Raises
    ------
    ValueError
        If no source is given, or a source is not a non-empty string.
    TypeError
        If ``f`` is not callable.

    See Also
    --------
    fempy.analysis.Analysis.evaluate : The values of an ``of`` after a
        step.
    fempy.analysis.Analysis.moduli : The tangent moduli of the laws.

    Examples
    --------
    A conductivity depends on the temperature:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> k = M.of("T", lambda T: M.Fourier(1.2 + 0.002 * (T - 20.0)))
    >>> k
    of('T', <lambda>)
    >>> round(float(k({"T": 70.0}).k), 6)       # the law at T = 70
    1.3

    A stiffness is graded in y, that is, in ``x[1]`` of the position "x".
    Its modulus ``E0`` is traced:

    >>> def graded(x, E0):
    ...     return M.Elastic(M.isotropic(E0 * (1 + x[1]), 0.3))
    >>> law = M.of("x", graded, 30e3)

    The strength is reduced to find a factor of safety, after the loads
    are applied up to ``t = 1``. The cohesion and ``tan(phi)`` are divided
    by ``F = max(1, t)`` until there is no equilibrium (with
    ``Analysis.advance(..., on_failure="stop")``):

    >>> def reduced(t, c, phi):
    ...     F = jnp.maximum(1.0, t)
    ...     f = M.MohrCoulomb(c / F, jnp.arctan(jnp.tan(phi) / F))
    ...     return M.Plastic(M.isotropic(30e3, 0.3), f)
    >>> law = M.of("t", reduced, 10.0, jnp.radians(30.0))
    >>> float(law({"t": 2.0}).f.c)
    5.0
    """

    _static = ("sources", "f")

    def __init__(self, sources, f, *args):
        sources = (sources,) if isinstance(sources, str) else tuple(sources)
        if not sources or not all(isinstance(n, str) and n for n in sources):
            raise ValueError("of: source names (strings), e.g. 'T', "
                             "'u.strain', 'x', 't'")
        if not callable(f):
            raise TypeError("of: f must be callable")
        self.sources, self.f, self.args = sources, f, tuple(args)

    def __call__(self, src):
        """The value at a point from the sources' values (a dict)."""
        return self.f(*(src[n] for n in self.sources), *self.args)

    def __repr__(self):
        return (f"of({', '.join(map(repr, self.sources))}, "
                f"{getattr(self.f, '__name__', 'f')})")


class Input(PointInput):
    """
    A coupling input of a bound law computed at each Gauss point from the
    nodal values of another physics' field (fempy.Model._bind): kind
    'value' (the field, "T"), 'grad' (its gradient as a 3-vector,
    "T.grad"), 'strain' (the 3D small strain of a displacement,
    "u.strain"; axisym: the hoop strain). 'source': the field's name (the
    coupling block d r / d source differentiates through it,
    fempy.Model._cross_tangent).
    """

    _static = ("kind", "axisym", "source")

    def __init__(self, field, kind="value", axisym=False, source=None):
        if kind not in ("value", "grad", "strain"):
            raise ValueError(f"Input: kind 'value', 'grad' or 'strain', got "
                             f"{kind!r}")
        self.field, self.kind, self.axisym = field, kind, bool(axisym)
        self.source = source

    @property
    def grad(self):
        return self.kind != "value"

    @property
    def vshape(self):
        """The value shape at a point."""
        return {"value": tuple(self.field.vshape), "grad": (3,),
                "strain": (3, 3)}[self.kind]

    def at(self, w, gw, x):
        if self.kind == "value":
            return w
        if self.kind == "grad":
            return _grad3(gw)
        return _strain3(gw, w, x, self.axisym)

    @property
    def ongauss(self):
        """The values at the Gauss points of the field's domain, a
        gField."""
        f = self.field
        if self.kind == "value":
            return f.ongauss
        if self.kind == "grad":
            return gradient(f)
        return strain(f, self.axisym)

    def __repr__(self):
        return f"Input({self.source!r}, {self.kind!r})"


class StateOf(Pytree):
    """
    A state entry of another physics' law at the point, from its field's
    nodal values (fempy.Model, a monolithic block): its law updated from
    its strain (a solid) or value and gradient (a diffusive law) and its
    old state, the entry of the new state. The inputs are recipes
    (Input), so a coupling block through the entry is exact (also through
    the inputs of that law, e.g. the nonlocal strain of a damage law).
    """

    _static = ("kind", "index", "shape")

    def __init__(self, inputs, law, old, index, kind, shape):
        self.inputs, self.law, self.old = tuple(inputs), law, tuple(old)
        self.index, self.kind, self.shape = index, kind, tuple(shape)

    @property
    def vshape(self):
        return self.shape

    def value(self):
        """The entry (inputs, law and old state at the point)."""
        if self.kind == "solid":
            new = self.law.stress(self.inputs[0], self.old)[1]
        else:
            phi, g = self.inputs
            new = _diffuse(self.law, g, phi, self.old)[1]
        return new[self.index]


def _sources(value):
    """The source names of an `of` (empty for other values)."""
    return value.sources if isinstance(value, of) else ()


def _describe(obj):
    """A law, criterion, effect or `of` as short text: its class and the
    laws and criteria in it (Implex(Plastic(MohrCoulomb, MohrCoulomb)));
    a bound law as its law, an `of` as its repr."""
    if isinstance(obj, of):
        return repr(obj)
    if isinstance(obj, _Bound):
        return _describe(obj.base)
    parts = [_describe(v) for v in vars(obj).values() if isinstance(
        v, (Law, of, Mises, Hill48, Cone, Fatigue))]
    if isinstance(getattr(obj, "name", None), str):
        parts.insert(0, repr(obj.name))
    name = type(obj).__name__
    return f"{name}({', '.join(parts)})" if parts else name


def _at(value, src):
    """value at a point: an `of` evaluated, other values as they are."""
    return value(src) if isinstance(value, of) else value


def _fixed(*values):
    """None of the values reads a field (an `of` of x and t at most):
    constant in a step (the effects' 'affine')."""
    return all(set(_sources(v)) <= {"x", "t"} for v in values)


class Eigenstrain(Pytree):
    """
    An eigenstrain of a solid law from a field (a coupling effect, see
    fempy.coupling): coef * (src[source] - ref), coef a number (times the
    unit tensor), a 3 x 3 tensor or an `of`; ref a number, field or `of`.
    """

    _static = ("source", "name")

    def __init__(self, source, coef, ref, name="eigenstrain"):
        self.source, self.coef, self.ref, self.name = source, coef, ref, name

    @property
    def sources(self):
        return (self.source,) + _sources(self.coef) + _sources(self.ref)

    @property
    def affine(self):
        """Affine in the source field: coef and ref read no fields."""
        return _fixed(self.coef, self.ref)

    def eigenstrain(self, src):
        c = jnp.asarray(_at(self.coef, src))
        dv = src[self.source] - _at(self.ref, src)
        return c * dv * jnp.eye(3) if c.ndim == 0 else c * dv


class ContentTerm(Pytree):
    """
    A content term of a diffusion law from other fields (a coupling
    effect, see fempy.coupling: BiotStorage, Content): its value (an `of`
    or a number) adds to the stored quantity, so its rate enters the
    transient term (BDF on the content: the same order as the field's
    own rate, conserved). affine: the value is affine in the fields it
    reads (declared by the effect: BiotStorage's biot tr(eps)).
    """

    def __init__(self, value, name="content", affine=False):
        self.value, self.name, self.affine = value, name, bool(affine)

    _static = ("name", "affine")

    @property
    def sources(self):
        return _sources(self.value)

    def content(self, src):
        return jnp.asarray(_at(self.value, src))


def _biot(eps, b):
    """b tr(eps): the fluid volume of the volumetric strain."""
    return b * jnp.trace(eps)


def _fixed_stress(p, p_prev, beta):
    """beta (p - p_prev): the fixed-stress term (zero at convergence)."""
    return beta * (p - p_prev)


class PoreStress(Pytree):
    """
    The pore pressure part of the total stress of a solid (a coupling
    effect, see fempy.coupling.EffectiveStress): -biot sum_k w_k p_k I,
    the pressures p_k fields (their names) or `of` (the ice pressure),
    their weights w_k numbers or `of` (saturations: Bishop's chi(S),
    Coussy's S_l, S_i).
    """

    _static = ("names",)

    def __init__(self, pressures, weights, biot):
        pressures = tuple(pressures)
        self.names = tuple(p if isinstance(p, str) else None
                           for p in pressures)
        self.exprs = tuple(None if isinstance(p, str) else p
                           for p in pressures)
        self.weights, self.biot = tuple(weights), biot

    @property
    def pressures(self):
        return tuple(n if n is not None else e
                     for n, e in zip(self.names, self.exprs))

    @property
    def sources(self):
        out = []
        for p, w in zip(self.pressures, self.weights):
            out += [p] if isinstance(p, str) else list(_sources(p))
            out += list(_sources(w))
        return tuple(out)

    @property
    def affine(self):
        """Affine in the pressures: fields, their weights and biot read
        no fields."""
        return all(n is not None for n in self.names) and \
            _fixed(self.biot, *self.weights)

    def stress(self, src):
        p = sum(jnp.asarray(_at(w, src))
                * (src[q] if isinstance(q, str) else _at(q, src))
                for q, w in zip(self.pressures, self.weights))
        return -jnp.asarray(self.biot) * p * jnp.eye(3)


class Prestress(Pytree):
    """
    An initial stress sigma0 of a solid law as its eigenstrain -C^-1 :
    sigma0 (a coupling effect, see fempy.coupling.InitialStress): the law
    of stiffness C gives sigma0 + C : (eps - eps_p) at the strain eps
    from the initial state, its yield check on that full stress. sigma0
    a 3 x 3 array, a field or an `of` (of 'x': fempy.geomechanics); C a
    stiffness tensor or a field of them. One tensor C: its compliance
    (Mandel) computed once (a solve at every point and evaluation costs
    ~1 ms for 1000 points on a CPU).
    """

    def __init__(self, sigma0, C):
        self.sigma0, self.C = sigma0, C
        self.S = None
        if not isinstance(C, of) and np.shape(C) == (3, 3, 3, 3):
            self.S = jnp.linalg.inv(_mandel(jnp.asarray(C, float)))

    @property
    def sources(self):
        return _sources(self.sigma0) + _sources(self.C)

    @property
    def affine(self):
        """Constant in a step: sigma0 and C read no fields."""
        return _fixed(self.sigma0, self.C)

    def eigenstrain(self, src):
        s = jnp.asarray(_at(self.sigma0, src), float)
        if self.S is not None:
            e = self.S @ _mandel_vec(s)
        else:
            C = jnp.asarray(_at(self.C, src), float)
            e = jnp.linalg.solve(_mandel(C), _mandel_vec(s))
        return -_from_mandel_vec(e)


class _Bound:
    """
    A law (or an `of` returning one) bound to its coupling inputs: the
    values of the sources (fields of other physics, the position, the
    time) as attributes (fields: the assembly passes their values at the
    Gauss points), the own sources read from the kernel's arguments, the
    coupling effects (eigenstrains of solids). Built by fempy.Model.
    """

    _static = ("own", "state_shapes", "state_names")

    def _src(self, own_values, state=None):
        """The sources at the point: the inputs, the own field's values
        and, given the law's new state, its entries (own state entries:
        read by the effects after the update)."""
        src = {k: v.value() if isinstance(v, StateOf) else v
               for k, v in self.inputs.items()}
        for name, what in self.own:
            if what.startswith("state:"):
                if state is not None:
                    src[name] = state[list(self.state_names).index(
                        what[6:])]
            else:
                src[name] = own_values[what]
        return src

    def _law(self, src, kind):
        law = _at(self.base, src)
        if not isinstance(law, kind):
            raise TypeError(f"of: f must return a {kind.__name__} law here, "
                            f"got {type(law).__name__}")
        if self.dt is not None:
            law = _at_dt(law, self.dt)
        return law


class BoundSolid(_Bound, Solid):
    """A solid law bound to its coupling inputs (see _Bound): sigma =
    law(src).stress(eps - sum of the eigenstrains, state) + the pore
    stresses (the total stress). plane: plane stress of that total
    stress (Model(plane="stress"), a thin plate loaded in its plane): at
    each point the out-of-plane strains e = (eps_zz, eps_yz, eps_xz)
    solve sigma_zz = sigma_yz = sigma_xz = 0 (see _condense; the shear
    ones vanish by themselves for materials symmetric about the plane,
    solved anyway: any anisotropy stays right), e the last state entry
    'out_of_plane_strain' if stored (stored: state_shapes and
    state_names include it; the thickness strain, the warm start of the
    next step; not stored where the warm start is unused, _stateless:
    the result from the strain, out_of_plane_strain). oop: generalized
    plane strain (a fempy.OutOfPlane): eps_zz = oop._ezz(x) at the
    position x (the input 'x'), set before the law and the effects."""

    _static = _Bound._static + ("plane", "stored")
    plane = False
    stored = True
    oop = None

    def __init__(self, base, effects, inputs, own, dt, state_shapes,
                 state_names, plane=False, oop=None, stored=True):
        self.base, self.effects, self.inputs = base, tuple(effects), inputs
        self.own, self.dt = own, dt
        self.state_shapes, self.state_names = state_shapes, state_names
        self.plane = bool(plane)
        self.stored = bool(stored)
        if oop is not None:
            self.oop = oop

    @property
    def _stateless(self):
        """Its stress depends on the strain only (not on the state nor
        on inputs): plane stress of an affine law without internal
        variables, nothing else bound (the out-of-plane strain from 0
        each time, the warm start unused)."""
        if not self.plane or self.oop is not None or self.inputs or \
                self.own:
            return False
        return _linear_stress(self._law(self._src({}), Solid))

    def stress(self, eps, state):
        if self.oop is not None:
            eps = eps.at[2, 2].set(self.oop._ezz(self.inputs["x"]))
        if not self.plane:
            return self._stress(eps, state)
        sig, new, e = self._plane_stress(eps, state)
        return sig, new + (e,) if self.stored else new

    def out_of_plane_strain(self, eps, state):
        """Plane stress: the out-of-plane strains (eps_zz, eps_yz, eps_xz)
        at the in-plane strain eps from the state before the step, and
        the new state (as stress)."""
        sig, new, e = self._plane_stress(eps, state)
        return e, new + (e,) if self.stored else new

    def _plane_stress(self, eps, state):
        """(sigma, the law's new state, e) of plane stress (_condense)."""
        law = self._law(self._src({"strain": eps}), Solid)
        linear = _linear_stress(law) and not self.own
        state = tuple(state)
        if self.stored:
            state, e0 = state[:-1], state[-1]
        else:
            e0 = jnp.zeros(3, eps.dtype)
        sig, new, e = _condense(self._stress, eps, state, e0, linear)
        return sig, tuple(new), e

    def _stress(self, eps, state):
        eps0 = eps
        src = self._src({"strain": eps})
        law = self._law(src, Solid)
        added = [e for e in self.effects if isinstance(e, PoreStress)]
        for e in self.effects:
            if not isinstance(e, PoreStress):
                eps = eps - e.eigenstrain(src)
        sig, state = law.stress(eps, state)
        if added and any(w.startswith("state:") for _, w in self.own):
            src = self._src({"strain": eps0}, state)    # (the new state)
        for e in added:
            sig = sig + e.stress(src)
        return sig, state


class BoundDiffusive(_Bound, Diffusive):
    """A diffusive law bound to its coupling inputs (see _Bound);
    'replaces': the law it gives is a storage law (its content replaces
    the capacity); 'stores': it has a content (the law's, the content
    terms of the effects, or both)."""

    _static = _Bound._static + ("stores", "replaces")
    stores = replaces = False

    def __init__(self, base, effects, inputs, own, dt, state_shapes,
                 state_names, replaces=False):
        self.base, self.effects, self.inputs = base, tuple(effects), inputs
        self.own, self.dt = own, dt
        self.state_shapes, self.state_names = state_shapes, state_names
        self.replaces = replaces
        self.stores = replaces or any(isinstance(e, ContentTerm)
                                      for e in self.effects)

    def flux(self, g, phi, state):
        src = self._src({"value": phi, "grad": g})
        return self._law(src, Diffusive).flux(g, phi, state)

    def _store(self, g, phi, state):
        src = self._src({"value": phi, "grad": g})
        m = 0.0
        if self.replaces:
            m, state = self._law(src, Diffusive).content(phi, state)
        if any(w.startswith("state:") for _, w in self.own):
            src = self._src({"value": phi, "grad": g}, state)
        for e in self.effects:
            m = m + e.content(src)
        return m, state


# ### Materials (substances)
# the law slots of a Material and the kind of law each takes
LAW_SLOTS = {"solid": Solid, "heat": Diffusive, "flow": Diffusive,
             "diffusion": Diffusive}


class Material(Pytree):
    """
    Substance, with its constitutive laws and parameters.

    A material holds its laws, one for each physics. It also holds the
    parameters shared by the physics or used by their couplings. All of
    them are given once:

    - The laws: ``solid``, a :class:`Solid` law (of
      :class:`~fempy.model.Mechanics`), and ``heat``, ``flow`` and
      ``diffusion``, which are :class:`Diffusive` laws (of
      :class:`~fempy.model.Heat`, :class:`~fempy.model.Flow` and
      :class:`~fempy.model.Diffusion`).
    - The parameters: any other names. Examples are ``rho`` (the density,
      which gives the mass and the heat capacity ``rho c``), ``c`` (the
      specific heat), ``storage`` (of a flow), ``capacity`` (of a
      diffusion) and ``alpha`` (the thermal expansion).

    Each physics takes the law and the parameters it needs. A missing one
    raises an error that names the element group. The laws may be given by
    an :class:`of`. The parameters are numbers, arrays, fields or
    :class:`of`. All of them are traced, so derivatives may be taken with
    respect to them.

    Parameters
    ----------
    **properties
        Laws and parameters by name.

    Raises
    ------
    TypeError
        If a law is not of the kind of its physics, for example a diffusion
        law given as ``solid``.

    Examples
    --------
    An asphalt has a solid law, a heat law and the parameters of both:

    >>> from fempy import materials as M
    >>> asphalt = M.Material(rho=2400.0, c=900.0, alpha=2e-5,
    ...                      solid=M.Elastic(M.isotropic(5e9, 0.35)),
    ...                      heat=M.Fourier(1.2))
    >>> asphalt
    Material(alpha=2e-05, c=900.0, heat=Fourier, rho=2400.0, solid=Elastic)
    >>> asphalt.get("storage") is None
    True
    """

    def __init__(self, **properties):
        for name, value in properties.items():
            kind = LAW_SLOTS.get(name)
            if kind is not None and not isinstance(value, (kind, of)):
                raise TypeError(f"Material: {name}= takes a {kind.__name__} "
                                f"law, got {type(value).__name__}")
            setattr(self, name, value)

    def get(self, name, default=None):
        """
        Return a law or a parameter by its name.

        Parameters
        ----------
        name : str
            Name, such as "solid" or "rho".
        default : optional
            Value returned if the material has nothing of this name.

        Returns
        -------
        object
            Law or parameter, or ``default``.
        """
        return self.__dict__.get(name, default)

    def __repr__(self):
        return "Material(" + ", ".join(
            f"{k}={type(v).__name__ if isinstance(v, Law) else repr(v)}"
            for k, v in sorted(self.__dict__.items())) + ")"


class Elastic(Solid):
    r"""
    Linear elasticity.

    .. math::

        \boldsymbol{\sigma} = \mathbb{C} : \boldsymbol{\varepsilon}

    Parameters
    ----------
    C : array or Field
        Stiffness tensor (see :func:`isotropic` and the others), or a field
        of them.

    Examples
    --------
    The stress under a uniaxial strain is:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> law = M.Elastic(M.isotropic(1.0, 0.25))
    >>> sig, _ = law.stress(jnp.diag(jnp.array([1e-3, 0.0, 0.0])), ())
    >>> [round(float(s), 6) for s in jnp.diag(sig)]
    [0.0012, 0.0004, 0.0004]
    """

    linearity = "constant"

    def __init__(self, C):
        self.C = C

    def stress(self, eps, state):
        return T.ddot(self.C, eps), state


# ### Plasticity
_TINY = 1e-30           # under the square roots of equivalent stresses


class Mises(Pytree):
    r"""
    Yield surface of von Mises (J2).

    The equivalent stress

    .. math::

        f = \sqrt{\tfrac{3}{2} \, \mathbf{s} : \mathbf{s}}, \quad
        \mathbf{s} = \operatorname{dev} \boldsymbol{\sigma},

    is the uniaxial stress with the same J2. The strength is the yield
    stress in uniaxial tension. In :class:`Plastic`, with an isotropic
    stiffness and a potential that is None or Mises, the return is the
    radial return in closed form.

    Parameters
    ----------
    sy : float, optional
        Yield stress, that is, the strength. A potential (the ``g`` of
        :class:`Plastic`) does not need it.

    Examples
    --------
    In pure shear, the equivalent stress is ``sqrt(3)`` times the shear
    stress:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> sig = jnp.diag(jnp.array([100.0, 0.0, -100.0]))
    >>> round(float(M.Mises().equivalent(sig)), 3)
    173.205
    """

    def __init__(self, sy=None):
        self.sy = sy

    @property
    def strength(self):
        """Yield stress ``sy``, or None for a potential."""
        return self.sy

    def equivalent(self, sig):
        """
        Compute the equivalent stress of von Mises.

        Parameters
        ----------
        sig : array
            Stress, ``3 x 3``.

        Returns
        -------
        array
            Equivalent stress ``sqrt(3/2 s : s)``, in the units of the stress.
        """
        s = T.dev(sig)
        return jnp.sqrt(1.5 * jnp.sum(s * s) + _TINY)

    def return_map(self, law, eps, state, g):
        """
        Compute the return of :class:`Plastic` in closed form.

        This is the radial return. It is used for a stiffness known to be
        isotropic and a potential that is None or Mises.

        Parameters
        ----------
        law : Plastic
            Plastic law.
        eps : array
            Strain, ``3 x 3``.
        state : tuple
            State before the step.
        g : Mises or None
            Potential of the law.

        Returns
        -------
        tuple or None
            Pair ``(plastic strain, d kappa)``. Otherwise, None is returned,
            and the law uses its local Newton iteration.
        """
        if g is not None and not isinstance(g, Mises):
            return None
        return law._closed(eps, state, self, self if g is None else g)


class Hill48(Pytree):
    r"""
    Orthotropic yield surface of Hill [Hill1948]_.

    The equivalent stress, in the material axes, is

    .. math::

        f^2 = F (\sigma_{22} - \sigma_{33})^2
        + G (\sigma_{33} - \sigma_{11})^2
        + H (\sigma_{11} - \sigma_{22})^2
        + 2 L \sigma_{23}^2 + 2 M \sigma_{13}^2 + 2 N \sigma_{12}^2.

    The coefficients are given by the yield stresses of the components
    relative to the uniaxial one, :math:`R_{ij}`,

    .. math::

        F = \tfrac{1}{2} \left(R_{22}^{-2} + R_{33}^{-2}
        - R_{11}^{-2}\right), \quad
        G = \tfrac{1}{2} \left(R_{33}^{-2} + R_{11}^{-2}
        - R_{22}^{-2}\right), \quad
        H = \tfrac{1}{2} \left(R_{11}^{-2} + R_{22}^{-2}
        - R_{33}^{-2}\right),

        L = \tfrac{3}{2} R_{23}^{-2}, \quad
        M = \tfrac{3}{2} R_{13}^{-2}, \quad
        N = \tfrac{3}{2} R_{12}^{-2}.

    If all the ratios are 1, this is the surface of von Mises.

    Parameters
    ----------
    sy : float, optional
        Uniaxial yield stress, that is, the strength. A potential does not
        need it.
    R11, R22, R33 : float, default 1.0
        Yield stresses in tension along the axes, relative to ``sy``.
    R23, R13, R12 : float, default 1.0
        Yield stresses in shear, relative to the shear yield stress of von
        Mises, ``sy / sqrt(3)``.
    Q : array_like, optional
        Material axes, as the columns of a rotation (see
        :func:`rotation`). Default is the global axes.

    References
    ----------
    .. [Hill1948] R. Hill, A theory of the yielding and plastic flow of
       anisotropic metals, Proceedings of the Royal Society of London A
       193 (1948) 281-297. https://doi.org/10.1098/rspa.1948.0045

    Examples
    --------
    A material is weaker along y:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> f = M.Hill48(sy=1.0, R22=0.8)
    >>> [float(f.equivalent(jnp.diag(jnp.array(s))))
    ...  for s in ([1.0, 0.0, 0.0], [0.0, 0.8, 0.0])]
    [1.0, 1.0]
    """

    def __init__(self, sy=None, R11=1.0, R22=1.0, R33=1.0, R23=1.0,
                 R13=1.0, R12=1.0, Q=None):
        a, b, c = (1.0 / jnp.asarray(R, dtype=float) ** 2
                   for R in (R11, R22, R33))
        self.sy = sy
        self.F = 0.5 * (b + c - a)
        self.G = 0.5 * (c + a - b)
        self.H = 0.5 * (a + b - c)
        self.L = 1.5 / jnp.asarray(R23, dtype=float) ** 2
        self.M = 1.5 / jnp.asarray(R13, dtype=float) ** 2
        self.N = 1.5 / jnp.asarray(R12, dtype=float) ** 2
        self.Q = Q

    @property
    def strength(self):
        """Uniaxial yield stress ``sy``, or None for a potential."""
        return self.sy

    def equivalent(self, sig):
        """
        Compute the equivalent stress of Hill.

        Parameters
        ----------
        sig : array
            Stress, ``3 x 3``, in the global axes.

        Returns
        -------
        array
            Equivalent stress ``f``, in the units of the stress.
        """
        s = T.sym(sig)              # (a symmetric gradient: flow)
        s = s if self.Q is None else self.Q.T @ s @ self.Q
        f = (self.F * (s[1, 1] - s[2, 2]) ** 2
             + self.G * (s[2, 2] - s[0, 0]) ** 2
             + self.H * (s[0, 0] - s[1, 1]) ** 2
             + 2 * (self.L * s[1, 2] ** 2 + self.M * s[0, 2] ** 2
                    + self.N * s[0, 1] ** 2))
        return jnp.sqrt(f + _TINY)


class Cone(Pytree):
    r"""
    Base class of the pressure-dependent yield surfaces.

    The equivalent stress is

    .. math::

        f = f_d(\operatorname{dev} \boldsymbol{\sigma})
        + a \operatorname{tr} \boldsymbol{\sigma},

    where ``f_d`` is positively homogeneous. Thus, the surface is a cone with
    its apex at the mean stress ``p = strength / (3 a)``, with tension
    positive. In :class:`Plastic`, a cone yield surface with a cone
    potential has an exact return to the apex, beyond which the material
    is in tension. A potential without dilatancy (``a = 0``) is taken as
    the limit ``a -> 0``. In perfect plasticity, the volumetric flow at the
    apex is then free (see :class:`Plastic`).

    Subclasses define:

    - ``deviatoric(s)``: the function ``f_d``;
    - ``pressure``: the coefficient ``a``;
    - ``dual(m)``: the dual norm of ``f_d``, that is, the maximum of
      ``m : s`` over ``f_d(s) <= 1``, used for the normal cone of the apex;
    - ``strength``.

    For :class:`DruckerPrager` and :class:`MohrCoulomb`,
    ``a = tan(phi) / 3``, where ``phi`` is the friction angle, or the
    dilatancy angle ``psi`` of a potential.
    """

    def equivalent(self, sig):
        """
        Compute the equivalent stress of the cone.

        Parameters
        ----------
        sig : array
            Stress, ``3 x 3``, with tension positive.

        Returns
        -------
        array
            Equivalent stress ``deviatoric(dev(sig)) + pressure tr(sig)``, in
            the units of the strength.
        """
        return self.deviatoric(T.dev(sig)) + self.pressure * T.tr(sig)


_FITS = ("plane_strain", "compression", "extension", "inscribed",
         "average")


class DruckerPrager(Cone):
    r"""
    Yield surface of Drucker and Prager.

    The cone :math:`\sqrt{3 J_2} + \alpha \operatorname{tr}
    \boldsymbol{\sigma}`, with tension positive, is fitted to the surface
    of Mohr and Coulomb with the cohesion ``c`` and the friction angle
    ``phi``. It passes through the pyramid of Mohr-Coulomb at one Lode
    angle :math:`\theta_0` [Wojciechowski2018]_. Elsewhere, the strengths
    of the two surfaces differ, by factors from 0.6 to 3. The equivalent
    stress, in the units of the cohesion, is

    .. math::

        f = \frac{\sqrt{3 J_2} + \alpha \operatorname{tr}
        \boldsymbol{\sigma}}{k}, \quad
        \alpha = \frac{\sin\varphi}{D}, \quad
        k = \frac{3 \cos\varphi}{D}, \quad
        D = \sqrt{3} \cos\theta_0 - \sin\varphi \sin\theta_0.

    Its strength is ``c``, that is, ``f <= c + H kappa`` in
    :class:`Plastic`. Its apex is at the mean stress ``c cot(phi)``.

    The fit is given by a Lode angle :math:`\theta_0` (``-pi/6`` in
    triaxial extension, ``pi/6`` in triaxial compression) or by one of the
    names:

    - "plane_strain": :math:`\theta_0 = -\arctan(\sin\psi / \sqrt{3})`,
      where :math:`\psi` is the dilatancy angle. :class:`Plastic` takes it
      from its potential, or uses ``psi = phi`` for an associated flow. In
      plane strain, the steady flow puts the stress at this Lode angle.
      Therefore, the strength and the dilatancy in the plane, and thus the
      limit loads, are those of Mohr-Coulomb. With ``psi = phi``, this is
      the classical :math:`\alpha = \sqrt{3} \tan\varphi / \sqrt{9 + 12
      \tan^2\varphi}`. With ``psi = 0``, ``theta0 = 0``.
    - "compression": ``pi/6``, through the compression corners. This is an
      outer cone, never weaker than Mohr-Coulomb.
    - "extension": ``-pi/6``, through the extension corners. This cone is
      at most 1.15 times stronger than Mohr-Coulomb.
    - "inscribed": :math:`-\arctan(\sin\varphi / \sqrt{3})`. This is an
      inner cone, never stronger than Mohr-Coulomb.
    - "average": 4.22 degrees. This cone has the strength of Mohr-Coulomb
      on average over the Lode angles and the friction angles from 0 to 90
      degrees.

    Parameters
    ----------
    c : float, optional
        Cohesion, that is, the strength. A potential does not need it.
    phi : float, optional
        Friction angle in radians. For a potential (the ``g`` of
        :class:`Plastic`), only the shape matters. Then ``phi`` is the
        dilatancy angle ``psi``, with a fit of its own.
    fit : str or float, default "plane_strain"
        Lode angle of the fit, or its name.
    alpha : float, optional
        Cone given directly, instead of ``phi``. Then ``k = 1``, the
        equivalent stress is ``sqrt(3 J2) + alpha tr(sigma)``, and the
        material yields in uniaxial tension at ``c / (1 + alpha)``.

    Raises
    ------
    ValueError
        If both or neither of ``phi`` and ``alpha`` are given, or the fit
        is an unknown name.

    Notes
    -----
    In :class:`Plastic`, with an isotropic stiffness and a potential that
    is None or DruckerPrager, the return to the cone or to its apex is in
    closed form.

    References
    ----------
    .. [Wojciechowski2018] M. Wojciechowski, A note on the differences
       between Drucker-Prager and Mohr-Coulomb shear strength criteria,
       Studia Geotechnica et Mechanica 40 (2018) 163-169.
       https://doi.org/10.2478/sgem-2018-0016

    Examples
    --------
    Through the compression corners, the cone has the strength of
    Mohr-Coulomb in uniaxial compression:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> c, phi = 10.0, jnp.radians(30.0)
    >>> qu = 2 * c * jnp.cos(phi) / (1 - jnp.sin(phi))
    >>> f = M.DruckerPrager(c, phi, fit="compression")
    >>> round(float(f.equivalent(jnp.diag(jnp.array([0.0, 0.0, -qu])))), 6)
    10.0
    """

    _static = ("fit",)

    def __init__(self, c=None, phi=None, fit="plane_strain", alpha=None):
        if (phi is None) == (alpha is None):
            raise ValueError("DruckerPrager: phi or alpha (one of them)")
        if isinstance(fit, str) and fit not in _FITS:
            raise ValueError(f"DruckerPrager: fit {fit!r} is not one of "
                             f"{_FITS} or a Lode angle")
        self.c, self.phi, self.fit, self.alpha = c, phi, fit, alpha
        self.dilatancy = None   # (the plane-strain fit's psi; None: phi)

    @property
    def strength(self):
        """Cohesion ``c``, or None for a potential."""
        return self.c

    def theta0(self):
        """
        Lode angle of the fit.

        Returns
        -------
        float
            Angle ``theta0`` in radians.
        """
        fit, phi = self.fit, self.phi
        if not isinstance(fit, str):
            return fit
        dil = phi if self.dilatancy is None else self.dilatancy
        return {"plane_strain": lambda: -jnp.arctan(jnp.sin(dil)
                                                   / jnp.sqrt(3.0)),
                "compression": lambda: jnp.pi / 6,
                "extension": lambda: -jnp.pi / 6,
                "inscribed": lambda: -jnp.arctan(jnp.sin(phi)
                                                 / jnp.sqrt(3.0)),
                "average": lambda: jnp.radians(4.22)}[fit]()

    def cone(self):
        """
        Coefficients of the cone.

        Returns
        -------
        tuple
            Pair ``(alpha, k)``, such that
            ``sqrt(3 J2) + alpha tr(sigma) = k c`` on the surface.
        """
        if self.alpha is not None:
            return self.alpha, 1.0
        t, sp = self.theta0(), jnp.sin(self.phi)
        D = jnp.sqrt(3.0) * jnp.cos(t) - sp * jnp.sin(t)
        return sp / D, 3 * jnp.cos(self.phi) / D

    @property
    def pressure(self):
        """Coefficient ``a = alpha / k``, or ``tan(phi) / 3`` for a fit."""
        alpha, k = self.cone()
        return alpha / k

    def deviatoric(self, s):
        """
        Compute the deviatoric part of the equivalent stress.

        Parameters
        ----------
        s : array
            Deviator of the stress, ``3 x 3``.

        Returns
        -------
        array
            Deviatoric part ``sqrt(3 J2) / k``.
        """
        return jnp.sqrt(1.5 * jnp.sum(s * s) + _TINY) / self.cone()[1]

    def dual(self, m):
        """
        Compute the dual norm of the deviatoric function.

        Parameters
        ----------
        m : array
            A ``3 x 3`` deviator.

        Returns
        -------
        array
            Dual norm ``k sqrt(2/3 m : m)``, that is, the maximum of ``m : s``
            over ``deviatoric(s) <= 1``.
        """
        return jnp.sqrt(2.0 / 3.0 * jnp.sum(m * m) + _TINY) * self.cone()[1]

    def equivalent(self, sig):
        """
        Compute the equivalent stress of the cone.

        Parameters
        ----------
        sig : array
            Stress, ``3 x 3``, with tension positive.

        Returns
        -------
        array
            Equivalent stress ``(sqrt(3 J2) + alpha tr(sig)) / k``, in the
            units of the cohesion.
        """
        alpha, k = self.cone()
        return (Mises().equivalent(sig) + alpha * T.tr(sig)) / k

    def return_map(self, law, eps, state, g):
        """
        Compute the return of :class:`Plastic` in closed form.

        This is the return to the cone or to its apex. It is used for a
        stiffness known to be isotropic and a potential that is None or
        DruckerPrager.

        Parameters
        ----------
        law : Plastic
            Plastic law.
        eps : array
            Strain, ``3 x 3``.
        state : tuple
            State before the step.
        g : DruckerPrager or None
            Potential of the law.

        Returns
        -------
        tuple or None
            Pair ``(plastic strain, d kappa)``. Otherwise, None is returned,
            and the law uses its local Newton iteration.
        """
        if g is not None and not isinstance(g, DruckerPrager):
            return None
        return law._closed(eps, state, self, self if g is None else g)


def _lode_sin3(s):
    """sin(3 theta) of a deviator s (tension positive: theta = pi/6 in
    triaxial compression, -pi/6 in triaxial extension). Not clipped to
    [-1, 1] (a clip at its bound halves the derivatives there: exactly
    triaxial states)."""
    J2 = 0.5 * jnp.sum(s * s)
    J3 = (s[0, 0] * (s[1, 1] * s[2, 2] - s[1, 2] * s[2, 1])
          - s[0, 1] * (s[1, 0] * s[2, 2] - s[1, 2] * s[2, 0])
          + s[0, 2] * (s[1, 0] * s[2, 1] - s[1, 1] * s[2, 0]))
    return -1.5 * jnp.sqrt(3.0) * J3 / (J2 + _TINY) ** 1.5


class MohrCoulomb(Cone):
    r"""
    Yield surface of Mohr and Coulomb.

    The surface with the cohesion ``c`` and the friction angle ``phi`` is
    the pyramid

    .. math::

        f = \frac{(\sigma_1 - \sigma_3)
        + (\sigma_1 + \sigma_3) \sin\varphi}{2 \cos\varphi} \le c.

    Here :math:`\sigma_1 \ge \sigma_2 \ge \sigma_3` are the principal
    stresses, with tension positive, and the equivalent stress is in the
    units of the cohesion. The apex is at the mean stress ``c cot(phi)``.
    With ``phi = 0``, this is the surface of Tresca. The corners of the
    pyramid are treated according to ``corners``:

    - "exact": the pyramid itself. In :class:`Plastic`, its return is in
      closed form, in the principal stresses, to a plane, to an edge or to
      the apex. It holds for an isotropic stiffness only, since the stress
      then stays coaxial with the trial stress. The potential must be None
      or ``MohrCoulomb(phi=psi)``, whose planes are exact too.
    - "smooth": the pyramid smoothed at its edges, with C2 continuity
      [Abbo2011]_. The equivalent stress is that of the cone of
      :class:`DruckerPrager` at the own Lode angle of the stress
      [Wojciechowski2018]_,

      .. math::

          f = \frac{q D(\theta) + \sin\varphi
          \operatorname{tr} \boldsymbol{\sigma}}{3 \cos\varphi},
          \quad D = \sqrt{3} \cos\theta - \sin\varphi \sin\theta.

      It is exactly the pyramid for :math:`|\theta| \le \theta_t`. Beyond
      this angle, :math:`D = A + B \sin 3\theta + C \sin^2 3\theta`. The
      value, the slope and the curvature are continuous at
      :math:`\theta_t`, and the slope is zero at the edges. Thus, the
      surface is smooth and convex. The strength at the edges is below that
      of the pyramid. With ``theta_t = 25`` degrees and ``phi = 30``
      degrees, it is lower by 3.3 % in triaxial compression and by 0.8 % in
      extension.
    - "auto" (the default): "exact" where :class:`Plastic` can use it, and
      "smooth" otherwise. The exact pyramid requires a potential that is
      None or MohrCoulomb and a stiffness not known to be anisotropic. A
      traced stiffness is taken as isotropic. Otherwise, for example with a
      :class:`DruckerPrager` or another potential or with an anisotropic
      stiffness, the surface is smoothed. The law resolves the choice when
      it is constructed. Alone, outside a law, the surface is the pyramid.

    Parameters
    ----------
    c : float, optional
        Cohesion, that is, the strength. It is 0 for a cohesionless
        material. A potential does not need it.
    phi : float
        Friction angle in radians. For a potential (the ``g`` of
        :class:`Plastic`), it is the dilatancy angle ``psi``.
    theta_t : float, default 25 degrees
        Lode angle at which the smoothing starts, in radians.
    corners : {"auto", "smooth", "exact"}, default "auto"
        Treatment of the corners.

    Raises
    ------
    ValueError
        If ``phi`` is not given, or ``corners`` is unknown.

    Notes
    -----
    A traced anisotropic stiffness requires ``corners="smooth"``.

    References
    ----------
    .. [Abbo2011] A. J. Abbo, A. V. Lyamin, S. W. Sloan, J. P.
       Hambleton, A C2 continuous approximation to the Mohr-Coulomb
       yield surface, International Journal of Solids and Structures 48
       (2011) 3001-3010. https://doi.org/10.1016/j.ijsolstr.2011.06.021

    Examples
    --------
    The uniaxial compressive strength is
    ``2 c cos(phi) / (1 - sin(phi))``:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> c, phi = 10.0, jnp.radians(30.0)
    >>> qu = 2 * c * jnp.cos(phi) / (1 - jnp.sin(phi))
    >>> f = M.MohrCoulomb(c, phi)
    >>> round(float(f.equivalent(jnp.diag(jnp.array([0.0, 0.0, -qu])))), 6)
    10.0
    """

    _static = ("corners",)

    def __init__(self, c=None, phi=None, theta_t=math.radians(25.0),
                 corners="auto"):
        if phi is None:
            raise ValueError("MohrCoulomb: phi is required")
        if corners not in ("auto", "smooth", "exact"):
            raise ValueError(f"MohrCoulomb: corners {corners!r} is not "
                             "'auto', 'smooth' or 'exact'")
        self.c, self.phi, self.theta_t = c, phi, theta_t
        self.corners = corners

    @property
    def strength(self):
        """Cohesion ``c``, or None for a potential."""
        return self.c

    @property
    def pressure(self):
        """Coefficient ``a = tan(phi) / 3``."""
        return jnp.tan(self.phi) / 3

    def _D(self, s3):
        sp = jnp.sin(self.phi)
        D = lambda t: jnp.sqrt(3.0) * jnp.cos(t) - sp * jnp.sin(t)
        sT = jnp.sin(3 * self.theta_t)
        t = jnp.arcsin(jnp.clip(s3, -sT, sT)) / 3      # (inner: no
        out = D(t)                                     # arcsin at +-1)
        for sgn in (1.0, -1.0):
            tt = sgn * self.theta_t
            u, c3 = jnp.sin(3 * tt), jnp.cos(3 * tt)
            M = jnp.array([[1.0, u, u * u], [0.0, 3 * c3, 6 * c3 * u],
                           [0.0, -9 * u, 18 * (c3 * c3 - u * u)]])
            rhs = jnp.stack([D(tt), jax.grad(D)(tt),
                             jax.grad(jax.grad(D))(tt)])
            A, B, C = _linalg.inv(M) @ rhs
            out = jnp.where(sgn * s3 > sT, A + B * s3 + C * s3 * s3, out)
        return out

    def deviatoric(self, s):
        """
        Compute the deviatoric part of the equivalent stress.

        For the pyramid, it is ``((s1 - s3) + (s1 + s3) sin(phi)) /
        (2 cos(phi))``, in the principal values of the deviator. For the
        smoothed surface, it is ``q D(theta) / (3 cos(phi))``.

        Parameters
        ----------
        s : array
            Deviator of the stress, ``3 x 3``.

        Returns
        -------
        array
            Deviatoric part, in the units of the cohesion.
        """
        if self.corners != "smooth":    # ((s1 - s3) + (s1 + s3) sin(phi))
            s1, _, s3 = jnp.sort(jnp.linalg.eigvalsh(T.sym(s)))[::-1]
            return ((s1 - s3) + (s1 + s3) * jnp.sin(self.phi)) / \
                (2 * jnp.cos(self.phi))
        q = jnp.sqrt(1.5 * jnp.sum(s * s) + _TINY)
        return q * self._D(_lode_sin3(s)) / (3 * jnp.cos(self.phi))

    def return_map(self, law, eps, state, g):
        """
        Compute the return of :class:`Plastic` in closed form.

        For ``corners="exact"``, this is the return to a plane, an edge or the
        apex, in the principal values of the trial ``xi = sigma - beta``. The
        backstress moves with the plastic strain. Therefore, the moduli of the
        return are ``K + 2 Hk / 9`` and ``G + Hk / 3``, where ``K`` and ``G``
        are the projections of the isotropic stiffness. The plastic strain is
        on the eigenvectors of the trial, and its derivative holds also at
        equal principal stresses.

        Parameters
        ----------
        law : Plastic
            Plastic law.
        eps : array
            Strain, ``3 x 3``.
        state : tuple
            State before the step.
        g : MohrCoulomb or None
            Potential of the law.

        Returns
        -------
        tuple or None
            Pair ``(plastic strain, d kappa)``. For ``corners="smooth"``, None
            is returned, and the law uses its local Newton iteration.
        """
        if self.corners == "smooth":
            return None
        ep0, k0, b0 = state
        K, G = _isotropic_moduli(law.C)
        c = 2.0 / 3.0 * law.Hk
        xi = T.ddot(law.C, eps - ep0) - b0
        psi = self.phi if g is None else g.phi
        dep, dl = T.sym_function(xi, _mc_principal, self.c, self.phi, psi,
                                 law.H, k0, K + c / 3, G + c / 2,
                                 has_aux=True)
        return ep0 + dep, dl

    def dual(self, m):
        """
        Compute the dual norm of the deviatoric function.

        The maximum of ``m : s`` over ``f_d(s) <= 1`` is sought over the Lode
        angles of the deviators ``s`` coaxial with ``m``. The angles are
        sampled twice, and the result is refined by a parabola, to about 1e-10
        relative. The norm only decides whether a return is to the apex.

        Parameters
        ----------
        m : array
            A ``3 x 3`` deviator.

        Returns
        -------
        array
            Dual norm.
        """
        m = jax.lax.stop_gradient(m)
        lam = jnp.sort(jnp.linalg.eigvalsh(0.5 * (m + m.T)))[::-1]

        def ratio(th):          # m:s / g(s), s of the Lode angles th
            a = jnp.sqrt(3.0) * jnp.tan(th)
            k = jnp.stack([1 - a / 3, 2 * a / 3, -1 - a / 3], -1)
            g = jax.vmap(lambda v: self.deviatoric(jnp.diag(v)))(k)
            return (k @ lam) / g
        th = jnp.linspace(-jnp.pi / 6, jnp.pi / 6, 121)
        h = th[1] - th[0]
        t0 = th[jnp.argmax(ratio(th))]
        th = jnp.clip(t0 + jnp.linspace(-h, h, 41), -jnp.pi / 6, jnp.pi / 6)
        r = ratio(th)
        i = jnp.clip(jnp.argmax(r), 1, len(th) - 2)
        a, b, c = r[i - 1], r[i], r[i + 1]
        den = a - 2 * b + c
        return jnp.maximum(b, jnp.where(den < 0, b - 0.125 * (c - a) ** 2
                                        / den, b))


def _isotropic_moduli(C):
    """K and G of a stiffness tensor (its isotropic projections)."""
    K = jnp.einsum("...iijj", C) / 9
    return K, (jnp.einsum("...ijij", C) - 3 * K) / 10


# the stiffnesses made by isotropic(), traced ones too (by id, while they
# live): isotropic whatever E and nu, see _isotropic
_MADE_ISOTROPIC = {}


def _made_isotropic(C):
    """C, made by isotropic(), recorded as isotropic (_isotropic)."""
    key = id(C)
    _MADE_ISOTROPIC[key] = weakref.ref(
        C, lambda _, key=key: _MADE_ISOTROPIC.pop(key, None))
    return C


def _isotropic(C):
    """Whether C (an array or a Field of them) is isotropic: True or
    False, None if it is traced (unknown); True for a C made by
    isotropic(), traced too (e.g. under AD with respect to E: a law's
    static isotropy, its closed-form returns, as for a concrete C)."""
    made = _MADE_ISOTROPIC.get(id(C))
    if made is not None and made() is C:
        return True
    try:
        C = np.asarray(getattr(C, "data", C), dtype=float)
    except (TypeError, jax.errors.TracerArrayConversionError):
        return None
    K = np.einsum("...iijj", C) / 9     # (numpy: concrete within a trace)
    G = (np.einsum("...ijij", C) - 3 * K) / 10
    i = np.eye(3)
    I4 = 0.5 * (np.einsum("ik,jl->ijkl", i, i)
                + np.einsum("il,jk->ijkl", i, i))
    iso = (np.einsum("...,ij,kl->...ijkl", K - 2 * G / 3, i, i)
           + np.einsum("...,ijkl->...ijkl", 2 * G, I4))
    return bool(np.allclose(C, iso, rtol=1e-10,
                            atol=1e-12 * np.abs(C).max()))


def _check_isotropic(C, who):
    """Raise if a concrete C (an array or a Field of them) is not
    isotropic; a traced one is taken as it is."""
    if _isotropic(C) is False:
        raise ValueError(f"{who}: C is not isotropic")


def _mc_planes(phi):
    """The Mohr-Coulomb planes in principal stresses (s1 >= s2 >= s3,
    tension positive) in units of the cohesion, rows: the main one (s1,
    s3), the second plane of the compression edge s1 = s2 (s2, s3) and
    of the extension edge s2 = s3 (s1, s2)."""
    sp, cp = jnp.sin(phi), jnp.cos(phi)
    a, b, z = (1 + sp) / (2 * cp), -(1 - sp) / (2 * cp), jnp.zeros_like(sp)
    return jnp.stack([jnp.stack([a, z, b]), jnp.stack([z, a, b]),
                      jnp.stack([a, b, z])])


def _mc_principal(lam, c, phi, psi, H, k0, K, G):
    """
    The Mohr-Coulomb return in principal values lam (descending) of the
    trial: (the plastic strain's principal values, d kappa). Linear
    isotropic elasticity K, G (D = (K - 2 G / 3) 1 1 + 2 G I) and
    hardening H of the cohesion; the planes of f (phi) and of the
    potential (psi), the multipliers in units of the strength (d kappa
    their sum). Each candidate in closed form (linear in the
    multipliers); the first valid by de Souza Neto, Peric & Owen (2008,
    Box 8.5): the main plane if it keeps s1 >= s2 >= s3; else the edge
    whose order it breaks first (by the trial: (1 - sin(psi)) (s1 - s2)
    > (1 + sin(psi)) (s2 - s3), the extension edge) if it keeps the
    remaining order; else the apex, p = (c + H kappa) cot(phi) (psi = H
    = 0: the volumetric flow free, d kappa the dual norm of the
    deviatoric flow, 2 max |e_i|). phi = 0 (Tresca): no apex.
    """
    dt = lam.dtype
    one = jnp.ones(3, dt)
    D = (K - 2 * G / 3) * jnp.outer(one, one) + 2 * G * jnp.eye(3, dtype=dt)
    n, m = _mc_planes(phi), _mc_planes(psi)
    r = c + H * k0
    scale = jnp.max(jnp.abs(lam)) + jnp.abs(r) + _TINY
    tol = 1e-12 * scale
    f_tr = n[0] @ lam - r

    dl_a = f_tr / (n[0] @ D @ m[0] + H)             # the main plane
    s_a = lam - dl_a * D @ m[0]

    def edge(k):                                    # planes 0 and k
        N, Mm = n[jnp.array([0, k])], m[jnp.array([0, k])]
        x = _linalg.inv(N @ D @ Mm.T + H) @ (N @ lam - r)  # (2 x 2)
        return lam - D @ (Mm.T @ x), jnp.sum(x)
    s_c, dl_c = edge(1)                             # s1 = s2
    s_e, dl_e = edge(2)                             # s2 = s3

    sp, cp = jnp.sin(phi), jnp.cos(phi)
    cot = cp / jnp.where(sp > 0, sp, 1.0)           # the apex
    tpsi = jnp.tan(psi)
    p_tr = jnp.sum(lam) / 3
    free = (psi == 0) & (H == 0)
    den = K * tpsi + H * cot
    dl_v = (p_tr - r * cot) / jnp.where(free, 1.0, den)
    p_ap = (r + jnp.where(free, 0.0, H * dl_v)) * cot
    s_ap = p_ap * one
    dev = (lam - p_tr) / (2 * G)
    dl_ap = jnp.where(free, 2 * jnp.maximum(dev[0], -dev[2]), dl_v)

    main = (s_a[0] - s_a[1] >= -tol) & (s_a[1] - s_a[2] >= -tol)
    ext = (1 - jnp.sin(psi)) * (lam[0] - lam[1]) > \
        (1 + jnp.sin(psi)) * (lam[1] - lam[2])
    s_ed = jnp.where(ext, s_e, s_c)
    dl_ed = jnp.where(ext, dl_e, dl_c)
    ok_ed = jnp.where(ext, s_ed[0] - s_ed[1], s_ed[1] - s_ed[2]) >= -tol
    ok_ed = ok_ed | ~(sp > 0)
    s = jnp.where(main, s_a, jnp.where(ok_ed, s_ed, s_ap))
    dl = jnp.where(main, dl_a, jnp.where(ok_ed, dl_ed, dl_ap))
    plastic = f_tr > 0
    ds = jnp.where(plastic, lam - s, 0.0)
    dep = (ds - jnp.mean(ds)) / (2 * G) + jnp.sum(ds) / (9 * K)
    return dep, jnp.where(plastic, dl, 0.0)


_STEPS = tuple(0.5 ** k for k in range(6))    # (local line search)
_YIELD_TOL = 1e-12  # the closed-form returns: elastic within this of
# the surface (its result is outside by round-off, ~1e-12 relative:
# the state of a converged step stays elastic, as the local Newton's
# is on average)
_APEX_TOL = 1e-6    # the apex also where the cone's deviator is below
# ~1e-6 of the trial's: there the cone return is ill-conditioned (1 / q
# terms, cancellation), the apex within that of the solution


def _newton_solve(f, x0, tol=1e-12, maxiter=50, floor=1e-8):
    """Newton iterations for f(x) = 0 (small dense systems), the step
    of the smallest residual among 1, 1/2, ... 1/32 (a line search:
    strongly curved surfaces, e.g. Mohr-Coulomb near its apex; near
    the root the full step), then one full step more (to round-off; a
    singular one not taken): x and whether they converged (False also
    for a non-finite residual; then x0). Converged: the residual below
    tol, or below 'floor' and no longer falling (by 10 % in a step:
    round-off, e.g. the flow direction s / q near a cone's apex, where
    tol is not attainable). An exact x0: no iteration."""
    def norm(r):
        return jnp.nan_to_num(jnp.linalg.norm(r), nan=jnp.inf)

    def body(c):
        x, r, res, k, _ = c
        dx = jnp.linalg.solve(jax.jacfwd(f)(x), r)
        xs = x - jnp.asarray(_STEPS, x.dtype)[:, None] * dx
        rs = jax.vmap(f)(xs)
        i = jnp.argmin(jax.vmap(norm)(rs))
        new = norm(rs[i])
        return xs[i], rs[i], new, k + 1, new > 0.9 * res

    def done(c):
        return (c[2] <= tol) | (c[4] & (c[2] <= floor))

    def cond(c):
        return ~done(c) & (c[3] < maxiter)
    r0 = f(x0)
    c = jax.lax.while_loop(cond, body, (x0, r0, norm(r0), 0, False))
    x, r = c[:2]
    ok = done(c)
    xn = x - jnp.linalg.solve(jax.jacfwd(f)(x), r)
    x = jnp.where(ok & jnp.all(jnp.isfinite(xn)), xn, x)
    return jnp.where(ok, x, x0), ok


def _linear_stress(law):
    """The law's stress affine in the strain (its linearity "constant" or
    "affine", no internal variables): one Newton step is exact."""
    return law.linearity in ("constant", "affine") and law.internal is None


def _out_of_plane(eps, e):
    """The strain eps (3 x 3) with its out-of-plane components e =
    (zz, yz, xz)."""
    return eps.at[2, 2].set(e[0]).at[1, 2].set(e[1]).at[2, 1].set(e[1]) \
        .at[0, 2].set(e[2]).at[2, 0].set(e[2])


def _condense(stress, eps, state, e0, linear):
    """
    Plane stress at a point: the out-of-plane strains e = (eps_zz,
    eps_yz, eps_xz) for which stress(eps with e, state) has sigma_zz =
    sigma_yz = sigma_xz = 0 (eps: the in-plane strain, its out-of-plane
    components replaced). Linear (an affine stress): one Newton step
    from 0, exact; else the local Newton from e0 (the last step's: a warm
    start), custom_root (the tangent by implicit differentiation: the
    condensed one). Returns (sigma with those components 0, the law's
    new state, e); not converged: NaN (the step is cut).
    """
    def oop(e):
        sig, _ = stress(_out_of_plane(eps, e), state)
        return jnp.stack([sig[2, 2], sig[1, 2], sig[0, 2]])

    z = jnp.zeros(3, eps.dtype)
    if linear:
        e = -jnp.linalg.solve(jax.jacfwd(oop)(z), oop(z))
        failed = False
    else:
        # the residual relative to the stress at the warm start (the
        # tolerances of _newton_solve are absolute)
        s0, _ = stress(_out_of_plane(eps, e0), state)
        sc = jax.lax.stop_gradient(jnp.sqrt(jnp.sum(s0 * s0)))
        sc = jnp.where(sc > 0, sc, 1.0)
        e, ok = jax.lax.custom_root(lambda e: oop(e) / sc, e0,
                                    _newton_solve, _tangent_solve,
                                    has_aux=True)
        failed = ~ok
    sig, new = stress(_out_of_plane(eps, e), state)
    sig = _out_of_plane(sig, z)
    return jax.tree_util.tree_map(lambda a: jnp.where(failed, jnp.nan, a),
                                  (sig, tuple(new), e))


def _tangent_solve(g, y):
    """The linear solves of custom_root's derivatives. A singular
    Jacobian (a branch not selected, e.g. the cone's at its apex)
    replaced by the identity: zero for its zero cotangents, not NaN."""
    A = jax.jacfwd(g)(y)
    bad = ~jnp.all(jnp.isfinite(jnp.linalg.solve(A, jnp.ones_like(y))))
    return jnp.linalg.solve(jnp.where(bad, jnp.eye(len(y)), A), y)


class Plastic(Solid):
    r"""
    Elastoplasticity at small strains.

    The stress is given by the elastic strain,
    :math:`\boldsymbol{\sigma} = \mathbb{C} : (\boldsymbol{\varepsilon}
    - \boldsymbol{\varepsilon}_p)`, within the yield surface

    .. math::

        f(\boldsymbol{\sigma} - \boldsymbol{\beta}) \le
        \sigma_y + H \kappa.

    Here :math:`f` is the equivalent stress and :math:`\sigma_y` is the
    strength of the yield surface ``f``. ``H`` is the modulus of the linear
    isotropic hardening of the strength, and :math:`\boldsymbol{\beta}` is
    the backstress of the linear kinematic hardening of Prager. The plastic
    strain flows along the gradient of the potential ``g``,

    .. math::

        d\boldsymbol{\varepsilon}_p = d\lambda \,
        \frac{\partial g}{\partial \boldsymbol{\sigma}}, \quad
        d\kappa = d\lambda, \quad
        d\boldsymbol{\beta} = \tfrac{2}{3} H_k \,
        d\boldsymbol{\varepsilon}_p.

    Thus, :math:`\kappa` is the plastic multiplier. For :class:`Mises`, it
    is the equivalent plastic strain. Without a potential, the flow is
    associated, ``g = f``.

    The return mapping is implicit (backward Euler). It uses a local
    Newton iteration with a line search. The consistent tangent follows by
    implicit differentiation. Where the iteration does not converge, the
    stress and the state are NaN. Then :func:`~fempy.solvers.newton`
    halves its step, and an analysis cuts the load step. A yield surface
    with a return of its own (``f.return_map``) replaces the iteration:

    - :class:`MohrCoulomb` with exact corners (by default, where possible).
      The return is in closed form in the principal stresses, and it does
      not fail. It requires an isotropic stiffness and a potential that is
      None or ``MohrCoulomb(phi=psi)``.
    - :class:`DruckerPrager` (with a potential that is None or
      DruckerPrager) and :class:`Mises` (with a potential that is None or
      Mises). The radial return and the return to the apex are in closed
      form, and they are the same as those of the local iteration. They
      require a stiffness known to be isotropic at construction. Such a
      stiffness is made by :func:`isotropic` (traced too, for example
      under AD with respect to ``E``), or it is a concrete isotropic array
      or field. Another traced stiffness takes the local iteration.

    A cone yield surface with a cone potential (:class:`DruckerPrager`,
    :class:`MohrCoulomb`) returns to the apex where that is the solution,
    for example under a large mean tension. The increment of the plastic
    strain is then in the normal cone of the potential at its apex:

    - Its volumetric part is ``tr(d eps_p) = 3 a_g dlambda``. Here ``a_g``
      is the pressure coefficient of the potential, that is, the ``a`` of
      :class:`Cone`, equal to ``tan(psi) / 3`` for the dilatancy angle
      ``psi``.
    - The dual norm of its deviatoric part is at most ``dlambda``.

    A potential without dilatancy (``psi = 0``, ``a_g = 0``) is taken as
    the limit ``a_g -> 0``:

    - In perfect plasticity (``H = 0``), any ``tr(d eps_p) >= 0`` is
      allowed at the apex. That is, the volumetric flow is free. The
      stress is at the apex wherever the trial pressure is beyond it, and
      ``kappa`` grows by the deviatoric flow only.
    - With hardening (``H != 0``), ``tr(d eps_p) = 0``, and the apex
      hardens to the trial pressure.

    Parameters
    ----------
    C : array or Field
        Elastic stiffness, possibly anisotropic.
    f : Mises, Hill48, DruckerPrager or MohrCoulomb
        Yield surface, with its strength. A zero strength (a cohesionless
        material) is allowed. Any object with ``equivalent(sig)`` and
        ``strength``, and optionally ``return_map``, is a yield surface. A
        cone (:class:`Cone`) also has ``deviatoric``, ``pressure`` and
        ``dual``. A :class:`DruckerPrager` with the fit "plane_strain"
        takes its Lode angle from the dilatancy angle of the potential.
        This angle is the ``phi`` of the potential, 0 for a potential of
        :class:`Mises` or :class:`Hill48`, or the ``phi`` of ``f`` without a
        potential.
    g : optional
        Plastic potential, of the same kinds, without a strength. Examples
        are ``DruckerPrager(phi=psi)`` or ``MohrCoulomb(phi=psi)``, with the
        dilatancy angle ``psi``. By default, the flow is associated.
    H : float, default 0.0
        Modulus of the linear isotropic hardening.
    Hk : float, default 0.0
        Modulus of the linear kinematic hardening.

    Attributes
    ----------
    state_names : tuple of str
        Names ``("plastic_strain", "kappa", "backstress")`` of the state.
        All of them are internal variables (see :class:`Solid`).

    Raises
    ------
    ValueError
        If ``f`` has no strength, if a "plane_strain" fit of ``f`` gets no
        dilatancy angle from a DruckerPrager ``g``, or if an exact
        MohrCoulomb is combined with another surface or with an anisotropic
        stiffness.

    See Also
    --------
    Delayed : The viscoplasticity of Duvaut and Lions,
        ``Delayed(Plastic(...), tau)``.
    Implex : The IMPL-EX integration, ``Implex(Plastic(...))``.

    Notes
    -----
    The stress at the given state, ``stress_at``, is
    ``C : (eps - eps_p)``. Therefore, the law is "affine" (see
    :class:`Law`).

    Examples
    --------
    A strain beyond the yield puts the stress on the hardened surface:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> law = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0), H=1000.0)
    >>> state = tuple(jnp.zeros(s) for s in law.state_shapes)
    >>> sig, new = law.stress(jnp.diag(jnp.array([2e-3, 0.0, 0.0])), state)
    >>> kappa = new[1]
    >>> se = M.Mises().equivalent(sig)
    >>> round(float(se), 4), round(float(250.0 + 1000.0 * kappa), 4)
    (250.2489, 250.2489)
    """

    state_shapes = ((3, 3), (), (3, 3))
    state_names = internal = ("plastic_strain", "kappa", "backstress")
    linearity = "affine"                # (stress_at)
    _static = ("isotropic",)

    def __init__(self, C, f, g=None, H=0.0, Hk=0.0):
        if not hasattr(f, "strength") or f.strength is None:
            raise ValueError("Plastic: f is a yield surface with its "
                             "strength (Mises(sy), DruckerPrager(c, phi), "
                             "MohrCoulomb(c, phi), ...)")
        self.isotropic = _isotropic(C)  # (None: traced, unknown)
        f, g = _corners(f, g, self.isotropic)
        if _plane_strain_fit(f) and isinstance(g, DruckerPrager) and \
                g.phi is None:
            raise ValueError("Plastic: f's fit 'plane_strain' needs the "
                             "dilatancy angle of g (DruckerPrager(phi="
                             "psi)), or give f a fit angle")
        if _exact(f):
            if g is not None and not isinstance(g, MohrCoulomb):
                raise ValueError("Plastic: an exact MohrCoulomb f takes a "
                                 "potential None or MohrCoulomb(phi=psi)")
            _check_isotropic(C, "Plastic with an exact MohrCoulomb")
        elif _exact(g):
            raise ValueError("Plastic: an exact MohrCoulomb potential "
                             "needs an exact MohrCoulomb f")
        self.C, self.f, self.g, self.H, self.Hk = C, f, g, H, Hk

    def surfaces(self):
        """
        Return the yield surface and the potential used by the return.

        Returns
        -------
        tuple
            Pair ``(f, g)``. Here ``f`` is the yield surface. A "plane_strain"
            fit of :class:`DruckerPrager` is taken at the dilatancy angle of
            the potential. ``g`` is the potential, or ``f`` if there is none.
        """
        f, g = self.f, self.g
        if _plane_strain_fit(f) and g is not None:
            f = f.replace(dilatancy=g.phi if isinstance(
                g, (DruckerPrager, MohrCoulomb)) else 0.0)
        return f, f if g is None else g

    def stress(self, eps, state):
        return self._return(eps, state)

    def stress_at(self, eps, state):
        """
        Compute the stress at the given plastic strain.

        Parameters
        ----------
        eps : array
            Strain, ``3 x 3``.
        state : tuple
            State, with the plastic strain.

        Returns
        -------
        tuple
            Pair ``(C : (eps - eps_p), state)``.
        """
        return T.ddot(self.C, eps - state[0]), state

    def _return(self, eps, state):
        """The implicit (backward Euler) return: (sigma, (plastic strain,
        kappa, backstress)). The surface's own return where it has one
        (f.return_map(law, eps, state, g): (plastic strain, d kappa), or
        None), else the local Newton (_local)."""
        ep0, k0, b0 = state
        crit, pot = self.surfaces()
        own = getattr(crit, "return_map", None)
        own = None if own is None else own(self, eps, state, self.g)
        if own is None:
            ep, dl, failed = self._local(eps, state, crit, pot)
        else:
            (ep, dl), failed = own, False
        beta = b0 + 2.0 / 3.0 * self.Hk * (ep - ep0)
        out = T.ddot(self.C, eps - ep), (ep, k0 + dl, beta)
        return jax.tree_util.tree_map(          # (failed: NaN, a cut step)
            lambda a: jnp.where(failed, jnp.nan, a), out)

    def _closed(self, eps, state, crit, pot):
        """
        The return in closed form for a C known isotropic (at
        construction, _isotropic; else the local Newton) and a cone
        or Mises surface with a circular potential (DruckerPrager,
        Mises): the radial return (_radial: the Lode angle stays, f
        linear in dlambda), at the apex of a cone where that is the
        solution (_apex_closed). (plastic strain, d kappa), or None.
        """
        if self.isotropic is not True:
            return None
        ep0, k0, b0 = state
        trial = T.ddot(self.C, eps - ep0)
        r = crit.strength + self.H * k0
        tol = _YIELD_TOL * (jnp.abs(r) + jnp.sqrt(jnp.sum(
            (trial - b0) ** 2)))
        plastic = crit.equivalent(trial - b0) - r > tol
        x = self._radial(eps, state, trial, crit, pot)
        ep, dl = x[:9].reshape(3, 3), x[9]
        if isinstance(crit, Cone) and isinstance(pot, Cone):
            ea, da, apex = self._apex_closed(trial, state, crit, pot)
            ep, dl = jnp.where(apex, ea, ep), jnp.where(apex, da, dl)
        return jnp.where(plastic, ep, ep0), jnp.where(plastic, dl, 0.0)

    def _apex_closed(self, trial, state, crit, pot):
        """_apex for an isotropic C (K, G; with the backstress K + 2 Hk
        / 9, G + Hk / 3) in closed form: the deviator of xi = trial -
        beta returned entirely, d eps_p = dev(xi) / (2 G) + tr / 3 I,
        (K tr = p - p_a)."""
        ep0, k0, b0 = state
        a, sy, ag = crit.pressure, crit.strength, pot.pressure
        K, G = _isotropic_moduli(self.C)
        c = 2.0 / 3.0 * self.Hk
        K, G = K + c / 3, G + c / 2
        a_ = jnp.where(a > 0, a, 1.0)       # (safe: no apex otherwise)
        free = (ag == 0) & (self.H == 0)    # (free volumetric flow)
        xi = trial - b0
        s, p = T.dev(xi), T.tr(xi) / 3
        dp = p - (sy + self.H * k0) / (3 * a_)
        dl = dp / jnp.where(free, 1.0, 3 * ag * K + self.H / (3 * a_))
        tr = jnp.where(free, dp / K, 3 * ag * dl)
        d = s / (2 * G) + tr / 3 * jnp.eye(3, dtype=s.dtype)
        dev = pot.dual(s / (2 * G))
        dl = jnp.where(free, dev, dl)
        ok = jnp.where(free, tr >= -_APEX_TOL * dev,
                       (dl >= 0) & (dev <= dl * (1 + _APEX_TOL)))
        return ep0 + d, dl, (a > 0) & ok

    def _local(self, eps, state, crit, pot):
        """The return by a local Newton iteration: (plastic strain, d
        kappa, failed)."""
        ep0, k0, b0 = state
        C = self.C
        sy = crit.strength
        c = 2.0 / 3.0 * self.Hk
        trial = T.ddot(C, eps - ep0)
        plastic = crit.equivalent(trial - b0) > sy + self.H * k0
        scale = jnp.where(sy > 0, sy,               # (0: cohesionless)
                          jnp.maximum(jnp.sqrt(jnp.sum(trial * trial)), 1.0))

        apex = jnp.zeros((), bool)
        if isinstance(crit, Cone) and isinstance(pot, Cone):
            ea, da, apex = self._apex(eps, state, crit, pot)
        cone = plastic & ~apex      # (the others: a trivial residual,
        # no iteration; vmapped, all points wait for the slowest)
        x0 = self._radial(eps, state, trial, crit, pot)

        def resid(x):
            ep, dl = x[:9].reshape(3, 3), x[9]
            beta = b0 + c * (ep - ep0)
            sig = T.ddot(C, eps - ep)
            n = jax.grad(pot.equivalent)(sig - beta)
            r1 = ep - ep0 - dl * n
            r2 = (crit.equivalent(sig - beta) - sy - self.H * (k0 + dl)) / \
                scale
            return jnp.where(cone, jnp.concatenate([r1.reshape(-1),
                                                    r2[None]]), x - x0)
        x, ok = jax.lax.custom_root(resid, x0, _newton_solve,
                                    _tangent_solve, has_aux=True)
        ep, dl = x[:9].reshape(3, 3), x[9]
        if isinstance(crit, Cone) and isinstance(pot, Cone):
            ep, dl = jnp.where(apex, ea, ep), jnp.where(apex, da, dl)
            ok = ok | apex
        ep = jnp.where(plastic, ep, ep0)
        dl = jnp.where(plastic, dl, 0.0)
        return ep, dl, plastic & ~ok    # (no return: NaN, the step cut)

    def _radial(self, eps, state, trial, crit, pot):
        """
        The local Newton's start (ep, dlambda): the radial return of the
        isotropic part of C (K, G) for a cone or Mises surface and a
        circular potential (DruckerPrager, Mises): along the radial path
        the Lode angle stays, f is linear in dlambda (exact for
        isotropic C, then no iteration); otherwise (ep0, 0).
        """
        ep0, k0, b0 = state
        zero = jnp.concatenate([ep0.reshape(-1), jnp.zeros(1, ep0.dtype)])
        if not (isinstance(crit, (Cone, Mises)) and
                isinstance(pot, (DruckerPrager, Mises))):
            return zero
        C = self.C
        K = jnp.einsum("iijj", C) / 9
        G = (jnp.einsum("ijij", C) - 3 * K) / 10
        c = 2.0 / 3.0 * self.Hk
        xi = trial - b0
        s, p = T.dev(xi), T.tr(xi) / 3
        q = jnp.sqrt(1.5 * jnp.sum(s * s) + _TINY)
        if isinstance(crit, Cone):
            g, a = crit.deviatoric(s), crit.pressure
        else:
            g, a = q, 0.0
        if isinstance(pot, DruckerPrager):  # (the flow w 3/2 s / q + ag I)
            ag, w = pot.pressure, 1.0 / pot.cone()[1]
        else:
            ag, w = 0.0, 1.0
        f = g + 3 * a * p - crit.strength - self.H * k0
        dl = f / (g * w * (3 * G + 1.5 * c) / q + 3 * a * ag * (3 * K + c)
                  + self.H)
        dl = jnp.maximum(dl, 0.0)
        ep = ep0 + dl * (w * 1.5 * s / q + ag * jnp.eye(3))
        return jnp.concatenate([ep.reshape(-1), dl[None]])

    def _apex(self, eps, state, crit, pot):
        """
        The return to the apex of a cone surface crit (its pressure
        coefficient a; the potential pot, its ag): sigma - beta = p_a I,
        p_a = (sy + H (kappa0 + dlambda)) / (3 a), tr(d eps_p) = 3 ag
        dlambda; linear in (d eps_p, dlambda) (linear hardening): one
        solve. Returns the plastic strain, dlambda and whether it is
        the solution (d eps_p in the normal cone of the potential at
        its apex: the dual norm of its deviatoric part <= dlambda).
        A potential without dilatancy (ag = 0): the limit ag -> 0 of
        that. With H = 0 the volumetric plastic strain is free (the
        normal cone tends to tr(d eps_p) >= 0, dlambda to infinity):
        the apex wherever the trial pressure is beyond it, the cone
        (isochoric flow) elsewhere; dlambda then the deviatoric part's
        dual norm (kappa does not act). With H != 0, tr(d eps_p) = 0:
        the apex hardens to the trial's pressure.
        """
        ep0, k0, b0 = state
        a, sy, ag = crit.pressure, crit.strength, pot.pressure
        c = 2.0 / 3.0 * self.Hk
        a_ = jnp.where(a > 0, a, 1.0)       # (safe: no apex otherwise)
        free = (ag == 0) & (self.H == 0)    # (free volumetric flow)

        def resid(x):                       # (+ the skew part: zero)
            d, dl = x[:9].reshape(3, 3), x[9]
            e = T.sym(d)
            r = T.ddot(self.C, eps - ep0 - e) - b0 - c * e - \
                (sy + self.H * (k0 + dl)) / (3 * a_) * jnp.eye(3)
            flow = jnp.where(free, dl, T.tr(e) - 3 * ag * dl)
            return jnp.concatenate([(r + 0.5 * (d - d.T)).reshape(-1),
                                    flow[None]])
        z = jnp.zeros(10, ep0.dtype)
        x = -jnp.linalg.solve(jax.jacfwd(resid)(z), resid(z))
        d, dl = T.sym(x[:9].reshape(3, 3)), x[9]
        dev = pot.dual(T.dev(d))
        dl = jnp.where(free, dev, dl)
        ok = jnp.where(free, T.tr(d) >= -_APEX_TOL * dev,
                       (dl >= 0) & (dev <= dl * (1 + _APEX_TOL)))
        return ep0 + d, dl, (a > 0) & ok




def _exact(f):
    return isinstance(f, MohrCoulomb) and f.corners != "smooth"


def _corners(f, g, isotropic):
    """f and g with MohrCoulomb's corners="auto" resolved: f exact for a
    potential None or MohrCoulomb and a C not known anisotropic, else
    smooth; a MohrCoulomb g as f (exact for an exact f)."""
    if isinstance(f, MohrCoulomb) and f.corners == "auto":
        exact = (g is None or isinstance(g, MohrCoulomb)) and \
            isotropic is not False
        f = f.replace(corners="exact" if exact else "smooth")
    if isinstance(g, MohrCoulomb) and g.corners == "auto":
        g = g.replace(corners="exact" if _exact(f) else "smooth")
    return f, g


def _plane_strain_fit(f):
    return isinstance(f, DruckerPrager) and f.alpha is None and \
        isinstance(f.fit, str) and f.fit == "plane_strain"


# ### Damage
def equivalent_strain(eps, k=1.0, nu=0.0):
    r"""
    Compute the modified von Mises equivalent strain.

    The equivalent strain of de Vree et al. [deVree1995]_ is

    .. math::

        e = \frac{k - 1}{2 k (1 - 2 \nu)} I_1
        + \frac{1}{2 k} \sqrt{\left(\frac{k - 1}{1 - 2 \nu} I_1\right)^2
        + \frac{12 k}{(1 + \nu)^2} J_2},

    where :math:`I_1` is the first invariant of the strain and :math:`J_2`
    is the second invariant of its deviator. It is sensitive to tension
    through the ratio ``k`` of the compressive to the tensile strength. A
    uniaxial stress in tension gives the strain along it. In compression,
    it gives ``1 / k`` of that strain. The equivalent strain is smooth,
    with a finite derivative at zero strain.

    Parameters
    ----------
    eps : array_like
        Strain, ``3 x 3``.
    k : float, default 1.0
        Ratio of the compressive to the tensile strength.
    nu : float, default 0.0
        Poisson's ratio.

    Returns
    -------
    array
        Equivalent strain.

    References
    ----------
    .. [deVree1995] J. H. P. de Vree, W. A. M. Brekelmans, M. A. J. van
       Gils, Comparison of nonlocal approaches in continuum damage
       mechanics, Computers & Structures 55 (1995) 581-588.
       https://doi.org/10.1016/0045-7949(94)00501-S

    Examples
    --------
    The equivalent strains of a uniaxial stress in tension and in
    compression are:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> eps = jnp.diag(jnp.array([1e-4, -2e-5, -2e-5]))
    >>> e = [M.equivalent_strain(s * eps, k=10.0, nu=0.2) for s in (1, -1)]
    >>> [round(float(v), 9) for v in e]
    [0.0001, 1e-05]
    """
    eps = jnp.asarray(eps)
    I1 = jnp.trace(eps)
    dev = eps - I1 / 3.0 * jnp.eye(3)
    J2 = 0.5 * jnp.sum(dev * dev)
    a = (k - 1.0) / (1.0 - 2.0 * nu)
    root = jnp.sqrt(jnp.maximum((a * I1) ** 2
                                + 12.0 * k * J2 / (1.0 + nu) ** 2, 1e-300))
    return (a * I1 + root) / (2.0 * k)


def tensile_strain(eps):
    r"""
    Compute the equivalent strain of Mazars.

    .. math::

        e = \sqrt{\textstyle\sum_i \langle \varepsilon_i \rangle^2}

    Only the positive parts of the principal strains count. Thus, only
    tension counts, and compression does not offset it. However, the
    lateral tension of a compressive load, given by Poisson's ratio, does
    count [Mazars1986]_. The derivative at zero strain is finite.

    Parameters
    ----------
    eps : array_like
        Strain, ``3 x 3``.

    Returns
    -------
    array
        Equivalent strain.

    References
    ----------
    .. [Mazars1986] J. Mazars, A description of micro- and macroscale
       damage of concrete structures, Engineering Fracture Mechanics 25
       (1986) 729-737. https://doi.org/10.1016/0013-7944(86)90036-6

    Examples
    --------
    The equivalent strains of a uniaxial stress in tension and in
    compression are:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> eps = jnp.diag(jnp.array([1e-4, -2e-5, -2e-5]))
    >>> [round(float(M.tensile_strain(s * eps)), 9) for s in (1, -1)]
    [0.0001, 2.8284e-05]
    """
    P = T.positive_part(jnp.asarray(eps))
    return jnp.sqrt(jnp.sum(P * P) + 1e-30)


class Fatigue(Pytree):
    r"""
    Base class of the fatigue laws of damage.

    A fatigue law of :class:`Damage` or :class:`AnisotropicDamage` gives
    the damage :math:`d_f` that grows under repeated loading below the
    static envelope. It is driven by the nominal ratio of the stress to the
    strength,

    .. math::

        S = \frac{(1 - d) \, e}{\kappa_0} = \frac{\sigma}{f_t}.

    Here ``e`` is the (nonlocal) equivalent strain of the damage law, and
    ``d`` is the damage at the start of the step. For
    :class:`AnisotropicDamage`, ``d`` is taken along the tensile
    directions. ``f_t = E kappa0`` is the tensile strength, exact in
    uniaxial tension. The law is also driven by the ratio ``R = e_rev / e``
    of the current reloading, where ``e_rev`` is the equivalent strain at
    the last reversal.

    The ratio ``R`` is non-negative. A compressive minimum counts as
    ``R = 0``, which overestimates the life. On and past the peak,
    ``S <= 1``, since the stress of the softening envelope is at most
    ``f_t``. Under load control, ``S`` is the applied ``sigma / f_t``.

    The fatigue counts only on reloading below the previous maximum, that
    is, for ``e <= kappa``. For :class:`AnisotropicDamage`, the maximum is
    the history along the tension. The first loading and the new maxima
    are covered by the softening, so nothing is counted twice.

    Subclasses define ``G(S, R)``. A step adds ``G(S, R) - G(S_n, R_n)``,
    where ``S_n`` and ``R_n`` are the ratios at the end of the last step.
    Therefore, the increments of a
    reloading at a constant ``d`` telescope to ``G(S_max, R) - G(S_rev,
    1)``.
    """

    def G(self, S, R):
        raise NotImplementedError

    def _increment(self, e, e_old, e_rev, kappa_old, kappa0, w):
        """
        The increment of the fatigue damage over a step.

        Parameters
        ----------
        e, e_old : array
            The equivalent strain at the end and at the start of the
            step.
        e_rev : array
            The equivalent strain at the last reversal.
        kappa_old : array
            The largest equivalent strain before the step.
        kappa0 : float
            The equivalent strain at the strength.
        w : array
            ``1 - d``, the nominal share of the stress.

        Returns
        -------
        array
            The increment of ``d_f``.
        """
        top = jnp.minimum(e, kappa_old)             # (below the envelope)
        on = top > e_old

        def g(x):
            pos = on & (x > 0)
            xs = jnp.where(pos, x, kappa0)          # (safe: R = 0 at x = 0)
            R = jnp.where(pos, jnp.clip(e_rev / xs, 0.0, 1.0), 0.0)
            return self.G(w * jnp.where(on, x, 0.0) / kappa0, R)
        return jnp.where(on, g(top) - g(jnp.maximum(e_old, e_rev)), 0.0)


class SemiLog(Fatigue):
    r"""
    Semi-logarithmic S-N line of concrete.

    The line of Aas-Jakobsen and of Tepfers and Kutti [Tepfers1979]_,

    .. math::

        S = 1 - \beta (1 - R) \log_{10} N,

    gives the life of ``N`` cycles at the ratios ``S = sigma_max / f_t`` and
    ``R = sigma_min / sigma_max``, where ``f_t`` is the strength. The slope
    ``beta`` is 0.064 after Aas-Jakobsen (in compression) or 0.0685 after
    Tepfers and Kutti (also in tension).

    The line is read as a linear residual strength. A cycle adds
    ``(1 - S) / N(S, R)`` to the damage. Thus, under a constant amplitude,
    the strength ``(1 - d) f_t`` falls to ``sigma_max`` after ``N`` cycles.
    The damage couples the stiffness and the strength. Therefore, a point
    fails when its damage reaches ``1 - S``, not one. Under a constant
    amplitude, this happens after ``N`` cycles, as by the linear rule of
    Palmgren and Miner [Miner1945]_. Under variable amplitudes, however,
    the sum of ``n_i / N_i`` at failure depends on the order of the
    loadings.

    Under load control, the life is ``N``, since the lines come from
    load-controlled tests. Under strain control, the life is longer,
    because the damage lowers ``sigma / f_t``. Variable amplitudes add
    ``(1 - S) / N`` per reloading, without counting the cycles. The
    function of :class:`Fatigue` (see there for ``S`` and ``R``) is

    .. math::

        G = (1 - S) \, 10^{-(1 - S) / (\beta (1 - R))}.

    Here ``S`` is capped at its maximum ``1 - beta (1 - R) / ln 10``, which
    corresponds to ``N`` of about 2.7 cycles, that is, a static loading.
    Thus, the increments stay non-negative.

    Parameters
    ----------
    beta : float, default 0.0685
        Slope of the line.

    References
    ----------
    .. [Tepfers1979] R. Tepfers, T. Kutti, Fatigue strength of plain,
       ordinary, and lightweight concrete, ACI Journal 76 (1979)
       635-652. https://doi.org/10.14359/6962
    .. [Miner1945] M. A. Miner, Cumulative damage in fatigue, Journal of
       Applied Mechanics 12 (1945) A159-A164.
       https://doi.org/10.1115/1.4009458

    Examples
    --------
    The lives at ``S = 0.8``, with ``R = 0`` and ``R = 0.5``, are:

    >>> from fempy import materials as M
    >>> law = M.SemiLog()
    >>> round(float(law.life(0.8))), round(float(law.life(0.8, R=0.5)))
    (831, 690901)
    """

    def __init__(self, beta=0.0685):
        self.beta = beta

    def G(self, S, R):
        q = self.beta * jnp.maximum(1.0 - R, 1e-12)
        S = jnp.minimum(S, 1.0 - q / jnp.log(10.0))
        return (1.0 - S) * 10.0 ** (-(1.0 - S) / q)

    def life(self, S, R=0.0):
        """
        Compute the life on the S-N line.

        Parameters
        ----------
        S : float or array
            Ratio of the maximum stress to the strength.
        R : float or array, default 0.0
            Ratio of the minimum to the maximum stress.

        Returns
        -------
        array
            Number of cycles to failure.
        """
        return 10.0 ** ((1.0 - S) / (self.beta * (1.0 - R)))


class Power(Fatigue):
    r"""
    Power law of fatigue.

    On reloading, the damage grows as

    .. math::

        \mathrm{d} d_f = c \, S^m \, \mathrm{d}S

    (see :class:`Fatigue` for ``S``). Therefore, a cycle from ``S_min`` to
    ``S_max`` adds ``c (S_max^(m+1) - S_min^(m+1)) / (m + 1)``.

    Parameters
    ----------
    c : float
        Rate at the strength, ``S = 1``.
    m : float
        Exponent.

    Examples
    --------
    A cycle from zero to the strength adds:

    >>> from fempy import materials as M
    >>> round(float(M.Power(c=0.01, m=4.0).G(1.0, 0.0)), 6)
    0.002
    """

    def __init__(self, c, m):
        self.c, self.m = c, m

    def G(self, S, R):
        return self.c * S ** (self.m + 1.0) / (self.m + 1.0)


def _softening(kappa, k0, alpha, beta):
    """The exponential softening d_s(kappa) of Peerlings et al., zero up
    to k0 (the parameters passed, not closed over: sym_function)."""
    ks = jnp.maximum(kappa, k0)
    d = 1.0 - k0 / ks * (1.0 - alpha + alpha * jnp.exp(-beta * (ks - k0)))
    return jnp.where(kappa > k0, d, 0.0)


class Damage(Solid):
    r"""
    Isotropic damage.

    .. math::

        \boldsymbol{\sigma} = (1 - d) \, \mathbb{C} :
        \boldsymbol{\varepsilon}

    The damage is driven by the equivalent strain ``e``. It is either the
    nonlocal strain given as ``e``, or the local
    :func:`equivalent_strain` of the strain. In gradient damage, the
    nonlocal strain is the field of ``e - l^2 lap e =
    equivalent_strain(eps)``, read through an :class:`of`. The local
    strain makes the results mesh dependent once the material softens. The
    history :math:`\kappa = \max e` gives the softening of Peerlings et al.
    [Peerlings1996]_,

    .. math::

        d_s = 1 - \frac{\kappa_0}{\kappa} \left(1 - \alpha + \alpha
        \mathrm{e}^{-\beta (\kappa - \kappa_0)}\right) \quad
        \text{for } \kappa > \kappa_0,

    and zero below. A fatigue law (see :class:`Fatigue`) adds the damage
    :math:`d_f`. It grows under repeated loading below the envelope, on
    reloading below the largest equivalent strain :math:`\kappa` reached so
    far, also after the peak of the stress. The damage is

    .. math::

        d = 1 - (1 - d_s)(1 - d_f),

    and at most ``dmax``.

    Parameters
    ----------
    C : array or Field
        Stiffness of the undamaged material.
    kappa0 : float
        Equivalent strain at the strength.
    alpha : float, default 0.99
        Share of the strength that is lost. The stress tends to
        ``(1 - alpha) E kappa0``.
    beta : float, default 100.0
        Rate of the softening, in the inverse units of the strain.
    e : of or Field, optional
        Nonlocal equivalent strain. By default, the equivalent strain is
        local.
    k : float, default 1.0
        Ratio of the compressive to the tensile strength of the local
        :func:`equivalent_strain`.
    nu : float, default 0.0
        Poisson's ratio of the local :func:`equivalent_strain`.
    fatigue : Fatigue, optional
        Fatigue law, such as :class:`SemiLog` or :class:`Power`.
    dmax : float, default 0.9999
        Largest damage.

    Attributes
    ----------
    state_names : tuple of str
        Names ``("kappa", "e_old", "e_rev", "fatigue", "damage", "crack")``
        of the state. The entries are:

        - ``kappa``: the history of ``e``;
        - ``e_old``: the last value of ``e``;
        - ``e_rev``: the value of ``e`` at the last reversal;
        - ``fatigue``: the fatigue damage ``d_f``;
        - ``damage``: the damage ``d``;
        - ``crack``: the volume opened by the cracks,
          ``tr <eps - C^-1 : sigma>``. It is the positive part, of the open
          cracks, ``d tr <eps>``. It closes on unloading, since the damage
          is secant.

        Other physics read them, for example as "u.damage" and "u.crack".
        The damage is the internal variable (see :class:`Solid`). The
        history ``kappa`` is a record, and ``d(kappa)`` is the value to
        which :class:`Delayed` relaxes the damage.

    Raises
    ------
    TypeError
        If ``fatigue`` is not a :class:`Fatigue` law.

    Notes
    -----
    The stress at the given damage, ``stress_at``, is
    ``(1 - d) C : eps``, with ``d`` clipped to ``[0, dmax]``. Therefore,
    the law is "affine" (see :class:`Law`).

    References
    ----------
    .. [Peerlings1996] R. H. J. Peerlings, R. de Borst, W. A. M.
       Brekelmans, J. H. P. de Vree, Gradient enhanced damage for
       quasi-brittle materials, International Journal for Numerical
       Methods in Engineering 39 (1996) 3391-3403.
       https://doi.org/10.1002/(SICI)1097-0207(19961015)39:19%3C3391::AID-NME7%3E3.0.CO;2-D

    Examples
    --------
    The softening at three values of the history, and the damage after a
    uniaxial strain, are:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> law = M.Damage(M.isotropic(30e3, 0.2), kappa0=1e-4, beta=300.0)
    >>> kappa = jnp.array([1e-4, 2e-4, 1e-3])
    >>> [round(float(d), 4) for d in law.softening(kappa)]
    [0.0, 0.5146, 0.9234]
    >>> state = tuple(jnp.zeros(s) for s in law.state_shapes)
    >>> sig, new = law.stress(jnp.diag(jnp.array([2e-4, 0.0, 0.0])), state)
    >>> round(float(new[law.state_names.index("damage")]), 4)
    0.5146
    """

    state_shapes = ((), (), (), (), (), ())
    state_names = ("kappa", "e_old", "e_rev", "fatigue", "damage", "crack")
    internal = ("damage",)
    linearity = "affine"                # (stress_at)

    def __init__(self, C, kappa0, alpha=0.99, beta=100.0, e=None, k=1.0,
                 nu=0.0, fatigue=None, dmax=0.9999):
        self.C, self.kappa0, self.alpha, self.beta = C, kappa0, alpha, beta
        self.e, self.k, self.nu = e, k, nu
        if fatigue is not None and not isinstance(fatigue, Fatigue):
            raise TypeError(f"{type(self).__name__}: fatigue is a Fatigue "
                            f"law (SemiLog(beta), Power(c, m)), got "
                            f"{fatigue!r}")
        self.fatigue, self.dmax = fatigue, dmax

    def softening(self, kappa):
        """
        Compute the damage of the softening.

        Parameters
        ----------
        kappa : array
            History of the equivalent strain.

        Returns
        -------
        array
            Damage ``d_s``. It is zero up to ``kappa0``.
        """
        return _softening(kappa, self.kappa0, self.alpha, self.beta)

    def _driver(self, eps):
        """The equivalent strain e: given (nonlocal) or local."""
        return equivalent_strain(eps, self.k, self.nu) if self.e is None \
            else jnp.asarray(self.e)

    def _fatigue(self, e, e_old, e_rev, kappa_old, w):
        """(the increment of d_f, the new e_rev) of a step to e (w = 1 -
        d: the damage at the start of the step)."""
        inc = 0.0 if self.fatigue is None else self.fatigue._increment(
            e, e_old, e_rev, kappa_old, self.kappa0, w)
        return inc, jnp.where(e < e_old, e, e_rev)

    def stress(self, eps, state):
        kappa_old, e_old, e_rev, df, d_old, _ = state
        e = self._driver(eps)
        kappa = jnp.maximum(kappa_old, e)
        ds = self.softening(kappa)
        inc, e_rev = self._fatigue(e, e_old, e_rev, kappa_old, 1.0 - d_old)
        df = jnp.minimum(df + inc, self.dmax)
        d = jnp.minimum(1.0 - (1.0 - ds) * (1.0 - df), self.dmax)
        sig, crack = self._secant(eps, d)
        return sig, (kappa, e, e_rev, df, d, crack)

    def _secant(self, eps, d):
        """The stress and the crack volume at the damage d."""
        return (1.0 - d) * T.ddot(self.C, eps), \
            d * jnp.trace(T.positive_part(eps))

    def stress_at(self, eps, state):
        """
        Compute the stress at the given damage.

        The damage is clipped to ``[0, dmax]``, and the crack volume is
        recomputed.

        Parameters
        ----------
        eps : array
            Strain, ``3 x 3``.
        state : tuple
            State, with the damage.

        Returns
        -------
        tuple
            Pair ``(sigma, state)``.
        """
        d = state[self.state_names.index("damage")]
        d = jnp.where(d < 0, 0.0, jnp.where(d > self.dmax, self.dmax, d))
        sig, crack = self._secant(eps, d)
        return sig, tuple(state[:-1]) + (crack,)


def _compliance(C, sig):
    """C^-1 : sig, the strain of a stress (C with minor symmetries, 3 x
    3 x 3 x 3; solved in Voigt form: C as 9 x 9 is singular)."""
    C = jnp.asarray(C)
    i = jnp.array([a for a, _ in _VOIGT])
    j = jnp.array([b for _, b in _VOIGT])
    w = jnp.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    A = C[i[:, None], j[:, None], i[None, :], j[None, :]]
    x = jnp.linalg.solve(A, sig[i, j])
    x = x / w                       # (engineering shears -> tensor)
    e = jnp.zeros((3, 3), sig.dtype).at[i, j].set(x)
    return e.at[j, i].set(x)


def _tension(eps):
    """M = <eps> / eps_max: the tensile principal directions of eps,
    weighted by their strains (the largest 1); zero without tension."""
    def w(lam):                             # (descending: lam[0] the max)
        m = jnp.maximum(lam[0], 0.0)
        ms = jnp.where(m > 0, m, 1.0)
        return jnp.where(m > 0, jnp.maximum(lam, 0.0) / ms, 0.0)
    return T.sym_function(jnp.asarray(eps), w)


class AnisotropicDamage(Damage):
    r"""
    Anisotropic damage.

    The damage is a symmetric tensor :math:`\mathbf{D}`. Its eigenvalues
    are the damage across the principal planes. The stress is

    .. math::

        \boldsymbol{\sigma} = \boldsymbol{\Phi} \left(\mathbb{C} :
        (\boldsymbol{\Phi} \boldsymbol{\varepsilon} \boldsymbol{\Phi})
        \right) \boldsymbol{\Phi}, \quad
        \boldsymbol{\Phi} = (\mathbf{I} - \mathbf{D})^{1/4}.

    It is energy equivalent, with a symmetric stiffness. With ``D = d I``,
    it gives ``(1 - d) C : eps``.

    The history is a tensor too. The equivalent strain ``e`` of
    :class:`Damage` acts along the tensile principal strains, as
    :math:`e \mathbf{M}`, with

    .. math::

        \mathbf{M} = \sum_i \frac{\langle \varepsilon_i
        \rangle}{\varepsilon_{\max}} \mathbf{m}_i \otimes \mathbf{m}_i,

    where :math:`\varepsilon_i` are the principal strains and
    :math:`\mathbf{m}_i` their directions. The history :math:`\mathbf{K}` grows
    by the part of :math:`e \mathbf{M}` that exceeds it, :math:`\mathbf{K}
    \leftarrow \mathbf{K} + \langle e \mathbf{M} - \mathbf{K} \rangle`. Thus,
    each direction keeps its own largest strain. A direction loaded for the
    first time therefore starts undamaged.

    The softening of :class:`Damage`, applied to the eigenvalues of ``K``,
    gives the tensor :math:`\mathbf{D}_s`. The fatigue (see
    :class:`Fatigue`) adds its increments along ``M`` to the tensor
    :math:`\mathbf{F}`. The damage is

    .. math::

        \mathbf{D} = \mathbf{I} - (\mathbf{I} - \mathbf{D}_s)^{1/2}
        (\mathbf{I} - \mathbf{F}) (\mathbf{I} - \mathbf{D}_s)^{1/2}.

    Along an axis common to both tensors, this is
    ``1 - (1 - d_s)(1 - d_f)`` of :class:`Damage`. Therefore, uniaxial
    tension damages only its own axis, as in the scalar law. Compression
    damages the lateral directions, which corresponds to cracks parallel
    to the load. Thus, an isotropic stiffness becomes anisotropic. The
    eigenvalues of ``D`` and ``F`` are capped at ``dmax``. The parameters
    are those of :class:`Damage`.

    Attributes
    ----------
    state_names : tuple of str
        Names ``("damage", "kappa", "e_old", "e_rev", "fatigue", "crack")``
        of the state, as for :class:`Damage`. Here the damage, the history
        and the fatigue damage are ``3 x 3`` tensors. Other physics read the
        damage as "u.damage", for example for an anisotropic permeability.
        The crack volume is opened along the damaged directions. The
        fatigue counts on reloading below the history along the tension,
        ``K : M / M : M``. The damage is the internal variable. It is a
        function of the records ``kappa`` and ``fatigue``, so an initial
        state is given by those.

    Examples
    --------
    Uniaxial tension along x damages only x. A tension along y applied
    afterwards starts from the undamaged material:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> law = M.AnisotropicDamage(M.isotropic(30e3, 0.2), kappa0=1e-4,
    ...                           beta=300.0, nu=0.2)
    >>> state = tuple(jnp.zeros(s) for s in law.state_shapes)
    >>> sig, state = law.stress(jnp.diag(jnp.array([2e-4, -4e-5, -4e-5])),
    ...                         state)
    >>> [round(float(d), 4) for d in jnp.diag(state[0])]
    [0.5146, 0.0, 0.0]
    >>> sig, state = law.stress(jnp.diag(jnp.array([-4e-5, 2e-4, -4e-5])),
    ...                         state)
    >>> [round(float(d), 4) for d in jnp.diag(state[0])]
    [0.5146, 0.5146, 0.0]
    """

    state_shapes = ((3, 3), (3, 3), (), (), (3, 3), ())
    state_names = ("damage", "kappa", "e_old", "e_rev", "fatigue", "crack")
    internal = ("damage",)

    def stress(self, eps, state):
        _, K, e_old, e_rev, F, _ = state
        e = self._driver(eps)
        M = _tension(eps)
        MM = jnp.sum(M * M)
        on = MM > 0
        kappa_old = jnp.where(on, jnp.sum(K * M) / jnp.where(on, MM, 1.0),
                              0.0)              # (the history along M)
        trM = jnp.trace(M)
        Dn = jnp.where(trM > 0, jnp.sum(state[0] * M)
                       / jnp.where(trM > 0, trM, 1.0), 0.0)
        inc, e_rev = self._fatigue(e, e_old, e_rev, kappa_old, 1.0 - Dn)
        K = K + T.positive_part(e * M - K)
        # (the parameters of the functions of the eigenvalues passed to
        # sym_function, not closed over: they may be traced, and its
        # derivative rule runs in other traces too)
        soft = (self.kappa0, self.alpha, self.beta, self.dmax)
        if self.fatigue is None:
            D = T.sym_function(K, lambda lam, k0, a, b, dmax: jnp.minimum(
                _softening(lam, k0, a, b), dmax), *soft)
        else:
            F = T.sym_function(F + inc * M, jnp.minimum, self.dmax)
            W = T.sym_function(K, lambda lam, k0, a, b, dmax: jnp.sqrt(
                1.0 - jnp.minimum(_softening(lam, k0, a, b), dmax)), *soft)
            D = T.sym_function(jnp.eye(3) - W @ (jnp.eye(3) - F) @ W,
                               jnp.minimum, self.dmax)
        sig, crack = self._secant(eps, D)
        return sig, (D, K, e, e_rev, F, crack)

    def _secant(self, eps, D):
        """The stress and the crack volume at the damage tensor D."""
        Phi = T.sym_function(jnp.eye(3) - D, lambda lam, dmax: jnp.maximum(
            lam, 1.0 - dmax) ** 0.25, self.dmax)
        sig = Phi @ T.ddot(self.C, Phi @ eps @ Phi) @ Phi
        return sig, jnp.trace(T.positive_part(eps - _compliance(self.C,
                                                                sig)))

    def stress_at(self, eps, state):
        """
        Compute the stress at the given damage tensor.

        The eigenvalues of the damage are capped at ``dmax`` in ``Phi``, and
        the crack volume is recomputed.

        Parameters
        ----------
        eps : array
            Strain, ``3 x 3``.
        state : tuple
            State, with the damage tensor.

        Returns
        -------
        tuple
            Pair ``(sigma, state)``.
        """
        sig, crack = self._secant(eps, state[0])
        return sig, tuple(state[:-1]) + (crack,)


# ### Viscoelasticity
class Viscoelastic(Solid):
    r"""
    Linear viscoelasticity, the generalized Maxwell model.

    The stress is a Prony series,

    .. math::

        \boldsymbol{\sigma} = \mathbb{C}_\infty : \boldsymbol{\varepsilon}
        + \sum_i \mathbf{h}_i, \quad
        \dot{\mathbf{h}}_i + \frac{\mathbf{h}_i}{\tau_i} =
        \mathbb{C}_i : \dot{\boldsymbol{\varepsilon}}.

    Here :math:`\mathbf{h}_i` are the stresses of the branches. The
    branches may have any stiffnesses, also anisotropic. With
    :func:`bulk` and :func:`shear`, the volumetric and deviatoric
    relaxations may differ. The series is integrated over the time step
    exactly for a strain linear in time (the exponential rule),

    .. math::

        \mathbf{h}_i = \mathrm{e}^{-\Delta t / \tau_i} \mathbf{h}_{i,n}
        + \frac{\tau_i}{\Delta t} \left(1 - \mathrm{e}^{-\Delta t / \tau_i}
        \right) \mathbb{C}_i : (\boldsymbol{\varepsilon}
        - \boldsymbol{\varepsilon}_n),

    where :math:`\mathbf{h}_{i,n}` and :math:`\boldsymbol{\varepsilon}_n`
    are the values at the end of the last step.

    Parameters
    ----------
    C_inf : array or Field
        Long-term stiffness.
    branches : sequence of tuple
        Branches ``(C_i, tau_i)``, with their stiffnesses and relaxation
        times.
    dt : float
        Time step, which an analysis sets at each step. The law of another
        step is ``law.replace(dt=...)``.

    Attributes
    ----------
    state_names : tuple of str
        Names ``("strain_old", "branch_stress1", ...)`` of the state. The
        entries are the strain of the last step and the stresses of the
        branches.

    Notes
    -----
    The stress of a step is affine in the strain at the state of its
    start, with a tangent that is constant at its ``dt``. Therefore, the
    linearity is "constant".

    Examples
    --------
    A strain is applied over the first step and then held. The stress
    relaxes to the stress of ``C_inf``:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> C = M.isotropic(1.0, 0.25)
    >>> law = M.Viscoelastic(C, [(2.0 * C, 1.0)], dt=0.1)
    >>> state = tuple(jnp.zeros(s) for s in law.state_shapes)
    >>> eps = jnp.diag(jnp.array([1e-3, 0.0, 0.0]))
    >>> ratio = []                          # to the stress of C_inf
    >>> for _ in range(50):
    ...     sig, state = law.stress(eps, state)
    ...     ratio.append(float(sig[0, 0]) / 1.2e-3)
    >>> round(ratio[0], 3), round(ratio[-1], 3)
    (2.903, 1.014)
    """

    # (affine at the state of the step start, the tangent constant at
    # its dt)
    linearity = "constant"

    def __init__(self, C_inf, branches, dt):
        self.C_inf = C_inf
        self.branches = tuple((C, tau) for C, tau in branches)
        self.dt = dt

    @property
    def state_shapes(self):
        return ((3, 3),) * (1 + len(self.branches))

    @property
    def state_names(self):
        return ("strain_old",) + tuple(f"branch_stress{i + 1}"
                                       for i in range(len(self.branches)))

    def stress(self, eps, state):
        e0, hs = state[0], state[1:]
        de = eps - e0
        sig = T.ddot(self.C_inf, eps)
        new = []
        for (C, tau), h in zip(self.branches, hs):
            r = self.dt / tau
            h = jnp.exp(-r) * h + (-jnp.expm1(-r) / r) * T.ddot(C, de)
            new.append(h)
            sig = sig + h
        return sig, (eps,) + tuple(new)


# (NumPy: no JAX array at import, which would start JAX's backends, so
# that jax_platforms can still be set after importing fempy)
_MW = np.array([1.0, 1.0, 1.0, 2 ** 0.5, 2 ** 0.5, 2 ** 0.5])
_MI = np.array([p[0] for p in _VOIGT]), np.array([p[1] for p in _VOIGT])


def _mandel(C):
    """A minor symmetric 4th order tensor as its 6 x 6 Mandel matrix."""
    i, j = _MI
    w = jnp.asarray(_MW)
    return w[:, None] * C[i[:, None], j[:, None], i[None], j[None]] * \
        w[None]


def _mandel_vec(e):
    return jnp.asarray(_MW) * e[_MI[0], _MI[1]]


def _from_mandel_vec(v):
    i, j = _MI
    t = v / jnp.asarray(_MW)
    return jnp.zeros((3, 3), v.dtype).at[i, j].set(t).at[j, i].set(t)


class Burgers(Solid):
    r"""
    Burgers model of viscoelasticity.

    A Maxwell element, that is, a spring :math:`\mathbb{C}_M` and a dashpot
    :math:`\mathbb{D}_M` in series, is in series with a Kelvin element,
    that is, a spring :math:`\mathbb{C}_K` parallel to a dashpot
    :math:`\mathbb{D}_K`. The strains add,

    .. math::

        \boldsymbol{\varepsilon} = \mathbb{C}_M^{-1} : \boldsymbol{\sigma}
        + \boldsymbol{\varepsilon}_v + \boldsymbol{\varepsilon}_K, \quad
        \dot{\boldsymbol{\varepsilon}}_v = \mathbb{D}_M^{-1} :
        \boldsymbol{\sigma}, \quad
        \boldsymbol{\sigma} = \mathbb{C}_K : \boldsymbol{\varepsilon}_K
        + \mathbb{D}_K : \dot{\boldsymbol{\varepsilon}}_K.

    The stiffnesses and the viscosities are tensors, possibly
    anisotropic. For example, ``D_M = shear(eta_s)`` gives a deviatoric creep
    only. In one dimension, the creep compliance is

    .. math::

        J(t) = \frac{1}{E_M} + \frac{t}{\eta_M}
        + \frac{1}{E_K} \left(1 - e^{-E_K t / \eta_K}\right).

    The law is integrated by backward Euler over the time step.

    Parameters
    ----------
    C_M : array
        Stiffness of the Maxwell spring.
    D_M : array, optional
        Viscosity of the Maxwell dashpot. Without it, there is no viscous
        flow, and the model is a standard linear solid.
    C_K : array, optional
        Stiffness of the Kelvin spring. Without it, there is no Kelvin
        element, and the model is a :class:`Maxwell` model.
    D_K : array, optional
        Viscosity of the Kelvin dashpot.
    dt : float, default 1.0
        Time step, which an analysis sets at each step.

    Attributes
    ----------
    state_names : tuple of str
        Names ``("viscous_strain", "kelvin_strain")`` of the state. The
        entries are the strains of the Maxwell dashpot and of the Kelvin
        element.

    Raises
    ------
    ValueError
        If ``D_K`` is given without ``C_K``.

    Notes
    -----
    The stress of a step is affine in the strain at the state of its
    start, with a tangent that is constant at its ``dt``. Therefore, the
    linearity is "constant".

    Examples
    --------
    A standard linear solid has two equal springs. Under a strain held from
    the first step, the stress relaxes to the stress of the springs in
    series, that is, to a half:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> C = M.isotropic(1.0, 0.25)
    >>> law = M.Burgers(C, C_K=C, D_K=C, dt=1.0)
    >>> state = tuple(jnp.zeros(s) for s in law.state_shapes)
    >>> eps = jnp.diag(jnp.array([1e-3, 0.0, 0.0]))
    >>> ratio = []                          # to the stress of C
    >>> for _ in range(30):
    ...     sig, state = law.stress(eps, state)
    ...     ratio.append(float(sig[0, 0]) / 1.2e-3)
    >>> round(ratio[0], 4), round(ratio[-1], 4)
    (0.6667, 0.5)
    """

    # (the step's sigma = S^-1 (eps - eps_v0 - ...), S of the parameters
    # and dt only: affine in eps at the state of the step start, the
    # tangent S^-1 constant at its dt)
    linearity = "constant"
    state_shapes = ((3, 3), (3, 3))
    state_names = ("viscous_strain", "kelvin_strain")

    def __init__(self, C_M, D_M=None, C_K=None, D_K=None, dt=1.0):
        if C_K is None and D_K is not None:
            raise ValueError("Burgers: D_K needs C_K (a Kelvin element)")
        self.C_M, self.D_M, self.C_K, self.D_K = C_M, D_M, C_K, D_K
        self.dt = dt

    def stress(self, eps, state):
        ev0, ek0 = state
        dt = self.dt
        S = jnp.linalg.inv(_mandel(self.C_M))
        rhs = _mandel_vec(eps) - _mandel_vec(ev0)
        if self.D_M is not None:
            S = S + dt * jnp.linalg.pinv(_mandel(self.D_M))
        if self.C_K is not None:
            A = _mandel(self.C_K)
            DK = None if self.D_K is None else _mandel(self.D_K) / dt
            if DK is not None:
                A = A + DK
            Ai = jnp.linalg.inv(A)
            S = S + Ai
            if DK is not None:
                rhs = rhs - Ai @ (DK @ _mandel_vec(ek0))
        s = jnp.linalg.solve(S, rhs)
        ev, ek = ev0, ek0
        if self.D_M is not None:
            ev = ev0 + _from_mandel_vec(
                dt * jnp.linalg.pinv(_mandel(self.D_M)) @ s)
        if self.C_K is not None:
            k = s if DK is None else s + DK @ _mandel_vec(ek0)
            ek = _from_mandel_vec(Ai @ k)
        return _from_mandel_vec(s), (ev, ek)


class Maxwell(Burgers):
    r"""
    Maxwell model of viscoelasticity.

    A spring :math:`\mathbb{C}` and a dashpot :math:`\mathbb{D}` are in
    series,

    .. math::

        \boldsymbol{\varepsilon} = \mathbb{C}^{-1} : \boldsymbol{\sigma}
        + \boldsymbol{\varepsilon}_v, \quad
        \dot{\boldsymbol{\varepsilon}}_v = \mathbb{D}^{-1} :
        \boldsymbol{\sigma}.

    The viscosity may be any tensor, for example ``shear(eta_s)`` for a
    deviatoric flow only. The law is integrated by backward Euler over the
    time step. It is a :class:`Burgers` model without the Kelvin element.
    For a viscosity proportional to the stiffness, ``D = tau C``, the same
    model is given by ``Viscoelastic(0 * C, [(C, tau)])``, which is
    integrated exactly (by the exponential rule).

    Parameters
    ----------
    C : array
        Stiffness of the spring.
    D : array
        Viscosity of the dashpot.
    dt : float, default 1.0
        Time step, which an analysis sets at each step.

    Attributes
    ----------
    state_names : tuple of str
        Names ``("viscous_strain",)`` of the state. The entry is the strain
        of the dashpot.

    Examples
    --------
    A strain is applied over one step as long as the relaxation time. By
    backward Euler, the stress is a half of the elastic one:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> C = M.isotropic(1.0, 0.25)
    >>> law = M.Maxwell(C, 1.0 * C, dt=1.0)            # tau = 1
    >>> eps = jnp.diag(jnp.array([1e-3, 0.0, 0.0]))
    >>> sig, _ = law.stress(eps, (jnp.zeros((3, 3)),))
    >>> round(float(sig[0, 0]) / 1.2e-3, 6)
    0.5
    """

    state_shapes = ((3, 3),)
    state_names = ("viscous_strain",)

    def __init__(self, C, D, dt=1.0):
        super().__init__(C, D, None, None, dt)

    def stress(self, eps, state):
        ev0 = state[0]
        sig, (ev, _) = Burgers.stress(self, eps, (ev0, jnp.zeros_like(ev0)))
        return sig, (ev,)


class KelvinVoigt(Solid):
    r"""
    Solid law with a viscous dashpot in parallel.

    The Kelvin-Voigt damping adds a stress linear in the strain rate,

    .. math::

        \boldsymbol{\sigma} = \boldsymbol{\sigma}_m(\boldsymbol{\varepsilon})
        + \mathbb{D} : \dot{\boldsymbol{\varepsilon}},

    to the stress of the material. The stress of the law, ``stress``, is
    that of the material, which is rate independent. The dashpot term is
    assembled by an analysis as a damping matrix. It uses the velocity of
    the time integration in dynamics, or ``(u - u_n) / dt`` in a
    quasi-static creep. An analysis gives it as the result
    "viscous_stress" and includes it in "stress".

    Parameters
    ----------
    material : Solid or array
        Solid law, or a stiffness tensor ``C`` for ``Elastic(C)``.
    D : array
        Viscosity tensor, in the forms of the stiffnesses, such as
        ``bulk(eta_b) + shear(eta_s)`` or
        ``eta * isotropic(1, nu)``.

    Raises
    ------
    TypeError
        If ``material`` is a law of another kind.

    Notes
    -----
    The law has the state and the linearity of the material. It is
    nonlinear for a material with internal variables.

    Examples
    --------
    An elastic stiffness is wrapped as an Elastic law:

    >>> from fempy import materials as M
    >>> C = M.isotropic(30e3, 0.2)
    >>> law = M.KelvinVoigt(C, 0.01 * C)
    >>> type(law.material).__name__, law.linearity
    ('Elastic', 'constant')
    """

    def __init__(self, material, D):
        if isinstance(material, Law) and not isinstance(material, Solid):
            raise TypeError(f"KelvinVoigt: a solid law (a dashpot on the "
                            f"strain rate), got {type(material).__name__}")
        if not isinstance(material, Law):       # a stiffness tensor
            material = Elastic(material)
        self.material = material
        self.D = D

    @property
    def linearity(self):                # (the dashpot: the damping matrix)
        m = self.material
        return m.linearity if m.internal is None else "nonlinear"

    @property
    def state_shapes(self):
        return self.material.state_shapes

    @property
    def state_names(self):
        return self.material.state_names

    def stress(self, eps, state):
        return self.material.stress(eps, state)


# ### Regularization
def _with_internal(law, who):
    """Check that a wrapper's law has internal variables; their indices
    in its state."""
    if not isinstance(law, Solid) or law.internal is None:
        raise TypeError(f"{who}: a solid law with internal variables "
                        f"(Plastic, Damage, ...), got {type(law).__name__}")
    return tuple(law.state_names.index(n) for n in law.internal)


class Delayed(Solid):
    r"""
    Law whose internal variables relax to their rate-independent values.

    The internal variables :math:`q` of the law lag their rate-independent
    values :math:`\bar q(\boldsymbol{\varepsilon})`. They relax to them in
    the time :math:`\tau`,

    .. math::

        \dot q = \frac{\bar q - q}{\tau}.

    By backward Euler,

    .. math::

        q = q_n + w (\bar q - q_n), \quad
        w = \frac{\Delta t}{\tau + \Delta t},

    where :math:`\bar q` is the update of the law from the state
    :math:`q_n` at the end of the last step. The stress is that of the law
    at :math:`q`, ``stress_at(eps, q)``. The records, such as ``kappa``, are
    those of the update of the law. The tangent follows by AD through the
    blend.

    For :class:`Plastic`, this is the viscoplasticity of Duvaut and Lions
    [Simo1998]_, with the tangent ``(1 - w) C + w C_ep``. For
    :class:`Damage`, it is a linear form of the delay damage model of
    Ladeveze et al. [Ladeveze2000]_. As ``tau -> 0`` or
    ``dt -> infinity``, it becomes the law itself. It regularizes the
    incremental problem in time, for example of a non-associated flow or
    of a softening. However, it gives no length scale.

    Parameters
    ----------
    law : Solid
        Solid law with internal variables, that is, :class:`Plastic`,
        :class:`Damage` or :class:`AnisotropicDamage`.
    tau : float
        Relaxation time. With 0, the law is the law itself. It may be
        traced, and then 0 gives the update of the law exactly.
    dt : float, optional
        Time step, which an analysis sets at each step. Without it, the
        law is the law itself.

    Raises
    ------
    TypeError
        If ``law`` has no internal variables.

    Notes
    -----
    Other rules, for example with a nonlinear rate or with internal
    variables that do not blend linearly, are subclasses that override
    :meth:`blend`.

    References
    ----------
    .. [Simo1998] J. C. Simo, T. J. R. Hughes, Computational
       Inelasticity, Springer, New York, 1998.
       https://doi.org/10.1007/b98904
    .. [Ladeveze2000] P. Ladeveze, O. Allix, J.-F. Deu, D. Leveque, A
       mesomodel for localisation and damage computation in laminates,
       Computer Methods in Applied Mechanics and Engineering 183 (2000)
       105-122. https://doi.org/10.1016/S0045-7825(99)00214-5

    Examples
    --------
    With ``tau = dt``, the internal variables move half of the way:

    >>> import jax.numpy as jnp
    >>> from fempy import materials as M
    >>> plastic = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0))
    >>> state = tuple(jnp.zeros(s) for s in plastic.state_shapes)
    >>> eps = jnp.diag(jnp.array([2e-3, 0.0, 0.0]))
    >>> kappa = [float(law.stress(eps, state)[1][1])
    ...          for law in (plastic, M.Delayed(plastic, 0.1, dt=0.1))]
    >>> round(kappa[1] / kappa[0], 6)
    0.5
    """

    def __init__(self, law, tau, dt=None):
        _with_internal(law, "Delayed")
        self.law, self.tau, self.dt = law, tau, dt

    @property
    def state_shapes(self):
        return self.law.state_shapes

    @property
    def state_names(self):
        return self.law.state_names

    def blend(self, q0, q_bar, w):
        """
        Compute the delayed internal variable.

        Parameters
        ----------
        q0 : array
            Internal variable at the start of the step.
        q_bar : array
            Update of the internal variable by the law.
        w : array
            Weight, ``dt / (tau + dt)``.

        Returns
        -------
        array
            Delayed variable ``q0 + w (q_bar - q0)``.
        """
        return q0 + w * (q_bar - q0)

    def stress(self, eps, state):
        law, tau, dt = self.law, self.tau, self.dt
        if dt is None or (isinstance(tau, (int, float)) and tau == 0):
            return law.stress(eps, state)
        pos = tau > 0               # (tau = 0 traced: w = 1, the law's)
        w = jnp.where(pos, dt / jnp.where(pos, tau + dt, 1.0), 1.0)
        sig, new = law.stress(eps, state)
        idx = _with_internal(law, "Delayed")
        q = tuple(self.blend(a, b, w) if i in idx else b
                  for i, (a, b) in enumerate(zip(state, new)))
        return jax.tree_util.tree_map(lambda x, y: jnp.where(w == 1, y, x),
                                      law.stress_at(eps, q), (sig, new))


class Implex(Solid):
    r"""
    Implicit-explicit integration of a law with internal variables.

    IMPL-EX [Oliver2008]_ is meant for problems whose incremental
    (backward Euler) problem is ill-posed or hard, for example of a
    non-associated flow or of a softening. The stress of the equilibrium
    is that of the law at the internal variables extrapolated from the
    last step, ``stress_at(eps, q_ex)``, with

    .. math::

        q_{ex} = q_n + r \, (q_n - q_{n-1}), \quad
        r = \frac{\Delta t}{\Delta t_n},

    where :math:`q_{n-1}` and :math:`q_n` are the internal variables at the
    ends of the last two steps, and :math:`\Delta t_n` is the length of the
    last step. Here ``r`` is clipped to ``[0, 2]``, and it is 0 at the first
    step. The tangent is taken at the fixed ``q_ex``. For :class:`Plastic`, it
    is ``C``. Thus, a run needs one factorization, and there is no local
    iteration inside the global one. The Implex of an "affine" law is "affine"
    too, so it belongs to the linear tier (see :mod:`fempy.linearity`).

    The new state is the update of the law, that is, its implicit return.
    Its stress ``stress_at(eps, q)`` differs from the stress of the
    equilibrium by an explicit error, the gap. For a smooth evolution of the
    state, the gap of a step is of the second order in the step. At a step in
    which a point starts to flow, it is of the first order.
    The stress of the equilibrium does not depend on the update, so the
    compiled residual skips it. An update that fails (NaN) gives a NaN
    state, while the stress stays finite. Then an analysis cuts the step.

    Parameters
    ----------
    law : Solid
        Solid law with internal variables, that is, :class:`Plastic`,
        :class:`Damage` or :class:`AnisotropicDamage`. A :class:`Delayed`
        law has no internal variables of its own. A :class:`KelvinVoigt`
        goes outside, as in ``KelvinVoigt(Implex(...), D)``.
    dt : float, optional
        Time step, which an analysis sets at each step. Without it, the
        steps are taken to be of equal lengths.

    Attributes
    ----------
    state_names : tuple of str
        Names of the state of the law, followed by the increments of its
        internal variables over the last step, "<name>_increment", and by
        "last_dt".

    Raises
    ------
    TypeError
        If ``law`` has no internal variables.

    See Also
    --------
    fempy.analysis.Collapse : The error of the gap.

    References
    ----------
    .. [Oliver2008] J. Oliver, A. E. Huespe, J. C. Cante, An
       implicit/explicit integration scheme to increase computability of
       non-linear material and contact/friction problems, Computer
       Methods in Applied Mechanics and Engineering 197 (2008)
       1865-1889. https://doi.org/10.1016/j.cma.2007.11.027

    Examples
    --------
    The Implex of a plastic law adds the increments to the state and is
    "affine":

    >>> from fempy import materials as M
    >>> law = M.Implex(M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0)))
    >>> law.state_names[-2:], law.linearity
    (('backstress_increment', 'last_dt'), 'affine')
    """

    def __init__(self, law, dt=None):
        _with_internal(law, "Implex")
        self.law, self.dt = law, dt

    @property
    def linearity(self):                # (stress_at at the fixed q_ex)
        return "nonlinear" if self.law.linearity == "nonlinear" \
            else "affine"

    @property
    def state_shapes(self):
        law = self.law
        idx = _with_internal(law, "Implex")
        return tuple(law.state_shapes) + tuple(
            law.state_shapes[i] for i in idx) + ((),)

    @property
    def state_names(self):
        law = self.law
        return tuple(law.state_names) + tuple(
            f"{n}_increment" for n in law.internal) + ("last_dt",)

    def _split(self, state):
        """
        The parts of a state.

        Parameters
        ----------
        state : tuple
            The state of the Implex.

        Returns
        -------
        tuple
            ``(the state of the law, the increments, last_dt)``.
        """
        n = len(self.law.state_names)
        return tuple(state[:n]), tuple(state[n:-1]), state[-1]

    def stress(self, eps, state):
        law = self.law
        idx = _with_internal(law, "Implex")
        s0, d0, h0 = self._split(state)
        _, new = law.stress(eps, s0)
        dt = 1.0 if self.dt is None else self.dt
        pos = h0 > 0
        r = jnp.where(pos, jnp.clip(dt / jnp.where(pos, h0, 1.0), 0.0, 2.0),
                      0.0)
        q = list(s0)
        for i, d in zip(idx, d0):
            q[i] = s0[i] + r * d
        sig, _ = law.stress_at(eps, tuple(q))
        inc = tuple(new[i] - s0[i] for i in idx)
        return sig, tuple(new) + inc + (jnp.zeros((), sig.dtype) + dt,)

    def _state_stress(self, eps, state):
        """
        The stresses of a state and before its last change.

        Parameters
        ----------
        eps : array
            The strain, ``3 x 3``.
        state : tuple
            The state of the Implex.

        Returns
        -------
        tuple
            ``(stress_at(eps, q), stress_at(eps, q - dq))``: the stress
            of the state and that before the last change of the internal
            variables, of which :class:`~fempy.analysis.Collapse` takes
            the gap and the released stress.
        """
        law = self.law
        idx = _with_internal(law, "Implex")
        s, d, _ = self._split(state)
        q0 = list(s)
        for i, di in zip(idx, d):
            q0[i] = s[i] - di
        return law.stress_at(eps, s)[0], law.stress_at(eps, tuple(q0))[0]


def _at_dt(law, dt):
    """The law for a time step dt: its dt and that of the laws it wraps
    (KelvinVoigt, Delayed, Implex)."""
    if isinstance(law, KelvinVoigt):
        law = law.replace(material=_at_dt(law.material, dt))
    elif isinstance(law, (Delayed, Implex)):
        law = law.replace(law=_at_dt(law.law, dt))
    return law.replace(dt=dt) if hasattr(law, "dt") else law


# ### Assembly
def _is_field(x):
    return isinstance(x, (Field, Input))


# The point functions of the laws, each jitted: traced once per law
# structure and the shapes of its arguments, and shared (with their
# derivatives and batched forms, cached by JAX) by the programs that
# evaluate a law at the points: the residual, the tangent, the state
# update, the results. Without them each of these traces the law anew,
# costly for a law of many operations (plane stress: its local Newton
# around the law's own). Called inside the traced programs, they are
# inlined there: no compilation of their own.
@jax.jit
def _point_stress(law, eps, state):
    return law.stress(eps, state)


@jax.jit
def _point_out_of_plane(law, eps, state):
    return law.out_of_plane_strain(eps, state)


@jax.jit
def _point_flux(law, g, phi, state):
    return _diffuse(law, g, phi, state)


@jax.jit
def _point_store(law, g, phi, state):
    return law._store(g, phi, state)


def _leaves(material):
    """Leaves (fields kept whole) and structure of a material."""
    return jax.tree_util.tree_flatten(material, is_leaf=_is_field)


def _kind(law):
    """'solid' or 'diffusion' (TypeError for anything else)."""
    if isinstance(law, Solid):
        return "solid"
    if isinstance(law, Diffusive):
        return "diffusion"
    raise TypeError(f"a constitutive law (Solid or Diffusive) expected, got "
                    f"{type(law).__name__}")


@functools.cache
def _kernel(treedef, nstate, axisym=False, kind="solid"):
    """The weak kernel of a law structure (cached: one compilation per
    structure): parameters = the law's leaves, then the state. axisym
    (solids): x = (r, z), u = (u_r, u_z), the hoop strain u_r / r and its
    virtual work; dV = 2 pi r dA: the domain's measure (assembly)."""
    nleaves = treedef.num_leaves

    def f(v, gv, u, gu, x, *p):
        law = jax.tree_util.tree_unflatten(treedef, p[:nleaves])
        sig, _ = _point_stress(law, _strain3(gu, u, x, axisym),
                               tuple(p[nleaves:]))
        n = gu.shape[0]
        w = T.ddot(sig[:n, :n], T.sym(gv))
        if axisym:
            w = w + sig[2, 2] * v[0] / x[0]
        return w

    def fd(v, gv, u, gu, x, *p):
        law = jax.tree_util.tree_unflatten(treedef, p[:nleaves])
        q, _ = _point_flux(law, _grad3(gu), u, tuple(p[nleaves:]))
        return -jnp.dot(q[:gv.shape[0]], gv)

    def fm(v, gv, u, gu, x, *p):        # the content: int m v dV
        law = jax.tree_util.tree_unflatten(treedef, p[:nleaves])
        m, _ = _point_store(law, _grad3(gu), u, tuple(p[nleaves:]))
        return m * v
    return weak({"solid": f, "diffusion": fd, "content": fm}[kind],
                method="point")


def _grad3(g):
    """The gradient of a scalar as a 3-vector (2D: g_z, axisymmetric:
    g_theta = 0)."""
    if g.shape == (3,):
        return g
    if g.shape == (2,):
        return jnp.zeros(3, g.dtype).at[:2].set(g)
    raise ValueError(f"materials: the gradient of a scalar of shape "
                     f"{g.shape} (needs 2 or 3; a diffusion law needs a "
                     "scalar unknown)")


def _strain3(gu, u=None, x=None, axisym=False):
    """The 3D small strain of a displacement gradient (plane strain in
    2D; axisym: the hoop strain u_r / r in zz)."""
    e = T.sym(gu)
    if e.shape == (3, 3) and not axisym:
        return e
    if e.shape == (2, 2):
        e3 = jnp.zeros((3, 3), e.dtype).at[:2, :2].set(e)
        return e3.at[2, 2].set(u[0] / x[0]) if axisym else e3
    raise ValueError(f"materials: a displacement gradient of shape "
                     f"{e.shape} (needs 2 x 2 or 3 x 3; axisymmetric: "
                     "2 x 2)")


def _axisym(d, axisym):
    """(domain, flag): the domain's own flag (axisym None); True: an
    axisymmetric copy of a plane domain (a shortcut)."""
    if axisym is None or bool(axisym) == d.axisymmetric:
        return d, d.axisymmetric
    if not axisym:
        raise ValueError("materials: axisym=False on an axisymmetric "
                         "domain (its measure is 2 pi r)")
    return d.with_measure(axisymmetric=True), True


def _args(material, state, axisym=False):
    kind = _kind(material)
    leaves, treedef = _leaves(material)
    state = tuple(state)
    if len(state) != len(material.state_shapes):
        raise ValueError(f"{type(material).__name__}: a state of "
                         f"{len(material.state_shapes)} entries expected "
                         f"(initial_state), got {len(state)}")
    return (_kernel(treedef, len(state), bool(axisym) and kind == "solid",
                    kind), tuple(leaves) + state)


def initial_state(d, material):
    """
    Create the initial state of a law at the Gauss points of a domain.

    Parameters
    ----------
    d : Domain
        Domain.
    material : Law
        Constitutive law.

    Returns
    -------
    tuple of gField
        Zero state entries, with the shapes ``state_shapes`` of the law.
        For a law without a state, the tuple is empty.

    Examples
    --------
    The state of a plastic law holds the plastic strain, the hardening
    variable and the backstress:

    >>> from fempy import shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
    >>> law = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0))
    >>> [s.data.shape for s in M.initial_state(d, law)]
    [(8, 4, 3, 3), (8, 4), (8, 4, 3, 3)]
    """
    return tuple(gField(d, jnp.zeros((d.nelem, d.ngauss) + tuple(s)))
                 for s in material.state_shapes)


def residual(d, material, u, state=(), batch_size=None, axisym=None,
             magnitude=False):
    r"""
    Compute the internal forces of a law on a domain.

    For the test functions :math:`v` of the nodes, the internal forces are

    .. math::

        \int_\Omega \boldsymbol{\sigma} : \nabla \mathbf{v} \, dV
        \quad \text{or} \quad
        \int_\Omega -\mathbf{q} \cdot \nabla v \, dV.

    The first form holds for a solid law at the displacement ``u``. The
    second holds for a diffusion law at the scalar potential ``u``. Both
    are evaluated from the state before the step. The volume includes the
    measure of the domain.

    On an axisymmetric domain (see :meth:`Domain.with_measure
    <fempy.domain.Domain.with_measure>`), the coordinates are ``(r, z)``,
    with the axis at ``r = 0``. The displacements are ``(u_r, u_z)``, and
    the strain includes the hoop strain ``u_r / r``. The forces (or the
    fluxes) are taken over the full circle, ``dV = 2 pi r dr dz``.

    Parameters
    ----------
    d : Domain
        Domain.
    material : Solid or Diffusive
        Constitutive law.
    u : nField
        Displacement, or potential.
    state : tuple, default ()
        State before the step (see :func:`initial_state`).
    batch_size : int, optional
        Number of elements assembled at once (see :mod:`fempy.assembly`).
        Default is all of them.
    axisym : bool, optional
        If True, the domain is taken as axisymmetric, as a shortcut. By
        default, it is taken as the domain is.
    magnitude : bool, default False
        Whether to return also the force scale, used by the relative
        convergence test of :func:`~fempy.solvers.newton` (see
        :func:`fempy.assembly.residual`).

    Returns
    -------
    nField or tuple
        Forces, an nField like ``u``. With ``magnitude``, the pair
        ``(r, scale)`` is returned.

    Raises
    ------
    ValueError
        If the state has a wrong number of entries, or ``axisym`` is False
        on an axisymmetric domain.
    TypeError
        If ``material`` is not a law.

    See Also
    --------
    tangent : Its derivative.
    fempy.model.Model : The laws, the loads and the constraints
        together.

    Examples
    --------
    A plate in tension, in plane strain, is solved without a model:

    >>> from fempy import Dirichlet, load, newton, nField, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
    >>> law = M.Elastic(M.isotropic(1.0, 0.25))
    >>> fixed = [Dirichlet("left", comps=0), Dirichlet("bottom", comps=1)]
    >>> f = load(d.boundary["right"], [1e-3, 0.0])
    >>> def system(u):
    ...     return M.residual(d, law, u) - f, M.tangent(d, law, u)
    >>> u = newton(system, nField(d, [0.0, 0.0]), constraints=fixed)
    >>> round(float(u[:, 0].max()), 9), round(float(u[:, 1].min()), 9)
    (0.001875, -0.0003125)
    """
    d, axisym = _axisym(d, axisym)
    kern, params = _args(material, state, axisym)
    return _residual(d, kern, u, *params, batch_size=batch_size,
                     magnitude=magnitude)


def tangent(d, material, u, state=(), batch_size=None, axisym=None):
    """
    Compute the consistent tangent matrix of a law on a domain.

    The matrix is the derivative of the :func:`residual` with respect to
    ``u``. It is obtained by automatic differentiation of the law.

    Parameters
    ----------
    d, material, u, state, batch_size, axisym
        As for :func:`residual`.

    Returns
    -------
    Matrix
        Sparse matrix (see :class:`~fempy.assembly.Matrix`).

    See Also
    --------
    residual : An example.
    """
    d, axisym = _axisym(d, axisym)
    kern, params = _args(material, state, axisym)
    return _tangent(d, kern, u, *params, batch_size=batch_size)


def _reads(material, what):
    """The input names a kernel of a bound law reads: 'residual' (a
    solid: the law and all effects; a diffusive law: its flux, the law)
    or 'content' (the content terms, the law if its content replaces)."""
    if not isinstance(material, _Bound):
        return set()
    law = set(_sources(material.base))
    if isinstance(material, BoundSolid):
        return law | {n for e in material.effects for n in e.sources}
    terms = {n for e in material.effects if isinstance(e, ContentTerm)
             for n in e.sources}
    if what == "content":
        return terms | (law if material.replaces else set())
    return law


def _wrt(material, source, what="residual"):
    """The positions of the Inputs of 'source' that a kernel of the law
    reads among its leaves (= the kernel's parameters)."""
    names = _reads(material, what)
    ids = {id(a) for n, v in getattr(material, "inputs", {}).items()
           if n in names
           for a in jax.tree_util.tree_leaves(v, is_leaf=_is_field)
           if isinstance(a, Input) and a.source == source}
    leaves, _ = _leaves(material)
    return tuple(i for i, a in enumerate(leaves) if id(a) in ids)


def cross_tangent(d, material, u, source, state=(), axisym=None):
    """The coupling block d r / d (field 'source') of a bound law (its
    Inputs of that field), a Matrix of rectangular blocks; None if the law
    does not read the field."""
    wrt = _wrt(material, source)
    if not wrt:
        return None
    d, axisym = _axisym(d, axisym)
    kern, params = _args(material, state, axisym)
    return _cross_tangent(d, kern, u, *params, wrt=wrt)


def cross_content(d, material, u, source, state=(), axisym=None):
    """The coupling block d m / d (field 'source') of the content of a
    storage law (content terms of other fields: BiotStorage, Content);
    None if the content does not read the field."""
    wrt = _wrt(material, source, "content")
    if not wrt or not getattr(material, "stores", False):
        return None
    d, axisym = _axisym(d, axisym)
    kern, params = _content_args(material, state, axisym)
    return _cross_tangent(d, kern, u, *params, wrt=wrt)


def _content_args(material, state, axisym):
    if _kind(material) != "diffusion" or not material.stores:
        raise TypeError(f"content: a storage law (a Diffusive law with "
                        f"content), got {type(material).__name__}")
    _, params = _args(material, state, axisym)
    _, treedef = _leaves(material)
    return _kernel(treedef, len(tuple(state)), False, "content"), \
        params


def storage(d, material, u, state=(), axisym=None):
    r"""
    Compute the stored quantity of a storage law on a domain, and its
    tangent.

    The vector is

    .. math::

        \int_\Omega m \, v \, dV,

    where ``m`` is the content of a storage law (see :class:`Diffusive`)
    and ``v`` are the test functions of the nodes. Its derivative with
    respect to ``u`` is computed as well. The rate of the vector is the
    transient term. Thus, a time step written by hand, for example by
    backward Euler, adds ``(m - m_n) / dt`` to the :func:`residual`.

    Parameters
    ----------
    d, material, u, state, axisym
        As for :func:`residual`. Here ``material`` must be a storage law.

    Returns
    -------
    tuple
        Pair ``(m, K)``. Here ``m`` is the vector, an nField like ``u``,
        and ``K`` is its tangent, a :class:`~fempy.assembly.Matrix`.

    Raises
    ------
    TypeError
        If ``material`` is not a storage law.

    See Also
    --------
    content : The content at the Gauss points.
    fempy.model.Model.storage : The same over the groups of a model.

    Examples
    --------
    A step of backward Euler of the unsaturated flow into a dry column,
    wetted at its left end, is solved without a model:

    >>> from fempy import Dirichlet, newton, nField, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 0.2, nx=10, ny=1)
    >>> law = M.VanGenuchten(K=1.0, alpha=1.0, n=2.0, theta_r=0.05,
    ...                      theta_s=0.4)
    >>> state = M.initial_state(d, law)
    >>> p0, dt = nField(d, -1.0), 0.1
    >>> m0, _ = M.storage(d, law, p0, state)
    >>> def system(p):
    ...     m, Km = M.storage(d, law, p, state)
    ...     r = (m - m0) / dt + M.residual(d, law, p, state)
    ...     return r, (1 / dt) * Km + M.tangent(d, law, p, state)
    >>> p = newton(system, p0, constraints=[Dirichlet("left", 0.0)])

    The test functions sum to 1. Therefore, the water in the column is the
    sum of the vector:

    >>> water = [float(M.storage(d, law, q, state)[0].sum())
    ...          for q in (p0, p)]
    >>> [round(w, 4) for w in water]
    [0.0595, 0.0748]
    """
    d, axisym = _axisym(d, axisym)
    kern, params = _content_args(material, state, axisym)
    return _residual(d, kern, u, *params), _tangent(d, kern, u, *params)


def _at_points(d, material, u, state, axisym=False, what=None):
    """Point-wise map of the law over the Gauss points of d: (sigma
    (nelem, ngauss, 3, 3) or the flux (nelem, ngauss, 3), new state
    arrays); what='content': the content of a storage law,
    'out_of_plane_strain': that of a solid law in plane stress,
    'moduli': the tangent moduli (see moduli) and the new state."""
    solid = _kind(material) == "solid"
    leaves, treedef = _leaves(material)
    pts = [_is_field(a) for a in leaves]
    vals = [a.ongauss.data if p else a for a, p in zip(leaves, pts)]
    g = grad(u).ongauss.data
    ug, xg = u.ongauss.data, d.xg.data
    st = [s.data for s in state]

    def point(e, uu, x, vals, st):
        mat = jax.tree_util.tree_unflatten(treedef, vals)
        if what == "moduli" and solid:
            def sig(e3):
                return _point_stress(mat, e3, tuple(st))
            e3 = _strain3(e, uu, x, axisym)
            C, new = jax.jacfwd(sig, has_aux=True)(e3)
            return 0.5 * (C + jnp.swapaxes(C, -1, -2)), tuple(new)
        if what == "moduli":
            def q(g3):
                return _point_flux(mat, g3, uu, tuple(st))
            a, new = jax.jacfwd(q, has_aux=True)(_grad3(e))
            return -a, tuple(new)
        if what == "out_of_plane_strain":
            sig, new = _point_out_of_plane(
                mat, _strain3(e, uu, x, axisym), tuple(st))
        elif solid:
            sig, new = _point_stress(mat, _strain3(e, uu, x, axisym),
                                     tuple(st))
        elif what == "content":
            sig, new = _point_store(mat, _grad3(e), uu, tuple(st))
        else:
            sig, new = _point_flux(mat, _grad3(e), uu, tuple(st))
        return sig, tuple(new)
    axes = ([0 if p else None for p in pts], [0] * len(st))
    f = jax.vmap(jax.vmap(point, (0, 0, 0) + axes), (0, 0, 0) + axes)
    return f(g, ug, xg, vals, st)


@functools.partial(jax.jit, static_argnames="axisym")
def _update(d, material, u, state, axisym=False):
    _, new = _at_points(d, material, u, state, axisym)
    return tuple(gField(d, s) for s in new)


@functools.partial(jax.jit, static_argnames="axisym")
def _stress(d, material, u, state, axisym=False):
    sig, _ = _at_points(d, material, u, state, axisym)
    return gField(d, sig)


@functools.partial(jax.jit, static_argnames="axisym")
def _content(d, material, u, state, axisym=False):
    m, _ = _at_points(d, material, u, state, axisym, what="content")
    return gField(d, m)


def content(d, material, u, state=(), axisym=None):
    """
    Compute the content of a storage law at the Gauss points.

    Parameters
    ----------
    d, material, u, state, axisym
        As for :func:`residual`. Here ``material`` must be a storage law.

    Returns
    -------
    gField
        Stored quantity per volume, from ``u`` and the state before the
        step. Examples are the water content of :class:`VanGenuchten` and
        the enthalpy of :class:`~fempy.freezing.Freezing`.

    Raises
    ------
    TypeError
        If ``material`` is not a storage law.

    See Also
    --------
    storage : The assembled vector, and its tangent.

    Examples
    --------
    The water content at a suction of 1 is:

    >>> from fempy import nField, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 0.2, nx=10, ny=1)
    >>> law = M.VanGenuchten(K=1.0, alpha=1.0, n=2.0, theta_r=0.05,
    ...                      theta_s=0.4)
    >>> theta = M.content(d, law, nField(d, -1.0), M.initial_state(d, law))
    >>> round(float(theta[0, 0]), 4)
    0.2975
    """
    d, axisym = _axisym(d, axisym)
    _content_args(material, state, axisym)
    return _content(d, material, u, tuple(state), axisym=bool(axisym))


@jax.jit
def _out_of_plane_strain(d, material, u, state):
    e, _ = _at_points(d, material, u, state, what="out_of_plane_strain")
    return gField(d, e)


def out_of_plane_strain(d, material, u, state=()):
    """The out-of-plane strains (eps_zz, eps_yz, eps_xz) at the Gauss
    points of a solid law in plane stress (a BoundSolid of plane=True,
    Model(plane="stress")), a gField, from u and the state before the
    step (as the stress; a stored entry: equal to that of the new
    state)."""
    if not getattr(material, "plane", False):
        raise TypeError("out_of_plane_strain: a law in plane stress")
    return _out_of_plane_strain(d, material, u, tuple(state))


def update(d, material, u, state, axisym=None):
    """
    Compute the state after a converged step.

    Parameters
    ----------
    d : Domain
        Domain.
    material : Law
        Constitutive law.
    u : nField
        Solution of the step.
    state : tuple
        State before the step.
    axisym : bool, optional
        As for :func:`residual`.

    Returns
    -------
    tuple of gField
        New state. The update is compiled once for a structure of the law
        and a mesh.

    Examples
    --------
    A uniform strain is applied beyond the yield:

    >>> import jax.numpy as jnp
    >>> from fempy import shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
    >>> law = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0))
    >>> u = d.x * jnp.array([2e-3, 0.0])
    >>> state = M.update(d, law, u, M.initial_state(d, law))
    >>> kappa = state[law.state_names.index("kappa")]
    >>> round(float(kappa[0, 0]), 9)
    0.00025
    """
    d, axisym = _axisym(d, axisym)
    return _update(d, material, u, tuple(state), axisym=bool(axisym))


def stress(d, material, u, state=(), axisym=None):
    """
    Compute the stress of a solid law at the Gauss points.

    Parameters
    ----------
    d : Domain
        Domain.
    material : Solid
        Solid law.
    u : nField
        Displacement.
    state : tuple, default ()
        State before the step.
    axisym : bool, optional
        As for :func:`residual`. In axisymmetry, the components 0, 1, 2
        are ``rr``, ``zz`` and ``theta theta``.

    Returns
    -------
    gField
        Stresses, ``3 x 3``.

    Raises
    ------
    TypeError
        If ``material`` is a diffusion law (see :func:`flux`).

    Examples
    --------
    The stress of a uniform strain is:

    >>> import jax.numpy as jnp
    >>> from fempy import shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
    >>> law = M.Elastic(M.isotropic(1.0, 0.25))
    >>> s = M.stress(d, law, d.x * jnp.array([1e-3, 0.0]))
    >>> [round(float(v), 6) for v in jnp.diag(s[0, 0])]
    [0.0012, 0.0004, 0.0004]
    """
    if _kind(material) != "solid":
        raise TypeError(f"stress: a solid law, got {type(material).__name__}"
                        " (a diffusion law: flux)")
    d, axisym = _axisym(d, axisym)
    return _stress(d, material, u, tuple(state), axisym=bool(axisym))


def flux(d, material, u, state=(), axisym=None):
    """
    Compute the flux of a diffusion law at the Gauss points.

    Parameters
    ----------
    d : Domain
        Domain.
    material : Diffusive
        Diffusion law.
    u : nField
        Potential, a scalar field.
    state : tuple, default ()
        State before the step.
    axisym : bool, optional
        As for :func:`residual`.

    Returns
    -------
    gField
        Fluxes, which are 3-vectors. In axisymmetry, the components are
        ``(r, z, theta)``.

    Raises
    ------
    TypeError
        If ``material`` is a solid law (see :func:`stress`).

    Examples
    --------
    A temperature that grows linearly in x gives a uniform flux:

    >>> from fempy import nField, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
    >>> T = nField(d, 2.0 * d.x[:, 0])
    >>> q = M.flux(d, M.Fourier(1.5), T)
    >>> float(q[0, 0][0])
    -3.0
    """
    if _kind(material) != "diffusion":
        raise TypeError(f"flux: a diffusion law, got "
                        f"{type(material).__name__} (a solid law: stress)")
    d, axisym = _axisym(d, axisym)
    return _stress(d, material, u, tuple(state), axisym=bool(axisym))


@functools.partial(jax.jit, static_argnames="axisym")
def _moduli(d, material, u, state, axisym=False):
    C, _ = _at_points(d, material, u, state, axisym, what="moduli")
    return gField(d, C)


def moduli(d, material, u, state=(), axisym=None):
    """
    Compute the tangent moduli of a law at the Gauss points.

    For a solid law, the moduli are ``C = d sigma / d eps``. For a
    diffusion law, they are the conductivity ``-d q / d grad u``. Both are
    taken at ``u`` and at the state before the step. They give, for
    example, the stiffness of the springs of the generalized boundary
    conditions (:class:`~fempy.constraints.Generalized`), or the acoustic
    tensor of a check of localization (:func:`~fempy.tensor.acoustic`).

    Parameters
    ----------
    d : Domain
        Domain.
    material : Law
        Constitutive law.
    u : nField
        Displacement, or potential.
    state : tuple, default ()
        State before the step.
    axisym : bool, optional
        As for :func:`residual`.

    Returns
    -------
    gField
        For a solid law, the ``3 x 3 x 3 x 3`` moduli, with the minor
        symmetry in the strain. In plane stress, they relate to the strain
        in the plane, with the strain out of the plane condensed. In
        axisymmetry, the components ``rr``, ``zz`` and ``theta theta`` are
        at 0, 1, 2. For a diffusion law, the result is the ``3 x 3``
        conductivity.

    Examples
    --------
    The conductivity of an isotropic Fourier law is:

    >>> from fempy import nField, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
    >>> k = M.moduli(d, M.Fourier(1.5), nField(d, 0.0))
    >>> [float(v) for v in k[0, 0].diagonal()]
    [1.5, 1.5, 1.5]
    """
    _kind(material)
    d, axisym = _axisym(d, axisym)
    return _moduli(d, material, u, tuple(state), axisym=bool(axisym))


def strain(u, axisym=None):
    """
    Compute the small strain of a displacement at the Gauss points.

    The strain is three-dimensional. On a two-dimensional domain, it is
    the strain of plane strain. In axisymmetry, it includes the hoop
    strain.

    Parameters
    ----------
    u : nField
        Displacement.
    axisym : bool, optional
        Whether the domain is axisymmetric. By default, it is taken as the
        domain of ``u`` is.

    Returns
    -------
    gField
        Strains, ``3 x 3``. They are compiled once for a structure of the
        domain, for example for the coupling inputs of every step.

    Examples
    --------
    The strain of a uniform stretch along x is:

    >>> import jax.numpy as jnp
    >>> from fempy import shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
    >>> e = M.strain(d.x * jnp.array([1e-3, 0.0]))
    >>> [round(float(v), 9) for v in jnp.diag(e[0, 0])]
    [0.001, 0.0, 0.0]
    """
    if axisym is None:
        axisym = u.domain.axisymmetric
    return _strain(u, bool(axisym))


@functools.partial(jax.jit, static_argnums=(1,))
def _strain(u, axisym):
    d = u.domain
    e = jax.vmap(jax.vmap(lambda g, uu, x: _strain3(g, uu, x, axisym)))(
        grad(u).ongauss.data, u.ongauss.data, d.xg.data)
    return gField(d, e)


def gradient(u):
    """
    Compute the gradient of a scalar field at the Gauss points, as
    3-vectors.

    On a two-dimensional domain, the z component is 0. In axisymmetry, the
    components are ``(r, z, theta)``, with ``theta`` equal to 0.

    Parameters
    ----------
    u : nField
        Scalar field.

    Returns
    -------
    gField
        Gradients. They are compiled once for a structure of the domain.

    Examples
    --------
    The gradient of a field that grows linearly in x is:

    >>> from fempy import nField, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
    >>> g = M.gradient(nField(d, 2.0 * d.x[:, 0]))
    >>> [float(v) for v in g[0, 0]]
    [2.0, 0.0, 0.0]
    """
    return _gradient(u)


@jax.jit
def _gradient(u):
    d = u.domain
    return gField(d, jax.vmap(jax.vmap(_grad3))(grad(u).ongauss.data))
