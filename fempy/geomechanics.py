"""
Geomechanics: the stress and the pore pressure of the ground at rest.

The module gives two initial states, both as an :class:`~fempy.materials.of` of
the position ``"x"``:

- :func:`geostatic` gives the initial stress of level ground.
- :func:`hydrostatic` gives the pore pressure below a water table.

The vertical is the last coordinate, positive up. It is ``y`` in 2D and in
axisymmetric ``(r, z)`` bodies, and ``z`` in 3D.

The initial stress goes to the solid by :class:`~fempy.coupling.InitialStress`,
or per element group by ``Material(sigma0=...)``. With a pore pressure, it is
the effective stress, used with :class:`~fempy.coupling.EffectiveStress`. The
weight depends on the pressure field:

- The buoyant weight ``gamma'`` goes with the excess pressure ``p``.
- The saturated weight goes with the total ``p``, which starts from the
  hydrostatic one.

The hydrostatic pressure is likewise the pressure of an EffectiveStress whose
field is the excess pressure. It is also the initial field of the total
pressure.
"""

import jax.numpy as jnp

from fempy.materials import of

__all__ = ["geostatic", "hydrostatic"]


def _geostatic(x, gamma, K0, top, q):
    n = x.shape[-1]
    sv = -(q + gamma * jnp.maximum(top - x[n - 1], 0.0))
    e = jnp.zeros(3).at[n - 1].set(1.0)
    return K0 * sv * jnp.eye(3) + (1.0 - K0) * sv * jnp.outer(e, e)


def geostatic(gamma, K0, top=0.0, q=0.0):
    """
    Return the geostatic stress of level ground at rest.

    Below the surface ``z = top``, the vertical stress is ``sigma_v = -(q +
    gamma (top - z))``. The horizontal stresses are ``K0 sigma_v``, in both
    horizontal directions. In 2D, one of them is the out-of-plane direction,
    and in an axisymmetric body the hoop direction. Compression is negative.
    Above the surface, the stress is that of ``q``.

    Parameters
    ----------
    gamma : float
        Unit weight. For the effective stress below the water table, it is the
        buoyant one, ``gamma'``.
    K0 : float
        Coefficient of the lateral earth pressure at rest. It is, for example,
        ``1 - sin(phi)`` (Jaky), or ``nu / (1 - nu)`` of an elastic body loaded
        by its weight.
    top : float, default 0.0
        Height of the surface.
    q : float, default 0.0
        Vertical stress at the surface, such as a surcharge or the weight of
        the layers above.

    Returns
    -------
    of
        Stress, a tensor ``(3, 3)`` of the position ``"x"``, such as for
        :class:`~fempy.coupling.InitialStress`.

    Notes
    -----
    A layered ground is given per element group, by
    ``Material(sigma0=geostatic(...))``. Each layer has its own ``gamma``,
    ``K0`` and ``top``, and its ``q`` is the weight of the layers above it.

    Examples
    --------
    The stress two metres below the surface at ``z = 3``, under the surcharge
    4, is evaluated:

    >>> import numpy as np
    >>> from fempy.geomechanics import geostatic
    >>> sigma0 = geostatic(20.0, 0.5, top=3.0, q=4.0)
    >>> print(np.diag(sigma0({"x": np.array([0.3, 1.0])})))
    [-22. -44. -22.]
    """
    return of("x", _geostatic, gamma, K0, top, q)


def _hydrostatic(x, gamma_w, level):
    return gamma_w * jnp.maximum(level - x[x.shape[-1] - 1], 0.0)


def hydrostatic(gamma_w, level=0.0):
    """
    Return the hydrostatic pore pressure.

    The pressure is ``gamma_w (level - z)`` below the water table ``z =
    level``, and zero above it.

    Parameters
    ----------
    gamma_w : float
        Unit weight of the water.
    level : float, default 0.0
        Height of the water table.

    Returns
    -------
    of
        Pressure, a number of the position ``"x"``, such as the pressure of an
        :class:`~fempy.coupling.EffectiveStress`.

    Examples
    --------
    The pressure is evaluated below and above the water table:

    >>> import numpy as np
    >>> from fempy.geomechanics import hydrostatic
    >>> p = hydrostatic(10.0, level=2.0)
    >>> [float(p({"x": np.array([0.0, z])})) for z in (-1.5, 3.0)]
    [35.0, 0.0]
    """
    return of("x", _hydrostatic, gamma_w, level)
