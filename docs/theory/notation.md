# Notation and conventions

All the theory pages use the common notation summarized below. Each
symbol is given together with the fempy function that evaluates it. Thus
the equations of these pages can be read directly as code. Throughout
the pages, consistent units are assumed. It should be noted that fempy
does not convert units, and the only quantity with a fixed unit is the
angle, which is always given in radians.

## Tensors

Scalars are written in italics ($E$, $\sigma_y$), vectors in bold
lowercase ($\mathbf{u}$, $\mathbf{n}$), second order tensors in bold
($\boldsymbol{\sigma}$, $\boldsymbol{\varepsilon}$) and fourth order
tensors in blackboard bold ($\mathbb{C}$). The components refer to a
Cartesian basis. The indices run from 1 to 3, and summation over
repeated indices is implied.

In fempy, tensors are stored in full. A vector is an array of shape
`(d,)`, a second order tensor is an array of shape `(d, d)` and a fourth
order tensor is an array of shape `(d, d, d, d)`, where `d` is the
dimension. In particular, the material laws always work in three
dimensions, i.e. on `3 x 3` strains and stresses and on `3 x 3 x 3 x 3`
stiffness tensors. This also holds on two-dimensional domains, as
explained in [](#two-dimensional-problems). The operations listed below
are evaluated by the functions of {mod}`fempy.tensor` (imported as `T`),
either at a single point or at all the points of a field:

| symbol | components | fempy |
|---|---|---|
| $\mathbf{a} \cdot \mathbf{b}$ | $a_i b_i$ | {func}`T.dot <fempy.tensor.dot>` |
| $\mathbf{A} : \mathbf{B}$ | $A_{ij} B_{ij}$ | {func}`T.ddot <fempy.tensor.ddot>` |
| $\mathbb{C} : \boldsymbol{\varepsilon}$ | $C_{ijkl} \varepsilon_{kl}$ | {func}`T.ddot <fempy.tensor.ddot>` |
| $\mathbf{a} \otimes \mathbf{b}$ | $a_i b_j$ | {func}`T.outer <fempy.tensor.outer>` |
| $\operatorname{tr} \mathbf{A}$ | $A_{ii}$ | {func}`T.tr <fempy.tensor.tr>` |
| $\operatorname{sym} \mathbf{A}$ | $\tfrac{1}{2} (A_{ij} + A_{ji})$ | {func}`T.sym <fempy.tensor.sym>` |
| $\operatorname{dev} \mathbf{A}$ | $A_{ij} - \tfrac{1}{3} A_{kk} \delta_{ij}$ | {func}`T.dev <fempy.tensor.dev>` |
| $\lVert \mathbf{A} \rVert$ | $\sqrt{A_{ij} A_{ij}}$ | {func}`T.norm <fempy.tensor.norm>` |
| $\mathbf{I}$ | $\delta_{ij}$ | {func}`T.eye <fempy.tensor.eye>` |
| $\mathbb{I}$ | $\tfrac{1}{2} (\delta_{ik} \delta_{jl} + \delta_{il} \delta_{jk})$ | {func}`T.I4sym <fempy.tensor.I4sym>` |
| $\mathbb{P}_{vol}$ | $\tfrac{1}{3} \delta_{ij} \delta_{kl}$ | {func}`T.P_vol <fempy.tensor.P_vol>` |
| $\mathbb{P}_{dev}$ | $\mathbb{I} - \mathbb{P}_{vol}$ | {func}`T.P_dev <fempy.tensor.P_dev>` |

The deviator and the projectors are written here for `d = 3`. For a `2 x
2` tensor, the functions compute the trace over two dimensions only.
This is the reason why the laws receive the full three-dimensional
tensors.

The stiffness tensors have both the minor and the major symmetries, i.e.
$C_{ijkl} = C_{jikl} = C_{klij}$. An isotropic stiffness tensor is given
by:

$$
\mathbb{C} = \lambda \, \mathbf{I} \otimes \mathbf{I} + 2 \mu \,
\mathbb{I} = 3 K \, \mathbb{P}_{vol} + 2 G \, \mathbb{P}_{dev},
$$ (eq-isotropic)

where $\lambda$ and $\mu = G$ are the Lamé constants and $K = \lambda +
\tfrac{2}{3} \mu$ is the bulk modulus. Such a tensor is built from
Young's modulus and Poisson's ratio by
{func}`~fempy.materials.isotropic`. Moreover, every stiffness tensor,
also an anisotropic one, has an isotropic part of the form
{eq}`eq-isotropic`. Its moduli are the projections of $\mathbb{C}$ on
$\mathbb{P}_{vol}$ and $\mathbb{P}_{dev}$, given by:

$$
K = \tfrac{1}{9} C_{iijj}, \qquad
G = \tfrac{1}{10} \left( C_{ijij} - 3 K \right).
$$ (eq-isotropic-part)

The inverse $\mathbb{C}^{-1}$ of a stiffness tensor is taken on the
symmetric tensors, so that $\mathbb{C}^{-1} : \mathbb{C} :
\boldsymbol{\varepsilon} = \boldsymbol{\varepsilon}$ for any symmetric
strain. The stresses and the strains over a domain $\Omega$ are measured
by the *energy norm*, defined as follows:

$$
\lVert \mathbf{A} \rVert_{\mathbb{K}} = \left( \int_\Omega
\mathbf{A} : \mathbb{K} : \mathbf{A} \, dV \right)^{1/2},
$$ (eq-energy-norm)

where $\mathbb{K}$ is a fourth order tensor, positive definite on the
symmetric tensors. In particular, $\lVert \boldsymbol{\varepsilon}
\rVert_{\mathbb{C}}^2$ is equal to twice the elastic energy of the
strain $\boldsymbol{\varepsilon}$, and $\lVert \boldsymbol{\sigma}
\rVert_{\mathbb{C}^{-1}}^2$ is equal to twice the elastic energy of the
stress $\boldsymbol{\sigma}$. Thus both norms have the same units, and
their ratio is dimensionless.

Finally, the Voigt matrices are used only where a stiffness tensor is
given or shown as a `6 x 6` matrix ({func}`~fempy.materials.voigt`,
{func}`~fempy.materials.from_voigt`). The order of their components is
11, 22, 33, 23, 13, 12, and the engineering shear strains $\gamma_{ij} =
2 \varepsilon_{ij}$ are used.

## Strain and stress

The solid laws in fempy assume small strains. The strain is obtained
from the displacement $\mathbf{u}$ as:

$$
\boldsymbol{\varepsilon} = \operatorname{sym} \nabla \mathbf{u},
$$ (eq-strain)

and $\boldsymbol{\sigma}$ denotes the Cauchy stress. Stresses and
strains are positive in *tension*. This convention is used also in
geomechanics, where compression is often taken as positive instead. Thus
the mean stress, defined as:

$$
p = \tfrac{1}{3} \operatorname{tr} \boldsymbol{\sigma},
$$ (eq-mean-stress)

is positive in tension, and a soil under its own weight has negative
stresses. However, the pore pressures are positive in compression, as
usual. The total stress is therefore given by $\boldsymbol{\sigma} =
\boldsymbol{\sigma}' - b \, p_w \mathbf{I}$, where
$\boldsymbol{\sigma}'$ is the effective stress, $b$ is Biot's
coefficient and $p_w$ is the pore pressure.

The yield surfaces are written in terms of the stress invariants. Let
$\mathbf{s} = \operatorname{dev} \boldsymbol{\sigma}$ denote the stress
deviator. The invariants are then defined as:

$$
J_2 = \tfrac{1}{2} \, \mathbf{s} : \mathbf{s}, \qquad
J_3 = \det \mathbf{s}, \qquad
q = \sqrt{3 J_2},
$$ (eq-invariants)

where $q$ is the von Mises equivalent stress, i.e. the uniaxial stress
with the same value of $J_2$. These invariants are computed by
{func}`T.J2 <fempy.tensor.J2>` and {func}`T.mises <fempy.tensor.mises>`.
The *Lode angle* $\theta \in [-\pi/6, \pi/6]$ is defined by:

$$
\sin 3\theta = -\frac{3 \sqrt{3}}{2} \, \frac{J_3}{J_2^{3/2}}.
$$ (eq-lode)

With tension positive, $\theta = \pi/6$ in triaxial compression
($\sigma_1 = \sigma_2 > \sigma_3$), $\theta = -\pi/6$ in triaxial
extension ($\sigma_1 > \sigma_2 = \sigma_3$) and $\theta = 0$ in pure
shear. The principal stresses are ordered as $\sigma_1 \ge \sigma_2 \ge
\sigma_3$. They can be computed from the three invariants as follows:

$$
\sigma_1 = p + \tfrac{2}{3} q \cos\left(\theta + \tfrac{\pi}{6}\right),
\qquad
\sigma_2 = p + \tfrac{2}{3} q \sin\theta,
\qquad
\sigma_3 = p - \tfrac{2}{3} q \cos\left(\theta - \tfrac{\pi}{6}\right).
$$ (eq-principal)

## Two-dimensional problems

A two-dimensional domain lies in the $(x, y)$ plane, but its solid laws
still receive the full `3 x 3` strain. The out-of-plane components of
this strain depend on the assumption made about the third direction.
This assumption is given by the argument `plane` of
{class}`~fempy.model.Model`, and the following cases are available:

- In *plane strain*, which is the default, $\varepsilon_{zz} =
  \varepsilon_{yz} = \varepsilon_{xz} = 0$.
- In *plane stress*, $\sigma_{zz} = \sigma_{yz} = \sigma_{xz} = 0$ at
  each point. The out-of-plane strains are then solved for at each
  point, in one step for a linear law and by local Newton iterations
  otherwise. The tangent of the resulting condensed law is obtained by
  implicit differentiation.
- In *generalized plane strain* ({class}`~fempy.model.OutOfPlane`),
  $\varepsilon_{zz}$ varies linearly over the section, and its three
  coefficients are global unknowns. The other two out-of-plane
  components are equal to zero.

An *axisymmetric* body is defined in the $(r, z)$ plane. Its strain
components are ordered as $(r, z, \theta)$, where the hoop strain is
$\varepsilon_{\theta\theta} = u_r / r$. Every integral over the section
is multiplied by the factor $2 \pi r$, which is the measure of the
domain described in [Weak form and
discretization](methods/discretization.md#measure-of-the-domain). It
should be noted that $\theta$ denotes here the angle about the axis, and
not the Lode angle.

## Steps and state

A time step, or a load step of a static analysis, goes from $t_n$ to
$t_{n+1}$. Quantities without an index refer to $t_{n+1}$, and the
increments are denoted by $\Delta(\cdot) = (\cdot)_{n+1} - (\cdot)_n$. A
*trial* value, marked as $(\cdot)^{tr}$, is computed for the new strain
with the internal variables of $t_n$. The *state* of a law is the set of
its internal variables at a point. The law receives the state at $t_n$
together with the strain at $t_{n+1}$. It then returns the stress and
the state at $t_{n+1}$.
