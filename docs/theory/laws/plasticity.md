# Plasticity

When a material is loaded beyond its elastic range, a part of its
deformation becomes permanent. Such plastic deformation is described in
fempy by the law {class}`~fempy.materials.Plastic`, which implements
elastoplasticity at small strains. The elastic stiffness may be of any
symmetry. The yield surface is one of the surfaces of von Mises, Hill,
Drucker and Prager, or Mohr and Coulomb, and the plastic potential may
be of the same kinds, which gives a non-associated flow. Moreover,
linear isotropic and kinematic hardening are included. In what follows,
the constitutive equations are given first. Then the yield surfaces are
described. Finally, the return mapping, i.e. the integration of the law
over a step, is presented. The notation follows [Notation and
conventions](../notation.md). In particular, it should be remembered
that stresses are positive in tension.

## Constitutive equations

The strain is split additively into an elastic and a plastic part
$\boldsymbol{\varepsilon}_p$, and the stress depends on the elastic part
only:

$$
\boldsymbol{\sigma} = \mathbb{C} : (\boldsymbol{\varepsilon}
- \boldsymbol{\varepsilon}_p).
$$ (pl-stress)

The stress is bounded by the yield condition:

$$
F = f(\boldsymbol{\sigma} - \boldsymbol{\beta})
- (\sigma_y + H \kappa) \le 0,
$$ (pl-yield)

where $F$ is the *yield function*, $f$ is the *equivalent stress* of the
yield surface, $\boldsymbol{\beta}$ is the backstress of kinematic
hardening, $\sigma_y$ is the *strength* of the surface (the yield
stress, or the cohesion), $H$ is the modulus of linear isotropic
hardening and $\kappa$ is the hardening variable. The equivalent stress
is a single measure of the stress state, expressed in the units of
stress, which is compared with the strength. It scales with the stress,
i.e. a stress multiplied by $\eta \ge 0$ has the equivalent stress
$f(\eta \boldsymbol{\sigma}) = \eta f(\boldsymbol{\sigma})$. For
example, the equivalent stress of von Mises is equal to $|\sigma|$ in
uniaxial stress.

The plastic strain flows along the gradient of the potential $g$, and
the hardening variables evolve with it as follows:

$$
\dot{\boldsymbol{\varepsilon}}_p = \dot{\lambda} \,
\frac{\partial g}{\partial \boldsymbol{\sigma}}
(\boldsymbol{\sigma} - \boldsymbol{\beta}), \qquad
\dot{\kappa} = \dot{\lambda}, \qquad
\dot{\boldsymbol{\beta}} = \tfrac{2}{3} H_k \,
\dot{\boldsymbol{\varepsilon}}_p.
$$ (pl-flow)

Here $\dot{\lambda}$ is the rate of the *plastic multiplier*. These
equations are complemented by the loading conditions $\dot{\lambda} \ge
0$, $F \le 0$ and $\dot{\lambda} F = 0$. When no potential is given,
$g = f$ and the flow is called *associated*. The backstress follows the
linear rule of Prager{footcite:p}`prager1956`, with the modulus $H_k$ of
kinematic hardening.

Thus the hardening variable $\kappa$ accumulates the plastic multiplier.
Let us consider the meaning of this variable. Since the equivalent
stress scales with the stress, Euler's theorem gives
$\boldsymbol{\sigma} : \partial f / \partial \boldsymbol{\sigma} = f$.
Therefore, in an associated flow without backstress, the rate of plastic
work is equal to $\boldsymbol{\sigma} :
\dot{\boldsymbol{\varepsilon}}_p = \dot{\lambda} f = (\sigma_y + H
\kappa) \, \dot{\kappa}$. This means that the multiplier is the measure
of plastic strain that does work against the strength. In particular,
for the surface of von Mises, $\kappa$ is the equivalent plastic strain
$\int \sqrt{\tfrac{2}{3} \dot{\boldsymbol{\varepsilon}}_p :
\dot{\boldsymbol{\varepsilon}}_p} \, dt$. In uniaxial tension the stress
then grows as $\sigma_y + (H + H_k) \varepsilon_p$. The symbols
correspond to the arguments and the state of the law as follows:

| symbol | fempy | |
|---|---|---|
| $\mathbb{C}$ | `C` | the elastic stiffness, also anisotropic |
| $f$, $\sigma_y$ | `f`, `f.strength` | the yield surface and its strength |
| $g$ | `g` | the plastic potential, by default `f` |
| $H$ | `H` | the isotropic hardening modulus |
| $H_k$ | `Hk` | the kinematic hardening modulus |
| $\boldsymbol{\varepsilon}_p$ | state `"plastic_strain"` | the plastic strain |
| $\kappa$ | state `"kappa"` | the hardening variable |
| $\boldsymbol{\beta}$ | state `"backstress"` | the backstress |

## Yield surfaces

### Von Mises

The surface {class}`~fempy.materials.Mises` uses the equivalent stress
of von Mises, with the uniaxial yield stress `sy` as its strength. The
equivalent stress and its gradient are given by:

$$
f(\boldsymbol{\sigma}) = q = \sqrt{\tfrac{3}{2} \, \mathbf{s} :
\mathbf{s}}, \qquad
\frac{\partial f}{\partial \boldsymbol{\sigma}} =
\frac{3}{2} \frac{\mathbf{s}}{q}.
$$ (pl-mises)

### Hill

The orthotropic surface of Hill{footcite:p}`hill1948` is implemented in
{class}`~fempy.materials.Hill48`. It is written in the material axes,
which are the columns of the rotation $\mathbf{Q}$. In these axes the
stress is $\hat{\boldsymbol{\sigma}} = \mathbf{Q}^T \boldsymbol{\sigma}
\mathbf{Q}$, and the equivalent stress is given by:

$$
f^2 = h_1 (\hat\sigma_{22} - \hat\sigma_{33})^2
+ h_2 (\hat\sigma_{33} - \hat\sigma_{11})^2
+ h_3 (\hat\sigma_{11} - \hat\sigma_{22})^2
+ 2 h_4 \hat\sigma_{23}^2 + 2 h_5 \hat\sigma_{13}^2
+ 2 h_6 \hat\sigma_{12}^2.
$$ (pl-hill)

The coefficients $h_1, \ldots, h_6$ follow from the yield stresses of
the components, relative to the uniaxial yield stress. These ratios are
denoted by $R_{11}, R_{22}, R_{33}$ in tension and by $R_{23}, R_{13},
R_{12}$ in shear, where the latter are relative to $\sigma_y /
\sqrt{3}$. The coefficients are then given by:

$$
\begin{aligned}
h_1 &= \tfrac{1}{2} \left(R_{22}^{-2} + R_{33}^{-2} - R_{11}^{-2}\right),
& h_4 &= \tfrac{3}{2} R_{23}^{-2}, \\
h_2 &= \tfrac{1}{2} \left(R_{33}^{-2} + R_{11}^{-2} - R_{22}^{-2}\right),
& h_5 &= \tfrac{3}{2} R_{13}^{-2}, \\
h_3 &= \tfrac{1}{2} \left(R_{11}^{-2} + R_{22}^{-2} - R_{33}^{-2}\right),
& h_6 &= \tfrac{3}{2} R_{12}^{-2}.
\end{aligned}
$$

When all the ratios are equal to one, the surface of von Mises is
obtained.

### Cones

The pressure-dependent surfaces are *cones*
({class}`~fempy.materials.Cone`). Their equivalent stress has the form:

$$
f(\boldsymbol{\sigma}) = f_d(\mathbf{s})
+ a \operatorname{tr} \boldsymbol{\sigma},
$$ (pl-cone)

where $f_d$ is a deviatoric function and $a > 0$ is the pressure
coefficient. The function $f_d$ scales with the deviator in the same way
as $f$ scales with the stress, i.e. $f_d(\eta \, \mathbf{s}) = \eta
f_d(\mathbf{s})$ for $\eta \ge 0$. The apex of the cone lies on the
hydrostatic axis, at the mean stress:

$$
p_a = \frac{\sigma_y + H \kappa}{3 a}.
$$ (pl-apex)

At the apex the gradient of the cone is not defined. Therefore the
return mapping needs the *dual norm* of the deviatoric function, which
describes the normal cone of the surface at its apex. It is defined as:

$$
f_d^*(\mathbf{m}) = \max \left\{ \mathbf{m} : \mathbf{s} \mid
f_d(\mathbf{s}) \le 1 \right\}.
$$ (pl-dual)

For both cones described below, $a = \tfrac{1}{3} \tan\varphi$, where
$\varphi$ is the friction angle (or the dilatancy angle $\psi$ in the
case of a potential). The apex is then at $p_a = c \cot\varphi$, where
$c$ is the cohesion.

### Mohr and Coulomb

The surface {class}`~fempy.materials.MohrCoulomb`, with the cohesion $c$
and the friction angle $\varphi$, is the hexagonal pyramid given by:

$$
f(\boldsymbol{\sigma}) = \frac{(\sigma_1 - \sigma_3)
+ (\sigma_1 + \sigma_3) \sin\varphi}{2 \cos\varphi} \le c.
$$ (pl-mc)

The equivalent stress is expressed here in the units of the cohesion.
For $\varphi = 0$ this is the surface of Tresca, with the shear strength
$c$. Using the principal stresses {eq}`eq-principal` of the notation
page, the same surface can be written in terms of the invariants:

$$
f(\boldsymbol{\sigma}) = \frac{q \, D(\theta)
+ \sin\varphi \operatorname{tr} \boldsymbol{\sigma}}{3 \cos\varphi},
\qquad
D(\theta) = \sqrt{3} \cos\theta - \sin\varphi \sin\theta.
$$ (pl-mc-lode)

This is a cone of the form {eq}`pl-cone`, whose deviatoric function
depends on the Lode angle $\theta$. The edges of the pyramid, at
$\theta = \pm \pi/6$, are treated according to the argument `corners`,
as follows:

- With `"exact"`, the pyramid itself is used. Its return mapping is
  obtained in closed form, in the principal stresses (see
  [below](#mohr-coulomb-in-principal-stresses)). This is possible for an
  isotropic stiffness and for a potential of Mohr and Coulomb, or for no
  potential.
- With `"smooth"`, the pyramid is smoothed at its edges, so that the
  surface is $C^2$ continuous{footcite:p}`abbo2011`. The smoothing
  starts at the Lode angle $\theta_t$, given by the argument `theta_t`.
  For $|\theta| \le \theta_t$, the function $D(\theta)$ is that of Eq.
  {eq}`pl-mc-lode`, so that the surface coincides with the pyramid.
  Beyond $\theta_t$, the function is replaced by:

  $$
  D(\theta) = A + B \sin 3\theta + C \sin^2 3\theta,
  $$ (pl-abbo)

  where $A$, $B$ and $C$ are chosen so that the value, the slope and the
  curvature are continuous at $\pm\theta_t$. The slope of Eq.
  {eq}`pl-abbo` vanishes at $\theta = \pm \pi/6$, and thus the surface
  is smooth and convex there. However, the strength at the edges is
  lower than that of the pyramid. For $\theta_t = 25°$ (the default) and
  $\varphi = 30°$, it is lower by 3.3 % in triaxial compression and by
  0.8 % in triaxial extension.
- With `"auto"`, which is the default, `"exact"` is used where the law
  allows it, and `"smooth"` otherwise, e.g. for a Drucker-Prager
  potential or an anisotropic stiffness. A stiffness traced by JAX is
  treated as isotropic.

### Drucker and Prager

The surface {class}`~fempy.materials.DruckerPrager` is the circular cone
fitted to the surface of Mohr and Coulomb{footcite:p}`drucker1952`. In
fempy, the fit is defined by a Lode angle $\theta_0$. The cone is
obtained from Eq. {eq}`pl-mc-lode` with $\theta$ fixed at $\theta_0$, so
that it passes through the pyramid at this
angle{footcite:p}`wojciechowski2018`. Thus the equivalent stress is
given by:

$$
f(\boldsymbol{\sigma}) = \frac{q + \alpha \operatorname{tr}
\boldsymbol{\sigma}}{k}, \qquad
\alpha = \frac{\sin\varphi}{D(\theta_0)}, \qquad
k = \frac{3 \cos\varphi}{D(\theta_0)},
$$ (pl-dp)

which is expressed in the units of the cohesion, with $a = \alpha / k =
\tfrac{1}{3} \tan\varphi$. The deviatoric function is $f_d = q / k$, and
its dual norm is $f_d^*(\mathbf{m}) = k \sqrt{\tfrac{2}{3} \mathbf{m} :
\mathbf{m}}$. Away from $\theta_0$, the strengths of the two surfaces
differ. Depending on the fit and on $\varphi$, their ratio ranges from
about 0.6 to 3. The fit is selected by the argument `fit`:

| `fit` | $\theta_0$ | the cone |
|---|---|---|
| `"plane_strain"` (the default) | $-\arctan(\sin\psi / \sqrt{3})$ | the limit loads of Mohr-Coulomb in plane strain |
| `"compression"` | $\pi/6$ | through the compression edges, never weaker than Mohr-Coulomb |
| `"extension"` | $-\pi/6$ | through the extension edges |
| `"inscribed"` | $-\arctan(\sin\varphi / \sqrt{3})$ | inside the pyramid, never stronger than Mohr-Coulomb |
| `"average"` | $4.22°$ | the strength of Mohr-Coulomb on average over $\theta$ and $\varphi \in [0, 90°]$ |
| a number | the number | through the pyramid at that Lode angle |

The plane-strain fit requires an explanation. Under a steady plastic
flow in plane strain, the out-of-plane plastic strain rate vanishes.
This means that the out-of-plane stress is the intermediate principal
stress, with $\partial g / \partial \sigma_2 = 0$. For a cone potential
with the dilatancy angle $\psi$, this condition holds at the Lode angle
$\tan\theta_0 = -\sin\psi / \sqrt{3}$. At this angle, the cone fitted
there and the pyramid have the same strength and the same dilatancy in
the plane. Consequently, the limit loads of plane-strain problems are
equal to those of Mohr and Coulomb. The law takes $\psi$ from its
potential, or $\psi = \varphi$ for an associated flow. A potential of
von Mises or of Hill gives $\psi = 0$. The associated flow gives the
classical value $\alpha = \sqrt{3} \tan\varphi / \sqrt{9 + 12
\tan^2\varphi}$ of Drucker and Prager. Finally, the cone may also be
given directly by the argument `alpha`, in which case $k = 1$.

## Return mapping

### Backward Euler

The law is integrated over a step by the implicit (backward) Euler
method{footcite:p}`simo1998`. Let us assume that the strain
$\boldsymbol{\varepsilon}$ at $t_{n+1}$ and the state
$(\boldsymbol{\varepsilon}_{p,n}, \kappa_n, \boldsymbol{\beta}_n)$ at
$t_n$ are given. The trial stress is then computed as:

$$
\boldsymbol{\sigma}^{tr} = \mathbb{C} : (\boldsymbol{\varepsilon}
- \boldsymbol{\varepsilon}_{p,n}), \qquad
\boldsymbol{\xi}^{tr} = \boldsymbol{\sigma}^{tr} - \boldsymbol{\beta}_n,
$$ (pl-trial)

and checked against the yield condition. If $f(\boldsymbol{\xi}^{tr})
\le \sigma_y + H \kappa_n$, the step is elastic and the state does not
change. Otherwise, the plastic strain and the increment of the
multiplier, $\mathbf{x} = (\boldsymbol{\varepsilon}_p, \Delta\lambda)$,
are found from the following ten equations:

$$
\begin{aligned}
\mathbf{r}_1 &= \boldsymbol{\varepsilon}_p - \boldsymbol{\varepsilon}_{p,n}
- \Delta\lambda \, \frac{\partial g}{\partial \boldsymbol{\sigma}}
(\boldsymbol{\xi}) = \mathbf{0}, \\
r_2 &= f(\boldsymbol{\xi}) - \sigma_y - H (\kappa_n + \Delta\lambda) = 0,
\end{aligned}
$$ (pl-residual)

where $\boldsymbol{\xi} = \boldsymbol{\sigma} - \boldsymbol{\beta}$, the
stress is given by Eq. {eq}`pl-stress` and the backstress is
$\boldsymbol{\beta} = \boldsymbol{\beta}_n + \tfrac{2}{3} H_k
(\boldsymbol{\varepsilon}_p - \boldsymbol{\varepsilon}_{p,n})$. The
hardening variable is then updated as $\kappa = \kappa_n +
\Delta\lambda$.

The system {eq}`pl-residual` is solved by local Newton iterations. Their
Jacobian is obtained by automatic differentiation, so that the method
works for any stiffness, surface and potential. In each iteration, the
step with the smallest residual is chosen among the fractions $1,
\tfrac{1}{2}, \ldots, \tfrac{1}{32}$ of the Newton step. This line
search is needed for strongly curved surfaces, e.g. near the apex of a
cone. For a cone or the surface of von Mises with the potential of
Drucker and Prager or of von Mises, the iterations start from the radial
return of the isotropic part of $\mathbb{C}$, which is described below.
For the other surfaces and potentials, they start from the state at
$t_n$, i.e. from $\boldsymbol{\varepsilon}_{p,n}$ and $\Delta\lambda =
0$. If they do not converge, the stress and the state are set to NaN. As
a result, the global {func}`~fempy.solvers.newton` halves its step, and
an analysis cuts its load step.

### Consistent tangent and derivatives

The stress at $t_{n+1}$ depends on the strain through the solution
$\mathbf{x}$ of $\mathbf{r}(\mathbf{x}, \boldsymbol{\varepsilon}) =
\mathbf{0}$, where $\mathbf{r} = (\mathbf{r}_1, r_2)$ is the residual of
Eq. {eq}`pl-residual`. By the implicit function theorem, the derivative
of $\mathbf{x}$ is given by:

$$
\frac{d\mathbf{x}}{d\boldsymbol{\varepsilon}} =
-\left(\frac{\partial \mathbf{r}}{\partial \mathbf{x}}\right)^{-1}
\frac{\partial \mathbf{r}}{\partial \boldsymbol{\varepsilon}},
\qquad
\frac{d\boldsymbol{\sigma}}{d\boldsymbol{\varepsilon}} =
\mathbb{C} - \mathbb{C} : \frac{d\boldsymbol{\varepsilon}_p}
{d\boldsymbol{\varepsilon}},
$$ (pl-tangent)

which is the consistent (algorithmic) tangent of Simo and
Taylor{footcite:p}`simo1985`. In fempy, this tangent is not derived by
hand. Instead, the local solve is declared to JAX as a root of
$\mathbf{r}$ (`jax.lax.custom_root`){footcite:p}`jax2018`. Then
automatic differentiation evaluates Eq. {eq}`pl-tangent` with the
Jacobian $\partial \mathbf{r} / \partial \mathbf{x}$ at the converged
solution. Thus the global Newton iterations converge quadratically, also
for a surface defined by the user. Moreover, the same implicit
differentiation gives the derivatives of the stress and of the new state
with respect to the parameters of the law ($\mathbb{C}$, $\sigma_y$,
$\varphi$, $H$, ...). Since the state of one step is the input of the
next one, the derivatives of a whole load history with respect to these
parameters are exact.

### Radial return

For an isotropic stiffness and the surfaces of von Mises or Drucker and
Prager, with a potential of the same kind, the return mapping has a
closed form. The backstress moves together with the plastic strain, so
that:

$$
\boldsymbol{\xi} = \boldsymbol{\xi}^{tr} - \bar{\mathbb{C}} :
\Delta\boldsymbol{\varepsilon}_p, \qquad
\bar{\mathbb{C}} = \mathbb{C} + \tfrac{2}{3} H_k \mathbb{I}.
$$ (pl-effective)

This means that the return acts with the moduli $\bar{K} = K +
\tfrac{2}{9} H_k$ and $\bar{G} = G + \tfrac{1}{3} H_k$. The parameters
$k$ and $a$ of the surface are denoted by the subscript $f$, and those
of the potential by the subscript $g$. The flow direction of the
potential, $\partial g / \partial \boldsymbol{\sigma} = \tfrac{3}{2}
\mathbf{s} / (q k_g) + a_g \mathbf{I}$, keeps the direction of the
deviator, and thus also its Lode angle. At the same time, $q$ and $p$
decrease linearly with $\Delta\lambda$. Therefore the yield condition is
linear in $\Delta\lambda$, which gives:

$$
\Delta\lambda = \frac{f(\boldsymbol{\xi}^{tr}) - \sigma_y - H \kappa_n}
{3 \bar{G} / (k_f k_g) + 9 a_f a_g \bar{K} + H},
$$ (pl-radial)

For von Mises, $k = 1$ and $a = 0$, which gives the classical formula
$\Delta\lambda = (q^{tr} - \sigma_y - H \kappa_n) / (3 G + H + H_k)$.
The radial return is used where the stiffness is known to be isotropic
when the law is constructed, i.e. when it is made by
{func}`~fempy.materials.isotropic`, also if it is traced by JAX, e.g.
under a derivative with respect to Young's modulus, or when it is a
concrete isotropic array or field. Any other stiffness traced by JAX
uses the local iterations instead. These iterations start from Eq.
{eq}`pl-radial` and converge immediately.

### Return to the apex

A cone surface with a cone potential returns to its apex where the
radial return would cross the hydrostatic axis, e.g. under a large mean
tension. At the apex, $\boldsymbol{\xi} = p_a \mathbf{I}$, with $p_a$
given by Eq. {eq}`pl-apex` at $\kappa_n + \Delta\lambda$. The increment
of the plastic strain lies in the normal cone of the potential at its
apex, i.e.:

$$
\operatorname{tr} \Delta\boldsymbol{\varepsilon}_p = 3 a_g
\Delta\lambda, \qquad
g_d^*(\operatorname{dev} \Delta\boldsymbol{\varepsilon}_p) \le
\Delta\lambda.
$$ (pl-apex-flow)

Here $g_d^*$ is the dual norm of Eq. {eq}`pl-dual` of the deviatoric
function $g_d$ of the potential. These equations are linear in
$(\Delta\boldsymbol{\varepsilon}_p, \Delta\lambda)$, and they are solved
in one step for any stiffness. For an isotropic stiffness, the whole
deviator is returned, i.e. $\operatorname{dev}
\Delta\boldsymbol{\varepsilon}_p = \operatorname{dev}
\boldsymbol{\xi}^{tr} / (2 \bar{G})$, and the multiplier is given by:

$$
\Delta\lambda = \frac{p^{tr} - (\sigma_y + H \kappa_n) / (3 a_f)}
{3 a_g \bar{K} + H / (3 a_f)}.
$$ (pl-apex-closed)

The apex is the solution if the inequality in Eq. {eq}`pl-apex-flow`
holds. Otherwise, the return is to the cone. A potential without
dilatancy ($\psi = 0$, $a_g = 0$) is treated as the limit $a_g \to 0$.
In perfect plasticity ($H = 0$), the volumetric flow is then free, i.e.
$\operatorname{tr} \Delta\boldsymbol{\varepsilon}_p \ge 0$. The stress
is at the apex wherever the trial mean stress lies beyond it, while
$\kappa$ grows only by $g_d^*(\operatorname{dev}
\Delta\boldsymbol{\varepsilon}_p)$. With hardening ($H \ne 0$),
$\operatorname{tr} \Delta\boldsymbol{\varepsilon}_p = 0$, and the apex
hardens up to the trial mean stress.

### Mohr-Coulomb in principal stresses

For the exact pyramid {eq}`pl-mc` and an isotropic stiffness, the stress
remains coaxial with the trial stress. Therefore the return is made in
the principal values $\xi^{tr}_1 \ge \xi^{tr}_2 \ge \xi^{tr}_3$ of
$\boldsymbol{\xi}^{tr}$, following de Souza Neto, Perić and
Owen{footcite:p}`desouzaneto2008`. In this section, $\boldsymbol{\xi}$
and $\boldsymbol{\xi}^{tr}$ denote the vectors of the principal values.
The elasticity in the principal values is described by the matrix
$\mathbf{P} = (\bar{K} - \tfrac{2}{3} \bar{G}) \, \mathbf{1}
\mathbf{1}^T + 2 \bar{G} \, \mathbf{I}$, where $\mathbf{1} = (1, 1, 1)$.
The planes of the pyramid are $\mathbf{n}_i \cdot \boldsymbol{\xi} \le
c + H\kappa$, where:

$$
\begin{aligned}
\mathbf{n}_1 &= \frac{1}{2 \cos\varphi}
\left(1 + \sin\varphi, \; 0, \; -(1 - \sin\varphi)\right), \\
\mathbf{n}_2 &= \frac{1}{2 \cos\varphi}
\left(0, \; 1 + \sin\varphi, \; -(1 - \sin\varphi)\right), \\
\mathbf{n}_3 &= \frac{1}{2 \cos\varphi}
\left(1 + \sin\varphi, \; -(1 - \sin\varphi), \; 0\right).
\end{aligned}
$$ (pl-mc-planes)

These are the main plane and the second planes of the compression edge
($\sigma_1 = \sigma_2$) and of the extension edge ($\sigma_2 =
\sigma_3$). The flow directions $\mathbf{m}_i$ of the potential are the
same, with $\psi$ in place of $\varphi$. Each of the following candidate
solutions is linear in the multipliers:

- For the main plane, $\Delta\lambda = (\mathbf{n}_1 \cdot
  \boldsymbol{\xi}^{tr} - c - H \kappa_n) / (\mathbf{n}_1 \cdot
  \mathbf{P} \mathbf{m}_1 + H)$ and $\boldsymbol{\xi} =
  \boldsymbol{\xi}^{tr} - \Delta\lambda \, \mathbf{P} \mathbf{m}_1$.
- For an edge, formed by the planes $1$ and $j$, the two multipliers are
  found from the $2 \times 2$ system of both yield conditions. In this
  case $\kappa$ grows by the sum of the multipliers.
- For the apex, $\boldsymbol{\xi} = p_a \mathbf{1}$ with $p_a = (c + H
  \kappa) \cot\varphi$ and $\operatorname{tr}
  \Delta\boldsymbol{\varepsilon}_p = \tan\psi \, \Delta\lambda$, as in
  Eq. {eq}`pl-apex-closed`.

The main plane is the solution if its result keeps the order $\xi_1 \ge
\xi_2 \ge \xi_3$. Otherwise, the edge whose order is broken by the main
plane is tried. This is the extension edge if $(1 -
\sin\psi)(\xi^{tr}_1 - \xi^{tr}_2) > (1 + \sin\psi)(\xi^{tr}_2 -
\xi^{tr}_3)$, and the compression edge otherwise. If the result for the
edge breaks the remaining order too, the return is to the apex. The
surface of Tresca ($\varphi = 0$) has no apex. Finally, the plastic
strain is mapped back onto the eigenvectors of $\boldsymbol{\xi}^{tr}$
({func}`T.sym_function <fempy.tensor.sym_function>`), whose derivative
is defined also for equal principal values. The consistent tangent then
follows by automatic differentiation through the closed form.

## Related laws

The plastic law is also the base of two regularizations in time, which
wrap it (see [Regularizations in time](regularization.md)).
{class}`~fempy.materials.Delayed` gives the viscoplasticity of Duvaut
and Lions, which is equivalent to that of Perzyna wherever the return is
radial. {class}`~fempy.materials.Implex` gives the implicit-explicit
integration{footcite:p}`oliver2008`. The steps of the latter are linear,
and therefore they converge also near the collapse of a structure. The
collapse itself is detected by {class}`~fempy.analysis.Collapse`.

## Symbols

The symbols of this page, in addition to the [common
symbols](../notation.md#common-symbols), are as follows:

| symbol | meaning | fempy |
|---|---|---|
| $\boldsymbol{\varepsilon}_p$ | plastic strain | state `"plastic_strain"` of {class}`~fempy.materials.Plastic` |
| $F$ | yield function, Eq. {eq}`pl-yield` | |
| $f$ | equivalent stress of a yield surface | method `equivalent` of the yield surface `f` of {class}`~fempy.materials.Plastic` |
| $\boldsymbol{\beta}$ | backstress of kinematic hardening | state `"backstress"` of {class}`~fempy.materials.Plastic` |
| $\sigma_y$ | strength of a yield surface, i.e. the yield stress or the cohesion | `f.strength` |
| $H$ | modulus of isotropic hardening | `H` of {class}`~fempy.materials.Plastic` |
| $\kappa$ | hardening variable | state `"kappa"` of {class}`~fempy.materials.Plastic` |
| $\eta$ | scaling factor of a stress | |
| $\sigma$, $\varepsilon_p$ | stress and plastic strain in uniaxial stress | |
| $g$ | plastic potential | `g` of {class}`~fempy.materials.Plastic` |
| $\lambda$ | plastic multiplier, with the rate $\dot{\lambda}$ and the increment $\Delta\lambda$ | |
| $H_k$ | modulus of kinematic hardening | `Hk` of {class}`~fempy.materials.Plastic` |
| $\mathbf{Q}$ | rotation, with the material axes as its columns | `Q` of {class}`~fempy.materials.Hill48` |
| $\hat{\boldsymbol{\sigma}}$ | stress in the material axes | |
| $h_1, \ldots, h_6$ | coefficients of the surface of Hill, Eq. {eq}`pl-hill` | attributes `F`, `G`, `H`, `L`, `M`, `N` of {class}`~fempy.materials.Hill48` |
| $R_{ij}$ | yield stresses of the components relative to the uniaxial yield stress | `R11`, `R22`, `R33`, `R23`, `R13`, `R12` of {class}`~fempy.materials.Hill48` |
| $f_d$ | deviatoric function of a cone, Eq. {eq}`pl-cone` | `deviatoric` of the cones ({class}`~fempy.materials.Cone`) |
| $a$ | pressure coefficient of a cone | `pressure` of the cones |
| $p_a$ | mean stress at the apex of a cone, Eq. {eq}`pl-apex` | |
| $f_d^*$ | dual norm of $f_d$, Eq. {eq}`pl-dual` | `dual` of the cones |
| $\varphi$ | friction angle | `phi` of {class}`~fempy.materials.DruckerPrager` and {class}`~fempy.materials.MohrCoulomb` |
| $\psi$ | dilatancy angle | `phi` of the potential `g` |
| $c$ | cohesion | `c` of {class}`~fempy.materials.DruckerPrager` and {class}`~fempy.materials.MohrCoulomb` |
| $D(\theta)$ | function of the Lode angle in the surface of Mohr and Coulomb, Eqs. {eq}`pl-mc-lode` and {eq}`pl-abbo` | |
| $\theta_t$ | Lode angle at which the smoothing starts | `theta_t` of {class}`~fempy.materials.MohrCoulomb` |
| $A$, $B$, $C$ | coefficients of the smoothed $D(\theta)$, Eq. {eq}`pl-abbo` | |
| $\theta_0$ | Lode angle of the fit of Drucker and Prager | `fit` of {class}`~fempy.materials.DruckerPrager`, its method `theta0` |
| $\alpha$, $k$ | parameters of the cone of Drucker and Prager, Eq. {eq}`pl-dp` | `alpha` of {class}`~fempy.materials.DruckerPrager`, its method `cone` |
| $\boldsymbol{\xi}$ | stress relative to the backstress, $\boldsymbol{\sigma} - \boldsymbol{\beta}$, or the vector of its principal values | |
| $\mathbf{x}$ | unknowns of the return mapping, $(\boldsymbol{\varepsilon}_p, \Delta\lambda)$ | |
| $\mathbf{r}_1$, $r_2$, $\mathbf{r}$ | residuals of the return mapping, Eq. {eq}`pl-residual` | |
| $\bar{\mathbb{C}}$ | stiffness of the return with kinematic hardening, Eq. {eq}`pl-effective` | |
| $\bar{K}$, $\bar{G}$ | bulk and shear moduli of $\bar{\mathbb{C}}$ | |
| $k_f$, $a_f$, $k_g$, $a_g$ | parameters $k$ and $a$ of the surface and of the potential | |
| $g_d$, $g_d^*$ | deviatoric function of a cone potential and its dual norm | `deviatoric` and `dual` of the potential `g` |
| $\xi_i$, $\xi^{tr}_i$ | principal values of $\boldsymbol{\xi}$ and $\boldsymbol{\xi}^{tr}$ | |
| $\mathbf{P}$ | elasticity matrix in the principal values | |
| $\mathbf{1}$ | vector of ones | |
| $\mathbf{n}_i$ | normals of the planes of the pyramid in the principal values, Eq. {eq}`pl-mc-planes` | |
| $\mathbf{m}_i$ | flow directions of the potential in the principal values | |
| $N_c$ | bearing capacity factor | |

## Verification

The law is verified by the tests in `fempy/tests/test_materials.py`. In
these tests, the closed-form returns are compared with the local
iterations, and the fits, the edges, the apex and the failures of the
return are checked. Moreover, the following problems with closed-form or
published solutions are considered:

- {doc}`/examples/plasticity` presents a thick-walled cylinder of von
  Mises material. Its plastic zone is compared with the closed-form
  solution.
- {doc}`/examples/footing` computes the bearing capacity of a strip
  footing (Mohr-Coulomb), which is compared with Prandtl's solution $c
  N_c$. Here $N_c$ is the bearing capacity factor.
- {doc}`/examples/slope` computes the factor of safety of a slope by
  strength reduction (Drucker-Prager, IMPL-EX), which is compared with
  the results of Griffiths and Lane.
- The verification studies of the
  [footing](../verification.md#bearing-capacity-of-a-strip-footing) and
  the [slope](../verification.md#factor-of-safety-of-a-slope) cover the
  different surfaces, flow rules and meshes.

## References

```{footbibliography}
```
