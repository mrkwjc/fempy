# Regularizations in time

The laws of plasticity and damage are rate independent. Their stress
follows from the strain and from the internal variables, which are
updated at each step by the backward Euler method. The resulting
incremental problem is solved by Newton's method. However, this problem
may be ill-posed or hard to solve. This happens in particular for a
softening, whose tangent loses its positive definiteness, and for a
non-associated flow, whose tangent is not symmetric and may be
indefinite. Near the collapse of a structure the iterations of Newton's
method then fail, and the steps are cut in vain. Two wrappers in fempy
regularize such laws in time. {class}`~fempy.materials.Delayed` lets the
internal variables lag behind their rate-independent values, which gives
a viscous regularization. {class}`~fempy.materials.Implex` extrapolates
the internal variables from the last step, so that each step requires a
single linear solve. Both wrappers act on any solid law with internal
variables, and neither of them needs a new return or a hand-written
tangent. In what follows, the internal variables of the laws are
introduced first. Then the delayed law is presented, together with its
relation to the viscoplasticity of Perzyna and to the delay damage.
Next, the implicit-explicit integration is described, and the error of
its steps is discussed. Finally, the combinations of the wrappers with
other laws are considered. The notation follows [Notation and
conventions](../notation.md).

## Internal variables

The state of a law consists of its internal variables and its records.
The *internal variables* $q$ describe the dissipative process itself,
i.e. the plastic strain with the hardening variables, or the damage. The
stress at a given strain depends on them. The other entries of the state
are called *records*. They describe the history of the loading, such as
the history of the equivalent strain in the damage laws. The internal
variables of the laws are as follows:

| law | internal variables | state |
|---|---|---|
| {class}`~fempy.materials.Plastic` | $\boldsymbol{\varepsilon}_p$, $\kappa$, $\boldsymbol{\beta}$ | `"plastic_strain"`, `"kappa"`, `"backstress"` |
| {class}`~fempy.materials.Damage` | $d$ | `"damage"` |
| {class}`~fempy.materials.AnisotropicDamage` | $\mathbf{D}$ | `"damage"` |

Each of these laws provides two functions, which are used by the
wrappers. The first one is the update of the law, `stress` (see
{class}`~fempy.materials.Solid`). It receives the strain
$\boldsymbol{\varepsilon}$ at the end of the step and the state $q_n$
from its start, and it returns the stress and the new state. The new
internal variables of this update are denoted by $\bar{q}$. They are the
rate-independent values, which follow from the backward Euler method
(see e.g. [Return mapping](plasticity.md#return-mapping)). The second
function, `stress_at`, gives the stress
$\boldsymbol{\sigma}(\boldsymbol{\varepsilon}, q)$ at fixed internal
variables. For the plastic law it is given by Eq. {eq}`pl-stress`, and
for the damage laws by Eqs. {eq}`dm-stress` and {eq}`dm-aniso`, with the
damage clipped to $[0, d_{max}]$. Thus the *trial stress*
$\boldsymbol{\sigma}^{tr} =
\boldsymbol{\sigma}(\boldsymbol{\varepsilon}, q_n)$ and the
rate-independent stress $\bar{\boldsymbol{\sigma}} =
\boldsymbol{\sigma}(\boldsymbol{\varepsilon}, \bar{q})$ are available
for any of the laws. It should be noted that a new law is wrapped in the
same way, provided that it names its internal variables in the attribute
`internal` and gives the method `stress_at`.

## Delayed response

Let us consider internal variables which lag behind their
rate-independent values $\bar{q}$ and relax to them within the
*relaxation time* $\tau$. Their evolution is given by:

$$
\dot{q} = \frac{\bar{q} - q}{\tau}.
$$ (rg-relax)

This rule applies to all the internal variables of the law, while the
records follow the update of the law without delay. The backward Euler
method, with $\bar{q}$ evaluated from the state $q_n$ and kept fixed in
the step, gives the delayed internal variables as follows:

$$
q = q_n + w \, (\bar{q} - q_n), \qquad
w = \frac{\Delta t}{\tau + \Delta t}.
$$ (rg-delayed)

The stress is the stress of the law at the delayed internal variables,
$\boldsymbol{\sigma} = \boldsymbol{\sigma}(\boldsymbol{\varepsilon},
q)$. Thus the weight $w$ is the part of the rate-independent increment
which takes place in the step. For example, with $\tau = \Delta t$ the
internal variables move a half of the way. The limits of Eq.
{eq}`rg-delayed` are as follows. For $\tau \to 0$ or $\Delta t \to
\infty$, the weight tends to 1 and the law itself is recovered. For
$\Delta t \ll \tau$, the weight tends to 0, and the response of the step
is elastic at the internal variables of its start. Without a time step,
e.g. outside an analysis, the wrapper gives the law itself. A relaxation
time traced by JAX may also be equal to zero, and it then gives the
update of the law exactly.

For the plastic and the damage law, the stress at a fixed strain is
affine in the internal variables (Eqs. {eq}`pl-stress` and
{eq}`dm-stress`). Therefore Eq. {eq}`rg-delayed` gives the stress as a
weighted mean of the trial and the rate-independent stress. For the
plastic law, the stress and its tangent are then given by:

$$
\boldsymbol{\sigma} = (1 - w) \, \boldsymbol{\sigma}^{tr}
+ w \, \bar{\boldsymbol{\sigma}}, \qquad
\frac{\partial \boldsymbol{\sigma}}{\partial \boldsymbol{\varepsilon}}
= (1 - w) \, \mathbb{C} + w \, \mathbb{C}_{ep},
$$ (rg-mean)

where $\mathbb{C}_{ep}$ is the consistent tangent of the return (Eq.
{eq}`pl-tangent`). For the damage law, $\mathbb{C}$ is replaced by $(1 -
d_n) \, \mathbb{C}$ and $\mathbb{C}_{ep}$ by the tangent of the law. In
fempy the tangent is obtained by automatic differentiation through Eq.
{eq}`rg-delayed`, for any law. Eq. {eq}`rg-mean` shows how the
regularization acts. Let us consider a non-associated flow without
hardening. The symmetric part of $\mathbb{C}_{ep}$ is then indefinite.
However, the tangent {eq}`rg-mean` is positive definite for steps short
enough compared with $\tau$, since its elastic part then dominates. The
same holds for a softening. Thus the incremental problem is well posed,
and Newton's method converges also beyond the peak of a structure.
Moreover, Eq. {eq}`rg-mean` gives the *overstress*
$\boldsymbol{\sigma} - \bar{\boldsymbol{\sigma}} = (1 - w)
(\boldsymbol{\sigma}^{tr} - \bar{\boldsymbol{\sigma}})$. Let us consider
a strain held after a step. In the damage law and in perfect plasticity,
the rate-independent value $\bar{q}$ then stays the same. Therefore the
overstress falls by the factor $1 / (1 + \Delta t / \tau)$ in each step,
which tends to $\mathrm{e}^{-t / \tau}$ as the steps shorten. The
symbols correspond to the arguments and the methods of the law as
follows:

| symbol | fempy | |
|---|---|---|
| | `law` | the wrapped law, {class}`~fempy.materials.Plastic`, {class}`~fempy.materials.Damage` or {class}`~fempy.materials.AnisotropicDamage` |
| $\tau$ | `tau` | the relaxation time, where 0 gives the law itself |
| $\Delta t$ | `dt` | the length of the time step, set by an analysis (without it, the law itself) |
| | `blend()` | the method of Eq. {eq}`rg-delayed`, which other rates override |

The state of the wrapper is the state of its law.

### Viscoplasticity

For the plastic law, Eq. {eq}`rg-relax` is the viscoplasticity of Duvaut
and Lions{footcite:p}`duvaut1976`, in the form given by Simo and
Hughes{footcite:p}`simo1998`. Another classical model, that of
Perzyna{footcite:p}`perzyna1966`, gives the rate of the plastic flow as
a function of the yield function. The rule of Duvaut and Lions is chosen
in fempy. The reasoning for this choice is as follows. First, it
requires only the rate-independent update and the stress at fixed
internal variables. Therefore it applies to any law with internal
variables, including the damage laws, without a new return for each
yield surface. Second, its tangent is the weighted mean {eq}`rg-mean` of
two known tangents. Third, it is equivalent to Perzyna's model with a
linear overstress wherever the return is radial, as shown below.

The model of Perzyna with a linear overstress is given by:

$$
\dot{\boldsymbol{\varepsilon}}_p = \frac{\langle F \rangle}{\eta} \,
\frac{\partial g}{\partial \boldsymbol{\sigma}}, \qquad
\dot{\kappa} = \frac{\langle F \rangle}{\eta},
$$ (rg-perzyna)

where $F$ is the yield function of Eq. {eq}`pl-yield`, $\langle F
\rangle = \max(F, 0)$, $g$ is the plastic potential and $\eta$ is a
viscosity in the units of stress times time. The backstress evolves as
in Eq. {eq}`pl-flow`. Let us compare the steps of the backward Euler
method of the two models where the return is radial (see [Radial
return](plasticity.md#radial-return)). In both models the flow keeps the
direction of the trial stress. Moreover, the yield function decreases
linearly with the increment $\Delta\lambda$ of the plastic multiplier,
i.e. $F = F^{tr} - h \, \Delta\lambda$, where $h$ is the denominator of
Eq. {eq}`pl-radial`. Perzyna's model gives $\Delta\lambda = \Delta t \,
F / \eta$, and thus $F = F^{tr} / (1 + h \, \Delta t / \eta)$. The
delayed law gives $\Delta\lambda = w \, F^{tr} / h$, and thus $F = (1 -
w) \, F^{tr} = F^{tr} / (1 + \Delta t / \tau)$. Therefore the steps of
the two models are equal for the viscosity:

$$
\eta = h \, \tau,
$$ (rg-eta)

i.e. $\eta = (3 G + H + H_k) \, \tau$ for the surface of von Mises,
where $H$ and $H_k$ are the isotropic and the kinematic hardening
moduli. For the other returns, e.g. at the apex of a cone or on the
edges of the pyramid of Mohr and Coulomb, the two models differ in
general.

### Delay damage

For the damage laws, Eq. {eq}`rg-relax` lets the damage lag behind the
damage $\bar{d}$ of the law, in which the softening and the fatigue are
combined (Eq. {eq}`dm-combined`). The history of the equivalent strain
and the other records follow the strain without delay. This is a linear
form of the delay damage model of Ladevèze et
al.{footcite:p}`ladeveze2000`. In their model, the rate of the damage is
a bounded function of the same difference, $\dot{d} = (1 -
\mathrm{e}^{-a \langle \bar{d} - d \rangle}) / \tau_c$, where $a$ is a
dimensionless parameter and $\tau_c$ is a characteristic time. Thus the
damage cannot grow faster than $1 / \tau_c$. For small differences this
rate is linear, and Eq. {eq}`rg-relax` is recovered with $\tau = \tau_c
/ a$. Other rates, such as the bounded one, are given by subclasses of
{class}`~fempy.materials.Delayed`, which override its method `blend`. In
the anisotropic law, the damage tensor $\mathbf{D}$ relaxes to the value
given by the records of the history $\mathbf{K}$ and of the fatigue
damage $\mathbf{F}$ (see Eq. {eq}`dm-aniso-combined`). Therefore the
part of the damage held back in a step is not lost, and it is added in
the later steps.

It should be noted that the regularization acts in time only. It
introduces no length scale, and therefore the width of a localization
band is still set by the mesh. A length scale is introduced by the
gradient damage (see [Gradient damage](damage.md#gradient-damage)).

## Implicit-explicit integration

The implicit-explicit (IMPL-EX) integration of Oliver et
al.{footcite:p}`oliver2008` takes a different approach. Instead of
changing the law, it changes the stress which enters the equilibrium of
a step. Let us consider the internal variables extrapolated linearly
from the last two steps:

$$
q_{ex} = q_n + r \, (q_n - q_{n-1}), \qquad
r = \frac{\Delta t}{\Delta t_n},
$$ (rg-implex)

where $\Delta t_n = t_n - t_{n-1}$ is the length of the last step. The
ratio $r$ is clipped to $[0, 2]$, and $r = 0$ at the first step, where
no increment is known yet. The stress of the equilibrium is the stress
at the extrapolated internal variables, $\boldsymbol{\sigma} =
\boldsymbol{\sigma}(\boldsymbol{\varepsilon}, q_{ex})$. For the plastic
and the damage law it is given by:

$$
\boldsymbol{\sigma} = \mathbb{C} : (\boldsymbol{\varepsilon}
- \boldsymbol{\varepsilon}_{p,ex}), \qquad
\boldsymbol{\sigma} = (1 - d_{ex}) \, \mathbb{C} :
\boldsymbol{\varepsilon},
$$ (rg-implex-stress)

respectively. Since the internal variables are fixed in the step, this
stress is affine in the strain. Its tangent is the elastic stiffness
$\mathbb{C}$ for the plastic law, and $(1 - d_{ex}) \, \mathbb{C}$ for
the damage law. Both tangents are symmetric and positive definite,
whatever the flow rule or the softening. For the plastic law, moreover,
the stiffness matrix is the same in all the steps. Since the direct
solvers keep their last factorization, this matrix is factorized only
once (see {mod}`fempy.solvers`). Thus the wrapper is of the linearity
"affine" (see {mod}`fempy.linearity`), and a model of such laws is
linear at a fixed state. This means that each step requires a single
linear solve, without Newton's iterations, and that it cannot fail to
converge.

After the solve, the state is updated by the law itself, i.e. by its
implicit return at the new strain. Thus the new internal variables are
$\bar{q}$, which satisfy the yield condition where a point flows. The
increments $\bar{q} - q_n$ and the length $\Delta t$ are kept in the
state for the extrapolation of the next step. The stress of the
equilibrium does not depend on this update. Therefore the update is
skipped when the residual is compiled. Moreover, a return which fails,
and gives NaN, does not spoil the solve. It gives a state which is not
finite, and the analysis then cuts the step. The symbols correspond to
the arguments and the state of the wrapper as follows:

| symbol | fempy | |
|---|---|---|
| | `law` | the wrapped law, {class}`~fempy.materials.Plastic`, {class}`~fempy.materials.Damage` or {class}`~fempy.materials.AnisotropicDamage` |
| $\Delta t$ | `dt` | the length of the time step, set by an analysis (without it, steps of equal lengths) |
| $q$ | the state of the law | the internal variables and the records of the law |
| $q_n - q_{n-1}$ | state `"<name>_increment"` | the increments of the internal variables over the last step, e.g. `"plastic_strain_increment"` |
| $\Delta t_n$ | state `"last_dt"` | the length of the last step |

IMPL-EX suits in particular the analyses of the collapse of structures,
such as the bearing capacity of a footing or the stability of a slope.
The reasoning for this is as follows. First, its steps cannot fail, also
for a non-associated flow or a softening, where Newton's method fails
near the collapse. Second, each step costs a single linear solve. Third,
the error of the steps is measured, so that their lengths are chosen
automatically, as described below.

### Error and length of the steps

The stress of the equilibrium differs from the stress of the new state,
$\boldsymbol{\sigma}_s = \boldsymbol{\sigma}(\boldsymbol{\varepsilon},
\bar{q})$. This difference is called the *gap*, and it is the error of
the extrapolation. For a smooth evolution of the internal variables, the
extrapolation {eq}`rg-implex` is exact to the first order, so that the
gap of a step is of the second order in $\Delta t$. However, the last
increment is zero at the step in which a point starts to flow. The
stress of the equilibrium of this step is then elastic, and it lies
outside the yield surface. The state itself returns to the surface, so
that the error does not accumulate in the state. However, the
equilibrium of each step is satisfied by the extrapolated stresses.
Therefore the errors of the steps enter the displacements, and they must
be controlled by the length of the steps.

This control is provided by {class}`~fempy.analysis.Collapse`, which
serves as the stop of {meth}`~fempy.analysis.Analysis.advance`. It
measures the error of a step as follows:

$$
e = \frac{\lVert \boldsymbol{\sigma} - \boldsymbol{\sigma}_s
\rVert_{\mathbb{C}^{-1}}}{\lVert \boldsymbol{\varepsilon}
- \boldsymbol{\varepsilon}_0 \rVert_{\mathbb{C}}},
$$ (rg-error)

where the norms are the energy norms over the domain, given by Eq.
{eq}`eq-energy-norm`. The stiffness $\mathbb{C}$ is the elastic
stiffness of the laws, i.e. the undamaged one for the damage laws. The
strain $\boldsymbol{\varepsilon}_0$ is the strain at the start of
{meth}`~fempy.analysis.Analysis.advance`. Thus the error is the gap
relative to the deformation since this start. Since the norms are taken
over the domain, no single point, e.g. at a singular edge, stalls the
steps. The next step is scaled by the factor $\sqrt{\bar{e} / e}$, where
the target $\bar{e}$ is $10^{-3}$ by default (`err`). Since the gap is
of the second order in $\Delta t$, this factor brings the error close to
its target. Two other limits bound the step in the same way. The first
one bounds the stress released at a point by the change of the internal
variables, which resolves the localization bands. The second one bounds
the change of the elastic share of the deformation, which resolves the
global failure process. In addition, the steps grow at most by the
factor 1.2 and shrink at most by the factor 0.5. Without such a rule,
{meth}`~fempy.analysis.Analysis.advance` would let the steps grow at
each step, since a step of IMPL-EX always converges at once. Therefore
it warns when Implex laws are stepped with growing steps and without a
rule.

Moreover, the steps of IMPL-EX do not fail even beyond the collapse of a
structure. There the deformation grows without bound, while the stresses
of the state stop changing. Therefore the collapse is not signaled by a
failure of the iterations, as in Newton's method. Instead, it is
detected by {class}`~fempy.analysis.Collapse` from the elastic share of
the change of the deformation, which falls to zero at a mechanism. With
an associated flow, the collapse load obtained in this way is within
about 0.8 % of that of Newton's method on any mesh, both for slopes and
for footings. With a non-associated flow, where Newton's method fails,
IMPL-EX still reaches the collapse. However, the collapse load then
depends on the mesh and on the steps, since no length scale is given.
{class}`~fempy.analysis.Collapse` does not apply to a
{class}`~fempy.coupling.CoupledAnalysis`. There the steps of IMPL-EX are
fixed or given by a rule.

## Combining the wrappers

Both wrappers are solid laws themselves. However, they have no internal
variables of their own. Therefore `Implex(Delayed(...))` and
`Delayed(Implex(...))` are errors (`TypeError`). The dashpot of
{class}`~fempy.materials.KelvinVoigt` goes outside them, e.g.
`KelvinVoigt(Implex(law), D)`. The wrappers may also be built by an
{class}`~fempy.materials.of`. An example is a law of the time with its
strength reduced by a factor that grows with the time, as in the
strength reduction of a slope. An analysis sets the length of the step
$\Delta t$ in the wrapper and in the laws inside it (see [The time
step](viscoelasticity.md#the-time-step)).
{class}`~fempy.analysis.Collapse` measures the Implex laws of the
element groups, also those built by an {class}`~fempy.materials.of` of
scalar inputs, e.g. of the time. It warns of the Implex laws which it
does not measure, i.e. those inside
{class}`~fempy.materials.KelvinVoigt`, inside an
{class}`~fempy.materials.of` which varies over the points, with coupling
effects or in plane stress.

## Related laws

The wrappers act on the laws described in [Plasticity](plasticity.md)
and in [Damage and fatigue](damage.md). The rate dependence of the
viscoelastic laws is of a different kind (see
[Viscoelasticity](viscoelasticity.md)). In those laws, the viscous
strains are governed by linear dashpots, which are a part of the law
itself. {class}`~fempy.materials.Delayed`, on the other hand, adds a
relaxation to the internal variables of a rate-independent law. A length
scale, which neither wrapper gives, is introduced by the gradient
damage.

## Symbols

The symbols of this page, in addition to the [common
symbols](../notation.md#common-symbols), are as follows:

| symbol | meaning | fempy |
|---|---|---|
| $q$ | internal variables of a law | the state entries named in `internal` of the laws |
| $\boldsymbol{\varepsilon}_p$ | plastic strain | state `"plastic_strain"` of {class}`~fempy.materials.Plastic` |
| $\kappa$ | hardening variable of the plastic law | state `"kappa"` of {class}`~fempy.materials.Plastic` |
| $\boldsymbol{\beta}$ | backstress | state `"backstress"` of {class}`~fempy.materials.Plastic` |
| $d$ | damage | state `"damage"` of {class}`~fempy.materials.Damage` |
| $\mathbf{D}$ | damage tensor | state `"damage"` of {class}`~fempy.materials.AnisotropicDamage` |
| $\bar{q}$ | rate-independent internal variables, given by the update of the law | `q_bar` of {meth}`~fempy.materials.Delayed.blend` |
| $\boldsymbol{\sigma}(\boldsymbol{\varepsilon}, q)$ | stress at fixed internal variables | `stress_at` of the laws |
| $d_{max}$ | largest damage | `dmax` of {class}`~fempy.materials.Damage` |
| $\bar{\boldsymbol{\sigma}}$ | rate-independent stress | |
| $\tau$ | relaxation time | `tau` of {class}`~fempy.materials.Delayed` |
| $w$ | weight of the rate-independent increment, Eq. {eq}`rg-delayed` | `w` of {meth}`~fempy.materials.Delayed.blend` |
| $\mathbb{C}_{ep}$ | consistent tangent of the return, Eq. {eq}`pl-tangent` | |
| $F$ | yield function, Eq. {eq}`pl-yield` | |
| $\eta$ | viscosity of Perzyna's model | |
| $g$ | plastic potential | `g` of {class}`~fempy.materials.Plastic` |
| $\Delta\lambda$ | increment of the plastic multiplier | |
| $h$ | denominator of Eq. {eq}`pl-radial` | |
| $H$, $H_k$ | isotropic and kinematic hardening moduli | `H`, `Hk` of {class}`~fempy.materials.Plastic` |
| $\bar{d}$ | damage of the law without delay | |
| $a$, $\tau_c$ | parameter and characteristic time of the delay damage model | |
| $\mathbf{K}$, $\mathbf{F}$ | history and fatigue damage of the anisotropic law | states `"kappa"`, `"fatigue"` of {class}`~fempy.materials.AnisotropicDamage` |
| $q_{ex}$, $\boldsymbol{\varepsilon}_{p,ex}$, $d_{ex}$ | extrapolated internal variables, Eq. {eq}`rg-implex` | |
| $q_n - q_{n-1}$ | increment of the internal variables over the last step | state `"<name>_increment"` of {class}`~fempy.materials.Implex` |
| $r$ | ratio of the step lengths, clipped to $[0, 2]$ | |
| $\Delta t_n$ | length of the last step, $t_n - t_{n-1}$ | state `"last_dt"` of {class}`~fempy.materials.Implex` |
| $\boldsymbol{\sigma}_s$ | stress of the new state | |
| $e$ | error of a step, Eq. {eq}`rg-error` | `errors` of {class}`~fempy.analysis.Collapse` |
| $\boldsymbol{\varepsilon}_0$ | strain at the start of {meth}`~fempy.analysis.Analysis.advance` | |
| $\bar{e}$ | target error of a step | `err` of {class}`~fempy.analysis.Collapse` |
| $\bar{t}$ | traction on a bar | |
| $\sigma_y$ | yield stress of the surface of von Mises | `sy` of {class}`~fempy.materials.Mises` |
| $\psi$ | dilatancy angle | `phi` of the potential `g` |

## Verification

The wrappers are verified by the tests in
`fempy/tests/test_materials.py`, `fempy/tests/test_damage.py`,
`fempy/tests/test_analysis.py` and `fempy/tests/test_coupling.py`. The
following problems are considered:

- For {class}`~fempy.materials.Delayed` of the plastic law, $\tau = 0$
  and a missing time step are shown to give the law exactly. The tangent
  is compared with finite differences and with Eq. {eq}`rg-mean`. Under
  a strain held after a step, the overstress is shown to fall by $1 /
  (1 + \Delta t / \tau)$ in each step, and the state is shown to tend to
  the rate-independent return. For a non-associated flow without
  hardening, the symmetric part of $\mathbb{C}_{ep}$ is shown to be
  indefinite, and that of the delayed tangent positive definite for
  short steps.
- For the damage laws, the delayed damage under a held strain is
  compared with the same geometric relaxation, also for the damage
  tensor, whose history follows the strain at once. The tangent is
  compared with finite differences. In an analysis, the time step is set
  also inside {class}`~fempy.materials.KelvinVoigt` and inside an
  {class}`~fempy.materials.of`.
- A bar is pulled with {class}`~fempy.materials.Delayed` plasticity and
  then held. Its reaction is shown to exceed the rate-independent one
  and then to relax to a rate-independent equilibrium. With $\tau = 0$
  the rate-independent run is recovered.
- A brittle bar with a weak element is pulled beyond the peak. With the
  rate-independent damage law, Newton's method fails at the peak. With
  {class}`~fempy.materials.Delayed` and with
  {class}`~fempy.materials.Implex`, the bar softens, and each step of
  the latter is a single linear solve.
- For {class}`~fempy.materials.Implex` of the plastic and the damage
  law, the state is compared with the update of the law, and the stress
  with Eq. {eq}`rg-implex-stress`, including the clipping of $r$. The
  tangent is shown to be equal to $\mathbb{C}$, or to $(1 - d_{ex}) \,
  \mathbb{C}$. A failed return is shown to give a state which is not
  finite and a finite stress, and the analysis is shown to cut the step.
- A necked bar of plastic material is pulled in 40 steps, each of them a
  single linear solve. Its force is compared with that of Newton's
  method, which it matches within $10^{-3}$. Where the last step was
  plastic, the stress of the state lies on the yield surface. Moreover,
  the runs of the linear models are compared with the same runs solved
  by Newton's iterations.
- The collapse of a plane strain bar under the traction $\bar{t}$ and
  strength reduction is compared with the exact factor $2 \sigma_y /
  (\sqrt{3} \bar{t})$ of the collapse, which it matches within 1 %. Here
  $\sigma_y$ is the yield stress of the surface of von Mises. The
  collapse load of a strip footing with an associated flow is compared
  with the plateau of Newton's method, also within 1 %. The factor of
  safety of a slope is compared with that of Newton's method and with
  the value 1.4 of Griffiths and Lane. For the dilatancy angle $\psi =
  0$, where Newton's method fails, both structures are shown to collapse
  a little earlier.
- The warnings of {meth}`~fempy.analysis.Analysis.advance` without a
  step rule and of {class}`~fempy.analysis.Collapse` for the laws it
  does not measure are checked, together with the error for a
  {class}`~fempy.coupling.CoupledAnalysis`.

The wrappers are used in {doc}`/examples/slope`, which computes the
factor of safety of a slope by strength reduction with IMPL-EX. The
verification studies of the
[slope](../verification.md#factor-of-safety-of-a-slope), the
[footing](../verification.md#bearing-capacity-of-a-strip-footing) and
the [footing on consolidating
clay](../verification.md#footing-on-consolidating-clay) use IMPL-EX too.

## References

```{footbibliography}
```
