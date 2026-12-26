# Viscoelasticity

Many materials, such as asphalt, polymers or soils, respond to loading
in a way that depends on its rate and on its history. Their stress
relaxes under a held strain, and their strain creeps under a held
stress. Such viscoelastic behaviour is described in fempy by laws built
of springs and dashpots. The stiffnesses and the viscosities of these
elements are fourth-order tensors, which may also be anisotropic. Four
laws are available. {class}`~fempy.materials.Viscoelastic` is the
generalized Maxwell model, whose relaxation is a series of exponentials.
{class}`~fempy.materials.Burgers` and {class}`~fempy.materials.Maxwell`
are the models of springs and dashpots in series. Finally,
{class}`~fempy.materials.KelvinVoigt` adds a dashpot in parallel to any
solid law. In what follows, the two basic elements are introduced first.
Then the laws are presented in the above order. Finally, the length of
the time step is discussed, since the first three laws depend on it. The
notation follows [Notation and conventions](../notation.md).

## Springs and dashpots

A spring with the stiffness $\mathbb{C}$ carries the stress
$\mathbb{C} : \boldsymbol{\varepsilon}$, and a dashpot with the
viscosity $\mathbb{D}$ carries the stress $\mathbb{D} :
\dot{\boldsymbol{\varepsilon}}$. The viscosities are tensors of the same
forms as the stiffnesses. For example, $\mathbb{D} = 3 \eta_b \,
\mathbb{P}_{vol} + 2 \eta_s \, \mathbb{P}_{dev}$ has different bulk and
shear viscosities (`bulk(eta_b) + shear(eta_s)`, see Eq.
{eq}`el-split`), and $\mathbb{D} = \tau \, \mathbb{C}$ is proportional
to a stiffness, with the factor $\tau$ of the dimension of time. Two
elements in series carry the same stress, and their strains add. Two
elements in parallel have the same strain, and their stresses add. A
spring in series with a dashpot $\mathbb{D} = \tau \, \mathbb{C}$ is
called a *Maxwell element*, and the two in parallel are called a *Kelvin
element*. Let us consider a strain $\boldsymbol{\varepsilon}_0$ applied
to a Maxwell element at $t = 0$ and then held, and a stress
$\boldsymbol{\sigma}_0$ applied to a Kelvin element in the same way. The
responses of the two elements are then given by:

$$
\boldsymbol{\sigma} = \mathrm{e}^{-t / \tau} \, \mathbb{C} :
\boldsymbol{\varepsilon}_0, \qquad
\boldsymbol{\varepsilon} = \left( 1 - \mathrm{e}^{-t / \tau} \right)
\mathbb{C}^{-1} : \boldsymbol{\sigma}_0.
$$ (ve-elements)

Thus the Maxwell element relaxes with the *relaxation time* $\tau$, and
the Kelvin element creeps with the *retardation time* $\tau$. In one
dimension, $\tau = \eta / E$, where $\eta$ is the viscosity of the
dashpot and $E$ is the modulus of the spring. The laws described below
are the classical combinations of these two elements, as given e.g. by
Findley et al.{footcite:p}`findley1976`.

## Generalized Maxwell model

In {class}`~fempy.materials.Viscoelastic`, a spring with the long-term
stiffness $\mathbb{C}_\infty$ is connected in parallel with Maxwell
elements, called *branches*. The branch $i$ has the stiffness
$\mathbb{C}_i$ and the dashpot $\mathbb{D}_i = \tau_i \, \mathbb{C}_i$.
The stress is given by:

$$
\boldsymbol{\sigma} = \mathbb{C}_\infty : \boldsymbol{\varepsilon}
+ \sum_i \mathbf{h}_i, \qquad
\dot{\mathbf{h}}_i + \frac{\mathbf{h}_i}{\tau_i} =
\mathbb{C}_i : \dot{\boldsymbol{\varepsilon}},
$$ (ve-prony)

where $\mathbf{h}_i$ is the stress of the branch $i$. This stress is
equal to the stress of its spring, $\mathbb{C}_i :
(\boldsymbol{\varepsilon} - \boldsymbol{\varepsilon}_i^v)$, where the
strain of its dashpot follows from $\dot{\boldsymbol{\varepsilon}}_i^v =
\mathbb{D}_i^{-1} : \mathbf{h}_i$. For a strain history that starts from
zero, including jumps, the solution of Eq. {eq}`ve-prony` is the
hereditary integral:

$$
\boldsymbol{\sigma}(t) = \int_0^t \mathbb{G}(t - s) :
\dot{\boldsymbol{\varepsilon}}(s) \, ds, \qquad
\mathbb{G}(t) = \mathbb{C}_\infty + \sum_i \mathbb{C}_i \,
\mathrm{e}^{-t / \tau_i}.
$$ (ve-relaxation)

The relaxation tensor $\mathbb{G}$ has the form of a *Prony series*. It
falls from the instantaneous stiffness $\mathbb{C}_0 =
\mathbb{C}_\infty + \sum_i \mathbb{C}_i$ to the long-term stiffness
$\mathbb{C}_\infty$. The branches may have any stiffnesses. In
particular, they may be anisotropic, or they may be built by
{func}`~fempy.materials.bulk` and {func}`~fempy.materials.shear` to
describe different volumetric and deviatoric relaxations, as in Taylor
et al.{footcite:p}`taylor1970`. For isotropic stiffnesses with a common
Poisson's ratio, the uniaxial relaxation modulus is the Prony series of
the moduli, $E(t) = E_\infty + \sum_i E_i \, \mathrm{e}^{-t / \tau_i}$.
Such series are fitted, for example, to the relaxation tests of asphalt.

The integral {eq}`ve-relaxation` requires the whole history of the
strain. However, the stresses of the branches turn it into a recursion
over the time steps. Each step then needs only the state of the previous
step, which has a fixed size. Let us assume that the strain is linear in
time within a step, i.e. $\dot{\boldsymbol{\varepsilon}} =
\Delta\boldsymbol{\varepsilon} / \Delta t$. Then Eq. {eq}`ve-prony` is
solved exactly by:

$$
\mathbf{h}_i = \mathrm{e}^{-\Delta t / \tau_i} \, \mathbf{h}_{i,n}
+ \frac{\tau_i}{\Delta t}
\left( 1 - \mathrm{e}^{-\Delta t / \tau_i} \right)
\mathbb{C}_i : \Delta\boldsymbol{\varepsilon}.
$$ (ve-exponential)

This is called the *exponential rule*. It is the recursion of Taylor et
al.{footcite:p}`taylor1970` at a constant temperature, where their
factor is exact. Thus the rule is exact for any length of the steps,
provided that the strain is piecewise linear in time. Moreover, it is
stable for any $\Delta t$, since $\mathrm{e}^{-\Delta t / \tau_i} < 1$.
The tangent of a step is given by:

$$
\frac{\partial \boldsymbol{\sigma}}{\partial \boldsymbol{\varepsilon}}
= \mathbb{C}_\infty + \sum_i \frac{\tau_i}{\Delta t}
\left( 1 - \mathrm{e}^{-\Delta t / \tau_i} \right) \mathbb{C}_i,
$$ (ve-tangent)

and it depends only on the length of the step. For steps much shorter
than the relaxation times it is equal to the instantaneous stiffness
$\mathbb{C}_0$, and for steps much longer it is equal to the long-term
stiffness $\mathbb{C}_\infty$ (see [](#the-time-step)). The symbols
correspond to the arguments and the state of the law as follows:

| symbol | fempy | |
|---|---|---|
| $\mathbb{C}_\infty$ | `C_inf` | the long-term stiffness |
| $\mathbb{C}_i$, $\tau_i$ | `branches` | the stiffnesses and the relaxation times of the branches, as pairs `(C_i, tau_i)` |
| $\Delta t$ | `dt` | the length of the time step, set by an analysis |
| $\boldsymbol{\varepsilon}_n$ | state `"strain_old"` | the strain of the last step |
| $\mathbf{h}_i$ | state `"branch_stress1"`, ... | the stresses of the branches |

## Burgers and Maxwell models

In {class}`~fempy.materials.Burgers`, a Maxwell element with the spring
$\mathbb{C}_M$ and the dashpot $\mathbb{D}_M$ is connected in series
with a Kelvin element with the spring $\mathbb{C}_K$ and the dashpot
$\mathbb{D}_K$. The strains of the elements add, which gives:

$$
\boldsymbol{\varepsilon} = \mathbb{C}_M^{-1} : \boldsymbol{\sigma}
+ \boldsymbol{\varepsilon}_v + \boldsymbol{\varepsilon}_K, \qquad
\dot{\boldsymbol{\varepsilon}}_v = \mathbb{D}_M^{-1} :
\boldsymbol{\sigma}, \qquad
\boldsymbol{\sigma} = \mathbb{C}_K : \boldsymbol{\varepsilon}_K
+ \mathbb{D}_K : \dot{\boldsymbol{\varepsilon}}_K,
$$ (ve-burgers)

where $\boldsymbol{\varepsilon}_v$ is the viscous strain of the Maxwell
dashpot and $\boldsymbol{\varepsilon}_K$ is the strain of the Kelvin
element. Here the viscosities do not have to be proportional to the
stiffnesses, so that the model has two independent times. In one
dimension, a stress $\sigma_0$ applied at $t = 0$ and then held gives
the strain $\varepsilon = J(t) \, \sigma_0$, with the creep
compliance{footcite:p}`findley1976`:

$$
J(t) = \frac{1}{E_M} + \frac{t}{\eta_M} + \frac{1}{E_K}
\left( 1 - \mathrm{e}^{-E_K t / \eta_K} \right),
$$ (ve-creep)

where $E_M$ and $E_K$ are the moduli of the springs, and $\eta_M$ and
$\eta_K$ are the viscosities of the dashpots. The three terms of the
compliance are the instantaneous elastic strain, the viscous flow at a
constant rate and the delayed elastic strain with the retardation time
$\eta_K / E_K$.

The law is integrated over the step by the backward Euler method:

$$
\boldsymbol{\varepsilon}_v = \boldsymbol{\varepsilon}_{v,n}
+ \Delta t \, \mathbb{D}_M^{-1} : \boldsymbol{\sigma}, \qquad
\boldsymbol{\sigma} = \mathbb{C}_K : \boldsymbol{\varepsilon}_K
+ \mathbb{D}_K : \frac{\boldsymbol{\varepsilon}_K
- \boldsymbol{\varepsilon}_{K,n}}{\Delta t}.
$$ (ve-burgers-euler)

The two strains are eliminated from the sum {eq}`ve-burgers`, which
gives the stress of the step:

$$
\boldsymbol{\sigma} = \mathbb{S}^{-1} : \left( \boldsymbol{\varepsilon}
- \boldsymbol{\varepsilon}_{v,n} - \mathbb{A}^{-1} :
\frac{\mathbb{D}_K}{\Delta t} : \boldsymbol{\varepsilon}_{K,n}
\right), \qquad
\mathbb{S} = \mathbb{C}_M^{-1} + \Delta t \, \mathbb{D}_M^{-1}
+ \mathbb{A}^{-1}, \qquad
\mathbb{A} = \mathbb{C}_K + \frac{\mathbb{D}_K}{\Delta t}.
$$ (ve-burgers-step)

The strains are then obtained from Eq. {eq}`ve-burgers-euler`, with
$\boldsymbol{\varepsilon}_K = \mathbb{A}^{-1} : (\boldsymbol{\sigma} +
\mathbb{D}_K : \boldsymbol{\varepsilon}_{K,n} / \Delta t)$. The
compliance of the step $\mathbb{S}$ depends only on the length of the
step, and its inverse is the tangent. The inverses are computed on the
symmetric tensors, as the inverses of $6 \times 6$ matrices with the
shear components scaled by $\sqrt{2}$ (Mandel's notation). For the
viscosity $\mathbb{D}_M$, the pseudo-inverse is used, so that a dashpot
that is singular for some strains does not flow in them. For example,
$\mathbb{D}_M = 2 \eta_s \, \mathbb{P}_{dev}$ (`shear(eta_s)`) gives the
deviatoric flow $\dot{\boldsymbol{\varepsilon}}_v = \operatorname{dev}
\boldsymbol{\sigma} / (2 \eta_s)$ at a constant volume. The backward
Euler method is of the first order. However, under a constant stress it
is exact for the viscous flow, since the rate of this flow is then
constant. Only the strain of the Kelvin element converges at the first
order to the exponential of Eq. {eq}`ve-creep`.

The elements are optional, and the model has three special cases.
Without the Maxwell dashpot, it is the *standard linear solid*, i.e. a
spring in series with a Kelvin element. Its creep tends to $1 / E_M + 1
/ E_K$ instead of growing without bound. Without the Kelvin dashpot, it
consists of two springs in series. Without the Kelvin element, it is the
Maxwell model {class}`~fempy.materials.Maxwell`, given by:

$$
\boldsymbol{\varepsilon} = \mathbb{C}^{-1} : \boldsymbol{\sigma}
+ \boldsymbol{\varepsilon}_v, \qquad
\dot{\boldsymbol{\varepsilon}}_v = \mathbb{D}^{-1} :
\boldsymbol{\sigma},
$$ (ve-maxwell)

with a viscosity of any form, e.g. `shear(eta_s)` for a viscous flow of
the deviator only. For a viscosity proportional to the stiffness,
$\mathbb{D} = \tau \, \mathbb{C}$, a step of the backward Euler method
gives:

$$
\boldsymbol{\sigma} = \frac{\boldsymbol{\sigma}_n + \mathbb{C} :
\Delta\boldsymbol{\varepsilon}}{1 + \Delta t / \tau}.
$$ (ve-maxwell-step)

The same model can also be written as `Viscoelastic(0 * C, [(C, tau)])`,
which is integrated exactly by the exponential rule
{eq}`ve-exponential`. The two rules agree to the first order in $\Delta
t / \tau$, but they differ for long steps. For example, a strain applied
over a step as long as $\tau$ gives the stress $\tfrac{1}{2} \,
\mathbb{C} : \boldsymbol{\varepsilon}$ by Eq. {eq}`ve-maxwell-step`, and
the exact stress $(1 - \mathrm{e}^{-1}) \, \mathbb{C} :
\boldsymbol{\varepsilon} \approx 0.632 \, \mathbb{C} :
\boldsymbol{\varepsilon}$ by Eq. {eq}`ve-exponential`. The symbols
correspond to the arguments and the state of the two laws as follows:

| symbol | fempy | |
|---|---|---|
| $\mathbb{C}_M$, $\mathbb{D}_M$ | `C_M`, `D_M` | the stiffness and the viscosity of the Maxwell element (`C`, `D` of {class}`~fempy.materials.Maxwell`) |
| $\mathbb{C}_K$, $\mathbb{D}_K$ | `C_K`, `D_K` | the stiffness and the viscosity of the Kelvin element |
| $\Delta t$ | `dt` | the length of the time step, set by an analysis |
| $\boldsymbol{\varepsilon}_v$ | state `"viscous_strain"` | the strain of the Maxwell dashpot |
| $\boldsymbol{\varepsilon}_K$ | state `"kelvin_strain"` | the strain of the Kelvin element (not in {class}`~fempy.materials.Maxwell`) |

## Kelvin-Voigt damping

{class}`~fempy.materials.KelvinVoigt` adds a dashpot with the viscosity
$\mathbb{D}$ in parallel to a solid law with the stress
$\boldsymbol{\sigma}_m$:

$$
\boldsymbol{\sigma} = \boldsymbol{\sigma}_m(\boldsymbol{\varepsilon})
+ \mathbb{D} : \dot{\boldsymbol{\varepsilon}}.
$$ (ve-kelvin)

The material may be any solid law, also one with internal variables,
e.g. a plastic one. A stiffness tensor given in its place stands for
{class}`~fempy.materials.Elastic`. The law has the state of its material
and, for a material without internal variables, also its linearity. The
stress of the law itself is the rate-independent stress of the material.
The stress of the dashpot, which is linear in the velocity, enters the
equations through its virtual work:

$$
\int_\Omega \operatorname{sym} \nabla \mathbf{v} : \mathbb{D} :
\operatorname{sym} \nabla \dot{\mathbf{u}} \, dV,
$$ (ve-damping)

where $\mathbf{v}$ is a test function. This means that the stress of the
dashpot enters through the damping matrix, i.e. the coefficient of
$\dot{\mathbf{u}}$ ({meth}`~fempy.model.Model.damping`), together with
the Rayleigh damping and the dashpots on the boundary. In dynamics, the
velocity is given by the time integration. A quasi-static model with
damping is integrated by {class}`~fempy.analysis.BDF`, by default of the
first order, with the velocity $(\mathbf{u} - \mathbf{u}_n) / \Delta t$.
An analysis gives the stress of the dashpots, $\mathbb{D} :
\dot{\boldsymbol{\varepsilon}}$, as the result `"viscous_stress"`, and
the strain rate as `"strain_rate"`. The result `"stress"` includes the
viscous stress. Nested wrappers add their viscosities.

Let us consider an elastic material with $\mathbb{D} = \tau \,
\mathbb{C}$. A stress held from $t = 0$ then gives the creep of the
Kelvin element {eq}`ve-elements`. BDF of the first order approximates
this creep by $\boldsymbol{\varepsilon}_n = (1 - (1 + \Delta t /
\tau)^{-n}) \, \mathbb{C}^{-1} : \boldsymbol{\sigma}_0$ after $n$ equal
steps. In dynamics, $\mathbb{D} = \beta_R \, \mathbb{C}$ gives the
damping matrix $\beta_R \mathbf{K}$, where $\mathbf{K}$ is the global
stiffness matrix. This is the stiffness-proportional Rayleigh damping
with the coefficient $\beta_R$. A mode with the angular frequency
$\omega$ is then damped with the ratio:

$$
\zeta = \frac{\beta_R \, \omega}{2}.
$$ (ve-rayleigh)

Thus a damping ratio $\zeta$ at the frequency $f$ is obtained with
$\beta_R = \zeta / (\pi f)$, while the higher modes are damped more
strongly. The symbols correspond to the arguments of the law as follows:

| symbol | fempy | |
|---|---|---|
| $\boldsymbol{\sigma}_m$ | `material` | the solid law, or a stiffness tensor for {class}`~fempy.materials.Elastic` |
| $\mathbb{D}$ | `D` | the viscosity of the dashpot |

## The time step

The laws {class}`~fempy.materials.Viscoelastic`,
{class}`~fempy.materials.Burgers` and {class}`~fempy.materials.Maxwell`
integrate their rates over the time step. Therefore they depend on its
length $\Delta t$, which is their argument `dt`. An analysis sets this
length at each step ({meth}`~fempy.model.Model.at_dt`). This is done
also in the laws wrapped by {class}`~fempy.materials.KelvinVoigt`,
{class}`~fempy.materials.Delayed` and {class}`~fempy.materials.Implex`,
and in the laws built by an {class}`~fempy.materials.of`. Thus steps of
different lengths are integrated, each with its own length. Outside an
analysis, `law.replace(dt=...)` gives the law for another step length.

At a given $\Delta t$, the stress of each of the three laws is affine in
the strain, at the state from the start of the step. Its tangent, given
by Eq. {eq}`ve-tangent` or by $\mathbb{S}^{-1}$ of Eq.
{eq}`ve-burgers-step`, depends neither on the strain nor on the state.
Therefore the laws are of the linearity "constant" (see
{mod}`fempy.linearity`), as is {class}`~fempy.materials.Elastic`. A
model of such laws is linear. This means that a step requires a single
linear solve, without Newton's iterations. Moreover, the stiffness
matrix is assembled once and reused as long as the length of the step
stays the same, while the state enters the right-hand side only. Like
any parameter of a law, the stiffnesses, the viscosities and the
relaxation times may be traced by JAX. Thus the derivatives of a
response with respect to them are obtained by automatic differentiation
through the steps.

## Related laws

The elastic law is a limit of the viscoelastic ones.
{class}`~fempy.materials.Viscoelastic` responds to slow loadings with
its long-term stiffness `C_inf`, and to fast loadings with the
instantaneous one. For the laws with internal variables, the rate
dependence is given instead by {class}`~fempy.materials.Delayed`. It
lets the internal variables of a plastic or damage law lag behind their
rate-independent values and relax to them within a time $\tau$. This
gives the viscoplasticity of Duvaut and Lions and the delay damage (see
[Regularizations in time](regularization.md)).

## Symbols

The symbols of this page, in addition to the [common
symbols](../notation.md#common-symbols), are as follows:

| symbol | meaning | fempy |
|---|---|---|
| $\mathbb{D}$ | viscosity of a dashpot | `D` of {class}`~fempy.materials.Maxwell` and {class}`~fempy.materials.KelvinVoigt` |
| $\dot{\boldsymbol{\varepsilon}}$ | strain rate | result `"strain_rate"` of an analysis |
| $\eta_b$, $\eta_s$ | bulk and shear viscosities | {func}`~fempy.materials.bulk`, {func}`~fempy.materials.shear` |
| $\tau$ | relaxation time, or retardation time of a Kelvin element, Eq. {eq}`ve-elements` | `tau` of {class}`~fempy.materials.Delayed` |
| $\boldsymbol{\varepsilon}_0$ | strain applied at $t = 0$ and then held | |
| $\boldsymbol{\sigma}_0$, $\sigma_0$ | stress applied at $t = 0$ and then held | |
| $\eta$ | viscosity of a dashpot in one dimension | |
| $\mathbb{C}_\infty$ | long-term stiffness | `C_inf` of {class}`~fempy.materials.Viscoelastic` |
| $\mathbb{C}_i$, $\tau_i$ | stiffness and relaxation time of the branch $i$ | `branches` of {class}`~fempy.materials.Viscoelastic`, as pairs `(C_i, tau_i)` |
| $\mathbb{D}_i$ | viscosity of the dashpot of the branch $i$, $\tau_i \, \mathbb{C}_i$ | |
| $\mathbf{h}_i$ | stress of the branch $i$ | state `"branch_stress1"`, ... of {class}`~fempy.materials.Viscoelastic` |
| $\boldsymbol{\varepsilon}_i^v$ | strain of the dashpot of the branch $i$ | |
| $\mathbb{G}$ | relaxation tensor, Eq. {eq}`ve-relaxation` | |
| $\mathbb{C}_0$ | instantaneous stiffness | |
| $E(t)$ | uniaxial relaxation modulus | |
| $E_\infty$, $E_i$ | Young's moduli of $\mathbb{C}_\infty$ and $\mathbb{C}_i$ | |
| $\boldsymbol{\varepsilon}_n$ | strain of the last step | state `"strain_old"` of {class}`~fempy.materials.Viscoelastic` |
| $\mathbb{C}_M$, $\mathbb{D}_M$ | stiffness and viscosity of the Maxwell element | `C_M`, `D_M` of {class}`~fempy.materials.Burgers`, `C`, `D` of {class}`~fempy.materials.Maxwell` |
| $\mathbb{C}_K$, $\mathbb{D}_K$ | stiffness and viscosity of the Kelvin element | `C_K`, `D_K` of {class}`~fempy.materials.Burgers` |
| $\boldsymbol{\varepsilon}_v$ | viscous strain of the Maxwell dashpot | state `"viscous_strain"` of {class}`~fempy.materials.Burgers` and {class}`~fempy.materials.Maxwell` |
| $\boldsymbol{\varepsilon}_K$ | strain of the Kelvin element | state `"kelvin_strain"` of {class}`~fempy.materials.Burgers` |
| $J(t)$ | creep compliance in one dimension, Eq. {eq}`ve-creep` | |
| $E_M$, $E_K$ | moduli of the Maxwell and Kelvin springs in one dimension | |
| $\eta_M$, $\eta_K$ | viscosities of the Maxwell and Kelvin dashpots in one dimension | |
| $\mathbb{S}$ | compliance of a step of the Burgers model, Eq. {eq}`ve-burgers-step` | |
| $\mathbb{A}$ | stiffness of the Kelvin element over a step, Eq. {eq}`ve-burgers-step` | |
| $\boldsymbol{\sigma}_m$ | stress of the material of a Kelvin-Voigt law | `material` of {class}`~fempy.materials.KelvinVoigt` |
| $\mathbf{v}$ | test function | |
| $\dot{\mathbf{u}}$ | velocity | `v` of {class}`~fempy.analysis.Analysis` |
| $\beta_R$ | coefficient of the stiffness-proportional Rayleigh damping | `rayleigh=(alpha, beta)` of {class}`~fempy.model.Model` |
| $\mathbf{K}$ | global stiffness matrix | {meth}`Model.system <fempy.model.Model.system>` |
| $\omega$ | angular frequency of a mode | |
| $\zeta$ | damping ratio of a mode, Eq. {eq}`ve-rayleigh` | |
| $f$ | frequency of a mode | |

## Verification

The laws are verified by the tests in `fempy/tests/test_materials.py`,
`fempy/tests/test_analysis.py`, `fempy/tests/test_model.py`,
`fempy/tests/test_coupling.py` and `fempy/tests/test_scan.py`. The
following problems are considered:

- A strain is applied over the first step and then held, with a
  deviatoric and a volumetric branch. The relaxation is compared with
  the closed form of Eq. {eq}`ve-relaxation`, which the exponential rule
  {eq}`ve-exponential` reproduces exactly. Its derivative with respect
  to a relaxation time is compared with finite differences.
- The same relaxation is computed over steps of different lengths, each
  with its own $\Delta t$, also for a law built by an
  {class}`~fempy.materials.of`.
- The stiffness matrix is assembled once per step length, and again when
  the length changes. The histories and the derivatives are the same as
  when the matrix is assembled at each step.
- The creep of {class}`~fempy.materials.Burgers` under a constant stress
  is compared with the recursions of the backward Euler method, over
  steps of different lengths. Its special cases, the Maxwell model and
  the standard linear solid, are also checked.
- {class}`~fempy.materials.Maxwell` is compared with the Burgers model
  without the Kelvin element. Its relaxation is shown to converge at the
  first order to the exponential of Eq. {eq}`ve-elements`, and the same
  model is integrated by the exponential rule.
- The creep of {class}`~fempy.materials.KelvinVoigt` under a constant
  stress is compared with the recursion of BDF of the first order.
  Moreover, the orders of convergence of BDF of the first and the second
  order are checked against the exact creep.
- The dashpot $\mathbb{D} = \beta_R \, \mathbb{C}$ is compared with the
  Rayleigh damping $\beta_R \mathbf{K}$ in dynamics.
- The results `"viscous_stress"` and `"strain_rate"` are checked,
  including their zero values in the element groups without a dashpot,
  and so are the nested wrappers.
- The compiled runs of viscoelastic and damped bars are compared with
  the steps computed one by one, together with their derivatives.

The laws are used in {doc}`/examples/fwd`, which simulates the falling
weight deflectometer test of a pavement. In this example, a viscoelastic
asphalt layer lies over layers with Kelvin-Voigt damping.

## References

```{footbibliography}
```
