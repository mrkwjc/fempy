# Time integration

The equations of the motion of a solid and those of a transient
diffusion contain the rates of the unknowns. After the discretization in
space, they form a system of ordinary differential equations in time,
which is integrated in steps. In fempy, the time integration is set by
the integrator of an {class}`~fempy.analysis.Analysis`. Static steps
ignore the rates. The backward differentiation formulas integrate the
problems of the first order, e.g. creep, consolidation or transient heat
conduction. Finally, Newmark's method and the generalized-alpha method
integrate the dynamics of solids. In what follows, the semi-discrete
system and the steps of an analysis are described first. Then the four
integrators are presented. Finally, the damping is discussed, including
the Rayleigh damping and the absorbing boundaries. The notation follows
[Notation and conventions](../notation.md), and the semi-discrete system
is derived in [Weak form and
discretization](discretization.md#residual-and-tangent).

## Semi-discrete system

Let $\mathbf{u}$ denote the vector of the degrees of freedom. The system
of Eq. {eq}`wf-semidiscrete`, completed by the content of the storage
laws described in [Diffusion and
storage](../laws/diffusion.md#capacity-and-storage), is given by:

$$
\mathbf{M} \, \ddot{\mathbf{u}} + \mathbf{C} \, \dot{\mathbf{u}} + \dot{\mathbf{m}}(\mathbf{u}) + \mathbf{f}_{int}(\mathbf{u}) = \mathbf{f}_{ext}(t),
\qquad
m_a = \int_\Omega m \, N_a \, dV,
$$ (ti-system)

where $\mathbf{M}$ is the mass matrix, $\mathbf{C}$ is the damping
matrix of Eq. {eq}`wf-damping`, and $\mathbf{m}$ is the vector of the
nodal contents of the storage laws, with the content $m$ per unit volume
and the shape functions $N_a$. The damping matrix also holds the
capacities of the linear diffusion laws, given by Eq. {eq}`df-capacity`.
The internal forces $\mathbf{f}_{int}$ depend on the state of the
materials as well, which is updated at the end of each step.

The integrators keep different terms of Eq. {eq}`ti-system`, as
summarized below:

| integrator | terms of Eq. {eq}`ti-system` | fempy |
|---|---|---|
| static | $\mathbf{f}_{int}$, $\mathbf{f}_{ext}$ | `Static()`, "static" |
| backward differentiation formulas | $\mathbf{C} \, \dot{\mathbf{u}}$, $\dot{\mathbf{m}}$, $\mathbf{f}_{int}$, $\mathbf{f}_{ext}$ | `BDF(order)`, "bdf1", "bdf2" |
| Newmark's method | $\mathbf{M} \, \ddot{\mathbf{u}}$, $\mathbf{C} \, \dot{\mathbf{u}}$, $\mathbf{f}_{int}$, $\mathbf{f}_{ext}$ | `Newmark(beta, gamma)`, "newmark" |
| generalized-alpha method | as Newmark's method | `GeneralizedAlpha(rho_inf)`, "generalized-alpha" |

The integrator is given to the analysis as an object or by its name,
e.g. `Analysis(model, integrator="bdf2")`. By default, it is chosen at
the first step: BDF of the first order for a model with damping or with
a storage law, and Static otherwise. Thus a heat conduction with the
capacity $\rho \, c_p$, where $\rho$ is the density and $c_p$ is the
specific heat, is transient by default, while the same model integrated
by Static gives the steady state. The dynamic integrators need the
density of the materials, and they are never chosen by default. On the
other hand, the storage laws are accepted by Static and BDF only, since
their problems are of the first order. In a coupled analysis, each
physics of the staggered scheme has its own integrator, while the fields
of a monolithic block share one, as described in [Coupled
fields](coupling.md#monolithic-scheme).

## Steps

A step advances the analysis from the time $t_n$ to $t_{n+1} = t_n +
\Delta t$. The integrator expresses the rates at $t_{n+1}$ by the
unknown $\mathbf{u}_{n+1}$ and by the values kept from the previous
steps. These expressions are affine in $\mathbf{u}_{n+1}$. Equation
{eq}`ti-system`, written at $t_{n+1}$ or at an intermediate time of the
step, then becomes a system of equations for $\mathbf{u}_{n+1}$:

$$
\mathbf{r}(\mathbf{u}_{n+1}) = \mathbf{0},
\qquad
\mathbf{K}_{step} = \frac{\partial \mathbf{r}}{\partial \mathbf{u}_{n+1}},
$$ (ti-step)

where $\mathbf{r}$ is the residual of the step. The system is solved by
Newton's method with the *step matrix* $\mathbf{K}_{step}$. The step
matrix is the tangent $\mathbf{K}$ of Eq. {eq}`wf-tangent` plus the
matrices $\mathbf{M}$ and $\mathbf{C}$ and the derivative of the
content, multiplied by the coefficients of the integrator, which are
given below for each of them. The internal forces
$\mathbf{f}_{int}(\mathbf{u}_{n+1})$ are evaluated from the state at
$t_n$, which the laws update over the step.

After the step, the analysis keeps the solution, its velocity
$\dot{\mathbf{u}}_{n+1}$ and its acceleration $\ddot{\mathbf{u}}_{n+1}$,
the state of the materials and the values which the integrator needs in
the next step, e.g. the solution at $t_n$ for the formula of the second
order. All of them are saved by {meth}`Analysis.save
<fempy.analysis.Analysis.save>`. An analysis loaded from the file thus
continues as if it had not stopped. A step which does not converge is
cut in half, and its parts are solved in turn. Therefore the formulas
given below use the lengths of the steps actually taken, which need not
be equal.

The mass and the damping matrices are assembled once, at the first step.
However, a density or a capacity which depends on the time or on other
fields gives matrices assembled again at each step. For a model whose
laws are linear with a constant tangent, e.g. the linear elasticity or
Fourier's law, the step matrix depends only on the length of the step.
The step matrix is then kept, together with its factorization, over the
steps of the same length, and a step takes one solve. Moreover, where
possible, a run of such steps of equal lengths is compiled as one loop,
whose results are those of the single steps up to round-off. The steps
of all the integrators are differentiable. Thus the derivatives of a
result with respect to the parameters of the model are obtained through
the whole history, including the values kept from step to step.

## Static steps

A static step solves the equilibrium at $t_{n+1}$:

$$
\mathbf{r}(\mathbf{u}_{n+1}) = \mathbf{f}_{int}(\mathbf{u}_{n+1}) - \mathbf{f}_{ext}(t_{n+1}),
\qquad
\mathbf{K}_{step} = \mathbf{K}.
$$ (ti-static)

The inertia, the damping and the content are ignored. The time is then a
load parameter, which the prescribed values and the loads follow through
their amplitudes. For example, a Kelvin-Voigt solid integrated by Static
responds at once with its elastic strain, and a diffusion reaches its
steady state in one step. The velocity is set to $(\mathbf{u}_{n+1} -
\mathbf{u}_n) / \Delta t$, which is used by the results that need it,
e.g. the strain rate. The acceleration is kept. At the prescribed
degrees of freedom, the residual {eq}`ti-static` gives the support
reactions.

## Backward differentiation formulas

The backward differentiation formulas approximate the rate at $t_{n+1}$
by the derivative of the polynomial which interpolates the solution at
the last steps{footcite:p}`hairer1993`. The formula of the first order
uses the line through $\mathbf{u}_n$ and $\mathbf{u}_{n+1}$, and it is
the backward Euler method. The formula of the second order uses the
parabola through $\mathbf{u}_{n-1}$, $\mathbf{u}_n$ and
$\mathbf{u}_{n+1}$. Both formulas are written as follows:

$$
\dot{\mathbf{u}}_{n+1} \approx \frac{1}{\Delta t} \left( \delta_0 \, \mathbf{u}_{n+1} + \delta_1 \, \mathbf{u}_n + \delta_2 \, \mathbf{u}_{n-1} \right),
$$ (ti-bdf)

with $\delta_0 = 1$, $\delta_1 = -1$ and $\delta_2 = 0$ for the first
order. For the second order, let $\Delta t' = t_n - t_{n-1}$ denote the
length of the previous step. The coefficients are then given by:

$$
\delta_0 = \frac{1 + 2 q}{1 + q}, \qquad
\delta_1 = -(1 + q), \qquad
\delta_2 = \frac{q^2}{1 + q}, \qquad
q = \frac{\Delta t}{\Delta t'},
$$ (ti-bdf2)

and the formula is exact for any quadratic function of time. For equal
steps, $q = 1$, and the well-known coefficients $3/2$, $-2$ and $1/2$
are obtained. The formula of variable steps thus holds for the steps of
any lengths, also after a cut. The first step has no previous one, and
it is taken by the formula of the first order. Its local error is of the
order $\Delta t^2$, as is the global error of the formula of the second
order. Therefore this start does not lower the order of the method.

The same formula gives the rate of the content of the storage laws,
$\dot{\mathbf{m}}_{n+1} \approx (\delta_0 \,
\mathbf{m}(\mathbf{u}_{n+1}) + \delta_1 \, \mathbf{m}_n + \delta_2 \,
\mathbf{m}_{n-1}) / \Delta t$. Here $\mathbf{m}_n$ and
$\mathbf{m}_{n-1}$ are the contents at the previous steps, which are
kept together with their states. The balance of the content is thus kept
exactly, as shown by Eq. {eq}`df-conservation` for the first order, and
a closed body keeps its content to round-off with both formulas. With
Eq. {eq}`ti-bdf`, the step solves:

$$
\begin{aligned}
\mathbf{r}(\mathbf{u}_{n+1}) &= \mathbf{C} \, \dot{\mathbf{u}}_{n+1} + \dot{\mathbf{m}}_{n+1} + \mathbf{f}_{int}(\mathbf{u}_{n+1}) - \mathbf{f}_{ext}(t_{n+1}), \\
\mathbf{K}_{step} &= \mathbf{K} + \frac{\delta_0}{\Delta t} \left( \mathbf{C} + \frac{\partial \mathbf{m}}{\partial \mathbf{u}} \right),
\end{aligned}
$$ (ti-bdf-step)

where the derivative of the content is obtained by automatic
differentiation. The velocity of the step is given by Eq. {eq}`ti-bdf`,
while the acceleration is kept.

For steps of equal lengths, both formulas are A-stable and, in addition,
L-stable{footcite:p}`hairer1996`. Thus they are stable for any length of
the step, also in stiff problems, e.g. on fine meshes, where the rates
of decay of the components of the solution differ by orders of
magnitude. Moreover, the fastest components are damped in one step. In
the trapezoidal rule, which is also A-stable, the amplification factor
of these components tends to $-1$ instead, so that they oscillate
without decay. For steps of variable lengths, the formula of the second
order requires a bound on their ratio. Let us consider a solution which
does not change, $\dot{\mathbf{u}} = \mathbf{0}$. Since $\delta_0 +
\delta_1 + \delta_2 = 0$, Eq. {eq}`ti-bdf` gives for a perturbation of
this solution:

$$
\mathbf{u}_{n+1} - \mathbf{u}_n = \frac{q^2}{1 + 2 q} \left( \mathbf{u}_n - \mathbf{u}_{n-1} \right).
$$ (ti-bdf-ratio)

The factor is less than one for $q < 1 + \sqrt{2} \approx 2.41$. The
perturbations, e.g. the errors of the round-off, then decay. The formula
is zero-stable if the ratios of the lengths of the successive steps stay
below a bound lower than $1 + \sqrt{2}${footcite:p}`hairer1993`. The
step cuts give ratios of at most 2, and {meth}`Analysis.advance
<fempy.analysis.Analysis.advance>` lengthens the steps by the factor 1.5
by default. The times given to {meth}`Analysis.run
<fempy.analysis.Analysis.run>` should satisfy this bound as well.

With the damping matrix of the Kelvin-Voigt dashpots or of the Rayleigh
damping, the BDF steps give the creep of a solid, as described in
[Viscoelasticity](../laws/viscoelasticity.md#kelvin-voigt-damping). With
the capacities and the storage laws, they give the transient diffusion.
The symbols of this section correspond to fempy as follows:

| symbol | fempy | |
|---|---|---|
| order 1, 2 | `BDF(1)`, `BDF(2)` | the order of the formula |
| $\dot{\mathbf{u}}_{n+1}$ | `an.v` | the velocity of the last step, Eq. {eq}`ti-bdf` |
| $\mathbf{C}$, $\mathbf{m}$ | `model.damping()`, a storage law | the damping matrix and the content |

## Newmark's method

Newmark's method{footcite:p}`newmark1959` updates the displacement and
the velocity over a step by the following formulas:

$$
\begin{aligned}
\mathbf{u}_{n+1} &= \mathbf{u}_n + \Delta t \, \dot{\mathbf{u}}_n + \Delta t^2 \left[ \left( \tfrac{1}{2} - \beta \right) \ddot{\mathbf{u}}_n + \beta \, \ddot{\mathbf{u}}_{n+1} \right], \\
\dot{\mathbf{u}}_{n+1} &= \dot{\mathbf{u}}_n + \Delta t \left[ (1 - \gamma) \, \ddot{\mathbf{u}}_n + \gamma \, \ddot{\mathbf{u}}_{n+1} \right],
\end{aligned}
$$ (ti-newmark)

with the parameters $\beta$ and $\gamma$. The first formula is solved
for the acceleration:

$$
\ddot{\mathbf{u}}_{n+1} = \frac{\mathbf{u}_{n+1} - \mathbf{u}_n - \Delta t \, \dot{\mathbf{u}}_n}{\beta \, \Delta t^2} - \frac{1 - 2 \beta}{2 \beta} \, \ddot{\mathbf{u}}_n,
$$ (ti-newmark-acc)

and the velocity then follows from the second one. Both rates are thus
affine in $\mathbf{u}_{n+1}$, with the derivatives $1 / (\beta \, \Delta
t^2)$ and $\gamma / (\beta \, \Delta t)$. The step solves Eq.
{eq}`ti-system` at $t_{n+1}$:

$$
\begin{aligned}
\mathbf{r}(\mathbf{u}_{n+1}) &= \mathbf{M} \, \ddot{\mathbf{u}}_{n+1} + \mathbf{C} \, \dot{\mathbf{u}}_{n+1} + \mathbf{f}_{int}(\mathbf{u}_{n+1}) - \mathbf{f}_{ext}(t_{n+1}), \\
\mathbf{K}_{step} &= \mathbf{K} + \frac{\gamma}{\beta \, \Delta t} \, \mathbf{C} + \frac{1}{\beta \, \Delta t^2} \, \mathbf{M}.
\end{aligned}
$$ (ti-newmark-step)

At the prescribed degrees of freedom, the values at $t_{n+1}$ are given
by the constraints, and the rates follow from Eqs. {eq}`ti-newmark` and
{eq}`ti-newmark-acc`.

The default parameters, $\beta = 1/4$ and $\gamma = 1/2$, give the
*average acceleration method*, in which the acceleration over the step
is the mean of $\ddot{\mathbf{u}}_n$ and $\ddot{\mathbf{u}}_{n+1}$. This
method is of the second order. In linear problems, it is stable for any
length of the step, and it has no numerical
damping{footcite:p}`hughes2000`. In particular, it conserves the energy
of an undamped linear system. Its only error is the elongation of the
periods. For a mode of the angular frequency $\omega$, the relative
elongation is about $(\omega \, \Delta t)^2 / 12$. It is exactly 3.2%
for 10 steps per period and 0.8% for 20. On the other hand, the highest
modes of a mesh are poorly resolved, and they are not damped either. A
numerical damping is obtained for $\gamma > 1/2$, e.g. with $\beta =
(\gamma + 1/2)^2 / 4$. However, the damping ratio of the low modes is
then about $(\gamma - 1/2) \, \omega \, \Delta t / 2$, and the method is
only of the first order. This drawback is removed by the
generalized-alpha method described below.

The first dynamic step needs the acceleration at the start. It is
obtained from Eq. {eq}`ti-system` at $t_0$:

$$
\mathbf{M} \, \ddot{\mathbf{u}}_0 = \mathbf{f}_{ext}(t_0) - \mathbf{f}_{int}(\mathbf{u}_0) - \mathbf{C} \, \dot{\mathbf{u}}_0,
$$ (ti-initial)

which is solved at the free degrees of freedom, while the acceleration
at the fixed and the prescribed ones is zero. For example, a body
released from a deflected position starts with the acceleration of its
internal forces. If the right-hand side is zero, the acceleration of the
analysis is kept, which is zero by default. The dynamic integrators need
the mass matrix, i.e. the density `rho` of the materials. The storage
laws are refused, since their problems are of the first order.

## Generalized-alpha method

The generalized-alpha method of Chung and Hulbert{footcite:p}`chung1993`
uses the updates {eq}`ti-newmark`, but it writes Eq. {eq}`ti-system` at
intermediate times of the step. The inertia is taken at
$t_{n+1-\alpha_m}$, and the other forces at $t_{n+1-\alpha_f}$. In
fempy, the forces at these times are the weighted means of those at the
ends of the step. The step thus solves:

$$
\begin{aligned}
\mathbf{r}(\mathbf{u}_{n+1}) = {} & (1 - \alpha_m) \, \mathbf{M} \, \ddot{\mathbf{u}}_{n+1} + \alpha_m \, \mathbf{M} \, \ddot{\mathbf{u}}_n
+ (1 - \alpha_f) \left[ \mathbf{C} \, \dot{\mathbf{u}}_{n+1} + \mathbf{f}_{int}(\mathbf{u}_{n+1}) \right] \\
& + \alpha_f \left[ \mathbf{C} \, \dot{\mathbf{u}}_n + \mathbf{f}_{int,n} \right]
- (1 - \alpha_f) \, \mathbf{f}_{ext}(t_{n+1}) - \alpha_f \, \mathbf{f}_{ext}(t_n),
\end{aligned}
$$ (ti-alpha)

where $\mathbf{f}_{int,n}$ denotes the internal forces at the end of the
previous step, which are kept. The step matrix is given by:

$$
\mathbf{K}_{step} = (1 - \alpha_f) \left( \mathbf{K} + \frac{\gamma}{\beta \, \Delta t} \, \mathbf{C} \right) + \frac{1 - \alpha_m}{\beta \, \Delta t^2} \, \mathbf{M}.
$$ (ti-alpha-step)

In nonlinear problems, the internal forces at the intermediate time may
also be taken at the intermediate displacement $(1 - \alpha_f) \,
\mathbf{u}_{n+1} + \alpha_f \, \mathbf{u}_n$. The weighted means are
used instead, since the laws are then evaluated at the ends of the steps
only. The state of the materials is updated at the end of the step from
$\mathbf{u}_{n+1}$, as in the other integrators. After the step, the
internal and the damping forces at $t_{n+1}$ are evaluated once more,
and they enter the weighted means of the next step. In linear problems,
both forms are identical. The acceleration at the start is given by Eq.
{eq}`ti-initial`, as in Newmark's method.

All four parameters follow from one, the spectral radius $\rho_\infty$
at infinite frequency, $0 \le \rho_\infty \le 1$:

$$
\begin{aligned}
\alpha_m &= \frac{2 \rho_\infty - 1}{\rho_\infty + 1}, &
\alpha_f &= \frac{\rho_\infty}{\rho_\infty + 1}, \\
\gamma &= \frac{1}{2} - \alpha_m + \alpha_f, &
\beta &= \frac{1}{4} \left( 1 - \alpha_m + \alpha_f \right)^2.
\end{aligned}
$$ (ti-alpha-params)

With these parameters, the method is of the second order and, in linear
problems, stable for any length of the step. The amplification of a mode
tends to $\rho_\infty$ as $\omega \, \Delta t \to \infty$. In this way,
the highest modes, which the mesh resolves poorly, are damped, while the
damping of the low modes is minimized for a given
$\rho_\infty${footcite:p}`chung1993`. The parameters and the properties
of the method for several values of $\rho_\infty$ are given below. The
damping ratio $\bar{\zeta}$ and the elongation of the period are those
of a mode with 10 steps per period, and $\rho_{10}$ is the spectral
radius at $\omega \, \Delta t = 10$:

| $\rho_\infty$ | $\alpha_m$ | $\alpha_f$ | $\gamma$ | $\beta$ | $\bar{\zeta}$ | period | $\rho_{10}$ |
|---|---|---|---|---|---|---|---|
| 1 | 1/2 | 1/2 | 1/2 | 1/4 | 0 | +3.2% | 1 |
| 0.8 | 1/3 | 4/9 | 11/18 | 25/81 | $1.6 \cdot 10^{-4}$ | +3.4% | 0.930 |
| 0.5 | 0 | 1/3 | 5/6 | 4/9 | $3.8 \cdot 10^{-3}$ | +4.7% | 0.683 |
| 0 | $-1$ | 0 | 3/2 | 1 | $5.5 \cdot 10^{-2}$ | +12.3% | 0.243 |

For $\rho_\infty = 1$, Eq. {eq}`ti-alpha` is the mean of Eq.
{eq}`ti-system` at both ends of the step. Since the analysis starts in
equilibrium by Eq. {eq}`ti-initial`, the method then gives the results
of the average acceleration method. For $\rho_\infty = 1/2$, $\alpha_m =
0$, and the method is that of Hilber, Hughes and
Taylor{footcite:p}`hilber1977` with their parameter equal to
$-\alpha_f = -1/3$. For $\rho_\infty = 0$, the spectral radius tends to
zero, and a mode of infinite frequency vanishes after three steps. Its
displacement is zero after the first step. After a displacement from its
equilibrium, however, it returns at minus half its initial value in the
second step. For instance, the tip of a stiff bar under a sudden load
reaches 1.0, 1.5 and 1.0 times its static displacement in the first
three steps. The default value, $\rho_\infty = 0.8$, damps the high
modes noticeably, while a mode with 10 steps per period is damped by
$\bar{\zeta} = 1.6 \cdot 10^{-4}$ only. The symbols of the two dynamic
methods correspond to fempy as follows:

| symbol | fempy | |
|---|---|---|
| $\beta$, $\gamma$ | `Newmark(beta, gamma)` | the parameters of Newmark's method |
| $\rho_\infty$ | `GeneralizedAlpha(rho_inf)` | the spectral radius at infinite frequency |
| $\alpha_m$, $\alpha_f$ | `ig.am`, `ig.af` | the weights of Eq. {eq}`ti-alpha` of an integrator `ig` |
| $\dot{\mathbf{u}}$, $\ddot{\mathbf{u}}$ | `an.v`, `an.a` | the velocity and the acceleration of an analysis |
| $\mathbf{M}$, $\mathbf{C}$ | `an.matrices()` | the mass and the damping matrices |

## Damping

The damping matrix of a solid is the sum of the Rayleigh damping, the
Kelvin-Voigt dashpots of the materials and the dashpots on the boundary,
as given by Eq. {eq}`wf-damping`. It acts in the dynamic steps, as well
as in the BDF steps, where it gives creep. The numerical damping of the
generalized-alpha method is not a part of the model. It depends on the
length of the step, and it acts only on the modes with $\omega \, \Delta
t \gtrsim 1$, i.e. on those which the steps resolve poorly. A physical
damping of the model is therefore given by the damping matrix.

The Rayleigh damping is given by the matrix $\alpha_R \, \mathbf{M} +
\beta_R \, \mathbf{K}_0$, where $\mathbf{K}_0$ is the tangent at
$\mathbf{u} = \mathbf{0}$ in the initial state. Its coefficients
$\alpha_R$ and $\beta_R$ are usually chosen by the damping ratios of the
modes. Let $\boldsymbol{\phi}_i$ denote the modes of the free vibration,
$\mathbf{K}_0 \, \boldsymbol{\phi}_i = \omega_i^2 \, \mathbf{M} \,
\boldsymbol{\phi}_i$, normalized by $\boldsymbol{\phi}_i^T \mathbf{M} \,
\boldsymbol{\phi}_i = 1$. They are orthogonal with respect to both
$\mathbf{M}$ and $\mathbf{K}_0$, and thus also with respect to the
Rayleigh damping matrix. Each mode then vibrates as a system of one
degree of freedom, with $\boldsymbol{\phi}_i^T \mathbf{C} \,
\boldsymbol{\phi}_i = \alpha_R + \beta_R \, \omega_i^2 = 2 \, \zeta_i \,
\omega_i$. The damping ratio of the mode is therefore given
by{footcite:p}`hughes2000`:

$$
\zeta(\omega) = \frac{\alpha_R}{2 \, \omega} + \frac{\beta_R \, \omega}{2}.
$$ (ti-rayleigh)

The term of the mass damps the low frequencies. It also resists a motion
of the body as a rigid one, since it acts on the absolute velocity. The
term of the stiffness damps the high frequencies, in proportion to
$\omega$. A ratio $\zeta$ given at two frequencies, $\omega_1 <
\omega_2$, is obtained with the following coefficients:

$$
\alpha_R = \frac{2 \, \zeta \, \omega_1 \, \omega_2}{\omega_1 + \omega_2}, \qquad
\beta_R = \frac{2 \, \zeta}{\omega_1 + \omega_2}.
$$ (ti-rayleigh-fit)

Between these frequencies, the ratio is lower than $\zeta$, with the
minimum $2 \, \zeta \sqrt{\omega_1 \omega_2} / (\omega_1 + \omega_2)$ at
$\omega = \sqrt{\omega_1 \omega_2}$. Outside of them, it is higher. For
example, $\zeta = 5\%$ at $\omega_1 = 2$ and $\omega_2 = 20$ gives the
minimum of 2.9% at $\omega = 6.3$, and 9.3% at $\omega = 1$ and at
$\omega = 40$. The matrix $\mathbf{K}_0$ of a plastic solid, for
instance, is its elastic stiffness. The damping matrix is thus constant,
and it does not follow the tangent when the material yields or softens.

The Kelvin-Voigt dashpots give a damping of the stiffness type for each
material separately. For an elastic material with the viscosity
$\mathbb{D} = \beta_R \, \mathbb{C}$, the dashpot gives the matrix
$\beta_R \, \mathbf{K}$, i.e. the stiffness term of the Rayleigh
damping, with the ratios of Eq. {eq}`ve-rayleigh`. Thus the parts of a
model may be damped differently, e.g. the soil and a structure on it.

Finally, the dashpots on the boundary truncate an unbounded medium, e.g.
the ground under a dynamic load. A wave which reaches the boundary of
the mesh should leave the domain, rather than be reflected into it. The
absorbing boundary of Lysmer and Kuhlemeyer{footcite:p}`lysmer1969` uses
the dashpots with the coefficients:

$$
c_n = \rho \, v_p, \qquad c_t = \rho \, v_s, \qquad
v_p = \sqrt{\frac{\lambda + 2 \mu}{\rho}}, \qquad
v_s = \sqrt{\frac{\mu}{\rho}},
$$ (ti-absorbing)

where $v_p$ and $v_s$ are the velocities of the pressure and the shear
waves, and $\lambda$ and $\mu$ are the Lamé constants of the medium. Let
us consider a pressure wave of the profile $g$ which leaves the domain
along the normal, $\mathbf{u} = g(\mathbf{x} \cdot \mathbf{n} - v_p \,
t) \, \mathbf{n}$. Its traction is $\boldsymbol{\sigma} \, \mathbf{n} =
(\lambda + 2 \mu) \, g' \, \mathbf{n}$ and its velocity is
$\dot{\mathbf{u}} = -v_p \, g' \, \mathbf{n}$. Hence
$\boldsymbol{\sigma} \, \mathbf{n} = -\rho \, v_p \, \dot{\mathbf{u}}$,
which is the traction of the normal dashpot. The same holds for a shear
wave with $c_t$. Therefore the plane waves at the normal incidence pass
through the boundary without reflection. The waves at an oblique
incidence and the surface waves are partly reflected. The coefficients
of {func}`~fempy.model.absorbing` are differentiable with respect to the
moduli and the density. The symbols of this section correspond to fempy
as follows:

| symbol | fempy | |
|---|---|---|
| $\alpha_R$, $\beta_R$ | `Model(..., rayleigh=(alpha, beta))` | the coefficients of the Rayleigh damping |
| $\mathbb{D}$ | `KelvinVoigt(material, D)` | the viscosity of a Kelvin-Voigt dashpot |
| $c_n$, $c_t$ | `Dashpot(where, normal, tangential)` | the dashpots on a boundary |
| Eq. {eq}`ti-absorbing` | `absorbing(where, E, nu, rho)` | the absorbing boundary |

## Symbols

The symbols of this page, in addition to the [common
symbols](../notation.md#common-symbols), are as follows:

| symbol | meaning | fempy |
|---|---|---|
| $\mathbf{u}$ | vector of the degrees of freedom | `u` of {class}`~fempy.analysis.Analysis` |
| $\mathbf{M}$ | mass matrix | {meth}`Model.mass <fempy.model.Model.mass>` |
| $\dot{\mathbf{u}}$, $\ddot{\mathbf{u}}$ | velocity and acceleration | `v`, `a` of {class}`~fempy.analysis.Analysis` |
| $\mathbf{C}$ | damping matrix, Eq. {eq}`wf-damping` | {meth}`Model.damping <fempy.model.Model.damping>` |
| $\mathbf{m}$, $m_a$ | vector of the nodal contents of the storage laws, and its entry at the node $a$ | {func}`~fempy.materials.storage` |
| $\mathbf{f}_{int}$, $\mathbf{f}_{ext}$ | internal and external forces | {func}`~fempy.materials.residual`, {meth}`Model.external <fempy.model.Model.external>` |
| $m$ | content per unit volume | `content` of {class}`~fempy.materials.Diffusive` |
| $N_a$ | shape function of the node $a$ | |
| $\rho$, $c_p$ | density, specific heat | `rho`, `c` of {class}`~fempy.materials.Material` |
| $\mathbf{r}$ | residual of a step, Eq. {eq}`ti-step` | |
| $\mathbf{K}_{step}$ | step matrix, Eq. {eq}`ti-step` | |
| $\mathbf{K}$ | tangent, Eq. {eq}`wf-tangent` | {meth}`Model.system <fempy.model.Model.system>` |
| $\delta_0$, $\delta_1$, $\delta_2$ | coefficients of the backward differentiation formulas, Eq. {eq}`ti-bdf` | |
| $\Delta t'$ | length of the previous step | |
| $q$ | ratio of the lengths of the last two steps, Eq. {eq}`ti-bdf2` | |
| $\beta$, $\gamma$ | parameters of Newmark's method, Eq. {eq}`ti-newmark` | `beta`, `gamma` of {class}`~fempy.analysis.Newmark` |
| $\omega$ | angular frequency of a mode | |
| $\alpha_m$, $\alpha_f$ | weights of the generalized-alpha method, Eq. {eq}`ti-alpha` | `am`, `af` of {class}`~fempy.analysis.GeneralizedAlpha` |
| $\rho_\infty$ | spectral radius at infinite frequency | `rho_inf` of {class}`~fempy.analysis.GeneralizedAlpha` |
| $\bar{\zeta}$ | numerical damping ratio of a mode | |
| $\rho_{10}$ | spectral radius at $\omega \, \Delta t = 10$ | |
| $\alpha_R$, $\beta_R$ | coefficients of the Rayleigh damping | `rayleigh=(alpha, beta)` of {class}`~fempy.model.Model` |
| $\mathbf{K}_0$ | tangent at $\mathbf{u} = \mathbf{0}$ in the initial state | |
| $\boldsymbol{\phi}_i$, $\omega_i$ | mode of the free vibration and its angular frequency | |
| $\zeta_i$, $\zeta$ | damping ratio of a mode, Eq. {eq}`ti-rayleigh` | |
| $\omega_1$, $\omega_2$ | frequencies at which a damping ratio is given, Eq. {eq}`ti-rayleigh-fit` | |
| $\mathbb{D}$ | viscosity of a Kelvin-Voigt dashpot | `D` of {class}`~fempy.materials.KelvinVoigt` |
| $c_n$, $c_t$ | coefficients of the normal and the tangential dashpots on a boundary | `normal`, `tangential` of {class}`~fempy.model.Dashpot` |
| $v_p$, $v_s$ | velocities of the pressure and the shear waves | |
| $g$ | profile of a plane wave | |
| $\tau$ | retardation time of a Kelvin-Voigt solid | |
| $L$ | length of a bar | |

## Verification

The integrators are verified by the tests in
`fempy/tests/test_analysis.py`, `fempy/tests/test_storage.py`,
`fempy/tests/test_physics.py` and `fempy/tests/test_restart.py`. The
following problems are considered:

- The creep of a Kelvin-Voigt solid with the retardation time $\tau$
  under a constant stress, $\varepsilon = (1 - \mathrm{e}^{-t / \tau})
  \, \sigma / E$, is integrated by BDF in 10 to 80 steps. When the step
  is halved, the error at $t = 1$ falls by the factor 2 for the first
  order and by 4.2 and 4.05 for the second, after 5.1 at the coarsest
  steps, where the first step of the first order still counts. In steps
  of varying lengths, as after cuts, the second order is about five
  times more accurate than the first, and it stays of the second order.
  The strain of the backward Euler method after $n$ equal steps, $(1 -
  (1 + \Delta t / \tau)^{-n}) \, \sigma / E$, is obtained within
  $10^{-10}$.
- The default integrator of a damped model is BDF of the first order,
  and that of a capacity or a storage law as well. Static gives the
  elastic strain of the Kelvin-Voigt solid at once and the steady state
  of a freezing soil. The dynamic integrators refuse a model without the
  density.
- A bar of the length $L$ with $\nu = 0$, fixed at one end and loaded
  suddenly at the other, is integrated by Newmark's method. The free end
  reaches twice the static displacement at $t = 2 L / v_p$, when the
  wave has run there and back, and its mean over the period $4 L / v_p$
  is the static displacement.
- The average acceleration method conserves the energy of the bar, i.e.
  the kinetic and the strain energy less the work of the load, to
  $10^{-10}$ of the kinetic energy. The generalized-alpha method with
  $\rho_\infty = 0.5$ loses energy at every step, and it never gains
  any.
- A bar released from its static deflection vibrates with the Rayleigh
  damping $\mathbf{C} = \alpha_R \, \mathbf{M}$. Its energy decays as
  $\mathrm{e}^{-\alpha_R t}$, within 3%, since each mode has $\zeta \,
  \omega = \alpha_R / 2$ by Eq. {eq}`ti-rayleigh`. The initial
  acceleration is obtained from the internal forces by Eq.
  {eq}`ti-initial`.
- A Kelvin-Voigt dashpot $\mathbb{D} = \beta_R \, \mathbb{C}$ gives the
  same dynamic response as the Rayleigh damping $\beta_R \, \mathbf{K}$,
  within $10^{-10}$.
- A pulse runs along a bar into an absorbing end. Less than 0.5% of its
  energy remains in the bar, which is due to the dispersion of the mesh,
  while a fixed end keeps the energy.
- A linear dynamic analysis keeps one step matrix and one factorization
  over steps of equal lengths, also with the Rayleigh damping. Its
  results agree with those of the step matrix assembled at each step
  within $10^{-12}$.
- An analysis of BDF of the second order with a storage law and one of
  Newmark's method are saved after some steps and loaded again. They
  continue as the runs without the interruption.
- The derivatives of the displacement history of an axisymmetric body
  under a load pulse, integrated by Newmark's method with Kelvin-Voigt
  dashpots, and by the generalized-alpha method with the Rayleigh
  damping and absorbing boundaries, are compared with central
  differences. The derivatives with respect to the modulus, also through
  the coefficients of the absorbing boundaries, and to the coefficients
  of the Rayleigh damping agree within $10^{-5}$.

The orders of BDF are also checked by the decay of a sine mode of the
temperature in a slab, and the content of a closed body is kept to
round-off by both orders, as described in [Diffusion and
storage](../laws/diffusion.md#verification). In addition, the examples
of the generalized-alpha method and BDF in the API reference are run as
tests: the step load on a bar, whose end swings to about twice its
static displacement, and the creep of a Kelvin-Voigt solid by both
orders.

## References

```{footbibliography}
```
