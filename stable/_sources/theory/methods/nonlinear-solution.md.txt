# Nonlinear solution

Each step of an analysis leads to a system of nonlinear equations for
the unknowns at the end of the step, as shown in [Time
integration](time-integration.md#steps). In fempy, this system is solved
by Newton's method with the consistent tangent. Near the solution, the
method converges quadratically. Far from it, however, the method needs
safeguards. Moreover, its test of convergence must hold for any units
and any length of the step. On the other hand, many models need no
iterations at all, since their steps are linear. In what follows,
Newton's method is described first, together with its test of
convergence and its safeguards. Then the three ways of solving a step
are presented, from a stiffness matrix assembled once to the full
iterations. Next, the steps of an analysis are discussed, i.e. the cuts
of the steps which do not converge and the steps of adaptive length.
Finally, the detection of the collapse of a structure is described. The
notation follows [Notation and conventions](../notation.md).

## Newton's method

Let $\mathbf{r}(\mathbf{u}) = \mathbf{0}$ denote the system of a step,
with the tangent $\mathbf{K} = \partial \mathbf{r} / \partial
\mathbf{u}$. In a static step, $\mathbf{r} =
\mathbf{f}_{int}(\mathbf{u}) - \mathbf{f}_{ext}$, and $\mathbf{K}$ is
the tangent of Eq. {eq}`wf-tangent`. In the other steps, $\mathbf{r}$ is
the residual of Eq. {eq}`ti-step`, and $\mathbf{K}$ is the step matrix.
The degrees of freedom are divided into the free ones, denoted by the
index $f$, and the prescribed ones, denoted by $p$. Starting from
$\mathbf{u}^0$, Newton's method repeats the following iteration:

$$
\mathbf{K}_{ff}(\mathbf{u}^k) \, \Delta\mathbf{u}_f = -\mathbf{r}_f(\mathbf{u}^k),
\qquad
\mathbf{u}^{k+1} = \mathbf{u}^k + \alpha_k \, \Delta\mathbf{u},
$$ (ns-newton)

where $k = 0, 1, \dots$ counts the iterations and $\Delta\mathbf{u}_p =
\mathbf{0}$. The factor $\alpha_k$ is equal to 1, unless the step is
shortened by one of the safeguards described below. In an analysis, the
start $\mathbf{u}^0$ is the solution of the last step. The rows of
$\mathbf{r}$ at the prescribed degrees of freedom are left out of the
solve, and at the solution of a static step they hold the reactions.

The prescribed values, however, change in the step, from those of the
start to the new values $\bar{\mathbf{u}}_p$. If they were simply set in
the start, their whole change would be concentrated in the elements next
to the prescribed nodes. Therefore the first iteration is a linear step
which brings the change in:

$$
\begin{aligned}
\mathbf{K}_{ff}(\mathbf{u}^0) \, \Delta\mathbf{u}_f &= -\mathbf{r}_f(\mathbf{u}^0) - \mathbf{K}_{fp}(\mathbf{u}^0) \, (\bar{\mathbf{u}}_p - \mathbf{u}^0_p), \\
\mathbf{u}^1_f &= \mathbf{u}^0_f + \Delta\mathbf{u}_f, \qquad \mathbf{u}^1_p = \bar{\mathbf{u}}_p.
\end{aligned}
$$ (ns-lift)

The change of the prescribed values is thus spread over the body by the
tangent at the start. The iterations of a step, as reported by an
analysis in its attribute `iterations`, count the linear solves,
including that of Eq. {eq}`ns-lift`. A linear problem is thus solved by
a single solve. The solve of Eq. {eq}`ns-lift` is not counted against
the limit of the iterations, so that a step with a lift may take one
solve more than `maxiter`.

The tangent of a law is the derivative of its stress, obtained by
automatic differentiation (see [Residual and
tangent](discretization.md#residual-and-tangent)). It is therefore the
consistent tangent, and the iterations converge quadratically near the
solution{footcite:p}`simo1985`. As an example, let us consider a bar of
a hardening Mises material with a neck at its middle, in plane strain.
The bar is pulled in one step from the strain 0.001 to 0.002, and it
yields in this step. The norms of the residual, relative to the force
scale of the solution defined below, are as follows:

| $k$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| $\lVert \mathbf{r}_f^k \rVert / \lVert \mathbf{a}_f \rVert$ | $9.9 \cdot 10^{-2}$ | $7.8 \cdot 10^{-2}$ | $1.5 \cdot 10^{-2}$ | $1.3 \cdot 10^{-3}$ | $9.0 \cdot 10^{-6}$ | $2.3 \cdot 10^{-10}$ | $3.2 \cdot 10^{-15}$ |

The ratio $\lVert \mathbf{r}_f^{k+1} \rVert / \lVert \mathbf{r}_f^k
\rVert^2$ of these relative norms stays between 2 and 8, until the
round-off is reached. Thus the number of correct digits roughly doubles
in each iteration. The test of convergence with the default tolerance
$10^{-10}$, given below, is met at $k = 7$.

### Test of convergence

The test of convergence compares the residual with the forces which it
balances. For this purpose, the terms of the residual of Eq.
{eq}`wf-residual` are summed in their absolute values, which gives the
*force scale*:

$$
a_{bi} = \sum_g dv_g \sum_\alpha |\varphi_{b\alpha}| \, |S_{i\alpha}| + |f_{ext,bi}|,
\qquad
\bar{\mathbf{a}}^k = \max\big(\bar{\mathbf{a}}^{k-1}, \, \mathbf{a}(\mathbf{u}^k)\big),
$$ (ns-scale)

where the maximum is taken for each degree of freedom over the
iterations. The boundary terms, e.g. the convection or the springs, add
their terms in the same way. Thus the force scale measures the forces
exerted on a node by the stresses of its elements, even where these
forces cancel, as they do at the equilibrium. The iterations converge
when:

$$
\lVert \mathbf{r}_f \rVert \le \text{tol} \, \lVert \bar{\mathbf{a}}_f \rVert,
$$ (ns-test)

where the tolerance `tol` is $10^{-10}$ by default. The test is
independent of the units, since both sides scale alike. It is also
independent of the length of the step, since the force scale follows the
whole stress and not its increment. By contrast, the classical test
$\lVert \mathbf{r}_f \rVert \le \text{tol} \, \max(1, \lVert
\mathbf{r}_f^0 \rVert)$, relative to the residual at the start, becomes
an absolute one for small forces. For example, the nonlinear conduction
in a bar with the conductivity $10^{-8}$ stops after three solves by
this test, with an error of $10^{-3}$ of the temperatures, while the
test of Eq. {eq}`ns-test` gives the same solution as for the
conductivity 1. The classical test is used only for the systems given to
{func}`~fempy.solvers.newton` directly, which return no force scale.

Where all the terms vanish, the force scale vanishes too, e.g. in a
steady state without a flow. The residual is then bounded by the
round-off of $\mathbf{K} \, \mathbf{u}$, and the test also accepts:

$$
\lVert \mathbf{r}_f \rVert \le \lVert \boldsymbol{\tau}_f \rVert,
\qquad
\tau_i = \min\big(100 \, \epsilon \, (|\mathbf{K}| \, |\mathbf{u}|)_i, \; \tau_i^0\big),
$$ (ns-floor)

where $\epsilon$ is the machine epsilon, $|\mathbf{K}|$ and
$|\mathbf{u}|$ hold the absolute values of the entries, and $\tau_i^0$
is the value of the first term at the first iterate which is tested. The
cap $\tau_i^0$ matters at a limit load. There the tangent becomes
singular, and the iterates may grow to $|\mathbf{u}| \sim 10^{12}$. A
floor which grew with them would accept them as a solution.

The norm of Eq. {eq}`ns-test` is dominated by the largest forces. Where
the forces in a part of the domain are much smaller than elsewhere, that
part may still be far from its solution when the test is met. The option
`local=True` therefore requires the convergence at each free degree of
freedom:

$$
|r_i| \le \max\big(\text{tol} \, \bar{a}_i, \; \tau_i\big),
$$ (ns-local)

where the floor $\tau_i$ is capped by $\max(\tau_i^0, \, \text{tol} \,
\max_j \bar{a}_j)$ instead of $\tau_i^0$. The latter cap is needed for a
start at rest, which has no round-off, while the forces of some degrees
of freedom vanish at the solution, e.g. those of the free horizontal
displacements of a block in a uniaxial compression. The monolithic
blocks of coupled fields, whose rows are of different units, always use
the local test (see [Coupled fields](coupling.md#monolithic-scheme)).

A residual or a force scale which is not finite never passes the test.
Without this rule, an infinite residual would pass it, since $\infty \le
\text{tol} \cdot \infty$. A residual which is not finite at the start
ends the solution with a {class}`~fempy.solvers.ConvergenceError`, since
there is no step to shorten. On the other hand, the finite entries whose
squares overflow, e.g. those of the order of $10^{160}$, are measured
correctly, since the norms are computed with the entries divided by the
largest one. Finally, with Lagrange multipliers, the constraints
$\mathbf{g} = \mathbf{0}$ must also satisfy $\lVert \mathbf{g} \rVert
\le \text{tol} \, \max(1, \lVert \mathbf{g}^0 \rVert)$.

### Step halving and line search

Far from the solution, the full step $\Delta\mathbf{u}$ may overshoot.
Two safeguards then shorten it. First, a step to a state whose residual
is not finite is halved, i.e. $\alpha_k = 1/2, 1/4, \dots$, up to 10
times. Such states arise, e.g., from $\log J$ of an inverted element,
where the ratio $J$ of the deformed and initial volumes is negative, or
from a local return of a law which fails. If the residual is still not
finite, the iterations end with a
{class}`~fempy.solvers.ConvergenceError`, and an analysis cuts its step,
as described below. The latter helps where the halving does not, since a
local return starts from the state at $t_n$, so that the halving reduces
the strain increment of the return only in part.

Second, the line search shortens the steps which do not reduce the
residual. A step is accepted when:

$$
\lVert \mathbf{r}_f(\mathbf{u}^k + \alpha_k \, \Delta\mathbf{u}) \rVert \le (1 - c \, \alpha_k) \, \lVert \mathbf{r}_f(\mathbf{u}^k) \rVert,
\qquad c = 10^{-4},
$$ (ns-armijo)

and otherwise $\alpha_k$ is halved, up to 10 times. Since
$\Delta\mathbf{u}$ is the step of Eq. {eq}`ns-newton`, along which
$\mathrm{d}\mathbf{r}_f / \mathrm{d}\alpha = \mathbf{K}_{ff} \,
\Delta\mathbf{u}_f = -\mathbf{r}_f$, the norm of the residual decreases
at the start as follows:

$$
\frac{\mathrm{d}}{\mathrm{d}\alpha} \lVert \mathbf{r}_f(\mathbf{u}^k + \alpha \, \Delta\mathbf{u}) \rVert \bigg|_{\alpha = 0} = -\lVert \mathbf{r}_f(\mathbf{u}^k) \rVert.
$$ (ns-descent)

Equation {eq}`ns-armijo` thus requires the fraction $c$ of the decrease
predicted by the linearization. This is the condition of sufficient
decrease of Armijo{footcite:p}`armijo1966`, in the form used for
nonlinear equations{footcite:p}`kelley1995`. If no trial step satisfies
it, which occurs at a kink of the residual at $\mathbf{u}^k$, e.g. that
of $|\boldsymbol{\varepsilon}|$ at zero strain, the largest step with a
finite residual, normally the full one, is taken, and the iterations go
on from it. With the local test of Eq. {eq}`ns-local`, each entry of the
residual is divided by its tolerance $\max(\text{tol} \, \bar{a}_i,
\tau_i)$ before the norm is taken, so that the rows of different units
count alike. The line search is not available with Lagrange multipliers,
and asking for both raises an error.

Each trial step costs an evaluation of the residual. Therefore the line
search is off by default. It is turned on, however, for the models with
storage laws, whose content may change sharply in a step, e.g. at the
freezing point (see [Freezing](../laws/freezing.md)), and for the
monolithic blocks of coupled fields, unless they have Lagrange
constraints. As an example, let us consider the equation $\int_\Omega
\arctan(u) \, v \, dV = 0$ for all $v$, whose solution is $u = 0$. For a
uniform $u$, Newton's method gives $u^{k+1} = u^k - (1 + (u^k)^2)
\arctan u^k$. From $|u^0| > 1.3917$, the iterates alternate in sign and
grow without bound, e.g. $2$, $-3.54$, $13.95$, $-279.3$. With the line
search, the first step from $u^0 = 2$ is halved once, and the iterations
then converge in five solves.

### Inexact solves

An iterative linear solver, e.g. the conjugate gradients, need not solve
the systems of Eq. {eq}`ns-newton` exactly. Far from the solution, a
loose solve gives as good a step as an exact one. With `inexact=True`,
the relative tolerance $\eta_k$ of the solve, $\lVert \mathbf{K}_{ff} \,
\Delta\mathbf{u}_f + \mathbf{r}_f \rVert \le \eta_k \, \lVert
\mathbf{r}_f \rVert$, therefore follows the convergence of Newton's
method:

$$
\eta_k = \gamma \left( \frac{\lVert \mathbf{r}_f^k \rVert}{\lVert \mathbf{r}_f^{k-1} \rVert} \right)^2,
\qquad \gamma = 0.9,
$$ (ns-forcing)

which is the second choice of Eisenstat and
Walker{footcite:p}`eisenstat1996`, starting from $\eta_0 = 0.1$. Where
$\gamma \, \eta_{k-1}^2 > 0.1$, $\eta_k$ is not allowed to fall below
it, so that the tolerance does not drop too fast. The tolerance is then
clipped to at most 0.1. Moreover, it is kept at least at the tolerance
of the solver and at $0.5 \, \text{tol} \, \lVert \bar{\mathbf{a}}_f
\rVert / \lVert \mathbf{r}_f^k \rVert$, so that no solve aims below half
of the residual which Eq. {eq}`ns-test` accepts. The tolerances are thus
loose far from the solution and tight near it. As a result, the
iterations take fewer Krylov iterations in all. The direct solvers
ignore this option.

## Ways of solving a step

Many models need no iterations. The rates of the integrators are affine
in the unknowns at the end of the step (see [Time
integration](time-integration.md#steps)). Therefore the system of a step
is affine in $\mathbf{u}$ whenever the internal forces are affine at the
fixed state of the materials at $t_n$. A single step of Eq.
{eq}`ns-newton` then solves it from any start. Moreover, where the
tangent does not change from step to step, it can be assembled and
factorized once. In order to use this, each law declares its
*linearity*, one of the following levels:

| level | the law | examples |
|---|---|---|
| "nonlinear" | the default, always correct | {class}`~fempy.materials.Delayed`, a law of the user which declares no level |
| "affine" | the stress is affine in the strain at fixed internal variables; the flux of a diffusion law is affine in the gradient and the value | {class}`~fempy.materials.Plastic`, {class}`~fempy.materials.Damage`, {class}`~fempy.materials.Implex` of these |
| "constant" | affine, and the tangent depends neither on the strain nor on the state or the time, only on the length of the step; no internal variables | {class}`~fempy.materials.Elastic`, {class}`~fempy.materials.Viscoelastic`, {class}`~fempy.materials.Fourier`, {class}`~fempy.materials.Darcy` |

From the levels of its laws and from its other terms, a model allows one
of three ways of solving a step, of which the fastest is chosen:

| way | a step | the model |
|---|---|---|
| "constant" | $\mathbf{r} = \mathbf{K} \, \mathbf{u} + \mathbf{r}_0 - \mathbf{f}_{ext}$, with $\mathbf{K}$ assembled and factorized once for each length of the step; one solve | as for "linear"; moreover, every law is "constant", the coupling effects read none of the quantities of the own field, and the coefficients of the boundary terms depend on no field and no time |
| "linear" | one evaluation of $\mathbf{r}$ and $\mathbf{K}$, and one solve | every law is "affine" or "constant" and has no internal variables, there are no storage laws, the coupling effects are affine, the loads are fixed or linear in $\mathbf{u}$, and there are no Lagrange or Macro constraints and no radiation |
| "nonlinear" | the iterations of Eq. {eq}`ns-newton` | otherwise |

A plastic law, for example, is "affine" at fixed internal variables.
However, its return changes the internal variables with the strain, so
that its model is solved by the iterations. Its IMPL-EX version, on the
other hand, fixes the internal variables in the step, and its model is
"linear" (see [Regularizations in
time](../laws/regularization.md#implicit-explicit-integration)). In the
way "linear", the residual after the solve is updated as $\mathbf{r} +
\mathbf{K} \, \Delta\mathbf{u}$ instead of being evaluated, so that a
step costs one evaluation and one solve. The test of Eq. {eq}`ns-test`
is applied to the updated residual. A solution which fails it is
evaluated, and the iterations go on. In the way "constant",
$\mathbf{r}_0$ is the residual at $\mathbf{u} = \mathbf{0}$, and the
force scale is $|\mathbf{K}| \, |\mathbf{u}| + |\mathbf{r}_0| +
|\mathbf{f}_{ext}|$. The matrix is kept over the steps of the same
length, and so is its factorization by a direct solver.

A level above the truth gives silently wrong answers, i.e. a single step
of Newton's method or a stale stiffness matrix. A level below it,
however, only costs time. The function {func}`fempy.linearity.check`
therefore tests the declared level of a law at random points. For an
affine law, it checks that its stress or flux $\mathbf{h}$ satisfies
$\mathbf{h}(s \, \mathbf{x} + (1 - s) \, \mathbf{y}) = s \,
\mathbf{h}(\mathbf{x}) + (1 - s) \, \mathbf{h}(\mathbf{y})$ at two
inputs $\mathbf{x}$ and $\mathbf{y}$, with $s = 0.3$ and $s = 2$. For a
constant law, it also checks that the tangent is the same at all the
points and states. The option `fastest` of an analysis caps the way,
e.g. `fastest="nonlinear"` gives the reference of the iterations.
Moreover, {meth}`Analysis.summary <fempy.analysis.Analysis.summary>`
shows the way chosen, together with the reason against the next faster
one.

## Steps of an analysis

### Step cuts

A step which does not converge is cut in half, and its parts are solved
in turn. A step does not converge when Newton's method does not meet its
test within `maxiter` iterations, 20 by default, not counting the lift
of Eq. {eq}`ns-lift`, or when its residual is still not finite after the
halvings. Moreover, a material state which is not finite after the step
fails the step as well. This occurs, e.g., when the return of an IMPL-EX
law fails, which the equilibrium of the step does not see. The ends of
the parts are kept in a stack. After a part converges, the next one goes
from its end to the latest pending end, so that a step cut once may be
completed in two parts. A part which does not converge is cut again,
down to `cutback` halvings, 6 by default, i.e. down to $\Delta t / 64$.
Below that, a {class}`~fempy.solvers.ConvergenceError` is raised, and
the analysis stays at the end of its last converged part. A linear step
with a singular matrix raises the error at once, since the halvings
would not help. After a step, the analysis holds the number of its
halvings in `cuts`, the length of its last converged part in `last_dt`,
and the largest number of iterations of its parts in `iterations`.

### Steps of adaptive length

The method {meth}`~fempy.analysis.Analysis.advance` steps to a final
time in steps of adaptive length. Its first step has the given length
$\Delta t_0$. The length of the next step then follows from the last
one:

$$
\Delta t_{n+1} =
\begin{cases}
\min(g \, \Delta t_n, \; \Delta t_{max}) & \text{after an easy step}, \\
\Delta t_n^{last} & \text{after a step with cuts}, \\
\Delta t_n & \text{otherwise},
\end{cases}
$$ (ns-advance)

where an easy step is one without cuts and with at most $k_{easy}$
iterations, and $\Delta t_n^{last}$ is the length of the last converged
part of a cut step. The factor $g$ (`grow`) is 1.5 by default,
$k_{easy}$ (`easy`) is half of `maxiter`, and $\Delta t_{max}$
(`dt_max`) is the whole interval. The last step is shortened to end at
the final time. For example, the plastic bar of the API reference,
stepped from $\Delta t_0 = 0.1$, reaches the times 0.1, 0.25, 0.475,
0.8125 and 1. A step shorter than `dt_min` counts as not converged. A
function `rule(analysis, dt)` may replace Eq. {eq}`ns-advance`, e.g.
that of {class}`~fempy.analysis.Collapse` described below, while $\Delta
t_{max}$ still applies. A step of IMPL-EX is a single solve, and thus it
is always easy. Its length would therefore grow at every step, and the
accuracy would be lost. Thus {meth}`~fempy.analysis.Analysis.advance`
warns when it steps IMPL-EX laws with growing steps and without a rule.

After the stepping, the attribute `ended` tells why it ended: "end" at
the final time, "stop" when the function `stop(analysis)`, called after
each step, returned true, "failed" after a step which did not converge,
"max_steps" at the largest number of steps, and "tmax" at the time limit
of a {class}`~fempy.monitor.Monitor`. A failure raises the error by
default. With `on_failure="stop"`, however, it ends the stepping, and
the time which was not reached is kept in `failed`. In this way, the
limit load under a load control is found. Beyond it, no equilibrium
exists, and the iterations fail. This is also the classical criterion of
failure in the strength reduction of slopes{footcite:p}`griffiths1999`.
The cuts of the last step then bring the analysis close to the limit.

## Detection of collapse

The failure of the iterations, however, is not a reliable sign of
collapse. Newton's method may fail before the collapse, e.g. for a
non-associated flow or a softening. On the other hand, the steps of
IMPL-EX never fail, even beyond the collapse, where the deformation
grows without bound. Under a displacement control, moreover, the
collapse shows only as a plateau of the reaction. Therefore
{class}`~fempy.analysis.Collapse` serves as the stop of
{meth}`~fempy.analysis.Analysis.advance`, and it detects the onset of a
mechanism from the stress and the strain alone. After each step, it
measures the elastic share of the change of the deformation:

$$
\eta_W = \frac{\lVert \Delta_W\boldsymbol{\sigma} \rVert_{\mathbb{C}^{-1}}}{\lVert \Delta_W\boldsymbol{\varepsilon} \rVert_{\mathbb{C}}},
\qquad
\Delta_W(\cdot) = (\cdot) - (\cdot)_W,
$$ (ns-eta)

where the norms are the energy norms over the domain, given by Eq.
{eq}`eq-energy-norm`, and $\mathbb{C}$ is a reference stiffness. The
changes $\Delta_W$ are those over a window, i.e. since the latest
earlier step whose strain $\boldsymbol{\varepsilon}_W$ satisfies:

$$
\lVert \boldsymbol{\varepsilon} - \boldsymbol{\varepsilon}_W \rVert_{\mathbb{C}} \ge w \, \lVert \boldsymbol{\varepsilon} - \boldsymbol{\varepsilon}_0 \rVert_{\mathbb{C}},
$$ (ns-window)

or since the start, if no step does. Here $\boldsymbol{\varepsilon}_0$
is the strain at the start of {meth}`~fempy.analysis.Analysis.advance`,
and the window $w$ (`window`) is 0.2 by default. Thus the changes are
taken over a fixed fraction of the deformation, rather than over a
single step, whose length varies. Moreover, each stage of an analysis,
e.g. after its weight is applied, is measured from where it starts.

In an elastic response, $\Delta_W\boldsymbol{\sigma} = \mathbb{C} :
\Delta_W\boldsymbol{\varepsilon}$ at every point, so that $\eta_W = 1$.
In a plastic flow, $\Delta_W\boldsymbol{\sigma} = \mathbb{C} :
(\Delta_W\boldsymbol{\varepsilon} -
\Delta_W\boldsymbol{\varepsilon}_p)$, where $\boldsymbol{\varepsilon}_p$
is the plastic strain, and $\eta_W$ decreases. At a mechanism, the
stresses stop changing, while the deformation goes on, and $\eta_W$
falls to 0. The stop fires when $\eta_W$ has stayed below the threshold
$\bar{\eta}$ (`eta`), 0.05 by default, while the strain grew by one more
window, i.e. when $\lVert \boldsymbol{\varepsilon} -
\boldsymbol{\varepsilon}_b \rVert_{\mathbb{C}} \ge w \, \lVert
\boldsymbol{\varepsilon} - \boldsymbol{\varepsilon}_0
\rVert_{\mathbb{C}}$, with $\boldsymbol{\varepsilon}_b$ the strain at
the first step below $\bar{\eta}$. The delay is needed since a
non-associated flow hovers near the threshold before the collapse. For a
proportional strain $\boldsymbol{\varepsilon} = \lambda \,
\boldsymbol{\varepsilon}^*$, with $\lambda = \lambda_b$ at
$\boldsymbol{\varepsilon}_b$, the stop thus fires at $\lambda =
\lambda_b / (1 - w)$. The stop also fires at a strain or a stress which
is not finite. For example, a perfectly plastic bar in plane strain,
pulled to eight times its yield strain in steps of equal lengths, gives
$\eta_W = 1$ in the elastic steps, $0.57$ in the step in which it yields
and $0.13$ in the next one. Then $\eta_W$ decreases slowly, as the
stress perpendicular to the plane approaches its limit, half of the
axial stress. It falls below $0.05$ at $t = 0.4$, and the stop fires at
$t = 0.5 = 0.4 / 0.8$.

The reference stiffness is, by default, the derivative of the stress of
a law with respect to the strain at zero strain and zero state, with the
internal variables fixed. It is obtained by automatic differentiation,
and it is the elastic stiffness of the plastic laws and the undamaged
one of the damage laws. A law given by an {class}`~fempy.materials.of`
of scalar inputs, e.g. of the time, is evaluated, while one which varies
over the points needs the stiffness `C` to be given. For an IMPL-EX law,
$\boldsymbol{\sigma}$ is the stress of the new state, on the yield
surface, and not the stress of the equilibrium of the step, which is not
on it.

The test uses neither the loads nor the reactions nor the control.
Therefore it holds under prescribed displacements, loads, gravity or a
strength reduction alike. In particular, the second-order work, the
classical measure of stability{footcite:p}`hill1958`, would not do. By
the virtual work at the equilibrium, with fixed supports, it is given
by:

$$
\int_\Omega \Delta\boldsymbol{\sigma} : \Delta\boldsymbol{\varepsilon} \, dV = \Delta\mathbf{f}_{ext} \cdot \Delta\mathbf{u},
$$ (ns-second-order)

which vanishes identically under a strength reduction, where the loads
are constant. For the bar under a constant traction and a reduced
strength, it is indeed $5 \cdot 10^{-11}$ of $\int_\Omega
|\Delta\boldsymbol{\sigma}| \, |\Delta\boldsymbol{\varepsilon}| \, dV$
in the step in which the bar yields, while $\eta_W = 0.027$.

With IMPL-EX laws, {class}`~fempy.analysis.Collapse` also sets the
lengths of the steps of {meth}`~fempy.analysis.Analysis.advance`,
through its method {meth}`~fempy.analysis.Collapse.next_dt`:

$$
\Delta t_{n+1} = \Delta t_n \, \max\left(0.5, \; \min\left(1.2, \; \frac{\delta}{|\Delta \log \eta_W|}, \; \frac{\bar{\rho}}{\rho}, \; \sqrt{\frac{\bar{e}}{e}}\right)\right),
$$ (ns-implex-rule)

where $\Delta \log \eta_W$ is the change of $\log \eta_W$ in the last
step, $\rho$ is the largest stress released at a point by the change of
the internal variables in the step, relative to the stress at the point,
and $e$ is the error of IMPL-EX of Eq. {eq}`rg-error`. The bounds are
0.5 (`shrink`), 1.2 (`grow`), $\delta = 0.03$ (`dlog_eta`),
$\bar{\rho} = 3$ (`release`) and $\bar{e} = 10^{-3}$ (`err`). The three
limits resolve the global failure process, the localization bands and
the error of the extrapolation, respectively, as described in
[Regularizations in
time](../laws/regularization.md#error-and-length-of-the-steps). An error
which did not fall when the step was shortened is not that of the step,
but the drift of the earlier steps. The step is then held, not shortened
again. Without IMPL-EX laws, {meth}`~fempy.analysis.Collapse.next_dt`
returns None, and the steps follow Eq. {eq}`ns-advance`.
{class}`~fempy.analysis.Collapse` applies to a solid
{class}`~fempy.analysis.Analysis` with laws, and not to a
{class}`~fempy.coupling.CoupledAnalysis`.

## Symbols

The symbols of this page, in addition to the [common
symbols](../notation.md#common-symbols), are as follows:

| symbol | meaning | fempy |
|---|---|---|
| $\mathbf{r}$, $r_i$ | residual of the system of a step | `r` returned by the `system` of {func}`~fempy.solvers.newton` |
| $\mathbf{u}$ | vector of the nodal unknowns | `u` of {func}`~fempy.solvers.newton` |
| $\mathbf{K}$ | tangent, or the matrix of a step | `K` returned by the `system` of {func}`~fempy.solvers.newton` |
| $\mathbf{f}_{int}$, $\mathbf{f}_{ext}$ | internal and external forces | |
| $f$, $p$ | free and prescribed degrees of freedom, as subscripts | `fixed` of {func}`~fempy.solvers.newton` |
| $k$ | counter of the iterations | |
| $\Delta\mathbf{u}$ | Newton's step, Eq. {eq}`ns-newton` | |
| $\alpha_k$, $\alpha$ | fraction of Newton's step | |
| $\bar{\mathbf{u}}_p$ | new prescribed values | {class}`~fempy.constraints.Dirichlet` |
| $\mathbf{a}$, $a_{bi}$ | force scale, Eq. {eq}`ns-scale` | `a` returned by the `system` of {func}`~fempy.solvers.newton` |
| $dv_g$ | volume represented by the integration point $g$ | {attr}`Domain.dv <fempy.domain.Domain.dv>` |
| $\varphi_{b\alpha}$ | shape function of the node $b$ and its gradient, Eq. {eq}`wf-residual` | |
| $S_{i\alpha}$ | derivative of the integrand with respect to the test function, Eq. {eq}`wf-residual` | |
| $\bar{\mathbf{a}}$ | largest force scale over the iterations | |
| $\text{tol}$ | tolerance of the test of convergence | `tol` of {func}`~fempy.solvers.newton` and of {class}`~fempy.analysis.Analysis` |
| $\boldsymbol{\tau}$, $\tau_i$ | round-off floor of the residual, Eq. {eq}`ns-floor` | |
| $\epsilon$ | machine epsilon | |
| $\tau_i^0$ | cap of the floor, its first term at the first iterate tested | |
| $\mathbf{g}$ | residual of the Lagrange constraints | `g` of {class}`~fempy.constraints.Lagrange` |
| $J$ | ratio of the deformed and initial volumes | |
| $c$ | fraction of the predicted decrease, Eq. {eq}`ns-armijo` | |
| $u$, $v$ | scalar unknown and test function of the example of the line search | |
| $\eta_k$ | relative tolerance of an inexact solve, Eq. {eq}`ns-forcing` | `inexact` of {func}`~fempy.solvers.newton` |
| $\gamma$ | factor of Eq. {eq}`ns-forcing` | |
| $\mathbf{r}_0$ | residual at $\mathbf{u} = \mathbf{0}$ in the way "constant" | |
| $\mathbf{h}$ | stress or flux of a law as a function of its inputs | {func}`fempy.linearity.check` |
| $s$ | weight of the test of affinity | |
| $\Delta t_0$ | length of the first step of an adaptive stepping | `dt` of {meth}`~fempy.analysis.Analysis.advance` |
| $g$ | growth factor of the steps, Eq. {eq}`ns-advance` | `grow` of {meth}`~fempy.analysis.Analysis.advance` |
| $\Delta t_{max}$ | longest step | `dt_max` of {meth}`~fempy.analysis.Analysis.advance` |
| $k_{easy}$ | largest number of iterations of an easy step | `easy` of {meth}`~fempy.analysis.Analysis.advance` |
| $\Delta t_n^{last}$ | length of the last converged part of a cut step | `last_dt` of {class}`~fempy.analysis.Analysis` |
| $\eta_W$ | elastic share of the change of the deformation, Eq. {eq}`ns-eta` | `etas` of {class}`~fempy.analysis.Collapse` |
| $\Delta_W(\cdot)$, $(\cdot)_W$ | change over the window and value at its start | |
| $\mathbb{C}$ | reference stiffness | `C` of {class}`~fempy.analysis.Collapse` |
| $w$ | window, as a fraction of the deformation since the start | `window` of {class}`~fempy.analysis.Collapse` |
| $\boldsymbol{\varepsilon}_0$ | strain at the start of {meth}`~fempy.analysis.Analysis.advance` | |
| $\boldsymbol{\varepsilon}_p$ | plastic strain | state `"plastic_strain"` of {class}`~fempy.materials.Plastic` |
| $\bar{\eta}$ | threshold of $\eta_W$ | `eta` of {class}`~fempy.analysis.Collapse` |
| $\boldsymbol{\varepsilon}_b$ | strain at the first step below $\bar{\eta}$ | its time: `first` of {class}`~fempy.analysis.Collapse` |
| $\lambda$, $\boldsymbol{\varepsilon}^*$ | factor and direction of a proportional strain | |
| $\lambda_b$ | factor of the strain $\boldsymbol{\varepsilon}_b$ | |
| $\delta$ | largest change of $\log \eta_W$ in a step | `dlog_eta` of {class}`~fempy.analysis.Collapse` |
| $\rho$ | largest relative stress released in a step | {meth}`~fempy.analysis.Collapse.released` |
| $\bar{\rho}$ | largest $\rho$ allowed | `release` of {class}`~fempy.analysis.Collapse` |
| $e$ | error of IMPL-EX, Eq. {eq}`rg-error` | `errors` of {class}`~fempy.analysis.Collapse` |
| $\bar{e}$ | target error of IMPL-EX | `err` of {class}`~fempy.analysis.Collapse` |
| $\sigma_y$ | yield stress | `sy` of {class}`~fempy.materials.Mises` |
| $\bar{t}$ | traction on a bar | |
| $F_c$ | factor of the strength reduction at the collapse | |

## Verification

Newton's method is verified by the tests in
`fempy/tests/test_convergence.py` and `fempy/tests/test_solvers.py`, the
line search in `fempy/tests/test_storage.py`, and the steps and the stop
of collapse in `fempy/tests/test_analysis.py`. In these tests, the
following properties are checked:

- A nonlinear conduction in a bar gives the same solution, within
  $10^{-12}$, with the conductivity 1 and $10^{-8}$. The test relative
  to the residual at the start, kept for the systems without a force
  scale, stops early with the latter.
- Two unconnected blocks, a linear one and a strongly nonlinear one with
  the fluxes $10^6$ times smaller, are solved together. The test in the
  norm stops when the first block is solved, while the local test solves
  the second one as well.
- Where every term vanishes at the solution, e.g. between two equal end
  temperatures, or at the free horizontal displacements of a compressed
  block started at rest with the local test, the round-off floor accepts
  the solution.
- A residual which becomes not finite beyond the solution is halved and
  converges to the solution of the plain iterations. A residual or a
  force scale which is not finite at the start is an error, while the
  residuals of the order of $10^{160}$ give the solution of the scale 1.
- The equation $\int_\Omega \arctan(u) \, v \, dV = 0$ diverges from
  $u^0 = 2$ without the line search, and converges to zero with it.
- The inexact solves give the solution of the exact ones with fewer
  Krylov iterations in all, starting from the tolerance 0.1 and
  tightening below $10^{-3}$.
- A step of a linear system takes one evaluation and one solve, also
  with a change of the prescribed values. Its solution and its reactions
  agree with those of the iterations within $10^{-12}$.
- A step too large for three iterations is cut, and its result agrees
  with that of eight small steps, up to the dependence on the path. A
  material whose local return fails on a large step is halved by
  Newton's method in vain, and the cuts of the analysis recover the
  result of small steps. Without the cuts, the step raises the error,
  and the analysis keeps its last converged state.
- The adaptive steps grow after the easy steps, and they reach the
  result of the fixed steps in fewer steps. The stop, the failure with
  `on_failure="stop"`, `dt_min` and `max_steps` end the stepping as
  described.
- Under a strength reduction of a bar in plane strain, with the yield
  stress $\sigma_y$ and the traction $\bar{t}$, the iterations fail
  beyond the exact factor of the reduction at the collapse, $F_c = 2
  \sigma_y / (\sqrt{3} \, \bar{t})$, and the analysis stops within
  $10^{-4}$ below it. With IMPL-EX and
  {class}`~fempy.analysis.Collapse`, the stop is within 1% of $F_c$, and
  each step is between 0.5 and 1.2 times the last one, unless it is
  limited by `dt_max`.
- The stop of collapse gives $\eta_W = 1$ in elastic steps. In the
  contained flow of the bar, it fires only after the strain grew by one
  window past the first crossing, and not when the bar unloads after a
  dip below the threshold. A stage measured from its own start stops
  earlier than the one measured from rest.
- The collapse of a strip footing by IMPL-EX, with associated flow, is
  within 1% of the plateau of the reaction found by Newton's method with
  the line search.
- An elastic model is solved by the way "constant", and an IMPL-EX one
  by the way "linear". The steps of the latter agree with those of the
  iterations within $10^{-10}$.

Moreover, in all the tests of fempy, every step solved by the way
"constant" or "linear" is solved again by Newton's iterations, and the
two solutions must agree. The function {func}`fempy.linearity.check`
rejects a law declared "constant" whose stress is not affine, as shown
by its example in the API reference.

## References

```{footbibliography}
```
